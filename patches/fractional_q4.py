"""Exact Meta `fractional_q4` (QAT INT4, gs=256, fp zero-point) quantization backend
for vLLM on NVIDIA Ampere (sm_80, CMP 170HX).

Hybrid Dual-Precision Architecture:
  - M <= W8A8_MIN_M (default 48, 1-2 user decode / DFlash2 verify):
      74-SM autotuned Humming W4A16 (uint4, gs=256, exact FP16 scale & zero_point)
      + pure-functional sm_80 CUDA fused sandwich RMSNorm (4.3 us/call)
      + fused DFlash2 5-layer context KV GEMM (10240x6656)
  - M > W8A8_MIN_M (default >48, 4+ user decode & ALL prefill chunks):
      CUTLASS W8A8 INT8 Tensor Cores (~250 TOPS @ 180W) with:
        * Fused CUDA sandwich_rms_norm -> INT8 (103 layers)
        * Fused CUDA silu_and_mul -> INT8 (52 layers)
        * Fused CUDA sigmoid_mul -> INT8 (52 layers)
        * Zero-copy 1024-row chunked CUTLASS for down_proj (6656x19968: 227 -> 252+ TOPS)

Toggle via env vars:
  - GLIMMER_DUAL_W8A8=1 (default 1): enable Dual W4A16 + CUTLASS W8A8
  - GLIMMER_W8A8_MIN_M=48 (default 48): switch threshold M > threshold -> W8A8
  - GLIMMER_HUMMING_TUNING=/glimmer-patches/tuning_sm80.json: per-shape 74-SM tile table
  - GLIMMER_FUSED_SANDWICH=1 (default 1): enable custom sm_80 CUDA fused ops
  - GLIMMER_FUSE_DFLASH_KV=1 (default 1): enable fused 5-layer DFlash2 context KV GEMM
"""
from __future__ import annotations

import ctypes
import json
import os
import re
from typing import Any

import torch
import torch.nn.functional as F
from torch.nn.parameter import Parameter

from humming import dtypes as hm_dtypes
from humming.config import LayerConfig
from humming.forward import humming_forward
from humming.transform import transform_humming_tensors

import vllm.utils.humming as _hm
from vllm import _custom_ops as vops
from vllm.model_executor.layers.linear import (
    LinearBase,
    LinearMethodBase,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.quantization import register_quantization_config
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.parameter import (
    GroupQuantScaleParameter,
    PackedvLLMParameter,
)
from vllm.model_executor.utils import set_weight_attrs

# Shared per-device Humming Stream-K locks
_HUMMING_LOCKS: dict[torch.device, torch.Tensor] = {}

# Registry of layer metadata keyed by integer id (opaque to torch.compile / Dynamo)
_LAYER_REGISTRY: list[dict[str, Any]] = []

_TUNING_TABLE: dict[str, Any] | None = None

# Custom sm_80 CUDA kernel library
_GLIMMER_CUDA_LIB: ctypes.CDLL | None = None
_GLIMMER_CUDA_TRIED: bool = False


def _get_glimmer_cuda_lib() -> ctypes.CDLL | None:
    global _GLIMMER_CUDA_LIB, _GLIMMER_CUDA_TRIED
    if not _GLIMMER_CUDA_TRIED:
        _GLIMMER_CUDA_TRIED = True
        candidates = [
            os.environ.get("GLIMMER_CUDA_LIB", ""),
            os.path.join(
                os.path.dirname(os.path.abspath(__file__)), "libglimmer_sm80.so"
            ),
        ]
        so_path = next((p for p in candidates if p and os.path.isfile(p)), "")
        if so_path:
            lib = ctypes.CDLL(so_path)
            for name in (
                "glimmer_sandwich_rms_norm_f16",
                "glimmer_sandwich_rms_norm_bf16",
            ):
                fn = getattr(lib, name)
                fn.argtypes = [ctypes.c_void_p] * 6 + [
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_float,
                    ctypes.c_float,
                    ctypes.c_void_p,
                ]
                fn.restype = None
            for name in (
                "glimmer_sandwich_rms_norm_i8_f16",
                "glimmer_sandwich_rms_norm_i8_bf16",
            ):
                fn = getattr(lib, name)
                fn.argtypes = [ctypes.c_void_p] * 7 + [
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_float,
                    ctypes.c_float,
                    ctypes.c_void_p,
                ]
                fn.restype = None
            for name in (
                "glimmer_silu_and_mul_i8_f16",
                "glimmer_silu_and_mul_i8_bf16",
            ):
                fn = getattr(lib, name)
                fn.argtypes = [ctypes.c_void_p] * 3 + [
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_void_p,
                ]
                fn.restype = None
            for name in (
                "glimmer_sigmoid_mul_i8_f16",
                "glimmer_sigmoid_mul_i8_bf16",
            ):
                fn = getattr(lib, name)
                fn.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_int64,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_void_p,
                ]
                fn.restype = None
            _GLIMMER_CUDA_LIB = lib
    return _GLIMMER_CUDA_LIB


def has_fused_sm80_ops() -> bool:
    return (
        os.environ.get("GLIMMER_FUSED_SANDWICH", "1") == "1"
        and _get_glimmer_cuda_lib() is not None
    )


def _enable_dflash_fused_context_kv() -> None:
    """Enable vLLM's built-in fused 5-layer context KV GEMM (10240x6656) for FractionalQ4 DFlash2."""
    if os.environ.get("GLIMMER_FUSE_DFLASH_KV", "1") != "1":
        return
    try:
        from vllm.model_executor.models import qwen3_dflash

        if getattr(qwen3_dflash, "_glimmer_fq4_patched", False):
            return
        orig_is_mxfp8 = qwen3_dflash._is_mxfp8_linear

        def _is_fused_ctx_kv_linear(layer: torch.nn.Module) -> bool:
            if isinstance(
                getattr(layer, "quant_config", None), FractionalQ4Config
            ) and not isinstance(layer.quant_method, UnquantizedLinearMethod):
                return True
            return orig_is_mxfp8(layer)

        qwen3_dflash._is_mxfp8_linear = _is_fused_ctx_kv_linear
        qwen3_dflash._QKV_PARAM = re.compile(
            r"^layers\.(\d+)\.self_attn\.qkv_proj\.(weight|weight_packed|weight_scale|weight_offset|bias)$"
        )
        qwen3_dflash._glimmer_fq4_patched = True
    except Exception:
        pass


def _get_locks(device: torch.device) -> torch.Tensor:
    locks = _HUMMING_LOCKS.get(device)
    if locks is None:
        locks = _hm.create_humming_locks(device)
        _HUMMING_LOCKS[device] = locks
    return locks


def _get_tuning_table() -> dict[str, Any]:
    global _TUNING_TABLE
    if _TUNING_TABLE is None:
        path = os.environ.get("GLIMMER_HUMMING_TUNING", "")
        if path and os.path.isfile(path):
            with open(path) as f:
                _TUNING_TABLE = json.load(f)
        else:
            _TUNING_TABLE = {}
    return _TUNING_TABLE


_USE_74SM_TUNING: dict[torch.device, bool] = {}


def _is_170hx(device: torch.device) -> bool:
    cached = _USE_74SM_TUNING.get(device)
    if cached is None:
        if os.environ.get("GLIMMER_FORCE_TUNING", "0") == "1":
            cached = True
        else:
            props = torch.cuda.get_device_properties(device)
            cached = (props.major, props.minor) == (8, 0) and props.multi_processor_count == 74
        _USE_74SM_TUNING[device] = cached
    return cached


def _select_tuning_config(
    shape_n: int, shape_k: int, gs: int, m: int, device: torch.device
) -> dict | None:
    if not _is_170hx(device):
        return None
    tbl = _get_tuning_table()
    if not tbl:
        return None
    entry = tbl.get(f"{shape_n}x{shape_k}x{gs}")
    if not entry:
        return None
    for max_m, cfg in entry:
        if m <= max_m:
            return cfg
    return None


def _dual_w8a8_enabled() -> bool:
    return os.environ.get("GLIMMER_DUAL_W8A8", "1") == "1"


def _w8a8_min_m() -> int:
    return int(os.environ.get("GLIMMER_W8A8_MIN_M", "48"))


def _pad_n_256(n: int) -> int:
    return ((n + 255) // 256) * 256


def _cutlass_w8a8_mm(
    x_i8: torch.Tensor,
    w_i8_col: torch.Tensor,
    x_sc: torch.Tensor,
    w_i8_scale: torch.Tensor,
    out_dtype: torch.dtype,
    orig_n: int,
    shape_k: int,
) -> torch.Tensor:
    """Zero-copy CUTLASS W8A8 GEMM with 1024-row chunking for down_proj (6656x19968) at M>2048."""
    m = x_i8.size(0)
    out = torch.empty((m, orig_n), dtype=out_dtype, device=x_i8.device)
    if m > 2048 and orig_n == 6656 and shape_k >= 16384:
        for s in range(0, m, 1024):
            e = min(s + 1024, m)
            torch.ops._C.cutlass_scaled_mm(
                out[s:e], x_i8[s:e], w_i8_col, x_sc[s:e], w_i8_scale, None
            )
    else:
        torch.ops._C.cutlass_scaled_mm(out, x_i8, w_i8_col, x_sc, w_i8_scale, None)
    return out


def _run_humming(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    zero_point: torch.Tensor,
    meta: dict[str, Any],
) -> torch.Tensor:
    cfg: LayerConfig = meta["layer_config"]
    tuning = _select_tuning_config(
        cfg.shape_n, cfg.shape_k, meta["eff_gs"], x.size(0), x.device
    )
    out = humming_forward(
        cfg,
        inputs=x,
        weight=weight,
        weight_scale=weight_scale,
        zero_point=zero_point,
        locks=meta["locks"],
        tuning_config=tuning,
    )
    if meta["padded_n"] != meta["orig_n"]:
        out = out[:, : meta["orig_n"]].contiguous()
    return out


@torch.library.custom_op("glimmer::fq4_linear", mutates_args=())
def _fq4_linear_op(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    zero_point: torch.Tensor,
    w_i8_col: torch.Tensor,
    w_i8_scale: torch.Tensor,
    layer_id: int,
) -> torch.Tensor:
    meta = _LAYER_REGISTRY[layer_id]
    m = x.size(0)
    if w_i8_col.numel() > 0 and m > meta["w8a8_min_m"]:
        x_i8, x_sc, _ = vops.scaled_int8_quant(x)
        return _cutlass_w8a8_mm(
            x_i8,
            w_i8_col,
            x_sc,
            w_i8_scale,
            x.dtype,
            meta["orig_n"],
            meta["layer_config"].shape_k,
        )
    return _run_humming(x, weight, weight_scale, zero_point, meta)


@_fq4_linear_op.register_fake
def _fq4_linear_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    zero_point: torch.Tensor,
    w_i8_col: torch.Tensor,
    w_i8_scale: torch.Tensor,
    layer_id: int,
) -> torch.Tensor:
    orig_n = _LAYER_REGISTRY[layer_id]["orig_n"]
    return torch.empty((x.size(0), orig_n), dtype=x.dtype, device=x.device)


@torch.library.custom_op("glimmer::sandwich_rms_norm", mutates_args=())
def _sandwich_rms_norm_op(
    x: torch.Tensor,
    residual: torch.Tensor,
    w_post: torch.Tensor,
    w_pre: torch.Tensor,
    eps_post: float,
    eps_pre: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    lib = _get_glimmer_cuda_lib()
    assert lib is not None
    x_c = x.contiguous()
    r_c = residual.contiguous()
    out = torch.empty_like(x_c)
    res_out = torch.empty_like(r_c)
    if x_c.numel() > 0:
        stream = torch.cuda.current_stream(x_c.device).cuda_stream
        fn = (
            lib.glimmer_sandwich_rms_norm_f16
            if x_c.dtype == torch.float16
            else lib.glimmer_sandwich_rms_norm_bf16
        )
        fn(
            x_c.data_ptr(),
            r_c.data_ptr(),
            res_out.data_ptr(),
            out.data_ptr(),
            w_post.data_ptr(),
            w_pre.data_ptr(),
            x_c.size(0),
            x_c.size(1),
            float(eps_post),
            float(eps_pre),
            ctypes.c_void_p(stream),
        )
    return out, res_out


@_sandwich_rms_norm_op.register_fake
def _sandwich_rms_norm_fake(
    x: torch.Tensor,
    residual: torch.Tensor,
    w_post: torch.Tensor,
    w_pre: torch.Tensor,
    eps_post: float,
    eps_pre: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(x), torch.empty_like(residual)


@torch.library.custom_op("glimmer::sandwich_norm_linear", mutates_args=())
def _sandwich_norm_linear_op(
    x: torch.Tensor,
    residual: torch.Tensor,
    w_post: torch.Tensor,
    w_pre: torch.Tensor,
    eps_post: float,
    eps_pre: float,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    zero_point: torch.Tensor,
    w_i8_col: torch.Tensor,
    w_i8_scale: torch.Tensor,
    layer_id: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    lib = _get_glimmer_cuda_lib()
    assert lib is not None
    meta = _LAYER_REGISTRY[layer_id]
    x_c = x.contiguous()
    r_c = residual.contiguous()
    m, h = x_c.size(0), x_c.size(1)
    res_out = torch.empty_like(r_c)
    if m == 0:
        return (
            torch.empty((0, meta["orig_n"]), dtype=x_c.dtype, device=x_c.device),
            res_out,
        )

    stream = torch.cuda.current_stream(x_c.device).cuda_stream
    if w_i8_col.numel() > 0 and m > meta["w8a8_min_m"]:
        x_i8 = torch.empty((m, h), dtype=torch.int8, device=x_c.device)
        x_sc = torch.empty((m, 1), dtype=torch.float32, device=x_c.device)
        fn = (
            lib.glimmer_sandwich_rms_norm_i8_f16
            if x_c.dtype == torch.float16
            else lib.glimmer_sandwich_rms_norm_i8_bf16
        )
        fn(
            x_c.data_ptr(),
            r_c.data_ptr(),
            res_out.data_ptr(),
            x_i8.data_ptr(),
            x_sc.data_ptr(),
            w_post.data_ptr(),
            w_pre.data_ptr(),
            m,
            h,
            float(eps_post),
            float(eps_pre),
            ctypes.c_void_p(stream),
        )
        out = _cutlass_w8a8_mm(
            x_i8,
            w_i8_col,
            x_sc,
            w_i8_scale,
            x_c.dtype,
            meta["orig_n"],
            meta["layer_config"].shape_k,
        )
        return out, res_out

    norm_out = torch.empty_like(x_c)
    fn = (
        lib.glimmer_sandwich_rms_norm_f16
        if x_c.dtype == torch.float16
        else lib.glimmer_sandwich_rms_norm_bf16
    )
    fn(
        x_c.data_ptr(),
        r_c.data_ptr(),
        res_out.data_ptr(),
        norm_out.data_ptr(),
        w_post.data_ptr(),
        w_pre.data_ptr(),
        m,
        h,
        float(eps_post),
        float(eps_pre),
        ctypes.c_void_p(stream),
    )
    out = _run_humming(norm_out, weight, weight_scale, zero_point, meta)
    return out, res_out


@_sandwich_norm_linear_op.register_fake
def _sandwich_norm_linear_fake(
    x: torch.Tensor,
    residual: torch.Tensor,
    w_post: torch.Tensor,
    w_pre: torch.Tensor,
    eps_post: float,
    eps_pre: float,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    zero_point: torch.Tensor,
    w_i8_col: torch.Tensor,
    w_i8_scale: torch.Tensor,
    layer_id: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    orig_n = _LAYER_REGISTRY[layer_id]["orig_n"]
    return (
        torch.empty((x.size(0), orig_n), dtype=x.dtype, device=x.device),
        torch.empty_like(residual),
    )


@torch.library.custom_op("glimmer::silu_mul_down", mutates_args=())
def _silu_mul_down_op(
    gate_up: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    zero_point: torch.Tensor,
    w_i8_col: torch.Tensor,
    w_i8_scale: torch.Tensor,
    layer_id: int,
) -> torch.Tensor:
    lib = _get_glimmer_cuda_lib()
    assert lib is not None
    meta = _LAYER_REGISTRY[layer_id]
    gu_c = gate_up.contiguous()
    m = gu_c.size(0)
    inter = gu_c.size(1) // 2
    if m == 0:
        return torch.empty((0, meta["orig_n"]), dtype=gu_c.dtype, device=gu_c.device)

    if w_i8_col.numel() > 0 and m > meta["w8a8_min_m"]:
        x_i8 = torch.empty((m, inter), dtype=torch.int8, device=gu_c.device)
        x_sc = torch.empty((m, 1), dtype=torch.float32, device=gu_c.device)
        stream = torch.cuda.current_stream(gu_c.device).cuda_stream
        fn = (
            lib.glimmer_silu_and_mul_i8_f16
            if gu_c.dtype == torch.float16
            else lib.glimmer_silu_and_mul_i8_bf16
        )
        fn(
            gu_c.data_ptr(),
            x_i8.data_ptr(),
            x_sc.data_ptr(),
            m,
            inter,
            ctypes.c_void_p(stream),
        )
        return _cutlass_w8a8_mm(
            x_i8,
            w_i8_col,
            x_sc,
            w_i8_scale,
            gu_c.dtype,
            meta["orig_n"],
            meta["layer_config"].shape_k,
        )

    act = torch.empty((m, inter), dtype=gu_c.dtype, device=gu_c.device)
    torch.ops._C.silu_and_mul(act, gu_c)
    return _run_humming(act, weight, weight_scale, zero_point, meta)


@_silu_mul_down_op.register_fake
def _silu_mul_down_fake(
    gate_up: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    zero_point: torch.Tensor,
    w_i8_col: torch.Tensor,
    w_i8_scale: torch.Tensor,
    layer_id: int,
) -> torch.Tensor:
    orig_n = _LAYER_REGISTRY[layer_id]["orig_n"]
    return torch.empty((gate_up.size(0), orig_n), dtype=gate_up.dtype, device=gate_up.device)


@torch.library.custom_op("glimmer::sigmoid_mul_o_proj", mutates_args=())
def _sigmoid_mul_o_proj_op(
    attn_out: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    zero_point: torch.Tensor,
    w_i8_col: torch.Tensor,
    w_i8_scale: torch.Tensor,
    layer_id: int,
) -> torch.Tensor:
    lib = _get_glimmer_cuda_lib()
    assert lib is not None
    meta = _LAYER_REGISTRY[layer_id]
    a_c = attn_out.contiguous()
    m, d = a_c.size(0), a_c.size(1)
    if m == 0:
        return torch.empty((0, meta["orig_n"]), dtype=a_c.dtype, device=a_c.device)

    if w_i8_col.numel() > 0 and m > meta["w8a8_min_m"] and gate.stride(1) == 1:
        x_i8 = torch.empty((m, d), dtype=torch.int8, device=a_c.device)
        x_sc = torch.empty((m, 1), dtype=torch.float32, device=a_c.device)
        stream = torch.cuda.current_stream(a_c.device).cuda_stream
        fn = (
            lib.glimmer_sigmoid_mul_i8_f16
            if a_c.dtype == torch.float16
            else lib.glimmer_sigmoid_mul_i8_bf16
        )
        fn(
            a_c.data_ptr(),
            gate.data_ptr(),
            gate.stride(0),
            x_i8.data_ptr(),
            x_sc.data_ptr(),
            m,
            d,
            ctypes.c_void_p(stream),
        )
        return _cutlass_w8a8_mm(
            x_i8,
            w_i8_col,
            x_sc,
            w_i8_scale,
            a_c.dtype,
            meta["orig_n"],
            meta["layer_config"].shape_k,
        )

    gated = torch.sigmoid(gate) * a_c
    return _run_humming(gated, weight, weight_scale, zero_point, meta)


@_sigmoid_mul_o_proj_op.register_fake
def _sigmoid_mul_o_proj_fake(
    attn_out: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    zero_point: torch.Tensor,
    w_i8_col: torch.Tensor,
    w_i8_scale: torch.Tensor,
    layer_id: int,
) -> torch.Tensor:
    orig_n = _LAYER_REGISTRY[layer_id]["orig_n"]
    return torch.empty((attn_out.size(0), orig_n), dtype=attn_out.dtype, device=attn_out.device)


def _build_per_channel_int8(
    weight_packed_u8: torch.Tensor,
    weight_scale_f16: torch.Tensor,
    weight_offset_f16: torch.Tensor,
    eff_gs: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dequantize exact fractional_q4 -> per-channel symmetric INT8 [N, K]."""
    orig_n, k_half = weight_packed_u8.shape
    shape_k = k_half * 2
    device = weight_packed_u8.device
    w_i8 = torch.empty((orig_n, shape_k), dtype=torch.int8, device=device)
    w_sc = torch.empty((1, orig_n), dtype=torch.float32, device=device)
    chunk = 8192
    for start in range(0, orig_n, chunk):
        end = min(start + chunk, orig_n)
        wp = weight_packed_u8[start:end]
        ws = weight_scale_f16[start:end].float()
        wo = weight_offset_f16[start:end].float()
        q = torch.stack((wp & 0x0F, wp >> 4), dim=-1).reshape(end - start, shape_k)
        w = (
            (q.float().view(end - start, shape_k // eff_gs, eff_gs) + wo[..., None])
            * ws[..., None]
        ).view(end - start, shape_k)
        amax = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
        sc = amax / 127.0
        w_sc[0, start:end] = sc.squeeze(1)
        w_i8[start:end] = torch.round(w / sc).clamp(-127, 127).to(torch.int8)
    return w_i8, w_sc


def _pack_to_humming(
    weight_packed_u8: torch.Tensor,
    weight_scale_f16: torch.Tensor,
    weight_offset_f16: torch.Tensor,
    eff_gs: int,
    params_dtype: torch.dtype,
) -> tuple[LayerConfig, dict[str, torch.Tensor], int]:
    """Convert Meta packed uint8 [N, K/2] + fp16 scale/offset [N, K/gs] into Humming tensors."""
    orig_n, k_half = weight_packed_u8.shape
    shape_k = k_half * 2
    padded_n = _pad_n_256(orig_n)

    w_u8 = weight_packed_u8.contiguous()
    ws = weight_scale_f16.to(params_dtype).contiguous()
    zp = (-weight_offset_f16).to(params_dtype).contiguous()

    if padded_n != orig_n:
        pad_rows = padded_n - orig_n
        w_u8 = F.pad(w_u8, (0, 0, 0, pad_rows))
        ws = F.pad(ws, (0, 0, 0, pad_rows))
        zp = F.pad(zp, (0, 0, 0, pad_rows))

    w_i32 = w_u8.view(torch.int32).contiguous()

    hm_dtype = (
        hm_dtypes.bfloat16 if params_dtype == torch.bfloat16 else hm_dtypes.float16
    )
    layer_config = LayerConfig(
        shape_n=padded_n,
        shape_k=shape_k,
        a_dtype=hm_dtype,
        b_dtype=hm_dtypes.uint4,
        c_dtype=hm_dtype,
        bs_dtype=hm_dtype,
        weight_scale_group_size=eff_gs,
        has_zero_point=True,
        is_fp_zero_point=True,
    )
    transformed = transform_humming_tensors(
        layer_config,
        {
            "weight": w_i32,
            "weight_scale": ws,
            "zero_point": zp,
        },
    )
    return layer_config, transformed, orig_n


class FractionalQ4LinearMethod(LinearMethodBase):
    """Dual W4A16 (74-SM Humming, M<=48) + W8A8 (CUTLASS INT8, M>48) exact fractional_q4 linear."""

    def __init__(self, quant_config: FractionalQ4Config, enable_w8a8: bool = True) -> None:
        self.quant_config = quant_config
        self.enable_w8a8 = enable_w8a8
        self.layer_id: int = -1
        self.orig_n: int = 0
        self.eff_gs: int = quant_config.group_size

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        gs = self.quant_config.group_size
        eff_gs = gs if (input_size_per_partition % gs == 0) else (gs // 2)
        assert input_size_per_partition % eff_gs == 0
        self.eff_gs = eff_gs
        layer.param_dtype = params_dtype
        layer.input_size = input_size
        layer.input_size_per_partition = input_size_per_partition
        layer.output_partition_sizes = output_partition_sizes
        output_size_per_partition = sum(output_partition_sizes)

        orig_loader = extra_weight_attrs.get("weight_loader", default_weight_loader)

        def _scale_loader(param, loaded_weight, *args, **kwargs):
            if eff_gs != gs and loaded_weight.shape[1] * 2 == input_size // eff_gs:
                loaded_weight = loaded_weight.repeat_interleave(2, dim=1)
            return orig_loader(param, loaded_weight, *args, **kwargs)

        weight_packed = PackedvLLMParameter(
            data=torch.empty(
                (output_size_per_partition, input_size_per_partition // 2),
                dtype=torch.uint8,
            ),
            input_dim=1,
            output_dim=0,
            packed_dim=1,
            packed_factor=2,
            weight_loader=orig_loader,
        )
        weight_scale = GroupQuantScaleParameter(
            data=torch.empty(
                (output_size_per_partition, input_size_per_partition // eff_gs),
                dtype=torch.float16,
            ),
            input_dim=1,
            output_dim=0,
            weight_loader=_scale_loader,
        )
        weight_offset = GroupQuantScaleParameter(
            data=torch.empty(
                (output_size_per_partition, input_size_per_partition // eff_gs),
                dtype=torch.float16,
            ),
            input_dim=1,
            output_dim=0,
            weight_loader=_scale_loader,
        )

        extra = {k: v for k, v in extra_weight_attrs.items() if k != "weight_loader"}
        for p in (weight_packed, weight_scale, weight_offset):
            set_weight_attrs(p, extra)

        layer.register_parameter("weight_packed", weight_packed)
        layer.register_parameter("weight_scale", weight_scale)
        layer.register_parameter("weight_offset", weight_offset)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        wp = layer.weight_packed.data
        ws = layer.weight_scale.data
        wo = layer.weight_offset.data
        device = wp.device

        use_w8a8 = self.enable_w8a8 and _dual_w8a8_enabled()
        if use_w8a8:
            w_i8, w_i8_sc = _build_per_channel_int8(wp, ws, wo, self.eff_gs)
        else:
            w_i8 = torch.empty(0, dtype=torch.int8, device=device)
            w_i8_sc = torch.empty(0, dtype=torch.float32, device=device)

        layer_config, tensors, orig_n = _pack_to_humming(
            wp, ws, wo, self.eff_gs, layer.param_dtype
        )
        self.orig_n = orig_n
        self.layer_id = len(_LAYER_REGISTRY)
        _LAYER_REGISTRY.append(
            {
                "layer_config": layer_config,
                "locks": _get_locks(device),
                "orig_n": orig_n,
                "padded_n": layer_config.shape_n,
                "eff_gs": self.eff_gs,
                "w8a8_min_m": _w8a8_min_m(),
            }
        )

        del layer._parameters["weight_packed"]
        del layer._parameters["weight_scale"]
        del layer._parameters["weight_offset"]
        layer.register_parameter("weight", Parameter(tensors["weight"], requires_grad=False))
        layer.register_parameter(
            "weight_scale", Parameter(tensors["weight_scale"], requires_grad=False)
        )
        layer.register_parameter(
            "zero_point", Parameter(tensors["zero_point"], requires_grad=False)
        )
        layer.register_parameter("w_i8", Parameter(w_i8, requires_grad=False))
        layer.register_parameter("w_i8_scale", Parameter(w_i8_sc, requires_grad=False))

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x_2d = x.reshape(-1, x.size(-1))
        w_i8_col = layer.w_i8.t() if layer.w_i8.ndim == 2 else layer.w_i8
        out = torch.ops.glimmer.fq4_linear(
            x_2d,
            layer.weight,
            layer.weight_scale,
            layer.zero_point,
            w_i8_col,
            layer.w_i8_scale,
            self.layer_id,
        )
        if bias is not None:
            out = out + bias
        return out.view(*x.shape[:-1], self.orig_n)


class FractionalQ4LMHeadMethod(QuantizeMethodBase):
    """Dual W4A16 (74-SM Humming, M<=48) + W8A8 (CUTLASS INT8, M>48) exact fractional_q4 LMHead."""

    def __init__(self, quant_config: FractionalQ4Config) -> None:
        self.quant_config = quant_config
        self.layer_id: int = -1
        self.orig_n: int = 0
        self.eff_gs: int = quant_config.group_size

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        gs = self.quant_config.group_size
        self.eff_gs = gs
        layer.param_dtype = params_dtype
        layer.use_fused_embedding = False
        n_part = sum(output_partition_sizes)
        k_part = input_size_per_partition

        weight_packed = Parameter(
            torch.empty((n_part, k_part // 2), dtype=torch.uint8),
            requires_grad=False,
        )
        set_weight_attrs(
            weight_packed,
            {"input_dim": 1, "output_dim": 0, "packed_dim": 1, "packed_factor": 2},
        )
        set_weight_attrs(weight_packed, extra_weight_attrs)

        weight_scale = Parameter(
            torch.empty((n_part, k_part // gs), dtype=torch.float16),
            requires_grad=False,
        )
        set_weight_attrs(weight_scale, {"input_dim": 1, "output_dim": 0})
        set_weight_attrs(weight_scale, extra_weight_attrs)

        weight_offset = Parameter(
            torch.empty((n_part, k_part // gs), dtype=torch.float16),
            requires_grad=False,
        )
        set_weight_attrs(weight_offset, {"input_dim": 1, "output_dim": 0})
        set_weight_attrs(weight_offset, extra_weight_attrs)

        layer.register_parameter("weight_packed", weight_packed)
        layer.register_parameter("weight_scale", weight_scale)
        layer.register_parameter("weight_offset", weight_offset)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        wp = layer.weight_packed.data
        ws = layer.weight_scale.data
        wo = layer.weight_offset.data
        device = wp.device

        if _dual_w8a8_enabled() and os.environ.get("GLIMMER_LM_HEAD_W8A8", "1") == "1":
            w_i8, w_i8_sc = _build_per_channel_int8(wp, ws, wo, self.eff_gs)
        else:
            w_i8 = torch.empty(0, dtype=torch.int8, device=device)
            w_i8_sc = torch.empty(0, dtype=torch.float32, device=device)

        layer_config, tensors, orig_n = _pack_to_humming(
            wp, ws, wo, self.eff_gs, layer.param_dtype
        )
        self.orig_n = orig_n
        self.layer_id = len(_LAYER_REGISTRY)
        _LAYER_REGISTRY.append(
            {
                "layer_config": layer_config,
                "locks": _get_locks(device),
                "orig_n": orig_n,
                "padded_n": layer_config.shape_n,
                "eff_gs": self.eff_gs,
                "w8a8_min_m": _w8a8_min_m(),
            }
        )

        del layer._parameters["weight_packed"]
        del layer._parameters["weight_scale"]
        del layer._parameters["weight_offset"]
        layer.register_parameter("weight", Parameter(tensors["weight"], requires_grad=False))
        layer.register_parameter(
            "weight_scale", Parameter(tensors["weight_scale"], requires_grad=False)
        )
        layer.register_parameter(
            "zero_point", Parameter(tensors["zero_point"], requires_grad=False)
        )
        layer.register_parameter("w_i8", Parameter(w_i8, requires_grad=False))
        layer.register_parameter("w_i8_scale", Parameter(w_i8_sc, requires_grad=False))

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x_2d = x.reshape(-1, x.size(-1))
        w_i8_col = layer.w_i8.t() if layer.w_i8.ndim == 2 else layer.w_i8
        out = torch.ops.glimmer.fq4_linear(
            x_2d,
            layer.weight,
            layer.weight_scale,
            layer.zero_point,
            w_i8_col,
            layer.w_i8_scale,
            self.layer_id,
        )
        if bias is not None:
            out = out + bias
        return out.view(*x.shape[:-1], self.orig_n)


class FractionalQ4EmbeddingMethod(QuantizeMethodBase):
    """Exact fractional_q4 VocabParallelEmbedding with on-the-fly FP32 dequant lookup."""

    def __init__(self, quant_config: FractionalQ4Config) -> None:
        self.quant_config = quant_config
        self.gs = quant_config.group_size

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        layer.param_dtype = params_dtype
        layer.use_fused_embedding = False
        n_part = sum(output_partition_sizes)
        k_part = input_size_per_partition
        gs = self.gs

        weight_packed = Parameter(
            torch.empty((n_part, k_part // 2), dtype=torch.uint8),
            requires_grad=False,
        )
        set_weight_attrs(
            weight_packed,
            {"input_dim": 1, "output_dim": 0, "packed_dim": 1, "packed_factor": 2},
        )
        set_weight_attrs(weight_packed, extra_weight_attrs)

        weight_scale = Parameter(
            torch.empty((n_part, k_part // gs), dtype=torch.float16),
            requires_grad=False,
        )
        set_weight_attrs(weight_scale, {"input_dim": 1, "output_dim": 0})
        set_weight_attrs(weight_scale, extra_weight_attrs)

        weight_offset = Parameter(
            torch.empty((n_part, k_part // gs), dtype=torch.float16),
            requires_grad=False,
        )
        set_weight_attrs(weight_offset, {"input_dim": 1, "output_dim": 0})
        set_weight_attrs(weight_offset, extra_weight_attrs)

        layer.register_parameter("weight_packed", weight_packed)
        layer.register_parameter("weight_scale", weight_scale)
        layer.register_parameter("weight_offset", weight_offset)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        layer.weight_scale = Parameter(
            layer.weight_scale.data.to(torch.float16).contiguous(),
            requires_grad=False,
        )
        layer.weight_offset = Parameter(
            layer.weight_offset.data.to(torch.float16).contiguous(),
            requires_grad=False,
        )

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        raise NotImplementedError("FractionalQ4EmbeddingMethod only supports embedding()")

    def embedding(self, layer: torch.nn.Module, input_: torch.Tensor) -> torch.Tensor:
        orig_shape = input_.shape
        flat_ids = input_.reshape(-1)
        packed = F.embedding(flat_ids, layer.weight_packed)
        scale = F.embedding(flat_ids, layer.weight_scale).float()
        offset = F.embedding(flat_ids, layer.weight_offset).float()
        q_lo = (packed & 0x0F).float()
        q_hi = (packed >> 4).float()
        q = torch.stack((q_lo, q_hi), dim=-1).view(flat_ids.size(0), -1, self.gs)
        out = ((q + offset.unsqueeze(-1)) * scale.unsqueeze(-1)).to(layer.param_dtype)
        return out.view(*orig_shape, -1)


@register_quantization_config("fractional_q4")
class FractionalQ4Config(QuantizationConfig):
    """Meta Muse Glimmer 1.5 official QAT INT4 (`fractional_q4`, gs=256) config."""

    def __init__(self, bits: int = 4, group_size: int = 256, **kwargs: Any) -> None:
        super().__init__()
        self.bits = bits
        self.group_size = group_size
        _enable_dflash_fused_context_kv()

    def get_name(self) -> str:
        return "fractional_q4"

    def get_supported_act_dtypes(self) -> list[torch.dtype]:
        return [torch.bfloat16, torch.float16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 80

    @classmethod
    def get_config_filenames(cls) -> list[str]:
        return ["packed_quant_config.json"]

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> FractionalQ4Config:
        bits = int(config.get("bits", 4))
        group_size = int(config.get("group_size", 256))
        return cls(bits=bits, group_size=group_size)

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        if any(
            k in prefix
            for k in (
                "kernel_projection",
                "candidate_selector",
                "vision_encoder",
                "vision_tower",
                "vision_adapter",
                "vision_projection",
                "perception_emb_norm",
            )
        ):
            if isinstance(layer, LinearBase):
                return UnquantizedLinearMethod()
            return None

        if isinstance(layer, ParallelLMHead):
            return FractionalQ4LMHeadMethod(self)
        if isinstance(layer, VocabParallelEmbedding):
            return FractionalQ4EmbeddingMethod(self)
        if isinstance(layer, LinearBase):
            scope = os.environ.get("GLIMMER_W8A8_SCOPE", "all")
            if scope == "mlp":
                use_w8 = ("gate_up_proj" in prefix) or ("down_proj" in prefix)
            else:
                use_w8 = True
            return FractionalQ4LinearMethod(self, enable_w8a8=use_w8)
        return None

    def get_scaled_act_names(self) -> list[str]:
        return []
