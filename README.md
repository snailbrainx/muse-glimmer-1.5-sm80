# Meta Muse Glimmer 1.5 30B on Ampere (sm_80 / sm_86)

Native `fractional_q4` backend, sm_80/sm_86 CUDA kernels, and vLLM serving patches for
[Meta Muse Glimmer 1.5 30B](https://dev.meta.ai/models/muse-glimmer) (official QAT INT4 + DFlash2 assistant) on NVIDIA
Ampere GPUs — running the full 262k context on one 64 GB card (`CMP 170HX` / `A100`) or up to 131k FP16 / 262k FP8 KV
on a single 24 GB card (`RTX 3090`).

Standard vLLM builds cannot load Meta's `fractional_q4` checkpoint directly, and re-quantizing from the BF16 checkpoint
degrades quality. This repository adds a native `fractional_q4` backend that uses Meta's 4-bit codes, scales and
offsets unchanged (`uint4`, `group_size=256`, FP16 scale and zero-point) using Humming on Ampere, pairs it with CUTLASS
`W8A8` INT8 Tensor Cores for prefill and multi-user batches, fuses sandwich RMSNorm/SiLU/sigmoid+INT8 passes in custom
CUDA, and routes sliding-window vs global layers to hybrid FA2 + FlashInfer attention.

On one NVIDIA CMP 170HX (GA100, sm_80, 64 GB, `MODE=dual`, `KV=fp16`, `965k` KV tokens / `3.68x` 262k):
- **At 250 W (stock TDP):** **160 tok/s** on prose, **401** on code, and **691** on counting (a 1–200 list) for one
  user streaming (`154 / 364 / 589` whole-request; `20.4 ms/step`), **609 / 1,369 / 2,622 tok/s** across 8 users
  streaming, and **4,784 tok/s** cold prefill at 2k (**4,756** at 8k, **4,376** at 32k, **3,198** at 128k, **2,358** at
  262k).
- **At 180 W:** **141 tok/s** on prose, **352** on code, and **604** on counting for one user streaming
  (`135 / 320 / 516` whole-request; `23.3 ms/step`), **536 / 1,209 / 2,319 tok/s** across 8 users streaming, and
  **4,180 tok/s** cold prefill at 2k (**4,158** at 8k, **3,836** at 32k, **2,833** at 128k, **2,086** at 262k).
- **On one RTX 3090 (24 GB, `MODE=lossless`, Meta's INT4 weights unchanged, `173k` FP16 KV):** **132 tok/s** on prose,
  **312** on code, and **533** on counting for one user streaming (`26.2 ms/step`), **1,320 tok/s** prefill at 8k, and
  `15/15` quality at the NLL of a Meta-formula INT4 reference (`0.4677` against `0.4683`).

`MODE=dual`, the default on 64 GB cards, trades some accuracy for speed: prompts and batches of 4 or more users run on
INT8 weights re-derived from Meta's 4-bit grid. Its NLL is `0.4967` against `0.4677` for `MODE=lossless` (+2.9%
perplexity; Meta's INT4 itself is +7.4% over BF16). `MODE=lossless` keeps Meta's INT4 weights unchanged, reads prompts at
about 2,350 tok/s instead of 4,200, writes at the same speed for one user, and leaves 2.86M KV tokens. See
[Quality Verification](#quality-verification) and [Known Limitations](#known-limitations) (text only in the 4-bit
modes; structured outputs are not enforced).

The base image `vllm/vllm-openai:qwen4` (`vLLM 0.1.dev26393+gf247de72b`) is not modified; `run.sh` mounts the patches
over it and compiles the sm_80/sm_86 CUDA library into the cache folder on first start (~2 s). The 74-SM Humming tile
table in `patches/tuning_sm80.json` activates automatically only on 74-SM sm_80 GPUs (CMP 170HX) and falls back cleanly
to Humming's built-in heuristics on A100 (108 SMs) and RTX 3090 (sm_86).

## Quick Start

Requires Docker with the NVIDIA container runtime and Meta's official `Muse-Glimmer-1.5-30B-INT4` +
`Muse-Glimmer-1.5-30B-INT4-assistant` checkpoints.

### 1× 64 GB Ampere (CMP 170HX / A100) — Max Performance (`MODE=dual`)

```bash
MODEL=/path/to/Muse-Glimmer-1.5-30B-INT4 \
DRAFT=/path/to/Muse-Glimmer-1.5-30B-INT4-assistant \
GPU=0 PORT=8000 ./run.sh
```

Test request (Muse Glimmer supports `"reasoning_effort": "low" | "medium" | "high" | "xhigh"`; the chat template's
default is `"xhigh"`):

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "muse-glimmer-1.5",
    "messages": [{"role": "user", "content": "Write a concise Python LRU cache."}],
    "chat_template_kwargs": {"reasoning_effort": "low"}
  }'
```

### 1× 64 GB Ampere — Meta's INT4 Weights Unchanged & 2.86M KV (`MODE=lossless`)

```bash
MODEL=/path/to/Muse-Glimmer-1.5-30B-INT4 \
DRAFT=/path/to/Muse-Glimmer-1.5-30B-INT4-assistant \
MODE=lossless GPU=0 PORT=8000 ./run.sh
```

### 1× 24 GB RTX 3090 (sm_86)

`MODE=lossless` loads target + DFlash2 assistant in `15.45 GiB`, leaving room for `173k` FP16 KV tokens (`LEN=131072`)
or the full `262k` context with `KV=fp8`:

```bash
# 131k context, FP16 KV (fastest on 24 GB)
MODEL=/path/to/Muse-Glimmer-1.5-30B-INT4 \
DRAFT=/path/to/Muse-Glimmer-1.5-30B-INT4-assistant \
MODE=lossless LEN=131072 SEQS=16 UTIL=0.96 GPU=0 PORT=8000 ./run.sh

# Full 262k context, FP8 KV on 24 GB
MODEL=/path/to/Muse-Glimmer-1.5-30B-INT4 \
DRAFT=/path/to/Muse-Glimmer-1.5-30B-INT4-assistant \
MODE=lossless KV=fp8 LEN=262144 SEQS=8 UTIL=0.96 GPU=0 PORT=8000 ./run.sh
```

### 2× 64 GB Full-Precision BF16 (`MODE=bf16`)

```bash
MODEL=/path/to/Muse-Glimmer-1.5-30B \
DRAFT=/path/to/Muse-Glimmer-1.5-30B-assistant \
MODE=bf16 GPU=0,1 TP=2 PORT=8000 ./run.sh
```

## Configuration

First startup compiles Humming cubins, `libglimmer_sm80.so`, and TorchInductor artifacts into `CACHE` (~2–3 minutes);
subsequent starts take ~60–75 seconds.

| Variable | Default | Description |
|---|---|---|
| `MODEL` | *(required)* | Path to `Muse-Glimmer-1.5-30B-INT4` or `Muse-Glimmer-1.5-30B` |
| `DRAFT` | *(required for `dflash2`)* | Path to `Muse-Glimmer-1.5-30B-INT4-assistant` or `-assistant` |
| `MODE` | `auto` | `auto` (INT4 folder: `dual` on GPUs of 46 GB or more, `lossless` on smaller ones; BF16 folder: `bf16`), `dual` (W4A16 decode + CUTLASS W8A8 prefill/4u+), `lossless` (Meta's INT4 weights unchanged, W4A16 only, `15.45 GiB`), or `bf16` (`TP=2`) |
| `ATTN` | `hybrid` | `hybrid` (39 SWA layers on FA2 + 13 global & 5 DFlash2 layers on FlashInfer), `fa2`, or `flashinfer` |
| `KV` | `fp16` | `fp16` (`965k` KV in `dual`, `2.86M` in `lossless` on 64 GB at the default `BATCH`) or `fp8` (auto-routes to FlashInfer; `1.64M` KV in `dual`) |
| `SPEC` | `dflash2` | `dflash2` or `none` |
| `K` | `15` | Speculative draft length per verify step (`7` increases 4–8u prose throughput at lower peak list/code speed) |
| `GPU` | `0` | GPU index, comma-separated list, or UUID |
| `TP` | `1` (`2` for `bf16`) | Tensor parallel size |
| `PORT` / `BIND` | `8000` / `127.0.0.1` | OpenAI-compatible API endpoint (unauthenticated; bind `0.0.0.0` only on trusted networks) |
| `LEN` | `262144` | Max context length |
| `BATCH` | `2048` | Prefill chunk size (`2048` maximizes sm_80 CUTLASS W8A8 efficiency and saves ~160k KV tokens vs `8192`) |
| `SEQS` | `64` | Max concurrent sequences |
| `UTIL` | `0.97` | GPU memory utilization fraction |
| `CACHE` | `~/.cache/muse-glimmer-sm80` | Persistent cache for CUDA library, TorchInductor, Triton, and Humming cubins |
| `IMAGE` | pinned digest | `vllm/vllm-openai:qwen4` (`vLLM 0.1.dev26393+gf247de72b`) |
| `NAME` | `muse-glimmer-sm80` | Docker container name |

Any trailing arguments are forwarded directly to `vllm serve`.

## What the Patches Do

1. **Native `fractional_q4` backend (`patches/fractional_q4.py`)**
   - Registers Meta's `"fractional_q4"` quantization format (`uint4`, `group_size=256`, FP16 `weight_scale` &
     `weight_offset`) directly in vLLM.
   - Maps `(q + weight_offset) * weight_scale` onto Humming's `(q - zero_point) * scale` with
     `zero_point = -weight_offset` in `--dtype float16`. Meta's 4-bit codes, scales and offsets are used as shipped, with
     no re-quantization. The arithmetic is FP16, so individual weights are not bit-identical to Meta's BF16-rounded
     dequant, but end to end it matches: NLL `0.4677` against `0.4683` for a reference dequantized with Meta's formula
     and served in BF16 on the unpatched image (see [Quality Verification](#quality-verification)).
   - Applies 74-SM autotuned Humming tile overrides (`patches/tuning_sm80.json`) across all 8 Muse Glimmer + DFlash2
     shapes on CMP 170HX (+10–36% over stock Humming heuristics, +20–47% over Marlin W4A16).

2. **Hybrid Dual-Precision (`M ≤ 48` W4A16 + `M > 48` CUTLASS W8A8)**
   - Memory-bandwidth-bound decode (`M ≤ 48`, 1–2 users) runs Meta's 4-bit weights on Humming W4A16.
   - Compute-bound prefill and 4+ user batches (`M > 48`) dispatch to GA100 INT8 Tensor Cores (`cutlass_scaled_mm`,
     `~250–265 TOPS` at 180 W) using per-channel INT8 weights derived on-the-fly from `fractional_q4` at load time,
     with zero-copy 1024-row chunking on `down_proj` (`6656×19968`: `227 → 252.5 TOPS`).

3. **Custom sm_80/sm_86 CUDA Kernels (`csrc/glimmer_sm80.cu`)**
   - Pure-functional out-of-place `sandwich_rms_norm` (`4.3 µs/call` in CUDA Graph vs `12.5 µs` TorchInductor Triton),
     preserving exact DFlash2 `aux_hidden_states` without in-place aliasing.
   - Fused `sandwich_rms_norm → INT8` (103×, 2.21× faster), `silu_and_mul → INT8` (52×, 1.86× faster), and
     `sigmoid_mul → INT8` (52×, 4.10× faster), eliminating 207/208 `scaled_int8_quant` kernel launches per forward pass.

4. **Model & DFlash2 Fusions (`patches/vllm/model_executor/models/muse_glimmer.py`, `patches/fractional_q4.py`)**
   - Fuses `q_proj + k_proj + v_proj + output_gate_proj` into a single `qkvg_proj` (`8704×6656`) GEMM (-52 launches/step).
   - Folds `qk_scale_factor` into softmax scaling and `+1.0` Gemma norm offsets into weights at load time.
   - Activates vLLM's fused 5-layer DFlash2 context KV projection (`10240×6656` single GEMM instead of 5× `6144×6656`).
   - Per-layer hybrid attention (`ATTN=hybrid`): runs the 39 sliding-window (`2048`) layers on FlashAttention-2 and the
     13 global layers + 5 DFlash2 layers on FlashInfer, matching FA2 short-context latency while delivering 2.2× faster
     decode at 151k context.

## Benchmarks

All numbers measured with `reasoning_effort="low"`, `K=15`, `BATCH=2048`, `ATTN=hybrid`, `KV=fp16` unless noted.

### 1× CMP 170HX (`MODE=dual`, `965,355` KV tokens / `3.68x` 262k) — 180 W vs 250 W

#### Multi-User Decode & Cold Prefill (5-run medians, 400 tokens out)

| Workload | 180 W *(whole / stream tok/s)* | 250 W *(whole / stream tok/s)* | 250 W Gain |
|---|---:|---:|---:|
| Counting, a 1–200 list (`1 / 2 / 4 / 8u`) | 516 / 828 / 1,334 / 1,682 *(604 / 1,016 / 1,744 / 2,319)* | **589 / 940 / 1,480 / 1,901** *(**691 / 1,154 / 1,927 / 2,622**)* | +13–14% |
| Code (`1 / 2 / 4 / 8u`) | 320 / 457 / 672 / 888 *(352 / 522 / 861 / 1,209)* | **364 / 510 / 749 / 1,006** *(**401 / 586 / 954 / 1,369**)* | +12–14% |
| Prose (`1 / 2 / 4 / 8u`) | 135 / 234 / 373 / 480 *(141 / 249 / 412 / 536)* | **154 / 266 / 416 / 545** *(**160 / 283 / 459 / 609**)* | +13–14% |
| Cold Prefill (`2k / 32k`) | 4,180 / 3,836 tok/s | **4,784 / 4,376 tok/s** | +14% |

#### Context Ladder (`1k → 262k`, 512 tokens out, random-word prompts)

| Prompt Length | 180 W Prefill / TTFT / Decode | 250 W Prefill / TTFT / Decode |
|---:|---:|---:|
| `1k` (`1,019`) | 3,962 tok/s / `0.26 s` / `96.1 tok/s` | **4,398 tok/s / `0.23 s` / `114.1 tok/s`** |
| `8k` (`8,150`) | 4,158 tok/s / `1.96 s` / `97.1 tok/s` | **4,756 tok/s / `1.71 s` / `92.6 tok/s`** |
| `32k` (`32,755`) | 3,849 tok/s / `8.51 s` / `83.3 tok/s` | **4,372 tok/s / `7.49 s` / `98.7 tok/s`** |
| `64k` (`65,340`) | 3,432 tok/s / `19.04 s` / `90.4 tok/s` | **3,887 tok/s / `16.81 s` / `101.3 tok/s`** |
| `128k` (`130,900`) | 2,833 tok/s / `46.19 s` / `79.1 tok/s` | **3,198 tok/s / `40.95 s` / `88.0 tok/s`** |
| `262k` (`261,350`) | 2,086 tok/s / `125.30 s` / `69.7 tok/s` | **2,358 tok/s / `110.80 s` / `73.8 tok/s`** |

#### `spec_probe` (single-stream)

| Prompt Set | 180 W (`tok/s`, `ms/step`) | 250 W (`tok/s`, `ms/step`) |
|---|---:|---:|
| `real` (chat prompts) | 129.4 tok/s (`3.09 tok/step`, `23.8 ms`) | **151.0 tok/s (`3.14 tok/step`, `20.8 ms`)** |
| `count` (list 1–200) | 599.4 tok/s (`13.97 tok/step`, `23.3 ms`) | **683.6 tok/s (`13.97 tok/step`, `20.4 ms`)** |
| `random` (1k random words) | 157.2 tok/s (`3.88 tok/step`, `24.7 ms`) | **179.3 tok/s (`3.88 tok/step`, `21.6 ms`)** |

### Mode & Hardware Comparison (180 W on CMP 170HX; 300 W on RTX 3090)

| Config | GPU(s) | KV Cache | Prefill `8k / 32k` | 1u Lists / Code / Prose *(stream)* | 8u Lists / Code / Prose *(stream)* | 75k / 151k Decode |
|---|---|---:|---:|---:|---:|---:|
| `MODE=bf16` (baseline) | 2× 170HX (180 W) | 1.98M | 2,379 / 2,347 | 415 / 298 / 110 (`33.5 ms`) | 1,470 / 814 / 338 | 77.5 *(32k)* |
| Untuned `fractional_q4` (FP16) | 1× 170HX (180 W) | 2.47M | 2,307 / 2,184 | 536 / 320 / 128 (`26.1 ms`) | 1,575 / 857 / 321 | 81.8 *(32k)* |
| `MODE=lossless`, `ATTN=hybrid` | 1× 170HX (180 W) | **2.40M** | 2,346 / 2,240 | 604 / 354 / 150 (`23.1 ms`) | 1,659 / 883 / 344 | 120.2 / 108.0 |
| `MODE=dual`, `ATTN=fa2` | 1× 170HX (180 W) | 822k | 4,187 / 3,834 | 613 / 350 / 139 (`22.8 ms`) | 2,291 / 1,375 / 511 | 78.6 / 52.3 |
| `MODE=dual`, `KV=fp8` (FI) | 1× 170HX (180 W) | 1.64M | 4,070 / 3,728 | 497 / 278 / 123 (`28.1 ms`) | 2,206 / 1,190 / 492 | 92.2 / 104.0 |
| **`MODE=dual`, `ATTN=hybrid`** | **1× 170HX (180 W)** | **965k** | **4,199 / 3,905** | **610 / 350 / 142 (`22.9 ms`)** | **2,325 / 1,225 / 512** | **125.9 / 115.0** |
| **`MODE=dual`, `ATTN=hybrid`** | **1× 170HX (250 W)** | **965k** | **4,756 / 4,376** | **691 / 401 / 160 (`20.4 ms`)** | **2,622 / 1,369 / 609** | — |
| `MODE=lossless`, `LEN=131072` | **1× RTX 3090 (24 GB)** | 173k | 1,320 / 1,259 | **533 / 312 / 132 (`26.2 ms`)** | 1,018 / 564 / 209 | 87.1 *(32k)* |

KV sizes are as logged by each benchmark run. A fresh `MODE=lossless` start with the defaults on a 64 GB card logs
`2,862,778` KV tokens (`10.92x` 262k).

### Quality Verification

Evaluated across a 15-task suite (multi-digit arithmetic, modular exponentiation, algebra, combinatorics, probability,
logic traps, factual recall, strict JSON, multi-tool calls, and 4 executed Python algorithm tests), 15,123-token Python
stdlib cross-entropy NLL/perplexity, and needle-in-a-haystack recall at 75k and 151k tokens:

| Mode | 15-Task Suite | 15k Python Stdlib NLL | Perplexity | 75k / 151k Needles |
|---|---:|---:|---:|---:|
| Meta BF16 (`TP=2`) | 15/15 | `0.3963` | `1.486` | — |
| Meta INT4 reference (Meta's dequant formula to BF16, unpatched image, `TP=2`) | 15/15 | `0.4683` | `1.597` | — |
| `MODE=lossless` (Meta's INT4 weights unchanged, 170HX & RTX 3090) | 15/15 | `0.4677` | `1.596` | PASS / PASS |
| `MODE=dual` (`W4A16` decode + `W8A8` prefill/4u+) | 15/15 | `0.4967` | `1.643` | PASS / PASS |
| `MODE=dual`, `KV=fp8` | 15/15 | `0.4961` | `1.642` | PASS / PASS |

The 15-task suite is a smoke test: every mode passes it, so it does not separate them. NLL does. The reference row is
Meta's INT4 language model dequantized with the formula in Meta's `packed_quant_config.json` and served as BF16 by the
unpatched image; `MODE=lossless` matches it, and the patched `MODE=bf16` matches unpatched BF16 (`0.3963` both).

## Known Limitations

- **Text only in the 4-bit modes.** `run.sh` starts vLLM with `--language-model-only`, so image and video inputs are
  rejected. The INT4 checkpoint's vision encoder is packed in a different format that this backend does not load, so
  the 4-bit modes do not start without that flag (tested with `dual`). `MODE=bf16` does start without it and answered
  three simple image prompts correctly, but `run.sh` has no switch for that and it is not benchmarked.
- **Structured outputs are not enforced.** With this vLLM build as `run.sh` starts it, `response_format`
  (`json_schema`, `json_object`), `structured_outputs`, and `tool_choice` set to `"required"` or to a named function are
  accepted but ignored: the model answers in free text. The unpatched image started with the same flags behaves the
  same. Ordinary tool calling (`tool_choice: "auto"`) works.
- **Tested hardware.** CMP 170HX (sm_80, 74 SMs) and RTX 3090 (sm_86). An A100 should take the same sm_80 path with
  Humming's built-in tile heuristics, but it has not been tested.

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
