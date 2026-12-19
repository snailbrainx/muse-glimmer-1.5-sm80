#!/usr/bin/env bash
# Serve Meta Muse Glimmer 1.5 30B on NVIDIA Ampere (sm_80 / sm_86) GPUs:
# mounts this repository's patches over vllm/vllm-openai:qwen4 without modifying the image.
# Stop with Ctrl-C (or `docker stop muse-glimmer-sm80`).
#
#   MODEL=/path/to/Muse-Glimmer-1.5-30B-INT4 DRAFT=/path/to/Muse-Glimmer-1.5-30B-INT4-assistant ./run.sh
#   MODEL=/path/to/Muse-Glimmer-1.5-30B-INT4 DRAFT=... MODE=lossless ./run.sh
#   MODEL=/path/to/Muse-Glimmer-1.5-30B-INT4 DRAFT=... GPU=0 MODE=lossless LEN=131072 SEQS=16 UTIL=0.96 ./run.sh  # 24 GB RTX 3090
#   MODEL=/path/to/Muse-Glimmer-1.5-30B DRAFT=/path/to/Muse-Glimmer-1.5-30B-assistant GPU=0,1 TP=2 ./run.sh      # full BF16
#
# MODEL   downloaded Meta Muse-Glimmer-1.5-30B-INT4 (recommended) or Muse-Glimmer-1.5-30B folder
# DRAFT   downloaded Meta assistant folder (required for SPEC=dflash2)
# MODE    auto (default: INT4 folder -> dual on GPUs of 46 GB or more, lossless on smaller ones; BF16 folder -> bf16),
#         dual (W4A16 decode + CUTLASS W8A8 prefill/4u+), lossless (Meta's INT4 weights unchanged, W4A16 only;
#         2.86M KV on 64 GB, also fits on 24 GB GPUs), or bf16 (requires 2x 64 GB)
# ATTN    hybrid (default: 39 SWA layers on FA2 + 13 global & 5 DFlash2 layers on FlashInfer), fa2, or flashinfer
# KV      fp16 (default, fastest; ~965k KV in dual / 2.86M in lossless on 64 GB) or fp8 (forces FlashInfer, ~1.64M KV in dual)
# SPEC    dflash2 (default) or none
# K       speculative draft tokens per step (default 15; try 7 for high-concurrency prose workloads)
# GPU     GPU index, comma-separated indices, or UUID as nvidia-smi shows them (default 0)
# TP      tensor parallel size (default 1 for INT4, 2 for bf16)
# PORT    host port (default 8000); BIND host address (default 127.0.0.1; there is no API key)
# LEN     context length (default 262144)
# BATCH   prompt tokens per prefill chunk (default 2048)
# SEQS    max concurrent requests (default 64)
# UTIL    share of GPU memory vLLM may take (default 0.97)
# CACHE   where compiled kernels and the CUDA library are kept between runs (default ~/.cache/muse-glimmer-sm80)
# IMAGE   defaults to the tested vllm/vllm-openai:qwen4 build (pinned by digest)
# NAME    container name (default muse-glimmer-sm80)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL="${MODEL:?set MODEL to the downloaded Muse-Glimmer-1.5-30B-INT4 or Muse-Glimmer-1.5-30B folder}"
MODE="${MODE:-auto}"
ATTN="${ATTN:-hybrid}"
KV="${KV:-fp16}"
SPEC="${SPEC:-dflash2}"
K="${K:-15}"
GPU="${GPU:-0}"
PORT="${PORT:-8000}"
BIND="${BIND:-127.0.0.1}"
LEN="${LEN:-262144}"
BATCH="${BATCH:-2048}"
SEQS="${SEQS:-64}"
UTIL="${UTIL:-0.97}"
CACHE="${CACHE:-${HOME}/.cache/muse-glimmer-sm80}"
HUMMING_CACHE="${HUMMING_CACHE:-${CACHE}/humming}"
# vllm/vllm-openai:qwen4 (vLLM 0.1.dev26393+gf247de72b). The patches replace muse_glimmer.py of that build
# (see patches/sm80.diff) and register the native fractional_q4 backend.
IMAGE="${IMAGE:-vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286}"
VLLM=/usr/local/lib/python3.14/dist-packages/vllm

[[ -f "${MODEL}/config.json" ]] || { echo "no config.json in ${MODEL}" >&2; exit 1; }

is_fq4=0
if [[ -f "${MODEL}/packed_quant_config.json" ]]; then
    is_fq4=1
fi

if [[ "${MODE}" == "auto" ]]; then
    if (( is_fq4 )); then
        first_gpu="${GPU%%,*}"
        vram_mib="$(nvidia-smi -i "${first_gpu}" --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n1 | tr -dc '0-9' || echo 0)"
        if (( vram_mib > 0 && vram_mib < 46000 )); then
            MODE="lossless"
        else
            MODE="dual"
        fi
    else
        MODE="bf16"
    fi
fi

case "${MODE}" in
    dual)
        TP="${TP:-1}"
        DTYPE="float16"
        QUANT_ARGS=(--quantization fractional_q4)
        DUAL_W8A8=1
        ;;
    lossless)
        TP="${TP:-1}"
        DTYPE="float16"
        QUANT_ARGS=(--quantization fractional_q4)
        DUAL_W8A8=0
        ;;
    bf16)
        TP="${TP:-2}"
        DTYPE="bfloat16"
        QUANT_ARGS=()
        DUAL_W8A8=0
        ;;
    *)
        echo "MODE must be auto, dual, lossless, or bf16 (got: ${MODE})" >&2
        exit 1
        ;;
esac

kv_args=()
case "${KV}" in
    fp16|bf16|auto) ;;
    fp8)
        kv_args=(--kv-cache-dtype fp8)
        # FlashAttention-2 does not support FP8 KV cache on sm_80/sm_86; route all layers to FlashInfer
        ATTN="flashinfer"
        ;;
    *)
        echo "KV must be fp16 or fp8 (got: ${KV})" >&2
        exit 1
        ;;
esac

case "${ATTN}" in
    hybrid)
        ATTN_BACKEND="FLASHINFER"
        HYBRID_ATTN=1
        ;;
    fa2)
        ATTN_BACKEND="FLASH_ATTN"
        HYBRID_ATTN=0
        ;;
    flashinfer)
        ATTN_BACKEND="FLASHINFER"
        HYBRID_ATTN=0
        ;;
    *)
        echo "ATTN must be hybrid, fa2, or flashinfer (got: ${ATTN})" >&2
        exit 1
        ;;
esac

mounts=(
    -v "${MODEL}:/model:ro"
    -v "${HERE}/patches:/glimmer-patches:ro"
    -v "${HERE}/patches/glimmer_sm80.pth:/usr/local/lib/python3.14/dist-packages/glimmer_sm80.pth:ro"
    -v "${HERE}/patches/vllm/model_executor/models/muse_glimmer.py:${VLLM}/model_executor/models/muse_glimmer.py:ro"
    -v "${CACHE}:/root/.cache"
    -v "${HUMMING_CACHE}:/root/.humming"
)

spec_args=()
case "${SPEC}" in
    dflash2)
        DRAFT="${DRAFT:?set DRAFT to the downloaded Meta assistant folder, or use SPEC=none}"
        [[ -f "${DRAFT}/config.json" ]] || { echo "no config.json in ${DRAFT}" >&2; exit 1; }
        mounts+=(-v "${DRAFT}:/draft:ro")
        spec_args=(--speculative-config "{\"method\":\"dflash\",\"model\":\"/draft\",\"num_speculative_tokens\":${K}}")
        ;;
    none) ;;
    *)
        echo "SPEC must be dflash2 or none (got: ${SPEC})" >&2
        exit 1
        ;;
esac

mkdir -p "${CACHE}" "${HUMMING_CACHE}"

# Build custom sm_80/sm_86 CUDA library once into CACHE (~2 s)
CUDA_SO="${CACHE}/libglimmer_sm80.so"
if [[ ! -f "${CUDA_SO}" || "${HERE}/csrc/glimmer_sm80.cu" -nt "${CUDA_SO}" ]]; then
    echo "Building libglimmer_sm80.so (sm_80 + sm_86) into ${CACHE}..."
    docker run --rm --entrypoint bash \
        -v "${HERE}/csrc:/csrc:ro" \
        -v "${CACHE}:/out" \
        "${IMAGE}" -c "OUT_DIR=/out bash /csrc/build.sh"
fi

exec docker run --rm --name "${NAME:-muse-glimmer-sm80}" \
    --gpus "\"device=${GPU}\"" \
    --ipc=host \
    -p "${BIND}:${PORT}:8000" \
    "${mounts[@]}" \
    -e CUDA_DEVICE_ORDER=PCI_BUS_ID \
    -e HF_HUB_OFFLINE=1 \
    -e TRITON_CACHE_DIR=/root/.cache/triton \
    -e GLIMMER_CUDA_LIB=/root/.cache/libglimmer_sm80.so \
    -e GLIMMER_HUMMING_TUNING=/glimmer-patches/tuning_sm80.json \
    -e GLIMMER_DUAL_W8A8="${DUAL_W8A8}" \
    -e GLIMMER_W8A8_MIN_M="${GLIMMER_W8A8_MIN_M:-48}" \
    -e GLIMMER_HYBRID_ATTN="${HYBRID_ATTN}" \
    -e GLIMMER_FUSED_SANDWICH="${GLIMMER_FUSED_SANDWICH:-1}" \
    -e GLIMMER_FUSE_DFLASH_KV="${GLIMMER_FUSE_DFLASH_KV:-1}" \
    "${IMAGE}" /model \
    --served-model-name muse-glimmer-1.5 \
    --host 0.0.0.0 --port 8000 \
    --dtype "${DTYPE}" \
    "${QUANT_ARGS[@]}" \
    --tensor-parallel-size "${TP}" \
    --attention-backend "${ATTN_BACKEND}" \
    --max-model-len "${LEN}" \
    --max-num-batched-tokens "${BATCH}" \
    --max-num-seqs "${SEQS}" \
    --gpu-memory-utilization "${UTIL}" \
    --enable-prefix-caching \
    --language-model-only \
    --reasoning-parser muse_glimmer \
    --enable-auto-tool-choice \
    --tool-call-parser muse_glimmer \
    "${kv_args[@]}" "${spec_args[@]}" \
    "$@"
