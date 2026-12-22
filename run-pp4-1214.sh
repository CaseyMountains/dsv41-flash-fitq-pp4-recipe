#!/usr/bin/env bash
# DeepSeek-V4.1-Flash-1214 FITQ 3.0bpw on 4x NVIDIA CMP 170HX (PP=4, TP=1 + DSpark K=5)
# Zero TP all-reduces over PCIe Gen2 x4! Uses Layer-8 + Layer-20 KV+IndexK mirrors,
# persistent packed ring-buffer hops, fused Triton g=128 dynamic INT8 hop compression,
# and optional 8-row kT3 MoE CUDA kernel (_fitq_C.abi3.so).
# Clean stock-weights launcher.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PATCH_DIR="${PATCH_DIR:-${SCRIPT_DIR}/patches}"

CONTAINER_NAME="${CONTAINER_NAME:-vllm-dsv41-1214-pp4}"
IMAGE="${IMAGE:-morrowmake/vllm-cmp170hx:fitq}"
MODEL_DIR="${MODEL_DIR:?Set MODEL_DIR to your DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw dir}"
RAW_MODEL_DIR="${RAW_MODEL_DIR:-$MODEL_DIR}"
ENGRAM_DIR="${ENGRAM_DIR:?Set ENGRAM_DIR to your stock DeepSeek-V4.1-Flash-1214 engram/DSpark dir}"
FITQ_EXT_SO="${FITQ_EXT_SO:-}"
CACHE_DIR="${CACHE_DIR:-$HOME/.cache/vllm-dsv41-fitq}"

PORT="${PORT:-1239}"
HOST="${HOST:-0.0.0.0}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-dsv41-flash}"
MAX_LEN="${MAX_LEN:-262144}"
GPU_UTIL="${GPU_UTIL:-0.97}"
# 1024 gives 1,026,761 KV tokens (3.92x 256K, zero preemptions under heavy multi-session load).
# Set MAX_BATCHED_TOKENS=2048 for peak cold prefill (~3,755 tok/s @ 34K, ~700K KV at GPU_UTIL=0.97).
MAX_BATCHED_TOKENS="${MAX_BATCHED_TOKENS:-1024}"
PREFILL_CHUNK_WITH_DECODES="${PREFILL_CHUNK_WITH_DECODES:-512}"
NUM_SPEC="${NUM_SPEC:-5}"
HYBRID_BF16="${HYBRID_BF16:-1}"
ENGRAM_ROW_CACHE_GIB="${ENGRAM_ROW_CACHE_GIB:-14}"
DSPARK_DEPTH_HINT="${DSPARK_DEPTH_HINT:-full=5,5,5,4;base=4,4,3,3}"
OFFLOAD_VISION="${OFFLOAD_VISION:-1}"
MEM_LIMIT="${MEM_LIMIT:-135g}"
CAPTURE='[1,2,3,4,5,6,7,8,9,10,12,14,15,16,18,20,21,24,25,28,30,32,35,36,40,42,48]'

EXTRA_DOCKER_ARGS=()
if [[ -n "$FITQ_EXT_SO" && -f "$FITQ_EXT_SO" ]]; then
  EXTRA_DOCKER_ARGS+=(-v "${FITQ_EXT_SO}:/opt/vllm-src/vllm/_fitq_C.abi3.so:ro")
fi
if [[ "$OFFLOAD_VISION" == "1" ]]; then
  EXTRA_DOCKER_ARGS+=(
    -v "${PATCH_DIR}/dsv4_vision_offload.py:/opt/vllm-src/vllm/models/deepseek_v4/common/vision.py:ro"
    -v "${PATCH_DIR}/dsv41_vl_model_offload.py:/opt/vllm-src/vllm/models/deepseek_v41/nvidia/vl_model.py:ro"
    -e VLLM_DSV41_OFFLOAD_VISION_EMBED=1
  )
fi

docker stop -t 60 "$CONTAINER_NAME" 2>/dev/null || true
docker rm -f "$CONTAINER_NAME" 2>/dev/null || true
mkdir -p "$CACHE_DIR"

exec docker run -d --name "$CONTAINER_NAME" \
  --gpus '"device=0,1,2,3"' \
  --memory="$MEM_LIMIT" \
  --memory-swap="$MEM_LIMIT" \
  --ipc=host \
  --shm-size=16g \
  --network=host \
  -v "${RAW_MODEL_DIR}:${RAW_MODEL_DIR}:ro" \
  -v "${ENGRAM_DIR}:/models/dsv41-engram:ro" \
  -v "${MODEL_DIR}:/models/dsv41:ro" \
  -v "${CACHE_DIR}:/root/.cache" \
  -v "${PATCH_DIR}/dsv41_attention_pp4.py:/opt/vllm-src/vllm/models/deepseek_v41/attention.py:ro" \
  -v "${PATCH_DIR}/dsv41_model_pp4.py:/opt/vllm-src/vllm/models/deepseek_v41/nvidia/model.py:ro" \
  -v "${PATCH_DIR}/dspark_utils_fitq.py:/opt/vllm-src/vllm/v1/worker/gpu/spec_decode/dspark/utils.py:ro" \
  -v "${PATCH_DIR}/fitq_quant_packed.py:/opt/vllm-src/vllm/sm80/kernels/fitq/quant.py:ro" \
  -v "${PATCH_DIR}/pp_hop_fast.py:/opt/vllm-src/vllm/sm80/worker/pp_hop.py:ro" \
  -v "${PATCH_DIR}/sm80_attn_fused_pp.py:/opt/vllm-src/vllm/models/deepseek_v41/nvidia/ops/sm80_attn_fused.py:ro" \
  -v "${PATCH_DIR}/sm80_attn_pipeline_pp.py:/opt/vllm-src/vllm/models/deepseek_v41/nvidia/ops/sm80_attn_pipeline.py:ro" \
  "${EXTRA_DOCKER_ARGS[@]}" \
  -e CUDA_DEVICE_ORDER=PCI_BUS_ID \
  -e PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True" \
  -e NCCL_P2P_LEVEL=SYS \
  -e VLLM_FITQ_VERIFY_SHA256=0 \
  -e VLLM_FITQ_HYBRID_BF16="${HYBRID_BF16}" \
  -e VLLM_CUDAGRAPH_ESTIMATE_SPLIT=1 \
  -e VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0 \
  -e VLLM_PP_LAYER_PARTITION="${VLLM_PP_LAYER_PARTITION:-9,11,11,9}" \
  -e VLLM_PP_PACKED_HOP="${VLLM_PP_PACKED_HOP:-1}" \
  -e VLLM_PP_HOP_NO_METADATA="${VLLM_PP_HOP_NO_METADATA:-1}" \
  -e VLLM_PP_SPLIT_DRAFT_EVENT="${VLLM_PP_SPLIT_DRAFT_EVENT:-1}" \
  -e VLLM_PP_SPREAD_DECODES="${VLLM_PP_SPREAD_DECODES:-1}" \
  -e VLLM_PP_HOP_QUANT="${VLLM_PP_HOP_QUANT:-int8}" \
  -e VLLM_PP_HOP_TELEMETRY="${VLLM_PP_HOP_TELEMETRY:-0}" \
  -e VLLM_DEEPSEEK_V41_ATTN_PIPELINE=1 \
  -e VLLM_DEEPSEEK_V41_DRAFT_PROLOGUE_FUSED=1 \
  -e VLLM_DEEPSEEK_V41_FUSED_ATTN_DECODE=1 \
  -e VLLM_DEEPSEEK_V41_FUSED_MHC=1 \
  -e VLLM_DEEPSEEK_V41_FUSED_MHC_FINISH=1 \
  -e VLLM_DEEPSEEK_V41_FUSED_MHC_FINISH_V2=1 \
  -e VLLM_DEEPSEEK_V41_FUSED_ROUTE=1 \
  -e VLLM_DEEPSEEK_V41_GATE_GEMV=1 \
  -e VLLM_DEEPSEEK_V41_ROUTER_MMA=1 \
  -e VLLM_DEEPSEEK_V41_SELECT_ONE_LAUNCH=1 \
  -e VLLM_DEEPSEEK_V41_SWA_META_BATCH=1 \
  -e VLLM_DEEPSEEK_V41_WO_A_GROUPED_GEMM=1 \
  -e VLLM_DSPARK_DEPTH_HINT="${DSPARK_DEPTH_HINT}" \
  -e VLLM_DSPARK_PER_K_WIDTH=1 \
  -e VLLM_ENGRAM_PLACEMENT=ssd \
  -e VLLM_ENGRAM_ROW_CACHE_GIB="${ENGRAM_ROW_CACHE_GIB}" \
  -e VLLM_FAIR_PREFILL_SHORT_BYPASS=1 \
  -e VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=128 \
  -e VLLM_USE_BREAKABLE_CUDAGRAPH=1 \
  "$IMAGE" \
  serve /models/dsv41 \
  --host "$HOST" --port "$PORT" \
  --served-model-name "$SERVED_MODEL_NAME" \
  --trust-remote-code \
  --dtype bfloat16 \
  --load-format fitq \
  --pipeline-parallel-size 4 \
  --tensor-parallel-size 1 \
  --kv-cache-dtype bfloat16 \
  --hf-overrides '{"engram_table_dir":"/models/dsv41-engram"}' \
  --max-model-len "$MAX_LEN" \
  --max-num-seqs 8 \
  --max-num-batched-tokens "$MAX_BATCHED_TOKENS" \
  --limit-mm-per-prompt '{"image":1}' \
  --prefill-chunk-with-decodes "$PREFILL_CHUNK_WITH_DECODES" \
  --gpu-memory-utilization "$GPU_UTIL" \
  --enable-prefix-caching \
  --async-scheduling \
  --reasoning-parser deepseek_v41 \
  --enable-auto-tool-choice \
  --tool-call-parser deepseek_v41 \
  --exclude-tools-when-tool-choice-none \
  --compilation-config "{\"cudagraph_mode\":\"FULL_DECODE_ONLY\",\"cudagraph_capture_sizes\":${CAPTURE}}" \
  --speculative-config "{\"method\":\"dspark\",\"model\":\"/models/dsv41-engram\",\"num_speculative_tokens\":${NUM_SPEC},\"adaptive_k\":{\"by_load\":[${NUM_SPEC},${NUM_SPEC},${NUM_SPEC},${NUM_SPEC},${NUM_SPEC},${NUM_SPEC},${NUM_SPEC},${NUM_SPEC},1,2,3,4,${NUM_SPEC}],\"draft_by_load\":true},\"enable_adaptive_verification\":false}"
