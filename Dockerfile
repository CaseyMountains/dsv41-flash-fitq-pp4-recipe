# Turnkey image: Morrowmake/vllm-cmp170hx:fitq + runtime patches + 8-row kT3 MoE CUDA kernel.
# Build:
#   docker build -t dsv41-flash-fitq:latest .
FROM morrowmake/vllm-cmp170hx:fitq

ARG TORCH_CUDA_ARCH_LIST="8.0;12.0"

COPY patches/ /opt/dsv41-patches/
COPY scripts/build_fitq_ext.py /opt/dsv41-patches/build_fitq_ext.py

# Apply Python runtime patches directly into vLLM
RUN cp /opt/dsv41-patches/dspark_utils_fitq.py /opt/vllm-src/vllm/v1/worker/gpu/spec_decode/dspark/utils.py && \
    cp /opt/dsv41-patches/fitq_quant_packed.py /opt/vllm-src/vllm/sm80/kernels/fitq/quant.py && \
    cp /opt/dsv41-patches/dspark_depth_policy_1214_k5.json /opt/vllm-src/vllm/models/deepseek_v41/nvidia/dspark_depth_policy_1214_k5.json && \
    cp /opt/dsv41-patches/dsv4_vision_offload.py /opt/vllm-src/vllm/models/deepseek_v4/common/vision.py && \
    cp /opt/dsv41-patches/dsv41_vl_model_offload.py /opt/vllm-src/vllm/models/deepseek_v41/nvidia/vl_model.py && \
    cp /opt/dsv41-patches/dsv41_model_state_pp4.py /opt/vllm-src/vllm/models/deepseek_v41/nvidia/model_state.py && \
    cp /opt/dsv41-patches/sm80_model_pp4.py /opt/vllm-src/vllm/models/deepseek_v41/nvidia/sm80_model.py && \
    cp /opt/dsv41-patches/sm80_attn_core_pp.py /opt/vllm-src/vllm/models/deepseek_v41/nvidia/ops/sm80_attn_core.py && \
    cp /opt/dsv41-patches/sm80_attn_pipeline_pp.py /opt/vllm-src/vllm/models/deepseek_v41/nvidia/ops/sm80_attn_pipeline.py && \
    cp /opt/dsv41-patches/sm80_engram_prefetch_pp4.py /opt/vllm-src/vllm/models/deepseek_v41/nvidia/sm80_engram_prefetch.py

# Patch csrc/fitq/moe_fused.cu with the 8-row kT3 small-M MoE kernel + prefill/combine upgrades and rebuild _fitq_C.abi3.so
# (if csrc/fitq is present in the base image; otherwise bind-mount your built _fitq_C.abi3.so at runtime)
RUN if [ -d /opt/vllm-src/csrc/fitq ]; then \
      cd /opt/vllm-src && \
      patch -p1 < /opt/dsv41-patches/0001-fitq-moe-smallm-n128-t3-kernel.patch && \
      python3 /opt/dsv41-patches/build_fitq_ext.py \
        --src /opt/vllm-src/csrc/fitq \
        --build-dir /tmp/fitq_build \
        --out /opt/vllm-src/vllm \
        --arch-list "${TORCH_CUDA_ARCH_LIST}" \
        --max-jobs 4 && \
      rm -rf /tmp/fitq_build; \
    fi
