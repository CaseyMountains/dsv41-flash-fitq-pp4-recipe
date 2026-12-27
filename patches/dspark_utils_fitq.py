# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
import torch
import torch.nn as nn
import triton
import triton.language as tl

from vllm.config import ModelConfig, ParallelConfig, VllmConfig, replace
from vllm.logger import init_logger
from vllm.model_executor.model_loader.utils import get_draft_load_config
from vllm.models.deepseek_v4.common.eplb_util import dspark_draft_supports_eplb
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.worker.gpu.spec_decode.utils import get_pp_safe_draft_load_config

logger = init_logger(__name__)


@triton.jit
def _fused_markov_gather_scatter_kernel(
    markov_embed_ptr,
    w2_ptr,
    base_vals_ptr,
    draft_idx_ptr,
    logits_ptr,
    stride_me_b,
    stride_w2_v,
    stride_bv_b,
    stride_di_b,
    stride_lg_b,
    scale,
    K_CAND: tl.constexpr,
    RANK: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    req = tl.program_id(0)
    k_offs = tl.program_id(1) * BLOCK_K + tl.arange(0, BLOCK_K)
    k_mask = k_offs < K_CAND
    r_offs = tl.arange(0, RANK)

    me = tl.load(markov_embed_ptr + req * stride_me_b + r_offs).to(tl.float32)
    idx = tl.load(draft_idx_ptr + req * stride_di_b + k_offs, mask=k_mask, other=0).to(
        tl.int64
    )
    bv = tl.load(base_vals_ptr + req * stride_bv_b + k_offs, mask=k_mask, other=0.0).to(
        tl.float32
    )
    w = tl.load(
        w2_ptr + idx[:, None] * stride_w2_v + r_offs[None, :],
        mask=k_mask[:, None],
        other=0.0,
    ).to(tl.float32)
    dot = tl.sum(w * me[None, :], axis=1)
    corr = (bv + dot * scale).to(logits_ptr.dtype.element_ty)
    tl.store(logits_ptr + req * stride_lg_b + idx, corr, mask=k_mask)


def fused_apply_markov_bias_gathered(
    markov_embed: torch.Tensor,
    w2_weight: torch.Tensor,
    logits: torch.Tensor,
    values: torch.Tensor,
    index: torch.Tensor,
    scale: float = 1.0,
) -> torch.Tensor:
    B, K_cand = values.shape
    if B == 0 or K_cand == 0:
        return logits
    rank = w2_weight.shape[1]
    if (
        markov_embed.is_cuda
        and markov_embed.is_contiguous()
        and w2_weight.is_contiguous()
        and (rank in (128, 256, 512))
    ):
        BLOCK_K = 16
        grid = (B, triton.cdiv(K_cand, BLOCK_K))
        _fused_markov_gather_scatter_kernel[grid](
            markov_embed,
            w2_weight,
            values,
            index,
            logits,
            markov_embed.stride(0),
            w2_weight.stride(0),
            values.stride(0),
            index.stride(0),
            logits.stride(0),
            float(scale),
            K_CAND=K_cand,
            RANK=rank,
            BLOCK_K=BLOCK_K,
            num_warps=4,
        )
        return logits
    # Exact PyTorch fallback
    w_sel = w2_weight[index]
    corr = values.unsqueeze(-1).clone()
    corr.baddbmm_(w_sel, markov_embed.unsqueeze(-1), beta=1.0, alpha=scale)
    return logits.scatter_(1, index, corr.squeeze(-1))


def _resolve_dspark_attention_backend(
    draft_model_config: ModelConfig,
    draft_backend: AttentionBackendEnum | None,
    target_backend: AttentionBackendEnum | None,
) -> AttentionBackendEnum | None:
    if draft_backend is not None:
        return draft_backend
    if draft_model_config.hf_config.model_type in ("deepseek_v4", "deepseek_v41"):
        if target_backend is not None:
            logger.info_once(
                "Using the target model's %s attention backend for the "
                "DeepSeek-V4 DSpark drafter.",
                target_backend.name,
            )
        return target_backend
    return None


def _get_dspark_parallel_config(
    parallel_config: ParallelConfig,
    tensor_parallel_size: int,
    draft_model_config: ModelConfig,
) -> ParallelConfig:
    enable_draft_eplb = parallel_config.enable_eplb and dspark_draft_supports_eplb(
        draft_model_config
    )
    if parallel_config.enable_eplb and not enable_draft_eplb:
        logger.warning_once(
            "EPLB is disabled for the DSpark draft model (%s). EPLB remains "
            "enabled for the target model.",
            draft_model_config.hf_config.model_type,
        )

    if enable_draft_eplb:
        return replace(
            parallel_config,
            pipeline_parallel_size=1,
            tensor_parallel_size=tensor_parallel_size,
            enable_elastic_ep=False,
        )

    return replace(
        parallel_config,
        pipeline_parallel_size=1,
        tensor_parallel_size=tensor_parallel_size,
        enable_eplb=False,
        eplb_config=replace(
            parallel_config.eplb_config,
            num_redundant_experts=0,
        ),
        enable_elastic_ep=False,
    )


def load_dspark_model(target_model: nn.Module, vllm_config: VllmConfig) -> nn.Module:
    speculative_config = vllm_config.speculative_config
    assert speculative_config is not None
    draft_model_config = speculative_config.draft_model_config

    from vllm.compilation.backends import set_model_tag
    from vllm.model_executor.model_loader import get_model
    from vllm.model_executor.models.qwen3_dflash import dflash_has_any_non_causal
    from vllm.model_executor.models.utils import get_draft_quant_config
    from vllm.v1.worker.gpu.spec_decode.eagle.utils import (
        _should_share,
        get_target_lm_head,
        maybe_share_target_embed,
    )

    draft_attention_backend = _resolve_dspark_attention_backend(
        draft_model_config,
        speculative_config.attention_backend,
        vllm_config.attention_config.backend,
    )

    draft_vllm_config = replace(
        vllm_config,
        parallel_config=_get_dspark_parallel_config(
            vllm_config.parallel_config,
            speculative_config.draft_parallel_config.tensor_parallel_size,
            draft_model_config,
        ),
        attention_config=replace(
            vllm_config.attention_config,
            use_non_causal=dflash_has_any_non_causal(draft_model_config.hf_config),
            backend=draft_attention_backend,
        ),
        cache_config=(
            replace(
                vllm_config.cache_config,
                cache_dtype=speculative_config.kv_cache_dtype,
            )
            if speculative_config.kv_cache_dtype is not None
            else vllm_config.cache_config
        ),
        load_config=get_pp_safe_draft_load_config(get_draft_load_config(vllm_config)),
    )
    from pathlib import Path as _Path
    _dpath = _Path(str(draft_model_config.model))
    _draft_is_fitq = _dpath.is_dir() and (
        (_dpath / "model.fitq.index.json").is_file()
        or any(_dpath.glob("*.fitq"))
    )
    if not _draft_is_fitq:
        if getattr(draft_vllm_config.load_config, "load_format", None) == "fitq":
            draft_vllm_config.load_config = replace(
                draft_vllm_config.load_config, load_format="auto"
            )
        if getattr(draft_model_config, "quantization", None) in (None, "fitq"):
            _qc = getattr(draft_model_config.hf_config, "quantization_config", None)
            if isinstance(_qc, dict) and _qc.get("scale_fmt") == "ue8m0":
                draft_model_config.quantization = "deepseek_v4_fp8"
            elif isinstance(_qc, dict) and _qc.get("quant_method"):
                draft_model_config.quantization = _qc["quant_method"]
            else:
                draft_model_config.quantization = "deepseek_v4_fp8"
        draft_vllm_config.quant_config = VllmConfig.get_quantization_config(
            draft_model_config, draft_vllm_config.load_config
        )
        import gc as _gc, torch as _torch
        _gc.collect()
        _torch.cuda.empty_cache()
    else:
        draft_vllm_config.quant_config = get_draft_quant_config(vllm_config)

    with set_model_tag("dspark_head"):
        import torch as _torch_lm
        import vllm.models.deepseek_v41.nvidia.dspark as _dspark_mod
        _orig_plh = _dspark_mod.ParallelLMHead
        _orig_vpe = _dspark_mod.VocabParallelEmbedding
        def _meta_plh(*a, **kw):
            with _torch_lm.device("meta"):
                return _orig_plh(*a, **kw)
        def _meta_vpe(*a, **kw):
            with _torch_lm.device("meta"):
                return _orig_vpe(*a, **kw)
        _dspark_mod.ParallelLMHead = _meta_plh
        _dspark_mod.VocabParallelEmbedding = _meta_vpe
        try:
            draft_model = get_model(
                vllm_config=draft_vllm_config, model_config=draft_model_config
            )
        finally:
            _dspark_mod.ParallelLMHead = _orig_plh
            _dspark_mod.VocabParallelEmbedding = _orig_vpe

    target_language_model = (
        target_model.get_language_model()
        if hasattr(target_model, "get_language_model")
        else target_model
    )
    target_inner = target_language_model.model
    draft_inner = draft_model.model
    target_vocab_size = vllm_config.model_config.get_vocab_size()

    if draft_model_config.get_vocab_size() <= target_vocab_size:
        try:
            maybe_share_target_embed(draft_model, draft_inner, target_inner)
        except RuntimeError as _e:
            if "unavailable on this PP stage" not in str(_e):
                raise
            import json as _json
            from safetensors import safe_open as _safe_open
            from vllm.model_executor.layers.vocab_parallel_embedding import (
                VocabParallelEmbedding as _VPE,
            )
            _idx = _json.load(open(_dpath / "model.safetensors.index.json"))
            _shard = _dpath / _idx["weight_map"]["embed.weight"]
            _dev = next(draft_model.parameters()).device
            with _safe_open(str(_shard), framework="pt", device=str(_dev)) as _sf:
                _w = _sf.get_tensor("embed.weight").to(torch.bfloat16)
            _emb = _VPE(
                num_embeddings=_w.shape[0],
                embedding_dim=_w.shape[1],
                params_dtype=torch.bfloat16,
            ).to(_dev)
            if hasattr(_emb.weight, "weight_loader"):
                _emb.weight.weight_loader(_emb.weight, _w)
            else:
                _emb.weight.data.copy_(_w)
            del _w
            draft_inner.embed_tokens = _emb

    target_lm_head = get_target_lm_head(target_model, target_language_model)
    draft_lm_head = getattr(draft_model, "lm_head", None)
    draft_output_vocab_size = (
        getattr(draft_model_config.hf_config, "draft_vocab_size", None)
        or draft_model_config.get_vocab_size()
    )
    if (
        target_lm_head is not None
        and draft_output_vocab_size == target_vocab_size
        and _should_share(draft_model, "has_own_lm_head", draft_lm_head, target_lm_head)
    ):
        if draft_lm_head is not None:
            del draft_model.lm_head
        draft_model.lm_head = target_lm_head

    # Always bind fused Triton apply_markov_bias_gathered onto DSparkDeepseekV4ForCausalLM
    # so dspark_draft_topk (if set) runs in 1 kernel launch (~2 us).
    def _apply_markov_gathered(
        markov_embed: torch.Tensor,
        logits: torch.Tensor,
        values: torch.Tensor,
        index: torch.Tensor,
    ) -> torch.Tensor:
        scale = float(getattr(draft_model.logits_processor, "scale", 1.0))
        w2 = getattr(
            draft_model,
            "_reduced_markov_w2",
            draft_model.model.markov_head.markov_w2.weight,
        )
        return fused_apply_markov_bias_gathered(
            markov_embed, w2, logits, values, index, scale=scale
        )

    draft_model.apply_markov_bias_gathered = _apply_markov_gathered

    # Optional 48K/32K reduced-vocab FITQ plain8 draft lm_head + sliced L2-resident markov_w2 on TP=1
    # (cuts DSpark base lm_head HBM read 2.6x: 631 MiB -> 240 MiB, and 5-step markov_w2 2.6x: 63 MiB -> 24 MiB L2-resident,
    # with 100.00% Stage-4 val / 99.98% real token coverage and higher T=0.7 acceptance via dead-tail pruning).
    _rv_env = os.getenv("VLLM_DSPARK_REDUCED_VOCAB", "1").strip().lower()
    _d2t_file = _dpath / os.getenv("VLLM_DSPARK_D2T_FILE", "dspark_d2t_48k.pt")
    if (
        _rv_env not in ("0", "false", "no")
        and _d2t_file.is_file()
        and draft_vllm_config.parallel_config.tensor_parallel_size == 1
        and target_lm_head is not None
        and hasattr(target_lm_head, "fitq_segments")
        and len(target_lm_head.fitq_segments) == 1
    ):
        _seg = target_lm_head.fitq_segments[0]
        if (
            _seg.qweight is not None
            and _seg.s_row is not None
            and _seg.rot_out == 1
            and _seg.out_signs is None
        ):
            import torch.nn.functional as _F
            from vllm.sm80.kernels.fitq import ops as _fitq_ops

            _dev = _seg.qweight.device
            _top_ids = torch.load(_d2t_file, map_location=_dev).to(
                device=_dev, dtype=torch.int64
            )
            _sub_v = int(_top_ids.shape[0])
            _d2t_off = _top_ids - torch.arange(_sub_v, device=_dev, dtype=torch.int64)
            # Assign plain Tensors (not nn.Parameter) because DSparkDeepseekV4ForCausalLM
            # defines class attribute `draft_id_to_target_id = None`.
            draft_model.__dict__["draft_id_to_target_id"] = _d2t_off
            draft_model.__dict__["_reduced_qweight"] = (
                _seg.qweight.data.index_select(0, _top_ids).contiguous()
            )
            draft_model.__dict__["_reduced_s_row"] = (
                _seg.s_row.data.index_select(0, _top_ids).contiguous()
            )
            _mw2 = draft_model.model.markov_head.markov_w2
            _w2_sub = _mw2.weight.data.index_select(0, _top_ids).contiguous()
            draft_model.__dict__["_reduced_markov_w2"] = _w2_sub
            if "weight" in _mw2._parameters:
                del _mw2._parameters["weight"]
            del _top_ids
            import gc as _gc2

            _gc2.collect()
            torch.cuda.empty_cache()

            _code_id = _seg.code_id
            _unit = _seg.unit
            _rot_in = _seg.rot_in
            _sign_in = _seg.sign_in
            _lp_scale = float(getattr(draft_model.logits_processor, "scale", 1.0))

            def _compute_reduced_draft_logits(
                hidden_states: torch.Tensor,
            ) -> torch.Tensor:
                h_norm = draft_model.model.norm(hidden_states)
                orig_shape = h_norm.shape[:-1]
                x_2d = h_norm.reshape(-1, h_norm.shape[-1]).contiguous()
                M_r, K_r = x_2d.shape
                if M_r == 0:
                    return torch.empty(
                        (*orig_shape, _sub_v), dtype=x_2d.dtype, device=x_2d.device
                    )
                needed = _fitq_ops.linear_scratch_words(M_r, K_r, _sub_v)
                scratch = _fitq_ops.get_linear_scratch(x_2d.device, needed)
                y = torch.empty((M_r, _sub_v), dtype=x_2d.dtype, device=x_2d.device)
                _fitq_ops.fitq_linear_a8(
                    x_2d,
                    draft_model._reduced_qweight,
                    draft_model._reduced_s_row,
                    _code_id,
                    _unit,
                    _rot_in,
                    1,
                    _sign_in,
                    None,
                    y,
                    scratch,
                )
                if _lp_scale != 1.0:
                    y.mul_(_lp_scale)
                return y.reshape(*orig_shape, _sub_v)

            def _reduced_markov_bias(markov_embed: torch.Tensor) -> torch.Tensor:
                out = _F.linear(markov_embed, draft_model._reduced_markov_w2)
                if _lp_scale != 1.0:
                    out.mul_(_lp_scale)
                return out

            def _map_draft_to_target(draft_ids: torch.Tensor) -> torch.Tensor:
                return draft_ids + draft_model.draft_id_to_target_id[draft_ids]

            draft_model.compute_draft_logits = _compute_reduced_draft_logits
            draft_model.markov_bias = _reduced_markov_bias
            draft_model.map_draft_to_target = _map_draft_to_target
            logger.info(
                "DSpark reduced-vocab FITQ draft lm_head enabled: %d / %d tokens "
                "(qweight=%.1f MiB, markov_w2=%.1f MiB, topk=%s)",
                _sub_v,
                target_vocab_size,
                draft_model._reduced_qweight.nbytes / (1024**2),
                draft_model._reduced_markov_w2.nbytes / (1024**2),
                getattr(draft_model_config.hf_config, "dspark_draft_topk", None),
            )

    if vllm_config.parallel_config.tensor_parallel_size > 1:
        try:
            import torch as _torch_end
            _torch_end._C._accelerator_setAllocatorSettings("expandable_segments:False")
        except Exception:
            pass
    return draft_model
