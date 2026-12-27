# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Early Engram gathers and WKV projection beside decoder compute (PP=4 / FITQ optimized).

Upgrades over stock ``sm80_engram_prefetch.py``:
1. Uses a dedicated per-device CUDA stream whenever ``engram.wkv`` runs native
   cuBLAS BF16 (``_all_exact`` or ``_hybrid_bf16``), avoiding contention with
   shared-expert projections on ``aux_stream()``.
2. Split decode vs prefill scheduling:
   - Decode & CUDA-graph capture (``n_tok <= 64`` or capturing): forks BOTH
     ``embed_tokens.lookup`` and ``wkv`` onto the side stream via CUDA events
     (bypassing ``@eager_break_during_capture``), giving monolithic zero-break
     decode CUDA graphs (~800 MiB/GPU VRAM saved) and full async WKV overlap.
   - Eager prefill chunks (``n_tok > 64``): forks ONLY the host/SSD lookup + H2D
     DMA onto the side stream behind L0 (PP0) / L10-L13 (PP1), and runs the
     78.6 MB ``[T, 6144] -> [T, 25600]`` ``wkv`` GEMM inline on ``current_stream()``
     right before ``_fused_engram_post_wkv_kernel`` so it never steals Tensor Core
     SMs from L0/L10-13 or evicts GA100's 40 MiB L2 cache prematurely.
"""

from itertools import islice

import torch

from vllm.models.deepseek_v41.common.engram import Engram
from vllm.models.deepseek_v41.nvidia.sm80_engram_projection import project_rows
from vllm.utils.torch_utils import aux_stream, current_stream

_STREAMS: dict[int, torch.cuda.Stream] = {}
_EARLY_WKV_MAX_TOKENS = 64


def _projection_stream(engram: Engram) -> torch.cuda.Stream | None:
    from vllm.sm80.kernels.exl3.quant import Exl3LinearMethod
    from vllm.sm80.kernels.fitq.quant import FitqLinearMethod

    qm = getattr(engram.wkv, "quant_method", None)
    qm = getattr(qm, "inner", qm)
    if isinstance(qm, Exl3LinearMethod):
        return aux_stream()
    if isinstance(qm, FitqLinearMethod) and not (
        getattr(qm, "_all_exact", False) or getattr(qm, "_hybrid_bf16", False)
    ):
        return aux_stream()
    index = torch.cuda.current_device()
    stream = _STREAMS.get(index)
    if stream is None:
        stream = _STREAMS[index] = torch.cuda.Stream(device=index)
    return stream


class EarlyEngram(Engram):
    """An Engram with decode-captured early WKV projection and prefill lookup-only overlap."""

    @classmethod
    def adopt(cls, engram: Engram) -> None:
        if engram.use_sequence_parallel or engram._batch is not None:
            raise ValueError("early Engram requires unbatched TP projection")
        if engram.embed_tokens.dp_size != 1:
            raise ValueError("early Engram requires TP-only table sharding")
        stream = _projection_stream(engram)
        if stream is None:
            raise ValueError(
                "early Engram with a quantized projection requires aux_stream()"
            )
        engram.__class__ = cls
        engram._prefetch_stream = stream
        engram._fork_event = torch.cuda.Event()
        engram._prefetch_done = torch.cuda.Event()
        engram._projection_done = torch.cuda.Event()
        engram._early_kv = None
        engram._lookup_pending = False

    def prepare_embeddings(self, hash_ids: torch.Tensor) -> None:
        if self._early_kv is not None or getattr(self, "_lookup_pending", False):
            raise RuntimeError("previous Engram projection was not consumed")
        stream = self._prefetch_stream
        assert stream is not None
        cur = current_stream()
        capturing = torch.cuda.is_current_stream_capturing()
        n_tok = hash_ids.shape[0]
        rows = self.staged_rows[:n_tok]
        assert rows.shape[0] == n_tok, "engram staging buffer too small"

        self._fork_event.record(cur)
        stream.wait_event(self._fork_event)
        if not capturing:
            hash_ids.record_stream(stream)

        if capturing or n_tok <= _EARLY_WKV_MAX_TOKENS:
            with torch.cuda.stream(stream):
                if self.embed_tokens.tp_size == 1 and self.embed_tokens.dp_size == 1:
                    self.embed_tokens.lookup(hash_ids, rows)
                    emb_rows = rows[:, : self.embed_tokens.n_hash_cols]
                    mask_fn = getattr(self.embed_tokens, "mask_failed_rows", None)
                    if mask_fn is not None and not capturing:
                        emb_rows = mask_fn(emb_rows)
                    self._early_kv = self.wkv(emb_rows.flatten(-2))
                else:
                    super().prepare_embeddings(hash_ids)
                    self._early_kv = project_rows(self, hash_ids)
                self._projection_done.record(stream)
        else:
            # Eager prefill chunk (n_tok > 64): overlap ONLY the host/SSD lookup + H2D
            # DMA on the side stream; defer the heavy [T, 6144] -> [T, 25600] WKV GEMM
            # to run inline at L1 / L14 so L0 / L10-13 keep 100% of SMs & L2 cache.
            with torch.cuda.stream(stream):
                self.embed_tokens.lookup(hash_ids, rows, background=True)
                self._prefetch_done.record(stream)
            self._lookup_pending = True

    def _project_kv(self, hash_ids: torch.Tensor) -> torch.Tensor:
        n_tok = hash_ids.shape[0]
        stream = current_stream()
        if self._early_kv is not None:
            kv = self._early_kv
            if kv.shape[0] != n_tok:
                raise RuntimeError("Engram projection missing for this step's rows")
            stream.wait_event(self._projection_done)
            if not torch.cuda.is_current_stream_capturing():
                kv.record_stream(stream)
            self._early_kv = None
            return kv

        if not getattr(self, "_lookup_pending", False):
            raise RuntimeError("Engram lookup missing for this step's rows")
        self._lookup_pending = False
        stream.wait_event(self._prefetch_done)
        if self.embed_tokens.tp_size == 1 and self.embed_tokens.dp_size == 1:
            emb_rows = self.staged_rows[:n_tok, : self.embed_tokens.n_hash_cols]
            mask_fn = getattr(self.embed_tokens, "mask_failed_rows", None)
            if mask_fn is not None:
                emb_rows = mask_fn(emb_rows)
            return self.wkv(emb_rows.flatten(-2))
        self._prefetch_done = None  # already waited above
        try:
            return project_rows(self, hash_ids)
        finally:
            self._prefetch_done = torch.cuda.Event()


def adopt_early_engram(model) -> None:
    """Enable early gathers only for a topology with one forward in flight."""
    if model.vllm_config.parallel_config.use_ubatching:
        raise ValueError("early Engram does not support microbatching")
    mode = model.vllm_config.compilation_config.cudagraph_mode
    if mode is not None and mode.has_piecewise_cudagraphs():
        raise ValueError(
            "early Engram requires eager or full CUDA graphs; "
            "piecewise capture cannot retain a side-stream fork across breaks"
        )
    for layer in islice(model.layers, model.start_layer, model.end_layer):
        engram = getattr(layer, "engram", None)
        if engram is not None:
            EarlyEngram.adopt(engram)
