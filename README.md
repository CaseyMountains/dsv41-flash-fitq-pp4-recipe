# DeepSeek-V4.1-Flash-1214 — FITQ 1.0 `PP=4` & `TP=4` Recipes + 8-Row `kT3` Kernel (4× 64 GiB CMP 170HX)

<p align="center">
  <img src="assets/dsv41_1214_fitq_pp4_v2_card.png" alt="DeepSeek-V4.1-Flash-1214 FITQ 1.0 PP=4 & TP=4 Benchmark & Architecture Card" width="100%"/>
</p>

A production serving recipe, runtime patch set, turnkey `Dockerfile`, and custom 8-row `kT3` MoE CUDA kernel for running **[AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw](https://huggingface.co/AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw)** (base: **[deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)**) on **4× 64 GiB NVIDIA CMP 170HX** GPUs — supporting **both** stock **PCIe Gen2 ×4 (`PP=4`, `run-pp4-1214.sh`)** and **`TP=4 + EP` (`run-tp4-1214.sh`)**, with 262K BF16 KV cache, tool calling, reasoning, and DSpark speculative decoding.

> **Compatible Checkpoints:** Primary target is **`DeepSeek-V4.1-Flash-1214`** ([AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw](https://huggingface.co/AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw)). The same `PP=4` stack and `kT3` kernel also work with earlier same-architecture `DeepSeek-V4.1-Flash` FITQ 1.0 quants such as **`1017`** ([mountains11/DeepSeek-V4.1-Flash-1017-FITQ-3.05bpw](https://huggingface.co/mountains11/DeepSeek-V4.1-Flash-1017-FITQ-3.05bpw), `run.sh`) and **`1031`** FITQ checkpoints.

---

## What We Changed Over Upstream (vLLM, Kernel & Runtime Upgrades)

On top of upstream `Morrowmake/vllm-cmp170hx:fitq` and `adrienbrault/deepseek-v4.1-flash-4x-cmp170hx`, this repo adds the following performance and stability upgrades:

1. **Custom 8-Row + 16-Row `kT3` MoE Decode & Prefill/Combine CUDA Kernels (`patches/0001-fitq-moe-smallm-n128-t3-kernel.patch`)** — adds register-resident `cp.async.16` fused small-`M` (`moe_smallm_n128_t3_kernel`, `M <= 48`, `2.21×–3.07×` faster) and 16-row medium-`M` (`moe_medm_n128_t3_kernel`, `M = 49..288`, `+10–17%` faster, `REG:128 STACK:0`, bit-exact `max_diff = 0.000000`) kernels for 3.0bpw (`kT3`) MoE experts, hoists `Tile256LanePlan` out of the prefill K-loop, vectorizes `moe_swiglu_had_quant_kernel`, raises the CTA grid cap (`512 → 4096`), and adds a `6×` faster `moe_combine_vec8_kernel`.
2. **Direct Sparse Candidate Scoring (`L24, L28, L32, L36`) (`patches/sm80_attn_core_pp.py`, `patches/sm80_attn_pipeline_pp.py`)** — replaces full-context dense indexer scoring on upper sparse layers with 256-tile parallel candidate scoring (`_index_candidate_scores_tile_kernel`) + a single-CTA in-register 16K 4-byte radix top-512 + global block remap kernel (`_select_remap_cand_reg_kernel`, `num_warps=16`): **`5.45×` faster `196K` decode upper-indexers** (`0.531 → 0.098 ms`) and **`15.04×` faster `196K` prefill upper-indexers** (`10.683 → 0.710 ms`), verified with `0` mismatches (`0–262,143` context + CUDA graphs).
3. **Cross-Stage `PP2 → PP3` Decoder SWA Bounded Replay (`L20–39`) + Lossless `int16` Candidate Hops (`patches/dsv41_model_pp4.py`, `patches/dsv41_model_state_pp4.py`, `patches/sm80_model_pp4.py`)** — unlocks `DecoderReplayLayers` across pipeline stages `PP2` (`L20–30`, `owns_cut=True`) and `PP3` (`L31–39`, `owns_cut=False`) via `VLLM_PP_DECODER_REPLAY=1` + `10,10,11,9` partitioning (skipping non-trailing tokens across all 20 upper SWA layers during eager prefill), packs `l20_cand` as lossless `int16` (`-6.29 MB` per `1536`-tok chunk) while keeping `l8_kv`/`l20_kv` RoPE mirrors bit-exact BF16, fixes upstream `model_state.py` KV-group resizing, and trims unused mirror tensors from `PP0→PP1` (`-25.3%`) and `PP1→PP2` (`-35.6%`).
4. **Decode/Prefill-Split `EarlyEngram` Side-Stream Scheduling (`patches/sm80_engram_prefetch_pp4.py`, `VLLM_DEEPSEEK_V41_ENGRAM_EARLY_GATHER=1`)** — captures `embed_tokens.lookup` + `wkv` inside monolithic break-free decode CUDA graphs (`n_tok <= 64`, saving `~1.0–1.5 GiB/GPU` VRAM and overlapping decode `wkv`), while keeping eager prefill chunks (`n_tok > 64`) on lookup-only side-stream DMA + inline `wkv` so `L0` and `L10–L13` retain 100% of SMs and GA100's `40 MiB` L2 cache.
4. **Zero-Allreduce `PP=4` Pipeline-Parallel vLLM Stack (`patches/dsv41_attention_pp4.py`, `patches/sm80_attn_fused_pp.py`, `patches/pp_hop_fast.py`)** — replaces `TP=4`'s 80+ per-token PCIe Gen2 ×4 all-reduces with balanced `10,10,11,9` stages, Layer-8/20 KV+IndexK mirror routing, unlocked 64/32-head fused `sm_80` decode attention under `TP=1`, persistent 2-slot send/recv ring buffers, and **fused Triton `g=128` dynamic INT8 activation hop compression** (`~1.97×` fewer PCIe bytes, `~3 µs`).
5. **Hybrid BF16 Dense Attention Trunk (`patches/fitq_quant_packed.py`, `VLLM_FITQ_HYBRID_BF16=1`)** — promotes the small `~4.7B` always-read dense attention trunk to native cuBLASLt BF16 at load time for faster prefill & decode with zero quality loss.
6. **Vision Encoder VRAM Offload (`patches/dsv4_vision_offload.py`, `patches/dsv41_vl_model_offload.py`)** — offloads the ViT vision encoder from GPU VRAM when unused to preserve 256K BF16 KV cache headroom on 64 GiB cards.
7. **Probabilistic DSpark `K=5` + Full-Depth `PP=4` Scheduling (`patches/dspark_utils_fitq.py`, `run-pp4-1214.sh`)** — enables `draft_sample_method="probabilistic"` (`+0.13–0.32 tok/step` at `T > 0` with zero quality loss), clears `VLLM_DSPARK_DEPTH_HINT` under `PP=4` to avoid silent `K=3` truncation (and free `~270 MiB` of unused `K=1..4` graphs on `PP3`), and preserves `expandable_segments:True` when `TP=1`.
8. **vLLM CUDAGraph & Zero-Swap Cgroup v2 Lock (`--memory=135g --memory-swap=135g`)** — captures sizes `1` and `7` (no silent eager fallback), tunes `MAX_BATCHED_TOKENS=1536` / `PREFILL_CHUNK_WITH_DECODES=1536` (`~807K` KV tokens, `3.08× 256K`), and enforces `memory.swap.max=0` (`VmSwap=0 kB` on all workers).

---

## Topology Comparison: `PP=4` (Measured on Gen2 ×4) vs. `TP=4` (Estimated on ×16 Mod)

Stock CMP 170HX cards are limited to **PCIe Gen2 ×4** (`~1–1.5 GB/s` effective), where `TP=4`'s 80+ per-token all-reduces become bus-bound. On Gen2 ×4, **`PP=4` (`9,11,11,9`)** eliminates TP all-reduces and compresses the 3 inter-stage hops to **INT8 (`g=128`)** (`1.62×` fewer PCIe bytes, `43.5 dB` SQNR).

On **PCIe ×16-modded CMP 170HXs** (or A100 NVLink), `TP=4` removes the PCIe all-reduce bottleneck while still benefiting from our **8-row `kT3` MoE CUDA kernel (`2.21×–3.07×` faster small-M decode)** and **Hybrid BF16 dense trunk**:

| Topology (4× 64 GiB CMP 170HX) | Single-User Decode | 32K Uncached Prefill | 8-User Burst | Status |
| --- | ---: | ---: | ---: | --- |
| Stock `PP=4` (PCIe Gen2 ×4) | `53.7 tok/s` | — *(16K: `2,421`)* | — | Measured |
| Tuned `TP=2 × PP=2` (PCIe Gen2 ×4) | `63.7 tok/s` | — *(16K: `1,445`)* | — | Measured |
| Tuned `TP=4` (PCIe Gen2 ×4) | `72.9 tok/s` | — *(16K: `917`)* | — | Measured |
| **Optimized `PP=4` (PCIe Gen2 ×4, this recipe)** | **`85–127+ tok/s`** *(often 100+ live, up to 135)* | **`3,928 tok/s`** | **`319–340 tok/s`** | **Measured** |
| **Optimized `TP=4` (PCIe ×16 cap-mod + P2P)** | **`~180–300+ tok/s`** *(prose → code/structured)* | **`~4,200–5,000+ tok/s`** | **`~700–900+ tok/s`** | **Estimated\*** |

*\*Estimated `TP=4` range is projected from our measured `PP=4` Gen2 ×4 numbers + `Morrowmake/dsv41-flash-cmp170hx-recipe` ×16 `TP=4` baselines (`170–297 tok/s` decode, `868 tok/s` 8-user, `3,824 tok/s` 32K prefill) combined with FITQ's INT8 (`A8`) TensorCore prefill advantage and our `2.21×–3.07×` faster 8-row `kT3` MoE kernel. Community ×16 `TP=4` benchmark reports are welcome!*

---

## Measured Throughput & Capabilities

| Workload | Result | Notes |
| --- | ---: | --- |
| **Single-user decode** | **`85–127+ tok/s`** | Frequently `100+ tok/s` live (peaks up to `135 tok/s` on structured/tool output) |
| **4K / 8K uncached prefill** | **`2,698` / `3,408 tok/s`** | `MAX_BATCHED_TOKENS=2048` |
| **16K / 32K uncached prefill** | **`3,911` / `3,928 tok/s`** | Cold prompts |
| **16K prefix-cached prefill** | **`40,357 tok/s`** | Real multi-turn sessions average `25K+ tok/s` at ~93% prefix hit rate |
| **2 / 4 / 8-user concurrent burst** | **`121.5` / `206.9` / `319–340 agg tok/s`** | All 8-user decode sizes (`M <= 64`) stay on the 8-row `kT3` kernel |
| **Native vision** | **3/3 exact** (`75–103 tok/s`) | All 259 BF16 vision tensors included in `model.fitq` |
| **Tool calling & JSON** | **Verified** | `--tool-call-parser deepseek_v41`, `--reasoning-parser deepseek_v41` |

---

## Memory & Storage Footprint

- **VRAM (`4× 64 GiB` = `256 GiB` total)**:
  - Model GPU weights (`~3.05 bpw` FITQ 1.0 + Hybrid BF16 dense trunk): **`~202 GiB`** total across 4 stages (`9,11,11,9` split: `~48 / 57 / 57 / 49 GiB`).
  - Remaining **`~35–45 GiB`** across the 4 cards holds the compressed MLA KV cache (`~6 KiB/tok` BF16), supporting `131K–262K+` context.
- **Host RAM (`~32–48 GiB` required — no 240 GiB RAM needed)**:
  - Uses `VLLM_ENGRAM_PLACEMENT=ssd` with `VLLM_ENGRAM_ROW_CACHE_GIB=14` (`~7.9 GiB` host staging per Engram layer at L1 & L14), running comfortably inside a `--memory=48g` container limit on an NVMe SSD.
  - If you have `240+ GiB` of host RAM free, you can set `VLLM_ENGRAM_PLACEMENT=ram` to eliminate cold-token SSD lookup latency.
- **Disk**: `472.86 GB` for `model.fitq` ([mountains11/DeepSeek-V4.1-Flash-1017-FITQ-3.05bpw](https://huggingface.co/mountains11/DeepSeek-V4.1-Flash-1017-FITQ-3.05bpw)).

---

## Quantization Quality (Held-Out `fitq.eval`)

Evaluated against `deepseek-ai/DeepSeek-V4.1-Flash-1017` (`11,269` scored assistant tokens across 16 held-out documents in 6 domains, 40 layers / `30,845` tensors):

| Metric | Overall |
| --- | ---: |
| **Mean Forward KL Divergence** | **`0.0362 nats/token`** *(median `0.0077`)* |
| **Top-1 Agreement** | **`94.96%`** |
| **Top-5 Agreement** | **`99.81%`** |
| **High-Confidence Flips (≥90% prob)** | **`6 / 6,888` (`0.087%`)** |
| **Perplexity (Orig → FITQ)** | **`3.089 → 3.122` (`+1.06%`)** |

| Domain | Mean KL | Top-1 | Top-5 | HC Flips | Δ PPL |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Tools** | `0.0022` | 98.20% | 100.00% | 0 / 379 | +0.50% |
| **Structured** | `0.0025` | 100.00% | 100.00% | 0 / 207 | -1.72% |
| **Math** | `0.0062` | 97.27% | 100.00% | 0 / 1,501 | +0.34% |
| **Chat** | `0.0186` | 96.06% | 100.00% | 0 / 2,017 | +0.29% |
| **Code** | `0.0322` | 96.92% | 99.95% | 5 / 1,766 | +1.55% |
| **Multilingual** | `0.0934` | 89.33% | 99.29% | 1 / 1,018 | +2.50% |

---

## vLLM Engine & What's in `patches/`

This recipe runs on top of the public **[Morrowmake/vllm-cmp170hx](https://github.com/Morrowmake/vllm-cmp170hx)** Docker Hub image **`morrowmake/vllm-cmp170hx:fitq`** (`sha256:b828def0ca6250056d66211e085b31998c7ce758d19df9cf60b3b7e4c988364b`, containing the `vllm-sm80` plugin and `csrc/fitq` CUDA extension). Every runtime patch is bind-mounted cleanly from `patches/` (or baked in via the included `Dockerfile`), so anyone can reproduce this setup from scratch without a private image.

### 1. Custom 8-Row `kT3` MoE Decode + Prefill/Combine CUDA Kernels (`patches/0001-fitq-moe-smallm-n128-t3-kernel.patch`)
- **Small-`M` Decode (`moe_smallm_n128_t3_kernel`)**: Stock `csrc/fitq/moe_fused.cu` only has a register-resident fused small-M kernel for `kT4` (`4.0 bpw`), leaving 100% of DeepSeek-V4.1-Flash's `30,720` `kT3` (`3.0 bpw`) experts on the slower two-step `stage_i32` HBM path. This patch adds register-resident 24-word `__ldcg` + warp-shuffle decode, zero weight SMEM, zero `stage_i32` HBM round-trip, fused BF16 epilogue, and **8-row tiles (`block_rows = 8`, `A <= 384`, `M <= 64`)** utilizing all 8 native `mma_m16n8k32` row groups at 4 CTAs/SM (**`2.21×` faster at `M=1`**, **`3.07×` at `M=8`**, **`2.81×` at `M=16`**, 100% bit-exact `max_diff = 0.000000`).
- **Prefill & Combine Upgrades**: Vectorized `uint2` coalesced loads + register warp-shuffle transpose in `moe_swiglu_had_quant_kernel`, CTA grid cap raised `512 → 4096`, `block_rows=32` threshold lowered `12×local_E → 6×local_E`, and a `6×` faster `moe_combine_vec8_kernel`.
- Upstream issue: [Morrowmake/vllm-cmp170hx#11](https://github.com/Morrowmake/vllm-cmp170hx/issues/11).

### 2. Python Runtime Patches (`patches/*.py`)
- **`sm80_attn_core_pp.py` & `sm80_attn_pipeline_pp.py`**: Direct Sparse Candidate Scoring on `L24, L28, L32, L36` (`_cand_nvis_kernel`, 256-tile `_index_candidate_scores_tile_kernel`, fused single-CTA in-register `_select_remap_cand_reg_kernel` with `num_warps=16`, and `run_candidate_indexer_eager`) + unlocked 64/32-head fused `sm_80` decode attention & pipelining under `TP=1, PP=4`.
- **`dsv41_model_pp4.py`, `dsv41_model_state_pp4.py`, & `sm80_model_pp4.py`**: Cross-stage `PP2 → PP3` `DecoderReplayLayers` SWA bounded replay (`L20–39`, `VLLM_PP_DECODER_REPLAY=1`), slim `_pp_hop_flags()` intermediate tensors (`-25.3%` on `PP0→PP1`, `-35.6%` on `PP1→PP2`), `model_state.py` post-PP KV-group resize fix, and `PP=4` / `PP=5+` Layer-8/20 KV+IndexK mirror routing.
- **`dsv41_attention_pp4.py` & `sm80_attn_fused_pp.py`**: Layer-8/20 KV+IndexK mirror routing and 64/32-head fused `sm_80` decode attention under `TP=1, PP=4`.
- **`fitq_quant_packed.py`** (`VLLM_FITQ_HYBRID_BF16=1`): Dequantizes the small `~4.7B` always-read dense/attention trunk once at load time to native cuBLASLt BF16 (`~1.2 GiB`/GPU net), freeing packed dense buffers with zero quality loss.
- **`pp_hop_fast.py`** (`VLLM_PP_HOP_QUANT=int8`): Persistent 2-slot send/recv ring buffers + fused Triton `g=128` INT8 activation hop compression over PCIe Gen2 ×4.
- **`dspark_utils_fitq.py`**: Clean DSpark `k=5`/`k=7` speculative drafter integration with FITQ models under `PP > 1` and `TP=4` (preserving `expandable_segments:True` when `TP=1`).
- **`dsv4_vision_offload.py` & `dsv41_vl_model_offload.py`** (`OFFLOAD_VISION=1`): Offloads the ViT vision encoder from GPU VRAM to free extra KV cache headroom on 64 GiB cards.
- **`dspark_depth_policy_1214_k5.json`**: Optional adaptive speculative depth policy for `DeepSeek-V4.1-Flash-1214` (`K=5`).

---

## `DeepSeek-V4.1-Flash-1214` — Measured `PP=4` vs `TP=4` (4× CMP 170HX @ 180 W, Gen2 ×4)

Built on top of **[AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw](https://huggingface.co/AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw)** (`0.0134` mean KL, `96.57%` Top-1, `+0.16%` PPL) and **[adrienbrault/deepseek-v4.1-flash-4x-cmp170hx](https://github.com/adrienbrault/deepseek-v4.1-flash-4x-cmp170hx)**, measured apples-to-apples at `MAX_BATCHED_TOKENS=2048`, `262,144` max context, `BF16` KV cache, and `0 B` swap:

| Metric (`DeepSeek-V4.1-Flash-1214`) | `TP=4 + EP` (`run-tp4-1214.sh`) | **`PP=4` (`run-pp4-1214.sh`)** | Notes |
| --- | ---: | ---: | --- |
| **41.7K Uncached Code Prefill** | — *(~1.3K est.)* | **`4,364.8 tok/s`** (`9.55 s` TTFT) | Direct candidate scoring + `PP2→PP3` SWA replay + `int16` hops + split `EarlyEngram` |
| **86.2K Uncached Code Prefill** | — | **`4,174.2 tok/s`** (`20.66 s` TTFT) | `+12.9%` over prior v1 (`3,697 tok/s`) |
| **142.0K Uncached Code Prefill** | — | **`4,118.7 tok/s`** (`34.48 s` TTFT) | Sustained **4.1K+ tok/s** past 142K context (`15.04×` faster upper-indexers) |
| **86K / 142K Long-Context Decode** | — | **`97.4` / `135.7 tok/s`** | `86K T=0.7: 93.5 tok/s`; `142K T=0.0: 135.7 tok/s` (`4.80 tok/step`, `0.96s` cached TTFT) |
| **4-req / 8-req Concurrent (`T=0.7`)** | `155.1 tok/s` (`4-req`) | **`248.0–271.7`** / **`up to 349.0 tok/s`** | **+60–75% agg** vs. `TP=4` on Gen2 ×4 (`16-row kT3` MoE kernel) |
| **1-req Short Decode (`T=0.0` / `T=0.7`)** | `103.7 tok/s` | **`131.7`** / **`95–120.8 tok/s`** | `32.3 ms/step`, full `K=5` probabilistic DSpark + optional L2-resident reduced-vocab head |
| **KV Cache Capacity (`BF16`)** | `714,229` tok (`2.72× 256K`) | **`778K–807K` tok** (`~3.0× 256K`) | `GPU_UTIL=0.96`, `1536` chunk, `~1.0–1.5 GiB/GPU` less VRAM via monolithic decode graphs |
| **Cold Boot Time** | `436 s` | **`~340 s`** | **~95 s faster** |

```bash
# Option 1 (Recommended on stock PCIe Gen2 x4): PP=4 zero-allreduce
MODEL_DIR="/models/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw" \
ENGRAM_DIR="/models/DeepSeek-V4.1-Flash-1214-engram" \
FITQ_EXT_SO="/path/to/_fitq_C.abi3.so" \
PORT=8000 \
./run-pp4-1214.sh

# Option 2 (Best single-stream latency / 714K KV): TP=4 + EP
MODEL_DIR="/models/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw" \
ENGRAM_DIR="/models/DeepSeek-V4.1-Flash-1214-engram" \
PORT=8000 \
./run-tp4-1214.sh
```

---

## Rebuilding `_fitq_C.abi3.so` (Optional, Recommended)

After applying `patches/0001-fitq-moe-smallm-n128-t3-kernel.patch` to `csrc/fitq/moe_fused.cu`, rebuild `_fitq_C.abi3.so` for `sm_80` (or `8.0;12.0` for Ampere + Blackwell):

```bash
docker run --rm --entrypoint python3 \
  -v /path/to/csrc/fitq:/src/fitq:ro \
  -v /tmp/fitq_build:/build \
  -v /path/to/out:/out \
  -v "$(pwd)/scripts/build_fitq_ext.py:/build_fitq_ext.py:ro" \
  -e HOME=/tmp -e TORCH_EXTENSIONS_DIR=/build \
  morrowmake/vllm-cmp170hx:fitq \
  /build_fitq_ext.py --src /src/fitq --build-dir /build --out /out --arch-list "8.0;12.0" --max-jobs 4
```

Or build the all-in-one image using the included `Dockerfile`:
```bash
docker build -t dsv41-flash-fitq:latest .
```

Then pass `FITQ_EXT_SO=/path/to/out/_fitq_C.abi3.so` to `./run.sh`.

---

## Quickstart (100% Public & Reproducible)

### Option A: `DeepSeek-V4.1-Flash-1214` (`PP=4` recommended on Gen2 ×4, or `TP=4 + EP`)
1. Download the FITQ 3.0bpw quant ([AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw](https://huggingface.co/AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw)):
   ```bash
   hf download AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw --local-dir /models/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw
   ```
2. Download only the 5 stock DSpark/Engram shards (~10 GB) from [deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214):
   ```bash
   hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 \
     --include "config.json" "chat_template.jinja" "tokenizer*" "model.safetensors.index.json" \
     --include "model-00002-of-00048.safetensors" "model-00043-of-00048.safetensors" \
     --include "model-00044-of-00048.safetensors" "model-00045-of-00048.safetensors" \
     --include "model-00046-of-00048.safetensors" \
     --local-dir /models/DeepSeek-V4.1-Flash-1214-engram
   ```
3. Launch using the public `morrowmake/vllm-cmp170hx:fitq` image:
   ```bash
   # PP=4 (recommended on stock PCIe Gen2 x4 — 3,755 tok/s 34K prefill, 227.5 tok/s 4-user):
   MODEL_DIR="/models/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw" \
   ENGRAM_DIR="/models/DeepSeek-V4.1-Flash-1214-engram" \
   PORT=8000 \
   ./run-pp4-1214.sh

   # Or TP=4 + EP (103.7 tok/s 1-req decode, 714K KV):
   MODEL_DIR="/models/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw" \
   ENGRAM_DIR="/models/DeepSeek-V4.1-Flash-1214-engram" \
   PORT=8000 \
   ./run-tp4-1214.sh
   ```

### Option B: `DeepSeek-V4.1-Flash-1017` (`PP=4` Zero-Allreduce, best Gen2 ×4 prefill & multi-user)
1. Download the FITQ 1.0 checkpoint from Hugging Face:
   ```bash
   hf download mountains11/DeepSeek-V4.1-Flash-1017-FITQ-3.05bpw --local-dir /models/DeepSeek-V4.1-Flash-1017-FITQ
   ```
2. Launch `PP=4` on 4× 64 GiB GPUs:
   ```bash
   IMAGE="morrowmake/vllm-cmp170hx:fitq" \
   MODEL_DIR="/models/DeepSeek-V4.1-Flash-1017-FITQ" \
   FITQ_EXT_SO="/path/to/_fitq_C.abi3.so" \
   PORT=8000 \
   ./run.sh
   ```
3. Wait for `/health`:
   ```bash
   curl -sf http://127.0.0.1:8000/health && echo "READY"
   ```

### Running `TP=4` on PCIe ×16-Modded CMP 170HX (or NVLink)
If your cards have the **×16 capacitor mod** (or NVLink), you can use the exact same `model.fitq` checkpoint, `_fitq_C.abi3.so` 8-row `kT3` kernel, and `VLLM_FITQ_HYBRID_BF16=1` dense-trunk optimization in **`TP=4`**:
- Change `--pipeline-parallel-size 4 --tensor-parallel-size 1` to `--pipeline-parallel-size 1 --tensor-parallel-size 4`.
- Remove the `VLLM_PP_*` environment variables and `pp_hop_fast.py` / `dsv41_*_pp4.py` mounts.
- Keep `FITQ_EXT_SO` (`_fitq_C.abi3.so`), `fitq_quant_packed.py` (`VLLM_FITQ_HYBRID_BF16=1`), and `VLLM_DEEPSEEK_V41_MHC_SIDE_STREAM=1` (safe under `TP=4`).

---

## Credits & Upstream Recognition

Huge thanks to the upstream authors whose work this repo builds directly on:

- **Original Base Models**: [deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) & [deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) (MIT)
- **`1214` FITQ 3.0bpw Quantization & Original 4× CMP 170HX `TP=4` Recipe**: [AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw](https://huggingface.co/AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw) & [adrienbrault/deepseek-v4.1-flash-4x-cmp170hx](https://github.com/adrienbrault/deepseek-v4.1-flash-4x-cmp170hx)
- **`1017` FITQ 3.05bpw Quantization**: [mountains11/DeepSeek-V4.1-Flash-1017-FITQ-3.05bpw](https://huggingface.co/mountains11/DeepSeek-V4.1-Flash-1017-FITQ-3.05bpw)
- **FITQ 1.0 Quantizer & vLLM CMP 170HX Engine (`morrowmake/vllm-cmp170hx:fitq`)**: [Morrowmake/fitq](https://github.com/Morrowmake/fitq) & [Morrowmake/vllm-cmp170hx](https://github.com/Morrowmake/vllm-cmp170hx)
- **This Recipe & Patches**: MIT License (see `LICENSE`)
