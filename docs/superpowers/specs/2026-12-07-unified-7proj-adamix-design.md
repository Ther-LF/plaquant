# Unified 7-Projection AdaMix Design & ATC 2027 Re-Run Master Spec

- **Date:** 2026-12-07
- **Status:** Ready for User Approval (builder-reviewed 2026-12-07)
- **Target Venue:** ACM SIGOPS ATC 2027 (double-blind, 12-page limit excl. references)
- **Platforms:** NVIDIA RTX PRO 6000 Blackwell (SM120, CUDA 13, vLLM 0.32) & NVIDIA DGX Spark GB10 (SM121, 48 SMs, 128 GB unified memory, vLLM 0.33)

---

## 1. Intent and Why

Previously, AdaMix's global $\Delta D$ allocator covered only 6 of the 7 Transformer linear projection types (`q_proj, k_proj, v_proj, gate_proj, up_proj, down_proj`), while leaving `o_proj` outside the pool at a hardcoded per-head ratio (`1/8` = 16 of 128 channels per head) because `o_proj` still used ResQ's split-coupled per-head rotation $R_2 = \operatorname{blkdiag}(R_{2,1}^{112\times 112}, R_{2,2}^{16\times 16})$. This created three real methodological and experimental defects:

1. **Methodological inconsistency:** Leaving `o_proj` as a fixed `1/8` exception breaks the claim that AdaMix unifies split-independent rotation and global error-driven allocation across the entire Transformer.
2. **Budget drift at sweep endpoints:** Holding `o_proj` at `12.5%` prevented `r = 0.0` from reaching pure NVFP4 (`4.50 bits`) and prevented `r = 1.0` from reaching pure MXFP8 (`8.25 bits`), capping `r = 1.0` at `~7.90 bits` and causing an artificial `~1.2 pp` MMLU gap below `FP8 W8A8` on Llama-3-8B.
3. **Asymmetric high-budget clamping & rounding mismatches:** `rd_mmlu.py` applied `clamp_chosen` (forcing $\ge 1$ NVFP4 ring per Linear) to `global_var` and `var_uniform` but not to `measured`, leaking 7%–10% FP8 budget at high $r$ and complicating fair ablation comparisons.

This design eliminates all three defects cleanly:
- **Method:** Replace $R_2$ with a split-independent block-diagonal Hadamard rotation ($b_h = 32$) inside every attention head, rank `o_proj`'s per-head 32-channel blocks freely by measured $\Delta D$, pack every 16 ranked blocks into `b = 512` macro-groups, and place **all 7/7 linear projection types** into the exact same global `b = 512` $\Delta D$ pool.
- **Runtime:** Enable clean single-phase pure-MXFP8 dispatch (`K_low == 0`) via the **already-existing `cd.single_mxfp8_gemm_prepacked`** (CUTLASS) + `qpf.quant_pack_float_fp8` so `clamp_chosen` is completely retired and `r ∈ [0, 1]` spans exact `[4.50, 8.25]` parameter-weighted average linear bits end to end, with **zero CUDA kernel modifications** to the existing SM120/SM121 fused dual-phase GEMM or `quant_pack_float_mixed_gather`.
- **Experiments:** Define a unified, clean re-run plan covering both **RTX PRO 6000 (SM120)** and **DGX Spark GB10 (SM121)** behind a fast (~20 min) Gate-0 WikiText validation spike, while explicitly preserving all unchanged baselines and diagnostics to avoid wasted GPU time.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
- **G1 (100% Unified Method):** All 7 linear projections (`q, k, v, o, gate, up, down`) use split-independent block-diagonal Hadamard rotations and compete in one global `b = 512` $\Delta D$ allocation pool under budget $r \in [0, 1]$.
- **G2 (Zero Inter-Head Sacrifice on `o_proj`):** Sensitive attention heads inside a layer can receive more MXFP8 blocks than quiet heads (even within the same GQA group).
- **G3 (Exact Hardware Alignment & Zero Kernel Regression):** Every layer's `K_high` and `K_low` remain multiples of `512` (hence `% 128 == 0`, zero half-k-tile GEMM penalty), `o_proj` `gather+pack` improves warp coalescing (`32`-element contiguous loads vs. legacy `16`-element cross-head loads), and KV4 (`32`-element per-head high segment) aligns cleanly with $R_2$.
- **G4 (Exact Budget & Pure Single-Copy Serving):** `r = 0.0` realizes exact `4.50 bits`, `r = 1.0` realizes exact `8.25 bits` (no `clamp_chosen`), and all vLLM serving experiments run pure single-copy W4A4 (`PROMIX_DECODE_GEMV=0`) on both PRO 6000 and Spark GB10.

### Non-Goals (Explicitly Reused — Do NOT Re-Run)
- **NG1:** Do NOT re-run competitor baselines (`BF16`, `FP8 W8A8`, `NVFP4`, `GPTQ-W4A16`, `AWQ-W4A16`, `QuaRot`, `SpinQuant`, `Atom`, `ResQ`, `CoQuant`, `ARCQuant`, `MicroMix`, `SharQ`) on Llama-3 or Qwen3-8B/14B (only add the single missing `FP8 W8A8` anchor on `Qwen3-32B`).
- **NG2:** Do NOT re-run Motivation §3.1–§3.3 diagnostics (Figures 3–5) or EXP3 MicroMix diagnosis.
- **NG3:** Do NOT re-run shape-based 36-point operator microbenchmarks (EXP7 Part A) — those sweep pure `(M, N, K, K_high)` kernel latency independent of `o_proj` allocation.
- **NG4:** Do NOT modify SM120/SM121 fused GEMM or `quant_pack_float_mixed_gather` CUDA kernels.

### Anti-Goals (Failure Modes to Strictly Prevent)
- **AG1:** Never run `--limit` MMLU on `Llama-3.2-1B-Instruct`, `Llama-3.2-3B`, `Llama-3-8B`, or `Qwen3-8B/14B/32B` (all must assert real `n_samples_total == 14042`, including matching Qwen3 `BF16/FP8/NVFP4` vLLM anchors at full `14,042`). Only `Llama-3-70B` uses `lim25` (`n = 1425`) to match all committed 70B competitor baselines.
- **AG2:** Never re-enable `PROMIX_DECODE_GEMV=1` (W4A16/Marlin double-copy weight duplication) in any serving or Table 5 experiment.
- **AG3:** Never compare allocators in EXP6 at mismatched realized **parameter-weighted** average linear bits or with asymmetric clamping.
- **AG4:** Never compare GB10 serving points across machine reboots without logging `boot_id` and verifying the same-boot anchor gate.

---

## 3. Hard Constraints (Verified Across All 7 Models)

| Model | Layers $L$ | Hidden $d$ | Heads $H$ | KV Heads | $d_{\mathrm{head}}$ | `o_proj` $K_{\mathrm{in}} = H \cdot d_{\mathrm{head}}$ | $K_{\mathrm{in}} \bmod 512$ | FFN $d_{\mathrm{ff}}$ | $d_{\mathrm{ff}} \bmod 512$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Llama-3.2-1B-Instruct | 16 | 2048 | 32 | 8 | 64 | 2048 (`4×512`) | 0 | 8192 (`16×512`) | 0 |
| Llama-3.2-3B | 28 | 3072 | 24 | 8 | 128 | 3072 (`6×512`) | 0 | 8192 (`16×512`) | 0 |
| Llama-3-8B | 32 | 4096 | 32 | 8 | 128 | 4096 (`8×512`) | 0 | 14336 (`28×512`) | 0 |
| Llama-3-70B | 80 | 8192 | 64 | 8 | 128 | 8192 (`16×512`) | 0 | 28672 (`56×512`) | 0 |
| Qwen3-8B | 36 | 4096 | 32 | 8 | 128 | 4096 (`8×512`) | 0 | 12288 (`24×512`) | 0 |
| Qwen3-14B | 40 | 5120 | 40 | 8 | 128 | 5120 (`10×512`) | 0 | 17408 (`34×512`) | 0 |
| Qwen3-32B | 64 | 5120 | 64 | 8 | 128 | 8192 (`16×512`) | 0 | 25600 (`50×512`) | 0 |

Key invariants verified in the existing codebase:
1. **Per-head attention invariance (including GQA):** `rotate_ov_proj` (`promix/quantize/rotation.py:111-164`) applies $U_{V,\ell,g} R_2 \in \mathbb{R}^{d_{\mathrm{head}} \times d_{\mathrm{head}}}$ to KV head $g$ of `v_proj` and its inverse to all query heads $h$ sharing KV head $g$ on `o_proj`. Because $R_2$ is fixed and orthogonal across all heads, `(V_g U_{V,g} R_2)(R_2^T U_{V,g}^T W_{O,h}^T) = V_g W_{O,h}^T` holds identically even when query heads inside the same GQA group receive different MXFP8 masks on `o_proj`.
2. **KV4 compatibility:** `llama-3-8b-mxfp8-nvfp4-kv4.yaml:26-29` already rounds the per-head KV4 high-precision tail up to 32 elements (`kv_fp_high: "up"`). Setting $b_h = 32$ makes $R_2 = \operatorname{blkdiag}(H_{32}, \dots, H_{32})$ strictly aligned with KV4's 32-channel tail (fixing a prior boundary crossing under legacy `112|16` $R_2$).
3. **Zero CUDA kernel edits:** `quant_pack_float_mixed_gather` (`kernels/mixed_gemm_sm120/quant_pack_fused_ext.cu:254-280`) already accepts any contiguous `int32[K]` `gidx` for any `K_low % 16 == 0, K_high % 32 == 0`. With $b_h = 32$, each MXFP8 warp (32 threads) loads 32 contiguous FP16 elements (64 B, single coalesced transaction) from one head instead of crossing two heads as under legacy 16-channel gathering.
4. **Merged vLLM projections (`qkv_proj` and `gate_up_proj`):** `export.py:219-225` asserts that merged siblings (`q/k/v` and `gate/up`) share identical `K_high` and `column_order`. `o_proj` and `down_proj` are standalone projections with no siblings.

---

## 4. Approaches Considered

| Approach | Rotation $R_2$ | `o_proj` Global Pool Unit | Alignment (`% 128`) | Inter-Head Freedom | Verdict |
|---|---|---|---|---|---|
| **1. Per-Head Sub-Block + Intra-Layer Ranked `512`-Macro-Group (Picked)** | $\operatorname{blkdiag}(H_{32}, \dots, H_{32})$ per head | Measure $\Delta D$ on each `32`-ch head block; sort descending inside `o_proj`; pack every `16` consecutive blocks into a `512`-ch macro-group entering the global pool | **100% (`% 512 == 0`)** | **Full** (noisy heads get more blocks, quiet heads get 0) | **Selected**: unifies all 7 projections into one homogeneous `b = 512` pool, zero inter-head sacrifice, zero GEMM penalty, zero CUDA edits, better warp coalescing. |
| 2. Unpacked Per-Head `32`-ch Direct Entry | $\operatorname{blkdiag}(H_{32}, \dots, H_{32})$ per head | Each `32`-ch head block enters global $\Delta D/\Delta C$ pool individually | Only `% 32 == 0` (hits `+2.7%` half-k-tile penalty unless padded) | Full | Rejected: mixes 16×-disparate unit sizes (`32` vs `512`) in global pool and loses `128`-alignment by construction. |
| 3. Cross-Head Synced Vertical Slice | $\operatorname{blkdiag}(H_{16}, \dots, H_{16})$ per head | Group rank-slot $s$ (`16` ch) across all $H$ heads into `H × 16` slice | `% 128 == 0` | None (all heads in layer forced equal) | Rejected: forces quiet heads to pay FP8 budget whenever a noisy head needs higher precision; slice width varies by model (`384/512/640/1024`). |

---

## 5. Detailed Design — Part I: Unified 7-Projection Codebase Changes

### 5.1 Split-Independent Per-Head Rotation $R_2$
- Add `build_uniform_ring_R2(head_dim: int, head_block: int = 32, dtype=torch.float64)` in `promix/quantize/ring_rotation.py`:
  - Returns `torch.block_diag(*([sylvester_hadamard(head_block, dtype)] * (head_dim // head_block)))` of shape `(head_dim, head_dim)`.
  - For `head_dim = 128, head_block = 32`: 4 identical normalized $H_{32}$ blocks (`2` blocks for `1B`'s `head_dim = 64`).
- In `promix/quantize/rotation.py` (`fuse_basis_to_model`):
  - When `ring_r2=True` (new opt-in flag, enabled for the unified 7-proj path; legacy `ring_r2=False` preserved for regression/diagnostics), override `R2 = build_uniform_ring_R2(head_dim, head_block=head_block)` instead of loading split-coupled `R2_1 / R2_2` from `R_dict`.
  - **Disable legacy `o_proj_pca: "full_global"` on the unified path** (force `per_head=True` for `o_proj` so $U_{V,\ell,g} R_2$ cancels offline across attention with zero online rotation).
  - Skip legacy `rearrange_columns(model, high_fraction=0.125, ...)` when `ring_r2=True`, because `o_proj`'s column permutation is now determined by global $\Delta D$ allocation, not a hardcoded `1/8` tail!
- In `promix/quantize/kv_quant.py` (`setup_k_quant`):
  - When `ring_r2=True`, construct the exact same `R2 = build_uniform_ring_R2(head_dim, head_block=head_block)` for `k_rotation = U_key_pos @ R2`, so post-RoPE K and V rotations stay bit-consistent with `v_proj` / `o_proj`.

### 5.2 Unified 7-Projection Global $\Delta D$ Allocation (`rd_validity.py` / `adaptive.py`)
1. **Expand `ALLOC` to all 7 projections:**
   `ALLOC_7PROJ = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")`.
2. **Per-layer statistics collection (`collect_stats`):**
   - For `q/k/v/gate/up/down`: measure per-`b`-channel (`b = 512`) `deltaD` and `ring_var`, producing `G = d // 512` candidate groups (identical to today).
   - For `o_proj` (`K_in = H * d_head`):
     - Measure per-sub-block (`b_h = 32`) `sub_deltaD` (and `sub_var` for the `global_var` ablation!) of length `M = K_in // 32`.
     - Sort the `M` sub-blocks **descending** by `sub_deltaD` (or `sub_var` when running `global_var`/`var_uniform`!) → permutation `sub_order` of length `M`.
     - Group consecutive `b // b_h = 16` sorted sub-blocks into `G = K_in // 512` macro-groups:
       - Macro-group `g`'s score = mean `sub_deltaD` over its 16 sub-blocks (equivalently total MSE drop / 512 channels, exact same scale as every other projection!).
       - Record `macro_subblocks[g]` = the 16 `(head_idx, slot_idx)` 32-channel source ranges belonging to macro-group `g`.
     - *(Note on `b`-sweep: when sweeping smaller `b ∈ {32, 64, 128, 256, 512}`, `o_proj` packs `b // b_h` sub-blocks per macro-group — at `b = 32`, `1` sub-block = `1` macro-group; at `b = 512`, `16` sub-blocks = `1` macro-group.)*
3. **Global ranking & exact budget selection:**
   - All `total_groups = sum(G_ell for all 7 projections across all L layers)` groups enter **one single `allocate_by_budget` call** (homogeneous `b = 512` cost per group!).
   - **Merged-sibling consistency (`q/k/v` and `gate/up`):**
     - `q_proj, k_proj, v_proj` read the exact same input activation `x_attn`, so their `collect_stats` `deltaD` tensors are mathematically identical; likewise `gate_proj, up_proj` read the exact same `x_mlp`.
     - To prevent boundary tie-breaking from splitting `q/k/v` (or `gate/up`) when the global cutoff falls mid-tie, **score/select sibling families atomically** (or promote/demote the sibling tuple together at the single cutoff ring, matching `export.py:219-225` so `q/k/v` always agree bit-for-bit on `K_high` and `column_order`, and likewise `gate/up`). Note: verify the realized `avg_fp8` drift from atomic tie-breaking is $\le 2 / \text{total\_groups} < 0.001$.
   - **Retire `clamp_chosen` completely:** Do NOT clamp any allocator (`measured`, `global_var`, or `var_uniform`)! Every allocator is evaluated at exact, unclamped budgets from `r = 0.0` (`0%` MXFP8) to `r = 1.0` (`100%` MXFP8).
4. **Weight permutation & activation `column_order` construction (`build_eval`):**
   - For `q/k/v/gate/up/down`: unchanged (`ring_order = non_selected + selected`; if `order == arange(d)`, `export.py` drops it → zero runtime gather!).
   - For `o_proj`:
     - All unselected macro-groups' 32-ch sub-blocks come first (sorted by original column index for maximal NVFP4 memory locality!) → `[0 : K_low]`;
     - All selected macro-groups' 32-ch sub-blocks come second (sorted by original column index for maximal MXFP8 memory locality!) → `[K_low : K]`;
     - If `K_high == 0` or `K_high == K`, `order == arange(K)` → `export.py` drops `column_order` completely (**zero runtime gather on pure-NVFP4 or pure-MXFP8 `o_proj` layers!**).
     - Otherwise, `W_O` is permuted offline via `W[:, order]` and `o_proj` uses the existing single-pass fused `quant_pack_float_mixed_gather` kernel at runtime.

### 5.3 Clean Pure-MXFP8 (`K_low == 0`) Serving Dispatch (Retiring `clamp_chosen`)
- In `promix/quantize/weight_pack.py` (`pack_weight_mixed`), `promix/quantize/mixed_linear.py` (`MixedQuantLinear`), and `promix/vllm_integ/{export.py, plugin.py}`:
  - Currently `K_high == 0` (pure NVFP4) dispatches cleanly to `cd.single_nvfp4_gemm_prepacked`, whereas `K_low == 0` (pure MXFP8) raises `ValueError` — even though **`cd.single_mxfp8_gemm_prepacked`** is already compiled and exported in `kernels/mixed_gemm_sm120/codesign_fused_ext.cu:785-810, 845-848`!
  - Enable `K_low == 0` (zero CUDA edits, consistent CUTLASS stack across `r ∈ [0, 1]`):
    - `pack_weight_mixed`: when `K_low == 0`, skip `W_lo` packing (`W_lo_packed = None`, `physSFB_lo = None`), pack `W_hi_bytes` and `physSFB_hi` (swizzled `32_4_4` MXFP8 scales via `cd.prepack_sf_fp8_b`), set `g_w = 1.0`.
    - `export.py` / `plugin.py`: save/load `weight_hi_bytes` + `weight_hi_scale` without requiring `weight_lo_*` when `K_low == 0`.
    - `MixedQuantLinear.forward`: when `K_low == 0`, pack activations via **`qpf.quant_pack_float_fp8`** (note: `qpfm` requires `K_low > 0` without CUDA edits) and call **`cd.single_mxfp8_gemm_prepacked`** (symmetric with `cd.single_nvfp4_gemm_prepacked`, supports epilogue `alpha = g_w`, CUDA-graph safe, zero mid-sweep backend cliff, works identically on SM120 and SM121!).
  - **Bonus:** Also works cleanly at `r = 1.0` in vLLM serving on BOTH PRO 6000 and Spark GB10, giving a true 100%-MXFP8 right endpoint (`8.25 bits`) with zero hacks!

### 5.4 Canonical Allocator Scoring & Realized Bit-Width Accounting (All Scripts & Plots)
- **Allocator scoring (locked):** Keep ranking all `b = 512` groups globally by **mean per-channel $\Delta D$** (`deltaC = None` in `allocate_by_budget`).
- **Canonical X-axis bit-width (locked — parameter/FLOPs-weighted):** Every JSON output must record BOTH `avg_fp8_ch` (channel-weighted) AND **`avg_fp8_param`** (weight-parameter / FLOPs-weighted across all 7 linear projections: $\sum_\ell N_\ell K_{\mathrm{high},\ell} / \sum_\ell N_\ell K_\ell$), and compute the canonical **`avg_linear_bits = 4.50 + 3.75 * avg_fp8_param`**.
  - This matches real VRAM weight storage, Tensor Core GEMM FLOPs, and every competitor baseline's bit accounting 100% apples-to-apples.
  - At endpoints under unified 7-projection allocation with no clamping: `r = 0.0 -> 4.500 bits` exact and `r = 1.0 -> 8.250 bits` exact; intermediate budgets (`0 < r < 1`) are plotted at their exact realized `avg_linear_bits` (parameter-weighted).

---

## 6. Detailed Design — Part II: Unified ATC 2027 Re-Run Master Plan (PRO 6000 + Spark GB10)

### 6.0 Single Unified Quantization Recipe (Locked Across All 7 Models & All Ablations)
Every model (`Llama-3.2-1B-Instruct`, `Llama-3.2-3B`, `Llama-3-8B`, `Llama-3-70B`, `Qwen3-8B`, `Qwen3-14B`, `Qwen3-32B`) and every ablation (`EXP6`, `b`-sweep, serving exports) uses the **exact same quantization recipe** (eliminating any per-model hyperparameter tuning):
- **Rotation & grouping:** `ring_r1=True` (`b = 512`), `ring_r2=True` (`b_h = 32`), unified 7-proj global $\Delta D$ allocator, no `clamp_chosen`.
- **GPTQ & scale search:** `gptq_nsamples = 512`, `percdamp = 0.01`, `PROMIX_WEIGHT_MSE_STEPS = 7`, `PROMIX_ACT_MSE_STEPS = 3`, `PROMIX_ACT_MSE_STEPS_UP = 2`. *(Gate-0 verifies `percdamp = 0.01` on 3B and 8B; if 3B shows sensitivity vs. `0.025`, lock whichever single value is cleaner across both models before Stage 1.)*

### 6.1 Stage 0 — Mandatory Gate-0 Validation Spike (~20–30 min, MUST Pass Before Full Re-Runs)
Before launching any multi-hour MMLU or serving sweep, run a fast WikiText-2 spike on **Llama-3.2-3B** and **Llama-3-8B** using the unified recipe (§6.0):
- Sweep `r ∈ {0.0, 0.05, 0.125, 0.5, 1.0}` for both **KV16** and **KV4** (wiki-only, ~2 min/point on 3B, ~4 min/point on 8B).
- **Optional A/B check inside Gate-0 (if `b_h = 32` lags legacy at `r = 0.125` by > 0.03 PPL):** compare `b_h = 16` vs `b_h = 32` at `r = 0.125` (10 min).
- **Gate-0 Pass Criteria:**
  1. `r = 0.125` (KV16): 3B WikiText-2 $\le 8.24$ (legacy `8.218`) and 8B $\le 6.58$ (legacy `6.562`); KV4 within `+0.08` of KV16 (no regression vs. legacy KV4!).
  2. `r = 1.0` (KV16): 3B WikiText-2 $\le 7.88$ (vs. legacy `7.954`, approaching BF16 `7.81` / FP8 `7.88`!) and 8B $\le 6.21$ (vs. legacy `6.279`, approaching BF16 `6.14` / FP8 `6.19`!).
  3. `r = 0.0` realizes exact `avg_fp8_param = 0.0000` (`4.500 bits`); `r = 1.0` realizes exact `avg_fp8_param = 1.0000` (`8.250 bits`).
  4. Single vLLM export + `gate_t2` sanity test on 3B (`r = 0.125` and `r = 1.0` via `cd.single_mxfp8_gemm_prepacked`) passes `|ΔPPL| <= 0.005` on PRO 6000.

---

### 6.2 Stage 1 — Accuracy Main Results (RQ1: Figure 6 + Table 1)
All Llama-3 competitor baselines (`BF16`, `FP8 W8A8`, `NVFP4`, `GPTQ-W4A16`, `AWQ-W4A16`, `QuaRot`, `SpinQuant`, `Atom`, `ResQ`, `CoQuant`, `ARCQuant`, `MicroMix`, `SharQ`) are **reused unchanged**.

1. **Figure 6 — Llama-3 Family `3 × 4` Grid (`WikiText-2 ↓`, `C4 ↓`, `5-shot MMLU ↑` × 4 Models):**
   - Models: `Llama-3.2-1B-Instruct`, `Llama-3.2-3B`, `Llama-3-8B`, `Llama-3-70B`.
   - Budgets:
     - `1B-Instruct`, `3B`, `8B`: full 11-point sweep `r ∈ {0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0}` (plus `r = 0.125` shipped anchor) × **KV16 & KV4** — **full `14,042` MMLU** (`lm-eval 0.4.5`, `--num_fewshot 5`, no `--limit`, asserting `n_samples_total == 14042`);
     - `70B`: 7-point sweep `r ∈ {0.0, 0.05, 0.1, 0.125, 0.2, 0.5, 1.0}` × **KV16** via 2-GPU `accelerate` (`rd_scale70b_lmeval.py` updated for unified 7-proj, `PROMIX_LOAD_DEVICE=cpu`, max 2 concurrent runs within host RAM) — **`lim25` (`n = 1425`) MMLU** matching all committed 70B competitor baselines (explicitly noted in Figure 6 caption!).
2. **Table 1 — Cross-Family Generalization on Qwen3 (`8B / 14B / 32B`):**
   - AdaMix unified 7-proj budgets: `r ∈ {0.0, 0.1, 0.125, 0.5, 1.0}` (KV16) + `r = 0.1` (KV4) on `Qwen3-8B`, `Qwen3-14B`, `Qwen3-32B` (WikiText-2, C4, and **full `14,042` MMLU** via `baselines/venv` tf 5.17, asserting `n_samples_total == 14042`).
   - **Matched Qwen3 vLLM anchors at full `14,042` MMLU** (fast vLLM backend, ~10–15 min/model): re-eval `BF16`, `FP8 W8A8` (incl. newly created `Qwen3-32B FP8`), and `NVFP4` on `Qwen3-8B / 14B / 32B` at full `14,042` so Table 1 has 100% matched full-MMLU baselines alongside `QuaRot/SharQ/MicroMix/ResQ` collapsed/unsupported status!

---

### 6.3 Stage 2 — Unified Ablations & Sensitivity (§6.4)
1. **EXP6 (Rebuilt Clean — All 7 Projections, Symmetric No-Clamp, Parameter-Weighted Bit Axis):**
   - Models: `Llama-3.2-3B`, `Llama-3-8B` (WikiText-2, KV16, unified recipe §6.0).
   - Allocators: `measured` (global $\Delta D$), `global_var` (global `ring_var`), `var_uniform` (per-layer fixed-fraction `ring_var`) — **all 3 unclamped, all 3 covering all 7 projections**.
   - Budgets: `r ∈ {0.05, 0.10, 0.125, 0.20, 0.30, 0.50, 0.75}` **PLUS exact low-budget matched points** for `measured` & `global_var` matching `var_uniform`'s exact realized parameter-weighted `avg_linear_bits` at `r = 0.05` (no rounding mismatch!).
   - **Presentation:** X-axis = exact realized parameter-weighted `avg_linear_bits` (`4.50 + 3.75 * avg_fp8_param`).
2. **Group-Width `b`-Sweep (`b ∈ {32, 64, 128, 256, 512}`, `r = 0.125`):**
   - Models: `Llama-3.2-3B`, `Llama-3-8B` (WikiText-2, C4, non-monotonic layer rate, operator `pack` / `gather+pack` / `GEMM` latency).
3. **EXP8 — $\Delta D$ Contiguity & Zero-Gather Verification (~10 min, no GPTQ/MMLU):**
   - Models: `Llama-3.2-3B`, `Llama-3-8B`, `Qwen3-8B`, `Qwen3-14B`.
   - Sweep `r ∈ {0.05, 0.10, 0.125, 0.20, 0.30, 0.50, 0.75}` at `b = 512` AND `b ∈ {32, 64, 128, 256, 512}` at `r = 0.125`.
   - Report separately for `pca_projs` (`q/k/v/gate/up`), `o_proj`, and `down_proj`:
     - Zero-gather rate ($\Pi_\ell = I$) under both `all_layers` and `mixed_only` ($0 < k < G_\ell$) denominators;
     - Spearman $\rho(\Delta D, \text{ring\_idx})$ and $\rho(\Delta D, \text{ring\_var})$, plus Top-1/Top-2 tail hit rate on `pca_projs`;
     - `measured` vs. `global_var` Jaccard overlap;
     - `o_proj` inter-head block distribution (confirming noisy heads actually receive more FP8 blocks than quiet heads!).

---

### 6.4 Stage 3 — End-to-End Serving & System Ablation on RTX PRO 6000 (SM120)
All AdaMix serving checkpoints are re-exported from the **unified 7-projection** pipeline, running **pure single-copy W4A4 (`PROMIX_DECODE_GEMV=0`)** on vLLM 0.32 (CUDA graphs ON, FP16 output, `mem-util 0.90`, `max_num_seqs 512`, `co-tenant = 0`, every checkpoint passing `gate_t2 |ΔPPL| <= 0.005`):
1. **Controlled Workloads (`bs ∈ {64, 128, 256}` — dropping `bs < 64` low-batch regime) + ShareGPT Trace:**
   - Models: `Llama-3.2-3B` and `Llama-3-8B` at shipped `r = 0.125`, compared against 5-way baselines (`BF16`, `FP8 W8A8`, `NVFP4`, `GPTQ-W4A16`, `AdaMix`).
   - Record single-copy steady-state weight VRAM (expected `~2.1 / 5.4 GiB` or exact measured single-copy footprint, zero Marlin W4A16 copy!).
2. **Clean 7-Point `r`-Sweep on Llama-3-8B (`bs = 128, 256` + ShareGPT):**
   - `r ∈ {0.0, 0.1, 0.125, 0.2, 0.5, 0.8, 1.0}` — verifies smooth monotonic prefill TTFT and flat decode TPOT all the way to true `r = 1.0` (`8.25 bits`, pure MXFP8 dispatch!).
3. **Real Measured 5-Row Table 5 End-to-End Kernel Ablation (Llama-3-8B, `r = 0.125`, `PROMIX_DECODE_GEMV=0`, `bs = 128 / 256`):**
   - Row 1: Naive two-launch (`torch._scaled_mm_v2` NVFP4 + MXFP8 + explicit add, aligned act-MSE) + unfused quant/gather;
   - Row 2: + Fused dual-phase GEMM (`codesign_fused_ext`);
   - Row 3: + Fused activation quantization & packing (`qpfm`);
   - Row 4: + Fused `gather+pack` (`o_proj`) & epilogue cast-fold (`codesign_fused_bias_ext`);
   - Row 5: + Small-M / split-K tile tuning (`Full AdaMix`).
   - *(Note: EXP7 Part A 36-pt operator microbenchmark on SM120 is already shape-independent and reused; just ensure `r = 0` fix + naive two-launch curve are present.)*

---

### 6.5 Stage 4 — End-to-End Serving & Cross-Generation Deployment on DGX Spark GB10 (SM121)
Re-export and re-benchmark on **DGX Spark GB10 (SM121, vLLM 0.33, `PROMIX_DECODE_GEMV=0`, KDA-4 kernel stack: `fk_smallk` + `castfold` + `qpfm` + `gather_pack`)**, enforcing the **`same-boot` constraint** (`boot_id` recorded per point, `co-tenant = 0`, `gate_t2 |ΔPPL| <= 0.005`):
1. **3B Unified 7-Proj `r`-Sweep (`b64, b128` main — `b128` sweet spot; workloads: Decode `128/1024`, Prefill `1024/128` + `L2048`, QServe `1024/512` `c128/c256`, + ShareGPT):**
   - `r ∈ {0.0, 0.1, 0.125, 0.2, 0.5, 0.8, 1.0}` (with true single-phase MXFP8 at `r = 1.0`!).
2. **Same-Boot 5-Way Peer Comparison on GB10 (Llama-3.2-3B, `r = 0.125`):**
   - `BF16`, `FP8 W8A8`, `NVFP4`, `GPTQ-W4A16`, and **Unified 7-Proj `AdaMix` (`PROMIX_DECODE_GEMV=0`)** run consecutively in one clean boot without rebooting (or verified against the existing `gb10v3` same-boot baseline anchor within `±1.5%` if no reboot occurred; if rebooted, re-run the 4 peer baselines in the same boot session — takes ~35 min on 3B!).
3. **KDA-4 Kernel Dispatch & Tuning Verification on GB10:**
   - Re-verify `fk_smallk` vs `nofk` prefill gain on the unified 7-proj 3B checkpoint (and log profiler evidence of actual kernel dispatch in serving).

---

## 7. What Is Left to the Builder

- Exact CLI flag naming (e.g., `--ring_r2 --head_block 32 --alloc_oproj`) as long as legacy paths remain backward-compatible under default-off flags until Gate-0 passes.
- Exact directory naming under `docs/rd_atc27_unified/` (or versioned subfolders) and GPU scheduling/parallelization across the 8× RTX PRO 6000 GPUs and Spark GB10.
- Exact internal refactoring of `rd_validity.py` / `rd_mmlu.py` / `export.py` to avoid code duplication between `o_proj` and the other 6 projections.
- Unit tests verifying: (a) offline rotation invariance `||Y_fp16 - Y_rot_fp16|| < 1e-4` with `ring_r2=True` on GQA models (3B/8B/Qwen3-8B/Qwen3-32B); (b) KV4 bit-consistency with `ring_r2=True`; (c) exact `avg_fp8 == 0.0` at `r = 0` and `1.0` at `r = 1`; (d) `MixedQuantLinear` `K_low == 0` cosine similarity `>= 0.9999` vs. fake-quant MXFP8.
