# ATC 2027 Unified 7-Projection AdaMix — Aligned Master Experiment Plan

- **Date:** 2026-12-08
- **Status:** Drafted for Final User Sign-Off (aligned item-by-item with `introduction.tex`, `evaluation.tex`, and `2026-12-07-unified-7proj-adamix-design.md`)
- **Codebase Revision:** `feat/rd-alloc` (`cb5ec367`, zero `.cu/.cuh` edits)
- **Platforms:**
  - **RTX PRO 6000 Blackwell (SM120, 8×96 GB, vLLM 0.32)**
  - **DGX Spark GB10 (SM121a, 1×128 GB unified LPDDR, 48 SMs, vLLM 0.33)**

---

## 1. Locked Method & Quantization Recipe (100% Uniform Across All 7 Models & All Ablations)

- **Scope:** All 7/7 Transformer linear projections (`q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`).
- **Rotations:**
  - `R1`: split-independent ring-block Hadamard (`b = 512`, `ring_r1=True`);
  - `R2`: split-independent per-head block-diagonal Hadamard (`b_h = 32`, `ring_r2=True`, `o_proj_global=False`).
- **Global Allocator:**
  - `o_proj` per-head `32`-ch sub-blocks ranked descending by mean per-channel $\Delta D$ and packed `16`-at-a-time into `b = 512` macro-groups entering the exact same global pool as the other 6 projections;
  - Mean per-channel $\Delta D$ ranking, unclamped (no `clamp_chosen`), atomic `q/k/v` and `gate/up` siblings;
  - Pure-MXFP8 (`K_low == 0`) single-phase CUTLASS dispatch (`qpf.quant_pack_float_fp8` → `cd.single_mxfp8_gemm_prepacked`).
- **Canonical X-Axis Bit-Width Accounting:**
  - Parameter/FLOPs-weighted across all 7 linear projections:
    $$\mathrm{avg\_fp8\_param} = \frac{\sum_\ell N_\ell K_{\mathrm{high},\ell}}{\sum_\ell N_\ell K_\ell}, \qquad \mathrm{avg\_linear\_bits} = 4.50 + 3.75 \times \mathrm{avg\_fp8\_param}$$
  - Spans exact `[4.5000, 8.2500]` at `r = 0.0` and `r = 1.0`.
- **Single Quantization Recipe (zero per-model tuning):**
  - `b = 512`, `b_h = 32`, `gptq_nsamples = 512`, `percdamp = 0.01`, `PROMIX_ACT_MSE=1`, `PROMIX_ACT_MSE_FAST=1`, `PROMIX_ACT_MSE_STEPS=3`, `PROMIX_ACT_MSE_STEPS_UP=2`, `PROMIX_WEIGHT_MSE=1`, `PROMIX_WEIGHT_MSE_STEPS=7`, `PROMIX_WEIGHT_2LEVEL=1`.
- **Serving Mode:** Pure single-copy W4A4 (`PROMIX_DECODE_GEMV=0`, `PROMIX_MARLIN=0`, `PROMIX_MARLIN_HI=0`; no W4A16/Marlin duplicate weights).

---

## 2. Paper-Aligned Experiment Matrix & Reuse Policy

### 2.1 Motivation (§3)
- **Reuse:** Existing cross-layer / cross-projection $\Delta D$ and hardware-alignment diagnostics.
- **New Addition (M-New, ~5 min):** Export `o_proj` per-head intra-head $\Delta D$ concentration across the four `32`-ch bands (`0..3`) inside each `128`-dim head (showing why `d_h = 128` is non-uniform and motivates `b_h = 32`).

### 2.2 Main Accuracy (§6.2 — Figure 6 & Table 1)
- **Models (7 total):**
  - Llama-3 family: `Llama-3.2-1B-Instruct`, `Llama-3.2-3B`, `Llama-3-8B`, `Llama-3-70B-Instruct`;
  - Qwen3 family: `Qwen3-8B`, `Qwen3-14B`, `Qwen3-32B`.
- **Evaluation Protocol:**
  - `1B / 3B / 8B / Qwen3-8B / 14B / 32B`: **Full `14,042` 5-shot MMLU** (`assert n_samples_total == 14042`) + 6-task 0-shot + WikiText-2 + C4 via real SM120 kernel (`--real_kernel`), for **both KV16 and KV4** (KV4 runs Wiki + C4 + full `14,042` MMLU across all 6 models);
  - `Llama-3-70B-Instruct`: 2-GPU `accelerate` offload, **`lim25` (`n = 1425`) 5-shot MMLU** + 0-shot + WikiText-2 + C4 for **both KV16 and KV4** (matching all committed 70B competitor baselines).
- **Budget Grid `r` (Two-Tier Priority, Strictly Additive on `avg_linear_bits`):**
  - **Tier 1 (Immediate — Complete First):**
    - All 7 models complete the 7-point core grid `r ∈ {0.0, 0.05, 0.125, 0.25, 0.5, 0.75, 1.0}` (KV16 + KV4, all with MMLU);
    - Small/mid models (`1B, 3B, 8B, Qwen3-8B`) immediately backfill the remaining 7 decimal points `r ∈ {0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 0.9}` (14 points total per curve).
  - **Tier 2 (Full-Parity Backfill — Immediately After Tier 1):**
    - Large models (`Qwen3-14B, Qwen3-32B, Llama-3-70B`) also backfill `r ∈ {0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 0.9}` so all 7/7 models reach identical 14-point density.
- **Competitor Baselines:**
  - **Llama-3 (`1B/3B/8B/70B`):** Reuse all committed competitor baselines (`BF16, FP8 W8A8, NVFP4, GPTQ-W4A16, AWQ-W4A16, QuaRot, SpinQuant, Atom, ResQ, CoQuant, ARCQuant, MicroMix, SharQ`) unchanged; verified against fresh same-harness `1B/3B/8B` BF16 full-`14,042` anchors.
  - **Qwen3 (`8B/14B/32B`):** Re-evaluate **`BF16`, `FP8 W8A8` (including newly created `Qwen3-32B FP8`), and `NVFP4`** at **full `14,042` MMLU + Wiki + C4** via fast vLLM backend so Table 1 has 100% matched `n = 14,042` commercial peers; retain prior collapsed/unsupported records for `QuaRot / ResQ / MicroMix`.

### 2.3 Operator Latency (§6.3 — Figure 7)
- **Reuse:** Existing shape-based 36-point SM120 & SM121 operator microbenchmarks (`(M, N, K, K_high)` latency is independent of `o_proj` allocation; verify `r = 0` and naive two-launch curves are present).

### 2.4 End-to-End vLLM Serving (§6.4 — Figure 8, Table 2, Table 3)
- **RTX PRO 6000 (SM120, vLLM 0.32, pure single-copy `PROMIX_DECODE_GEMV=0`):**
  - Models: `Llama-3.2-3B` & `Llama-3-8B`, high-concurrency batch regime **`bs ∈ {64, 128, 256}`** (low-batch `bs = 16` dropped — no Marlin double-copy);
  - Unified 7-proj 7-pt frontier (`r ∈ {0.0, 0.05, 0.125, 0.25, 0.5, 0.75, 1.0}`), `gate_t0/t2` (`|ΔPPL| <= 0.1`), same-GPU BF16 anchor, ShareGPT 512-prompt (`BF16 / r=0.125 / r=0.25`) — **ALREADY COMPLETE**;
  - Pro6000 peer baselines (`FP8 W8A8, NVFP4, GPTQ-W4A16, AWQ-W4A16` + ShareGPT): **Reuse `docs/vllm_final_data/`** (verified BF16 anchor parity within `0.05%–0.91%` on identical vLLM 0.32 stack).
- **DGX Spark GB10 (SM121a, vLLM 0.33, pure single-copy `PROMIX_DECODE_GEMV=0`, KDA-4 stack):**
  - Model: `Llama-3.2-3B` in a **single continuous boot (`boot_id` logged & verified)**:
    - 5-way peers (`BF16, FP8 W8A8, GPTQ-W4A16, NVFP4`) + 7-pt unified AdaMix frontier + `gate_t0/t2` (`r=0.125, r=1.0`) — **RUNNING NOW**;
    - Append same-boot **ShareGPT** (`BF16 / FP8 / AdaMix r=0.125`, ~10 min) and **KDA-4 `fk_smallk` on/off verification** (~5 min).

### 2.5 Ablations & Overhead (§6.5 — Tables 4–7, EXP4, EXP6, EXP8)
1. **Cumulative Accuracy Ablation (`tab:eval-ablation-acc`, 3B @ `r = 0.125`, ~15 min):** Refresh 8-row build-up (`NVFP4 RTN → +GPTQ → +Ring R1/R2 → +Uniform FP8 → +Global ΔD → +Weight/Act MSE`) under unified 7-proj.
2. **Allocator Comparison (EXP6, 3B & 8B):** `measured (ΔD)` vs `global_var` vs `var_uniform` (all 7 proj, unclamped, parameter-weighted bits, full `14,042` MMLU + Wiki + C4) + verify low-budget exact bit alignment — **3B DONE, 8B RUNNING**.
3. **Ring-Width `b` Sensitivity (EXP4 / `tab:eval-ringsize`, 3B & 8B @ `r = 0.125`):** `b ∈ {32, 64, 128, 256, 512}` — **`64/128/256/512` DONE, add `b = 32` (~10 min)**.
4. **Zero-Gather Contiguity & `o_proj` Per-Head Distribution (EXP8, 6 models):** **ALREADY COMPLETE**.
5. **Cumulative Serving System Ablation (`tab:eval-ablation-perf`, 3B & 8B @ `r = 0.125`):** Rows 2–5 (`fused_r0 → dispatch → splitk → full_sc`) **ALREADY COMPLETE**; add measured **Row 1 naive two-launch** (`PROMIX_NAIVE_TWO_LAUNCH=1`, ~6 min).
6. **`o_proj` Head Sub-Block Ablation (`b_h = 32` vs `b_h = 128`, ~15 min):** `Qwen3-8B` (`r = 0.125, 0.25, 0.5`) + `Llama-3-8B` (`r = 0.75`) Wiki + C4 PPL comparison closing the Motivation → Method → Evaluation loop.
7. **Calibration-Seed Stability & Overhead/Memory (`tab:eval-overhead-mem`, ~10 min):** 3B `r = 0.125` across `seed ∈ {0, 1, 2}`, plus exact single-copy disk/VRAM bytes and offline prep times harvested from Stage 3 checkpoints and logs.

---

## 3. Execution Order & Resource Plan

1. **Let current 8/8 Pro6000 GPUs & Spark GB10 finish cleanly** (zero wasted compute: `Qwen3-14B`, `Qwen3-32B` 2-GPU, `Llama-3-70B` 2-GPU, `EXP6 8B` 3-GPU, `GB10` single-boot serving).
2. **Immediately as EXP6 8B GPUs (4, 6, 7) free up (~1.5 h):**
   - Run all **fast Tier-1 additions** (~2.5 h total across 3 GPUs):
     - All 5 quick ablations (§2.5 items 1, 3 `b=32`, 5 Row 1, 6 `b_h=32 vs 128` + `o_proj` head-band stats, 7 3-seed) (~1 h on 1 GPU);
     - **Qwen3 `BF16 (32B) / FP8 (8B, 14B, 32B) / NVFP4 (8B, 14B, 32B)` full-`14,042` MMLU** (~1.5 h on 1 GPU);
     - **KV4 full-`14,042` MMLU backfill** on `1B` and `Qwen3-8B` (~1.5 h on 1 GPU), and add `--mmlu` to remaining `Qwen3-14B / 32B` KV4 runs + `70B` KV4 `lim25` via `rd_scale70b_lmeval.py`.
3. **Next on freed GPUs — Tier-1 Small/Mid 14-pt Decimal Backfill:**
   - Add `r ∈ {0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 0.9}` (KV16 + KV4, full `14,042` MMLU) for `1B, 3B, 8B, Qwen3-8B`.
4. **GB10 Post-Sweep (same `boot_id`):**
   - Run GB10 ShareGPT (`BF16 / FP8 / AdaMix r=0.125`) + KDA-4 `fk` on/off verification.
5. **Tier-2 Large-Model 14-pt Decimal Backfill:**
   - Backfill `r ∈ {0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 0.9}` (KV16 + KV4) on `Qwen3-14B, Qwen3-32B, Llama-3-70B` so all 7/7 models achieve identical 14-point density.
6. **Final Harvest & Audit:**
   - Pull all JSONs into `docs/rd_atc27_unified7/`, verify exact `[4.50, 8.25]` bits, `n = 14042` (`1425` on 70B), `|ΔPPL| <= 0.1`, single `boot_id` on GB10, and commit.
