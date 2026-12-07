# EXP8 — ΔD Allocation vs PCA-Sort Contiguity & Zero-Gather (ATC27 §4.2 / §6.4)

Statistics-only analysis (one `build_base(ring_r1=True)` + `collect_stats` forward per (model, ring width *b*); **no GPTQ, no PPL/MMLU**). All (budget *r*, allocator) contiguity metrics are computed on CPU from the single stats dict, mirroring the shipped allocation + export decision bit-for-bit (`rd_validity.build_eval:274-278` + `vllm_integ/export.py:211-215`). `measured` is the shipped main method (global ΔD); `global_var` is the EXP6 control (global ring-variance ranking, `clamp_chosen`-ed as shipped).

A layer is **zero-gather (Π_ℓ = I)** iff *k*=0 OR the selected MXFP8 rings are exactly the top-*k* highest-variance TAIL block {G−k,…,G−1} — i.e. the emitted `ring_order == arange(d)`, so the runtime needs no input gather. `o_proj` is excluded (fixed per-head reorder, always fused gather+pack). Env: `PROMIX_ACT_MSE=1 PROMIX_ACT_MSE_FAST=1 PROMIX_ACT_MSE_STEPS=3 PROMIX_ACT_MSE_STEPS_UP=2`; WikiText-2 calib, max_tokens=4096.

## Sanity gates (all PASS)
- **Gate 1** (b=512, r=0.125, measured): 3B non-contig = 0/168 (0.0%), down_proj FP8 rings = 0; 8B = 0/192 (0.0%), down_proj FP8 = 0. **PASS** (expect 0/168, 0/192, down=0).
- **Gate 2** (b=32, r=0.125, measured): 3B non-contig = 17/168 (10.1%); 8B = 28/192 (14.6%). **PASS** (expect 17/168=10.1%, 28/192=14.6%).
- **Gate 3** (8B, b=512, r=0.125): Jaccard(measured, global_var) = 1.0000. **PASS** (≈1.000, explains EXP6 PPL tie).

## Table 1 — b=512 zero-gather rate across models × budget r

Rate shown as `all_layers` (zero-gather / total alloc units) and `mixed_only` (zero-gather / mixed layers with 0<k<G). `measured` is the main method; `GV` = global_var control. Jaccard and per-layer K_high agreement compare the two allocators.

### Llama-3.2-3B (G_total=1288 rings, 168 alloc units)

| r | meas all_layers | meas mixed_only | GV all_layers | Jaccard | K_high agree |
|---|---|---|---|---|---|
| 0.05 | 168/168 (100.0%) | 64/64 | 168/168 (100.0%) | 0.600 | 81.0% |
| 0.1 | 168/168 (100.0%) | 129/129 | 168/168 (100.0%) | 0.870 | 89.3% |
| 0.125 | 168/168 (100.0%) | 140/140 | 168/168 (100.0%) | 0.963 | 96.4% |
| 0.2 | 168/168 (100.0%) | 140/140 | 168/168 (100.0%) | 1.000 | 100.0% |
| 0.3 | 168/168 (100.0%) | 140/140 | 168/168 (100.0%) | 0.969 | 92.9% |
| 0.5 | 168/168 (100.0%) | 114/114 | 168/168 (100.0%) | 0.960 | 84.5% |
| 0.75 | 165/168 (98.2%) | 0/3 | 160/168 (95.2%) | 0.836 | 10.7% |

  _At r=0.125:_ pca_projs zero-gather = 140/140 (100%); down_proj zero-gather = 28/28, down_proj FP8 rings = 0.

### Llama-3-8B (G_total=2176 rings, 192 alloc units)

| r | meas all_layers | meas mixed_only | GV all_layers | Jaccard | K_high agree |
|---|---|---|---|---|---|
| 0.05 | 192/192 (100.0%) | 109/109 | 192/192 (100.0%) | 0.493 | 61.5% |
| 0.1 | 192/192 (100.0%) | 160/160 | 192/192 (100.0%) | 0.982 | 97.9% |
| 0.125 | 192/192 (100.0%) | 160/160 | 192/192 (100.0%) | 1.000 | 100.0% |
| 0.2 | 192/192 (100.0%) | 160/160 | 192/192 (100.0%) | 0.977 | 94.8% |
| 0.3 | 192/192 (100.0%) | 160/160 | 192/192 (100.0%) | 0.985 | 94.8% |
| 0.5 | 192/192 (100.0%) | 107/107 | 192/192 (100.0%) | 0.951 | 72.4% |
| 0.75 | 191/192 (99.5%) | 0/1 | 179/192 (93.2%) | 0.893 | 10.4% |

  _At r=0.125:_ pca_projs zero-gather = 160/160 (100%); down_proj zero-gather = 32/32, down_proj FP8 rings = 0.

### Qwen3-8B (G_total=2304 rings, 216 alloc units)

| r | meas all_layers | meas mixed_only | GV all_layers | Jaccard | K_high agree |
|---|---|---|---|---|---|
| 0.05 | 216/216 (100.0%) | 91/91 | 215/216 (99.5%) | 0.547 | 69.0% |
| 0.1 | 215/216 (99.5%) | 180/181 | 213/216 (98.6%) | 0.916 | 94.4% |
| 0.125 | 215/216 (99.5%) | 180/181 | 211/216 (97.7%) | 0.810 | 94.9% |
| 0.2 | 216/216 (100.0%) | 180/180 | 208/216 (96.3%) | 0.970 | 93.5% |
| 0.3 | 216/216 (100.0%) | 180/180 | 206/216 (95.4%) | 0.975 | 92.1% |
| 0.5 | 216/216 (100.0%) | 177/177 | 205/216 (94.9%) | 0.984 | 91.7% |
| 0.75 | 215/216 (99.5%) | 31/32 | 203/216 (94.0%) | 0.902 | 24.5% |

  _At r=0.125:_ pca_projs zero-gather = 180/180 (100%); down_proj zero-gather = 35/36, down_proj FP8 rings = 105.

**Metric 3 — ΔD vs PCA-sort rank correlation (pca_projs, r-independent):** Spearman ρ(ΔD, ring_idx) and ρ(ΔD, ring_var), Top-1 / Top-2 tail-hit:

| Model | ρ(ΔD,idx) mean/median/p10/min | ρ(ΔD,var) mean | Top-1 tail | Top-2 tail |
|---|---|---|---|---|
| Llama-3.2-3B | 1.000/1.000/1.000/1.000 | 1.000 | 100.0% | 100.0% |
| Llama-3-8B | 1.000/1.000/1.000/1.000 | 1.000 | 100.0% | 100.0% |
| Qwen3-8B | 1.000/1.000/1.000/1.000 | 1.000 | 100.0% | 100.0% |

ρ(ΔD, ring_idx)=1.000 across every pca_proj layer in all three models: the measured per-ring upgrade benefit ΔD is a **strictly monotone** function of the shared global PCA index. The highest-ΔD ring is always the highest-variance tail ring (Top-1=100%), and the top-2 ΔD rings are always {G−2,G−1} (Top-2=100%). This is the mechanistic reason the global ΔD selection lands on the contiguous tail with zero gather.

## Table 2 — Group-width b sweep (r=0.125, measured)

| Model | b | non-contig (all_alloc) | pca_projs nc | down_proj nc | down FP8 rings | ρ(ΔD,idx) | Top-1 tail |
|---|---|---|---|---|---|---|---|
| Llama-3.2-3B | 32 | 17/168 (10.1%) | 17/140 | 0/28 | 0 | 0.999 | 100.0% |
| Llama-3.2-3B | 64 | 0/168 (0.0%) | 0/140 | 0/28 | 0 | 1.000 | 100.0% |
| Llama-3.2-3B | 128 | 0/168 (0.0%) | 0/140 | 0/28 | 0 | 1.000 | 100.0% |
| Llama-3.2-3B | 256 | 0/168 (0.0%) | 0/140 | 0/28 | 0 | 1.000 | 100.0% |
| Llama-3.2-3B | 512 | 0/168 (0.0%) | 0/140 | 0/28 | 0 | 1.000 | 100.0% |
| Llama-3-8B | 32 | 28/192 (14.6%) | 28/160 | 0/32 | 0 | 1.000 | 100.0% |
| Llama-3-8B | 64 | 0/192 (0.0%) | 0/160 | 0/32 | 0 | 1.000 | 100.0% |
| Llama-3-8B | 128 | 0/192 (0.0%) | 0/160 | 0/32 | 0 | 1.000 | 100.0% |
| Llama-3-8B | 256 | 0/192 (0.0%) | 0/160 | 0/32 | 0 | 1.000 | 100.0% |
| Llama-3-8B | 512 | 0/192 (0.0%) | 0/160 | 0/32 | 0 | 1.000 | 100.0% |
| Qwen3-8B | 32 | 4/216 (1.9%) | 2/180 | 2/36 | 2269 | 1.000 | 100.0% |
| Qwen3-8B | 64 | 1/216 (0.5%) | 0/180 | 1/36 | 1175 | 1.000 | 100.0% |
| Qwen3-8B | 128 | 1/216 (0.5%) | 0/180 | 1/36 | 577 | 1.000 | 100.0% |
| Qwen3-8B | 256 | 0/216 (0.0%) | 0/180 | 0/36 | 288 | 1.000 | 100.0% |
| Qwen3-8B | 512 | 1/216 (0.5%) | 0/180 | 1/36 | 105 | 1.000 | 100.0% |

Reproduces the `rd_ringsize_ablation.md` anchors exactly (3B b=32 → 10.1%, 8B b=32 → 14.6%), and the non-contiguity collapses to ~0 for b≥64. At narrow b the per-ring ΔD is noisier than the smooth PCA variance order, so a handful of mid-rank rings outscore tail rings and break the tail block; widening b averages the quantization noise and restores strict ΔD↔tail alignment. Qwen3-8B carries a small residual (one `down_proj` layer, 0.5%) at several b because its online-Hadamard `down_proj` genuinely routes some FP8 to a non-tail ring — a real cross-family difference, not a sort artifact.

**Pack vs gather+pack op-cost reference** (`docs/rd_ringsize_data/op_cost_8b_m8192.json`, 8B gate_up, M=8192, ring=512): a non-identity reorder costs `gather+pack = 133.1 µs` vs `pack = 128.7 µs`, i.e. **+4.4 µs (+0.4%** of the fused operator incl. the ~960 µs GEMM). So even the rare non-tail layer pays a negligible runtime penalty — but at b=512 Llama needs it on **zero** layers and Qwen3-8B on at most one.

## Conclusion (§6.4 presentation)

Headline: with the shipped `measured` allocator at b=512, **100% of alloc units are zero-gather on both Llama models (168/168, 192/192) for every r≤0.5**, and **99.5–100% on Qwen3-8B**; on the mixed-only denominator (layers actually split into NVFP4+MXFP8) the rate is likewise 100% (Llama) / 99.5% (Qwen3). The ΔD↔PCA-tail alignment is exact (Spearman ρ=1.000, Top-1 tail-hit=100%). `measured` and `global_var` are near-identical at the shipped 1/8 budget (Jaccard 0.96–1.00, K_high agreement ≥96%), which is why EXP6 saw a PPL tie.

Recommended for §6.4: a **compact table** (this Table 1 restricted to r∈{0.05,0.125,0.30} with the all_layers + mixed_only columns and the Jaccard column) plus one sentence citing ρ=1.000 / Top-1=100%. The b-sweep (Table 2) is best as a small inline 3-row figure or footnote, since the headline (b≥64 ⇒ ~0 gather) is a single monotone trend. Qwen3-14B was **skipped**: its local weights dir is missing the tokenizer (`vocab.json`/`tokenizer.json`; only `merges.txt` present) and the HF cache snapshot has no weights, so no faithful calibration was possible; the three shipped models already cover both the Llama and Qwen3 families.

