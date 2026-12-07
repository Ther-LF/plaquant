# Track B — KDA plan draft: sm_121 (GB10) dual-format fused GEMM

> Workspace: `kernels/mixed_gemm_sm120/gb10_kda/`. Driven by the NVlabs KDA flow
> (KernelWiki + ncu-report-skill). Oracle = `../b1_fused.py` co-design kernel.

## Task contract

- **Task**: single-launch dual-format fused GEMM for sm_121 (GB10 Grace-Blackwell).
  Low-precision segment NVFP4 (E2M1, block-16 scale) + high-precision segment MXFP8
  (E4M3, block-32 scale), sharing ONE FP32 accumulator, no intermediate DRAM round-trip.
- **Inputs/shapes**: LLM projection GEMMs, (N, K_low, K_high), high_fraction=0.125:
  - 1B: q/o (2048,1792,256), k/v (512,1792,256), gate/up (8192,1792,256), down (2048,7168,1024)
  - 3B: q (3072,2688,384), down (3072,7168,1024)
  - M (tokens): decode {1,16}, prefill {256,2048,4096}.
- **Correctness**: cosine >= 0.999 vs the b1_fused oracle (dequant-reference). Hard gate
  every candidate BEFORE timing. Current oracle itself: cosine 1.000000 on GB10.
- **Perf target**: latency monotonically improving across rounds; co-design <= FP16 cuBLAS
  (torch.matmul half) on BOTH decode (small M) and prefill (large M). Secondary: band
  position between pure-NVFP4 (fast bound) and pure-MXFP8 (slow bound).
- **Build**: TORCH_CUDA_ARCH_LIST=12.1a, -std=c++20, CUTLASS 4.4.2, CUDA 13.0, torch 2.14.
- **Validation cmd**: `python gb10_kda/run_baseline_validate.py` (cosine gate).
- **Eval cmd**: `python gb10_kda/run_perf_baseline.py` (latency vs FP16 + bounds, clean GPU).
- **Promotion**: keep a candidate only if cosine>=0.999 AND median latency improves on the
  targeted (shape,M) cells without regressing others; record parent + ncu evidence.

## Baseline (round 0)

- Oracle b1_fused compiles for sm_121a, cosine=1.000000 all shapes/M/cfg on GB10 (48 SM).
- Device: GB10, 48 SMs, 100 KB smem/SM, 65536 regs/SM, 1536 threads/SM, 3003 MHz, 131 GB UMA.
- **Key risk**: the production config-dispatch (`config_dispatch.hpp`) + per-shape winners
  were grid-searched on RTX PRO 6000 (SM120, **188 SMs**). GB10 has **3.9x fewer SMs** and a
  1536 (not 2048) thread/SM cap -> persistent-wave / tile-count / occupancy assumptions are
  almost certainly mistuned. First-order win = re-derive the dispatch for 48 SMs.

## Risks / unknowns

- ncu counter permissions on GB10 (need `ncu --version` + a counter-access probe; may need
  sudo / `-cap-add` for PM sampling). B.1 pre-flight.
- Single shared GPU: perf + ncu need a CLEAN window (flock -x). sglang (another team) often
  holds 60 GB. Yield; do generate/compile/analyze meanwhile.
- SM121 != B200: mma.sync, NO tcgen05/TMEM/2-SM. ncu metric names mostly generic; check
  `ncu-report-skill/reference/08-b200-metric-names.md` for the few that differ.
- cooperative kernel needs Tile-M>=128; 256-wide tiles overflow MXFP8 smem (101376 B cap).
  ClusterShape fixed 1x1x1 (no SM120 multicast).

## Candidate directions (ranked by expected value x risk)

1. **Re-tune co-design config dispatch for 48 SMs** (tile TN/TM, NV/MX stage split,
   cooperative vs pingpong) via a GB10 grid search, ncu-validated. Highest EV, low risk
   (config-only, mainloop untouched, reuses protected headers).
2. **Decode small-M path (M=1,16)**: 128-tall tiles waste rows; few CTAs underfill 48 SMs.
   Investigate 128x64 / split-K / GEMV-style dispatch. From KernelWiki: sglang PR-10101
   (small-M NVFP4), cutlass PR-3176 / flashinfer PR-3152 (Small-Tile-N block-scaled SM12x).
2b. Register spilling under dual-phase pressure (KernelWiki: sglang PR-8127) — check regs
    via `-Xptxas -v` and ncu `launch__registers_per_thread`.
3. **Pipeline / cp.async staging** for prefill if ncu shows memory/issue stalls.

## First concrete steps

1. ncu pre-flight: `ncu --version`, counter-access probe on a tiny kernel (clean window).
2. Perf baseline (clean window): co-design(auto) vs FP16 cuBLAS vs pure bounds, all cells
   -> `runs/perf_baseline.csv`. Identifies which cells already beat FP16 and which lose.
3. Round-1 ncu on the worst-vs-FP16 prefill cell (likely down_proj M=2048) AND a decode cell
   (q_proj M=16): --set full + source counters -> `profile/r1_*/REPORT.md`.
4. Diagnose with the playbook; pick the top-EV config change; re-measure; promote or reject.
