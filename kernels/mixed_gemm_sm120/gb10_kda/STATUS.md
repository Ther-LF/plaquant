# Track B (GB10 / sm_121 KDA) — STATUS

Updated: 2026-11-10. Workspace: kernels/mixed_gemm_sm120/gb10_kda/.

## KDA setup: COMPLETE
- NVlabs/kda at /home/luofan/kda; submodules initialized:
  skills/KernelWiki (76d27b5), skills/ncu-report-skill (d188794).
- Linked into ~/.claude/skills/ (KernelWiki, ncu-report-skill).
- Methodology absorbed: profile->diagnose->plan; one run = one profile/<run>/ dir;
  --set full + source counters; parse with ncu_report python; 6 analysis dims;
  diagnosis playbook. KernelWiki queried for decode/register-pressure/low-SM-util.

## Round 0 — baseline (DONE, GPU-shared, correctness only)
- Oracle b1_fused compiles for sm_121a (cached .so, TORCH_CUDA_ARCH_LIST=12.1a, c++20).
- Correctness: cosine = 1.000000 on ALL shapes x M x (cfg x stages). PASS.
  (run_baseline_validate.py; log logs/baseline_validate.log)

## GB10 device facts (drive all tuning)
- 48 SMs (RTX PRO 6000 had 188 -> 3.9x fewer). 1536 threads/SM (not 2048).
- 100 KB smem/SM, 65536 regs/SM, 3003 MHz max SM clock, 130.7 GB unified mem.
- IMPLICATION: config_dispatch + b1_fused auto-dispatch (cfg=0) heuristics were
  grid-searched on 188 SMs -> mistuned for 48 SMs. Decode (small M, small grid)
  underfills 48 SMs; prefill tiles cause wave-quantization/tail. CLC unavailable
  (SM100-only). Persistent-kernel / tile-scheduling + tile re-selection are levers.

## ncu on GB10
- ncu 2025.3.1.0 present. RmProfilingAdminOnly=1 -> counters need root. Passwordless
  sudo works. run_ncu.sh runs ncu under sudo -n env HOME/PATH (root python finds venv
  + cached sm_121 .so), then chowns reports back. list-sets OK.

## Round 1 — GB10 config grid-search (QUEUED, auto-fires on clean GPU)
- run_cfg_grid.py: per (shape,M in {1,16,256,2048,4096}) sweep cfg{1,2,3,4,5,6,7,10}
  x stages{1,2,3}; cosine-gate(>=0.999) then median-time; report GB10-best vs
  auto(cfg0, Pro6000-tuned) vs FP16 cuBLAS -> runs/cfg_grid.csv + dispatch recommendation.
- Poller wait_and_run.sh (memory-gated <40GB) launched detached; log logs/cfg_grid.log.
- BLOCKED: another team sglang actively computing (96 pct util, 61 GB). Yielding per
  discipline. Will auto-run when sglang frees.

## Next (after round 1)
- Pick worst-vs-FP16 prefill cell + a decode cell; run_ncu.sh -> profile/r1_*/ ;
  diagnose (tail/occupancy/stalls/TC util) with ncu-report-skill playbook; write
  profile/r1_*/REPORT.md; propose top-EV change (tile/stage or new decode cfg).
- Promote GB10 dispatch into b1_fused_ext auto-dispatch (config-only, mainloop untouched).

## Files
- run_baseline_validate.py, run_cfg_grid.py, run_perf_baseline.py, ncu_oneshot.py,
  run_ncu.sh, wait_and_run.sh, docs/draft.md, logs/, runs/, profile/.
