"""Track B GB10 perf baseline (CLEAN GPU only). Measures co-design fused (auto
dispatch, cfg=0) vs FP16 cuBLAS vs pure NVFP4/MXFP8 bounds across GB10 shapes x M.
Writes runs/perf_baseline.csv. Latency = median-of-50 (mg._time_ms_median)."""
import os
os.environ["TORCH_CUDA_ARCH_LIST"] = "12.1a"
import sys, csv, time
HERE = "/home/luofan/plaquant/kernels/mixed_gemm_sm120"
sys.path.insert(0, HERE)
import torch
import mixed_gemm as mg
import b1_fused as b1

b1.get_ext()
dev = "cuda"
SHAPES = {**mg.SHAPES_1B, **mg.SHAPES_3B}
M_LIST = [1, 16, 256, 2048, 4096]
tmode = mg._time_ms_median if hasattr(mg, "_time_ms_median") else mg._time_ms

rows = [("shape", "M", "N", "Ktot", "cd_ms", "fp16_ms", "cd_over_fp16",
         "fp4_ms", "fp8_ms", "band_pct", "cosine")]
print("%-14s %5s %6s %6s | %9s %9s %7s | %8s %8s %6s | %s" %
      ("shape","M","N","Ktot","cd_ms","fp16_ms","cd/fp16","fp4_ms","fp8_ms","band%","cos"), flush=True)
for name, (N, K_low, K_high) in SHAPES.items():
    K_total = K_low + K_high
    for M in M_LIST:
        p, oracle = mg.prep_mixed(M, N, K_low, K_high, seed=1)
        D = b1.b1_single(p, M, N, K_low, K_high, stages=0, cfg=0).float()
        cos = b1.cosine(D, oracle)
        cd = tmode(lambda: b1.b1_single(p, M, N, K_low, K_high, stages=0, cfg=0))
        Xf = torch.randn(M, K_total, device=dev, dtype=torch.float16)
        Wf = torch.randn(N, K_total, device=dev, dtype=torch.float16)
        fp16 = tmode(lambda: torch.matmul(Xf, Wf.t()))
        p4, _ = mg.prep_pure_fp4(M, N, K_total, seed=1)
        fp4 = tmode(lambda: mg.pure_fp4_fullK(p4, M, N, K_total))
        p8, _ = mg.prep_pure_fp8(M, N, K_total, seed=1)
        fp8 = tmode(lambda: mg.pure_fp8_fullK(p8, M, N, K_total))
        band = mg.band_position(cd, fp4, fp8)
        rows.append((name, M, N, K_total, f"{cd:.5f}", f"{fp16:.5f}",
                     f"{cd/fp16:.3f}", f"{fp4:.5f}", f"{fp8:.5f}",
                     f"{band:.1f}", f"{cos:.6f}"))
        print("%-14s %5d %6d %6d | %9.5f %9.5f %7.3f | %8.5f %8.5f %6.1f | %.6f" %
              (name, M, N, K_total, cd, fp16, cd/fp16, fp4, fp8, band, cos), flush=True)
with open(os.path.join(HERE, "gb10_kda/runs/perf_baseline.csv"), "w", newline="") as f:
    csv.writer(f).writerows(rows)
print("PERF_BASELINE_DONE", flush=True)
