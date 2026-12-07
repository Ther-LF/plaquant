"""Track B round-1 (CLEAN GPU): GB10 config grid-search over the hand-rolled
b1_fused cfg menu. For each (shape,M) try every valid (cfg,stages); cosine-gate
then median-time. Report GB10-best vs current auto(cfg=0, Pro6000-tuned) vs FP16.
Writes runs/cfg_grid.csv + prints a GB10 dispatch recommendation."""
import os
os.environ["TORCH_CUDA_ARCH_LIST"] = "12.1a"
import sys, csv
HERE = "/home/luofan/plaquant/kernels/mixed_gemm_sm120"
sys.path.insert(0, HERE)
import torch
import mixed_gemm as mg
import b1_fused as b1

b1.get_ext()
tmode = mg._time_ms_median if hasattr(mg, "_time_ms_median") else mg._time_ms
SHAPES = {**mg.SHAPES_1B, **mg.SHAPES_3B}
M_LIST = [1, 16, 256, 2048, 4096]
CFGS = [1, 2, 3, 4, 5, 6, 7, 10]
STAGES = [1, 2, 3]
INF = float("inf")

rows = [("shape","M","N","Klow","Khigh","cfg","stages","cosine","ms")]
best = {}
auto = {}
fp16 = {}
for name,(N,K_low,K_high) in SHAPES.items():
    for M in M_LIST:
        p, oracle = mg.prep_mixed(M, N, K_low, K_high, seed=1)
        try:
            Da = b1.b1_single(p,M,N,K_low,K_high,stages=0,cfg=0).float()
            ca = b1.cosine(Da, oracle)
            la = tmode(lambda: b1.b1_single(p,M,N,K_low,K_high,stages=0,cfg=0))
            auto[(name,M)] = (la, ca)
        except Exception as e:
            auto[(name,M)] = (INF, 0.0)
        Xf = torch.randn(M,K_low+K_high,device="cuda",dtype=torch.float16)
        Wf = torch.randn(N,K_low+K_high,device="cuda",dtype=torch.float16)
        fp16[(name,M)] = tmode(lambda: torch.matmul(Xf, Wf.t()))
        for cfg in CFGS:
            for st in STAGES:
                try:
                    D = b1.b1_single(p,M,N,K_low,K_high,stages=st,cfg=cfg).float()
                    cos = b1.cosine(D, oracle)
                    if cos < 0.999:
                        rows.append((name,M,N,K_low,K_high,cfg,st,"%.6f"%cos,"BADCOS"))
                        continue
                    ms = tmode(lambda: b1.b1_single(p,M,N,K_low,K_high,stages=st,cfg=cfg))
                    rows.append((name,M,N,K_low,K_high,cfg,st,"%.6f"%cos,"%.5f"%ms))
                    if (name,M) not in best or ms < best[(name,M)][0]:
                        best[(name,M)] = (ms,cfg,st,cos)
                except Exception as e:
                    rows.append((name,M,N,K_low,K_high,cfg,st,"ERR",str(e)[:40]))
        la,ca = auto[(name,M)]
        bm,bc,bs,bcos = best.get((name,M),(INF,-1,-1,0))
        f16 = fp16[(name,M)]
        speedup = (la/bm) if bm>0 and bm!=INF else 0.0
        bf = (bm/f16) if f16>0 and bm!=INF else 0.0
        print("%-14s M=%5d | auto(cfg0)=%8.5f | GB10best cfg%d st%d=%8.5f (%.2fx auto) | fp16=%8.5f best/fp16=%.2f" %
              (name,M,la,bc,bs,bm,speedup,f16,bf), flush=True)
with open(os.path.join(HERE,"gb10_kda/runs/cfg_grid.csv"),"w",newline="") as f:
    csv.writer(f).writerows(rows)
print("", flush=True)
print("=== GB10 recommended dispatch (shape,M -> cfg,stages) ===", flush=True)
for k in sorted(best):
    bm,bc,bs,bcos = best[k]
    print("  %-14s M=%5d -> cfg%d stages%d  %.5f ms" % (k[0],k[1],bc,bs,bm), flush=True)
print("CFG_GRID_DONE", flush=True)
