"""Single-shot kernel launcher for ncu. Args: shape_name M cfg stages reps.
Preps inputs (host/pack outside the profiled loop is impossible here, but ncu
--kernel-name isolates the fused kernel), then launches the fused kernel `reps`
times so ncu can grab it with --launch-count."""
import os
os.environ["TORCH_CUDA_ARCH_LIST"] = "12.1a"
import sys
HERE = "/home/luofan/plaquant/kernels/mixed_gemm_sm120"
sys.path.insert(0, HERE)
import torch
import mixed_gemm as mg
import b1_fused as b1

name = sys.argv[1]; M = int(sys.argv[2]); cfg = int(sys.argv[3])
stages = int(sys.argv[4]); reps = int(sys.argv[5]) if len(sys.argv) > 5 else 3
SHAPES = {**mg.SHAPES_1B, **mg.SHAPES_3B}
N, K_low, K_high = SHAPES[name]
b1.get_ext()
p, oracle = mg.prep_mixed(M, N, K_low, K_high, seed=1)
# warmup + correctness (not profiled; ncu profiles by --launch-count on the target kernel)
D = b1.b1_single(p, M, N, K_low, K_high, stages=stages, cfg=cfg).float()
print("cosine", b1.cosine(D, oracle), flush=True)
torch.cuda.synchronize()
for _ in range(reps):
    b1.b1_single(p, M, N, K_low, K_high, stages=stages, cfg=cfg)
torch.cuda.synchronize()
