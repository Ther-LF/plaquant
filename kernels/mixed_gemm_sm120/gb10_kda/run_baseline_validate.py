"""Track B GB10 baseline: build b1_fused oracle for sm_121 (12.1a), validate
correctness (cosine>=0.999). Correctness only -- safe to run on a shared GPU.
Perf/ncu are done separately in a clean-GPU window.
"""
import os
os.environ["TORCH_CUDA_ARCH_LIST"] = "12.1a"
import sys, time
sys.path.insert(0, "/home/luofan/plaquant/kernels/mixed_gemm_sm120")
import torch

t0 = time.time()
import b1_fused as b1
print("[build] compiling b1_fused_ext for sm_121 (TORCH_CUDA_ARCH_LIST=%s)..." % os.environ["TORCH_CUDA_ARCH_LIST"], flush=True)
b1.get_ext()
print("[build] done in %.1fs" % (time.time() - t0), flush=True)
print("[dev]", torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0), flush=True)

ok1 = b1.validate_step1()
ok2 = b1.validate_fused(stages=0)
ok3 = b1.validate_all_cfgs()
print("BASELINE_VALIDATE_RESULT:", "ALL_PASS" if (ok1 and ok2 and ok3) else "SOME_FAILED", flush=True)
