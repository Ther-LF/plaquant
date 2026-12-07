"""Shared torch-native FP4/MXFP8 `_scaled_mm_v2` helpers (pure torch, no kernel deps).

These are the EXACT functions used by `promix/eval/gemm_h2h_torchfp4.py` (motivation
§3.3 Fig5 / docs/rd_buildup_data/h2h_naive.json), extracted verbatim so the ATC27
Table-5 Row-1 naive two-launch baseline in `MixedQuantLinear._forward_naive_two_launch`
uses the SAME GEMM implementation (`torch._scaled_mm_v2`, NVFP4 BlockWise1x16 +
MXFP8 BlockWise1x32, SWIZZLE_32_4_4 scale layout, explicit lo+hi add).

Dependency-free on purpose (only torch): the vLLM forward path imports this without
pulling in `nvfp4_gemm` / `load_kernels`, and `gemm_h2h_torchfp4.py` imports the same
functions from here so Fig5 and Table5 are byte-for-byte the same GEMM code.
"""
import torch
from torch._C import _ScalingType as ST, _SwizzleType as SW

DEV = "cuda"

E2M1_VALS = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=DEV)
E2M1_MIDS = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], device=DEV)
E2M1_LUT16 = torch.cat([E2M1_VALS, -E2M1_VALS])  # code 0..15 -> value


def ceil_div(a, b):
    return (a + b - 1) // b


def to_blocked(m):
    """cuBLASLt SWIZZLE_32_4_4 block-scale layout (pytorch test-suite recipe)."""
    rows, cols = m.shape
    nrb, ncb = ceil_div(rows, 128), ceil_div(cols, 4)
    pr, pc = nrb * 128, ncb * 4
    if (rows, cols) != (pr, pc):
        p = torch.zeros(pr, pc, dtype=m.dtype, device=m.device)
        p[:rows, :cols] = m
        m = p
    blocks = m.view(nrb, 128, ncb, 4).permute(0, 2, 1, 3)
    return blocks.reshape(-1, 4, 32, 4).transpose(1, 2).reshape(-1, 32, 16).flatten()


def quant_nvfp4_ref(x):
    """Reference NVFP4 quantizer: per-1x16-block e4m3 scale + e2m1 codes.
    Returns packed bytes (R, C/2) uint8, scales fp32 (R, C/16) (post-e4m3-rounding),
    and the dequantized fp32 tensor."""
    R, C = x.shape
    xb = x.view(R, C // 16, 16)
    amax = xb.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
    scale = (amax / 6.0).to(torch.float8_e4m3fn).float()
    v = xb / scale
    sign = v.sign()
    idx = torch.bucketize(v.abs().clamp(max=6.0), E2M1_MIDS)
    q = E2M1_VALS[idx] * sign
    codes = idx.to(torch.uint8) + (sign < 0).to(torch.uint8) * 8
    codes = codes.view(R, C)
    packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).contiguous()
    deq = (q * scale).view(R, C)
    return packed, scale.view(R, C // 16), deq


def native_fp4_mm(Afp4, Bfp4_t, sA, sB):
    return torch._scaled_mm_v2(
        Afp4, Bfp4_t,
        [sA], [ST.BlockWise1x16], [SW.SWIZZLE_32_4_4],
        [sB], [ST.BlockWise1x16], [SW.SWIZZLE_32_4_4],
        None, torch.bfloat16)


def native_mxfp8_mm(A8, B8_t, sA, sB):
    return torch._scaled_mm_v2(
        A8, B8_t,
        [sA], [ST.BlockWise1x32], [SW.SWIZZLE_32_4_4],
        [sB], [ST.BlockWise1x32], [SW.SWIZZLE_32_4_4],
        None, torch.bfloat16)


def quant_nvfp4_actmse(x):
    """act-MSE NVFP4 quantizer — returns (packed bytes (R, C/2) uint8, sf (R, C/16)
    uint8 E4M3). Uses the SAME per-block act-MSE scale search as the fused qpf
    producer (quant_utils.act_block_scale_nvfp4_blocks + weight_pack.quantize_nvfp4_spec),
    so the activation codes+scale are VALUE-IDENTICAL to the fused Row-5 path.

    This is the quantizer the ATC27 Table-5 Row-1 naive baseline uses (so Row-1
    and Row-5 are the same model, isolating only the two-launch-vs-fused GEMM).
    Fig5 (gemm_h2h_torchfp4.py) keeps the plain-RTN quant_nvfp4_ref above — the
    quantizer values do not affect its latency measurement. Lazily imports the
    (pure-torch) quant_utils / weight_pack so this module stays import-light for
    callers that only need the RTN path."""
    from promix.quantize.quant_utils import act_block_scale_nvfp4_blocks
    from promix.quantize.weight_pack import quantize_nvfp4_spec
    R, C = x.shape
    xf = x.float()
    scale = act_block_scale_nvfp4_blocks(xf.view(R, C // 16, 16)).reshape(R, C // 16)
    codes, sf, _ = quantize_nvfp4_spec(xf, frozen_scale=scale)
    packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).contiguous()
    return packed, sf

