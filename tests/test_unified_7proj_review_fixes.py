from __future__ import annotations

import inspect
import os
import pytest
import torch

from promix.quantize.weight_pack import PackedWeight


def test_klow_zero_gate_common_expected_merged_buffers():
    """Critical #2: gates/common.py expected_merged_buffers must handle K_low == 0."""
    from promix.vllm_integ.gates.common import expected_merged_buffers

    class FakeCD:
        def prepack_sf_fp4_b(self, sf, N, K_low):
            raise AssertionError("prepack_sf_fp4_b must not be called when K_low == 0")

        def prepack_sf_fp8_b(self, sf, N, K_high):
            return sf.flatten().contiguous()

    N, K = 64, 512
    prefix = "model.layers.0.self_attn.o_proj"
    state = {
        prefix + ".weight_hi_bytes": torch.ones((N, K), dtype=torch.uint8),
        prefix + ".weight_hi_scale": torch.full((N, K // 32), 127, dtype=torch.uint8),
        prefix + ".weight_global_scale": torch.tensor([1.0], dtype=torch.float32),
    }
    out = expected_merged_buffers(state, prefix, FakeCD(), device="cpu")
    assert out["N"] == N
    assert out["K_low"] == 0
    assert out["K_high"] == K
    assert out["W_lo_packed"].shape == (N, 0)
    assert out["physSFB_lo"].numel() == 0
    assert out["W_hi_bytes"].shape == (N, K)


def test_klow_zero_gate_t1_build_mql():
    """Critical #2: gate_t1_replay.build_mql must handle K_low == 0."""
    from promix.vllm_integ.gates.gate_t1_replay import build_mql

    class FakeCD:
        def prepack_sf_fp4_b(self, sf, N, K_low):
            raise AssertionError("prepack_sf_fp4_b must not be called when K_low == 0")

        def prepack_sf_fp8_b(self, sf, N, K_high):
            return sf.flatten().contiguous()

    N, K = 64, 512
    m = "model.layers.0.self_attn.o_proj"
    state = {
        m + ".weight_hi_bytes": torch.ones((N, K), dtype=torch.uint8),
        m + ".weight_hi_scale": torch.full((N, K // 32), 127, dtype=torch.uint8),
        m + ".weight_global_scale": torch.tensor([1.0], dtype=torch.float32),
    }
    mql = build_mql(state, [m], FakeCD(), qpf=object(), dev="cpu")
    assert mql.K_low == 0
    assert mql.K_high == K
    assert mql.is_pure_mxfp8


def test_klow_zero_guards_ops_and_attach_marlin():
    """Important #4: handle_can_norm_fuse & attach_marlin must return False when K_low == 0."""
    from promix.quantize.mixed_linear import MixedQuantLinear
    from promix.vllm_integ import ops as promix_ops

    N, K = 128, 512
    pk = PackedWeight(
        N=N, K=K, K_low=0, K_high=K,
        W_lo_packed=torch.empty((N, 0), dtype=torch.uint8),
        physSFB_lo=torch.empty((0,), dtype=torch.uint8),
        W_hi_bytes=torch.zeros((N, K), dtype=torch.uint8),
        physSFB_hi=torch.zeros((16,), dtype=torch.uint8),
        W_deq=None, bias=None, g_w=1.0,
    )
    pk.S_hi_dec = torch.ones((N, K // 32), dtype=torch.float32)

    class FakeDG:
        def decode_gemv_w8a16_hi_add(self, *a, **kw):
            pass

    mql = MixedQuantLinear(
        pk, nv=None, mx=None, cd=object(), qpf=object(), dg=FakeDG(), out_dtype=torch.float16
    )
    h = promix_ops.register_layer(lambda x: x, N, mql=mql, vrq=object())
    assert promix_ops.handle_can_norm_fuse(h) is False
    assert mql.attach_marlin(object()) is False


def test_oproj_jaccard_physical_subblocks_and_head_histogram():
    """Important #3: o_proj Jaccard must intersect physical sub-blocks and emit per-head histogram."""
    from promix.scripts.rd_contiguity_analysis import (
        jaccard_and_khigh,
        oproj_per_head_histogram,
        allocation_bit_stats,
    )

    # 8 heads * head_dim 128 = 1024 ch = 32 sub-blocks of 32 ch = 2 macro rings of 512 ch
    # deltaD selects physical sub-blocks 0..15 (heads 0..3), var selects 16..31 (heads 4..7)
    o_name = "model.layers.0.self_attn.o_proj"
    stats = {
        o_name: {
            "deltaD": torch.tensor([10.0, 1.0]),
            "ring_var": torch.tensor([10.0, 1.0]),
            "sub_deltaD": torch.tensor([10.0] * 16 + [1.0] * 16),
            "sub_var": torch.tensor([1.0] * 16 + [10.0] * 16),
            "macro_subs_deltaD": [list(range(0, 16)), list(range(16, 32))],
            "macro_subs_var": [list(range(16, 32)), list(range(0, 16))],
            "head_block": 32,
            "nr": 2,
            "d": 1024,
            "out_features": 1024,
        }
    }
    # Both allocators select macro index {0}, which refers to DISJOINT physical sub-blocks!
    ch_m = {o_name: {0}}
    ch_g = {o_name: {0}}
    jk = jaccard_and_khigh(ch_m, ch_g, stats)
    assert jk["jaccard"] == 0.0, f"expected 0.0 physical overlap, got {jk['jaccard']}"

    hist = oproj_per_head_histogram(ch_m, stats, head_dim=128, metric="deltaD")
    # Heads 0..3 have 4/4 FP8 sub-blocks; heads 4..7 have 0/4 FP8 sub-blocks
    assert hist["per_layer"][o_name]["head_fp8_blocks"] == [4, 4, 4, 4, 0, 0, 0, 0]
    assert hist["global_histogram"]["4"] == 4
    assert hist["global_histogram"]["0"] == 4

    bstats = allocation_bit_stats(ch_m, stats)
    assert abs(bstats["avg_fp8_param"] - 0.5) < 1e-9
    assert abs(bstats["avg_linear_bits"] - (4.5 + 3.75 * 0.5)) < 1e-9


def test_harvest_curves_meta_bits_parameter_weighted():
    """Important #5: harvest_curves.meta_bits must weight by N*K (parameters), not K."""
    from promix.scripts.densesweep.harvest_curves import meta_bits

    meta = {
        "per_linear": {
            "layers.0.self_attn.q_proj": {"N": 4096, "K": 4096, "K_low": 0, "K_high": 4096},
            "layers.0.self_attn.k_proj": {"N": 1024, "K": 4096, "K_low": 4096, "K_high": 0},
        }
    }
    bits, frac = meta_bits(meta)
    # Parameter-weighted: (4096*4096) / (4096*4096 + 1024*4096) = 0.8
    assert abs(frac - 0.8) < 1e-9, f"expected 0.8 param-weighted frac, got {frac}"
    assert abs(bits - (4.5 + 3.75 * 0.8)) < 1e-9


def test_rd_scale_and_70b_lmeval_unified_7proj_interface():
    """Critical #1: rd_scale.py and rd_scale70b_lmeval.py must support --unified_7proj."""
    from promix.scripts import rd_scale
    sig = inspect.signature(rd_scale.collect_stats_offload)
    assert "alloc_oproj" in sig.parameters
    assert "head_block" in sig.parameters

    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    lmeval_path = os.path.join(repo_root, "promix", "scripts", "rd_scale70b_lmeval.py")
    assert os.path.exists(lmeval_path), "promix/scripts/rd_scale70b_lmeval.py missing"
    with open(lmeval_path) as f:
        src = f.read()
    assert "--unified_7proj" in src
    assert "--head_block" in src
    assert "avg_fp8_param" in src
    assert "avg_linear_bits" in src


def test_rd_mmlu_rejects_unified_7proj_with_uniform_alloc():
    """Re-graded #7: --unified_7proj + --alloc uniform must raise ValueError."""
    from promix.scripts.rd_mmlu import validate_unified_alloc

    with pytest.raises(ValueError):
        validate_unified_alloc(unified_7proj=True, alloc="uniform")
    # Valid combinations do not raise
    validate_unified_alloc(unified_7proj=True, alloc="measured")
    validate_unified_alloc(unified_7proj=True, alloc="global_var")
    validate_unified_alloc(unified_7proj=True, alloc="var_uniform")
    validate_unified_alloc(unified_7proj=False, alloc="uniform")


def test_act_quantizer_and_fake_mixed_linear_klow_zero_and_khigh_zero():
    """Holistic Audit #1: ActQuantizer & FakeMixedLinear must handle K_low==0 (r=1.0) and K_high==0 (r=0.0)."""
    from promix.quantize.quant_utils import (
        ActQuantizer,
        fake_quantize_mxfp8,
        fake_quantize_nvfp4,
    )
    from promix.quantize.full_network import FakeMixedLinear

    torch.manual_seed(0)
    x = torch.randn(4, 16, 512, dtype=torch.float16) * 0.5
    W = torch.randn(64, 512, dtype=torch.float32) * 0.05

    # Pure MXFP8 (K_low == 0, high_bits_length == K)
    q_all_hi = ActQuantizer()
    q_all_hi.configure(bits="nvfp4", high_bits="mxfp8", high_bits_length=512, low_bits_length=0)
    y_hi = q_all_hi(x)
    assert torch.equal(y_hi, fake_quantize_mxfp8(x))

    # Pure NVFP4 (K_high == 0, high_bits_length == 0)
    q_all_lo = ActQuantizer()
    q_all_lo.configure(bits="nvfp4", high_bits="mxfp8", high_bits_length=0, low_bits_length=0)
    y_lo = q_all_lo(x)
    assert torch.equal(y_lo, fake_quantize_nvfp4(x))

    # FakeMixedLinear at both endpoints
    fml_hi = FakeMixedLinear(W, K_low=0)
    fml_lo = FakeMixedLinear(W, K_low=512)
    assert torch.isfinite(fml_hi(x)).all()
    assert torch.isfinite(fml_lo(x)).all()


def test_gptq_and_shared_g_handle_klow_zero_and_khigh_zero():
    """Holistic Audit #2: GPTQ.fasterquant & shared_g must work cleanly at K_low==0 and K_high==0."""
    from promix.quantize.gptq import GPTQ
    from promix.quantize.kv_quant import WeightQuantizer
    from promix.vllm_integ.shared_g import rederive_frozen_scales_shared_g

    torch.manual_seed(1)
    N, K = 32, 64
    x = torch.randn(8, 16, K)
    for k_high in (0, K):
        lin = torch.nn.Linear(K, N, bias=False)
        g = GPTQ(lin, mixed_precision=True, high_bits_length=k_high, low_bits_length=0)
        g.quantizer = WeightQuantizer()
        g.quantizer.configure("nvfp4", perchannel=True, sym=True, mse=True)
        if k_high > 0:
            g.high_quantizer = WeightQuantizer()
            g.high_quantizer.configure("mxfp8", perchannel=True, sym=True, mse=True)
        g.add_batch(x, lin(x))
        g.fasterquant(percdamp=0.01)
        assert torch.isfinite(lin.weight.data).all()

    # shared_g with empty (N, 0) eff_nv (K_low == 0)
    eff_mx = torch.full((N, K // 32), 0.125, dtype=torch.float32)
    nv2, mx2 = rederive_frozen_scales_shared_g(
        torch.empty((N, 0), dtype=torch.float32), eff_mx, g_shared=1.0
    )
    assert nv2 is None
    assert mx2 is not None and mx2.shape == eff_mx.shape

