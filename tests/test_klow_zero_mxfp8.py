from __future__ import annotations

import pytest
import torch
from promix.quantize.weight_pack import PackedWeight


def test_mixed_linear_allows_klow_zero_and_disables_gather_pack():
    from promix.quantize.mixed_linear import MixedQuantLinear

    N, K = 128, 512
    pk = PackedWeight(
        N=N, K=K, K_low=0, K_high=K,
        W_lo_packed=torch.empty((N, 0), dtype=torch.uint8),
        physSFB_lo=torch.empty((0,), dtype=torch.uint8),
        W_hi_bytes=torch.zeros((N, K), dtype=torch.uint8),
        physSFB_hi=torch.zeros((16,), dtype=torch.uint8),
        W_deq=None, bias=None, g_w=1.0,
    )
    mql = MixedQuantLinear(pk, nv=None, mx=None, cd=object(), qpf=object(), qpfm=object(), out_dtype=torch.float16)
    assert mql.is_pure_mxfp8 is True
    assert mql.is_pure_nvfp4 is False
    assert mql.can_gather_pack() is False
    assert mql.can_had_pack() is False
    assert mql.gemv_route(1) is False


def test_plugin_register_weights_allows_klow_zero():
    pytest.importorskip("vllm")
    from promix.vllm_integ.plugin import PromixLinearMethod

    class FakeCfg:
        k_high_map = {"layers.0.self_attn.o_proj": 4096}
        reordered_prefixes = set()
        hadamard_down_proj = False
        fold_had_scale = True
        weight_two_level = True
        out_dtype = "float16"

    m = PromixLinearMethod.__new__(PromixLinearMethod)
    m.cfg = FakeCfg()
    m.key = "layers.0.self_attn.o_proj"
    m.kind = "o_proj"
    m.k_high = 4096
    m.reordered = False
    layer = torch.nn.Module()
    m.create_weights(
        layer,
        input_size_per_partition=4096,
        output_partition_sizes=[4096],
        input_size=4096,
        output_size=4096,
        params_dtype=torch.float16,
        weight_loader=lambda *a, **kw: None,
    )
    assert not hasattr(layer, "weight_lo_packed")
    assert not hasattr(layer, "weight_lo_scale")
    assert hasattr(layer, "weight_hi_bytes") and layer.weight_hi_bytes.shape == (4096, 4096)
    assert hasattr(layer, "weight_hi_scale") and layer.weight_hi_scale.shape == (4096, 128)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="SM120/SM121 GPU test")
def test_mixed_linear_klow_zero_gpu_cosine_and_m64():
    from promix.vllm_integ.kernels import load_kernels
    from promix.quantize.weight_pack import pack_weight_mixed
    from promix.quantize.mixed_linear import MixedQuantLinear
    from promix.quantize import quant_utils as qu

    cd, qpf = load_kernels()
    torch.manual_seed(0)
    N, K = 512, 1024
    W = torch.randn(N, K, device="cuda", dtype=torch.float16) * 0.05
    pk = pack_weight_mixed(W, K_low=0, K_high=K, nv=None, mx=None, cd=cd)
    mql = MixedQuantLinear(pk, nv=None, mx=None, cd=cd, qpf=qpf, out_dtype=torch.float16)
    assert not mql.can_gather_pack()
    for M in (64, 128, 256):
        x = torch.randn(M, K, device="cuda", dtype=torch.float16) * 0.5
        y_real = mql(x).float()
        y_ref = qu.fake_quantize_mxfp8(x.float()) @ qu.fake_quantize_mxfp8(W.float()).T
        cos = torch.nn.functional.cosine_similarity(
            y_real.flatten(), y_ref.flatten(), dim=0
        ).item()
        assert cos >= 0.9995, f"M={M}: cos={cos}"
