from __future__ import annotations

import inspect
import torch
from promix.quantize.ring_rotation import build_uniform_ring_R2
from promix.quantize.rotation import rotate_ov_proj, fuse_basis_to_model
from promix.quantize.kv_quant import setup_k_quant


def test_build_uniform_ring_R2_orthogonality_and_shapes():
    for hd in (64, 128):
        R2 = build_uniform_ring_R2(hd, head_block=32)
        assert R2.shape == (hd, hd)
        assert torch.allclose(R2 @ R2.T, torch.eye(hd, dtype=R2.dtype), atol=1e-12)
        for i in range(0, hd, 32):
            for j in range(0, hd, 32):
                if i != j:
                    assert torch.equal(
                        R2[i : i + 32, j : j + 32],
                        torch.zeros(32, 32, dtype=R2.dtype),
                    )


def test_gqa_ov_rotation_invariance_qwen32b_non_square():
    # Scaled Qwen3-32B geometry: hidden=64, H=4, KV=2, hd=32 -> o_in=128 != hidden=64
    torch.manual_seed(0)
    H, KV, hd, d = 4, 2, 32, 64
    v_proj = torch.nn.Linear(d, KV * hd, bias=False)
    o_proj = torch.nn.Linear(H * hd, d, bias=False)
    x = torch.randn(2, 5, d)

    V = v_proj(x).view(2, 5, KV, hd).repeat_interleave(H // KV, dim=2)
    attn = torch.softmax(torch.randn(2, H, 5, 5), dim=-1)
    y_ref = o_proj(torch.einsum("bhij,bjhd->bihd", attn, V).reshape(2, 5, H * hd))

    R2 = build_uniform_ring_R2(hd, head_block=16)
    U_v = torch.stack(
        [torch.linalg.qr(torch.randn(hd, hd, dtype=torch.float64))[0] for _ in range(KV)]
    )
    U_eff = torch.matmul(U_v, R2)

    class DummyAttn:
        pass

    class DummyLayer:
        pass

    layer = DummyLayer()
    layer.self_attn = DummyAttn()
    layer.self_attn.v_proj = v_proj
    layer.self_attn.o_proj = o_proj

    rotate_ov_proj(layer, H, hd, U_eff, per_head=True)

    V_rot = v_proj(x).view(2, 5, KV, hd).repeat_interleave(H // KV, dim=2)
    y_rot = o_proj(torch.einsum("bhij,bjhd->bihd", attn, V_rot).reshape(2, 5, H * hd))
    assert (y_ref - y_rot).abs().max().item() < 1e-4


def test_fuse_basis_and_k_quant_accept_ring_r2_signature():
    assert "ring_r2" in inspect.signature(fuse_basis_to_model).parameters
    assert "head_block" in inspect.signature(fuse_basis_to_model).parameters
    assert "ring_r2" in inspect.signature(setup_k_quant).parameters
    assert "head_block" in inspect.signature(setup_k_quant).parameters
