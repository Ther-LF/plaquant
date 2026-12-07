from __future__ import annotations

import torch
from promix.quantize.adaptive import (
    build_oproj_macro_groups,
    allocate_by_budget_atomic,
    build_oproj_column_order,
    compute_avg_fp8_stats,
)


def test_oproj_macro_groups_inter_head_freedom_and_alignment():
    # 8B o_proj: K=4096, head_block=32 -> 128 sub-blocks, ring_size=512 -> 8 macro-groups of 16
    sub = torch.zeros(128)
    sub[0:4] = torch.tensor([10.0, 9.0, 8.0, 7.0])
    sub[20:24] = torch.tensor([6.0, 5.0, 4.0, 3.0])
    sub[40:48] = torch.linspace(2.0, 1.3, 8)
    macro_scores, macro_subs = build_oproj_macro_groups(sub, ring_size=512, head_block=32)
    assert macro_scores.shape == (8,)
    assert len(macro_subs) == 8 and all(len(g) == 16 for g in macro_subs)
    assert set(range(0, 4)).issubset(set(macro_subs[0]))
    assert set(range(20, 24)).issubset(set(macro_subs[0]))
    assert torch.all(macro_scores[:-1] >= macro_scores[1:])


def test_atomic_sibling_allocation_never_splits_qkv_or_gateup():
    names = [
        "model.layers.0.self_attn.q_proj",
        "model.layers.0.self_attn.k_proj",
        "model.layers.0.self_attn.v_proj",
        "model.layers.0.self_attn.o_proj",
        "model.layers.0.mlp.gate_proj",
        "model.layers.0.mlp.up_proj",
        "model.layers.0.mlp.down_proj",
    ]
    scores = [
        torch.tensor([1.0, 5.0]), torch.tensor([1.0, 5.0]), torch.tensor([1.0, 5.0]),
        torch.tensor([4.0, 0.5]),
        torch.tensor([3.0, 2.0]), torch.tensor([3.0, 2.0]),
        torch.tensor([0.1, 0.2, 0.3, 0.4]),
    ]
    for r in (0.0, 0.1, 0.25, 0.5, 0.75, 1.0):
        masks = allocate_by_budget_atomic(scores, names, target_mean_fp8=r)
        assert torch.equal(masks[0], masks[1]) and torch.equal(masks[1], masks[2])
        assert torch.equal(masks[4], masks[5])
        if r == 0.0:
            assert all(int(m.sum()) == 0 for m in masks)
        if r == 1.0:
            assert all(bool(m.all()) for m in masks)


def test_oproj_column_order_identity_at_endpoints_and_sorted_within_partitions():
    macro_subs = [list(range(i * 16, (i + 1) * 16)) for i in range(4)]
    macro_subs = list(reversed(macro_subs))
    ord0 = build_oproj_column_order(macro_subs, selected_macros=set(), head_block=32, K=2048)
    assert torch.equal(ord0, torch.arange(2048))
    ord1 = build_oproj_column_order(macro_subs, selected_macros={0, 1, 2, 3}, head_block=32, K=2048)
    assert torch.equal(ord1, torch.arange(2048))
    ord_mid = build_oproj_column_order(macro_subs, selected_macros={0}, head_block=32, K=2048)
    assert ord_mid.shape == (2048,) and len(torch.unique(ord_mid)) == 2048
    assert torch.all(ord_mid[:1535] < ord_mid[1:1536])
    assert torch.all(ord_mid[1536:2047] < ord_mid[1537:2048])


def test_param_weighted_avg_fp8_differs_from_channel_weighted():
    layers_info = [("gate_proj", 14336, 4096, 4096), ("down_proj", 4096, 14336, 0)]
    st = compute_avg_fp8_stats(layers_info)
    assert abs(st["avg_fp8_ch"] - (4096 / 18432)) < 1e-6
    assert abs(st["avg_fp8_param"] - 0.5) < 1e-6
    assert abs(st["avg_linear_bits"] - (4.50 + 3.75 * 0.5)) < 1e-6
