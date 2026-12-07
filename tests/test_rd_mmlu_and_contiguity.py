from __future__ import annotations

import torch
from promix.scripts.rd_contiguity_analysis import (
    analyze_allocation_contiguity,
    jaccard_overlap,
)


def test_contiguity_analyzer_dual_denominators_and_spearman():
    stats = {
        "model.layers.0.self_attn.q_proj": {
            "deltaD": torch.tensor([1.0, 2.0, 3.0, 4.0]),
            "ring_var": torch.tensor([1.0, 2.0, 3.0, 4.0]),
            "nr": 4,
            "d": 2048,
        },
        "model.layers.0.self_attn.k_proj": {
            "deltaD": torch.tensor([1.0, 5.0, 2.0, 3.0]),
            "ring_var": torch.tensor([1.0, 2.0, 3.0, 4.0]),
            "nr": 4,
            "d": 2048,
        },
        "model.layers.0.mlp.down_proj": {
            "deltaD": torch.tensor([0.1] * 8),
            "ring_var": torch.tensor([0.1] * 8),
            "nr": 8,
            "d": 4096,
        },
    }
    chosen = {
        "model.layers.0.self_attn.q_proj": {3},  # contiguous tail -> zero_gather=True
        "model.layers.0.self_attn.k_proj": {1},  # non-tail -> zero_gather=False
        "model.layers.0.mlp.down_proj": set(),   # 0 FP8 -> zero_gather=True, not mixed
    }
    res = analyze_allocation_contiguity(stats, chosen)
    assert res["pca_projs"]["all_layers"]["zero_gather_rate"] == 0.5
    assert res["pca_projs"]["mixed_only"]["zero_gather_rate"] == 0.5
    assert res["down_proj"]["all_layers"]["zero_gather_rate"] == 1.0
    assert res["down_proj"]["mixed_only"]["total"] == 0
    assert res["rank_alignment"]["spearman_deltaD_idx_mean"] > 0.5
    assert res["rank_alignment"]["top1_tail_hit_rate"] == 0.5


def test_jaccard_overlap_exact_and_partial():
    a = {"l0.q": {2, 3}, "l0.k": {3}}
    b = {"l0.q": {2, 3}, "l0.k": {3}}
    assert jaccard_overlap(a, b) == 1.0
    c = {"l0.q": {3}, "l0.k": {2}}
    # inter = {(l0.q, 3)} (1), union = {(l0.q,2),(l0.q,3),(l0.k,3),(l0.k,2)} (4) -> 0.25
    assert abs(jaccard_overlap(a, c) - 0.25) < 1e-9
