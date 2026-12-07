# Unified 7-Projection AdaMix Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Unify all 7 Transformer linear projections (`q, k, v, o, gate, up, down`) under split-independent block-diagonal Hadamard rotations (`b = 512`, `b_h = 32` per head on `o_proj`), one global `b = 512` $\Delta D$ allocation pool with zero `clamp_chosen`, parameter-weighted bit accounting, and clean single-phase pure-MXFP8 serving (`cd.single_mxfp8_gemm_prepacked`), then gate and execute the unified ATC 2027 experiments on RTX PRO 6000 (SM120) and DGX Spark GB10 (SM121).

**Architecture:** Replace split-coupled per-head $R_2 = \operatorname{blkdiag}(R_{2,1}^{112}, R_{2,2}^{16})$ with uniform block-diagonal Hadamard $R_2 = \operatorname{blkdiag}(H_{32}, \dots, H_{32})$ across `v_proj`/`o_proj` and KV4 `k_rotation`. In `o_proj`, rank all $K_{\mathrm{in}} / 32$ per-head sub-blocks freely by measured $\Delta D$, pack every `b / 32 = 16` ranked sub-blocks into a `512`-channel macro-group, and allocate all 7 projections in one global pool while keeping merged siblings (`q/k/v`, `gate/up`) atomic. For `K_low == 0` layers, dispatch directly to the already-exported CUTLASS `cd.single_mxfp8_gemm_prepacked` + `qpf.quant_pack_float_fp8` with zero CUDA edits.

**Tech Stack:** Python 3.12, PyTorch, HuggingFace `transformers` (`venv_acl44` tf 4.45 / lm-eval 0.4.5 for Llama; `venv` tf 5.17 / lm-eval 0.4.13 for Qwen3), CUTLASS SM120/SM121 C++ extensions (`codesign_fused_ext`, `quant_pack_float_ext`, `quant_pack_fused_ext`), vLLM 0.32 (PRO 6000) / vLLM 0.33 (Spark GB10), `pytest`.

**Spec:** `docs/superpowers/specs/2026-12-07-unified-7proj-adamix-design.md`

## Global Constraints

- **Zero CUDA kernel edits (NG4):** Do not modify `.cu` or `.cuh` files under `kernels/mixed_gemm_sm120/`. Reuse existing `cd.single_mxfp8_gemm_prepacked`, `qpf.quant_pack_float_fp8`, `codesign_fused_ext`, and `quant_pack_float_mixed_gather`.
- **Backward compatibility:** All new flags (`ring_r2`, `head_block`, `alloc_oproj`, `unified_7proj`) default to `False` on existing functions so legacy scripts stay byte-identical until Gate-0 passes.
- **Single uniform quantization recipe (§6.0):** `b = 512`, `b_h = 32`, `gptq_nsamples = 512`, `percdamp = 0.01`, `PROMIX_WEIGHT_MSE_STEPS = 7`, `PROMIX_ACT_MSE_STEPS = 3`, `PROMIX_ACT_MSE_STEPS_UP = 2` across all 7 models and all ablations (Gate-0 confirms `percdamp = 0.01` vs `0.025` on 3B before locking).
- **Canonical bit-width & scoring (§5.4):** Allocator scores by mean per-channel $\Delta D$ (`deltaC = None`). Every JSON records `avg_fp8_ch`, `avg_fp8_param` ($\sum N_\ell K_{\mathrm{high},\ell} / \sum N_\ell K_\ell$), and `avg_linear_bits = 4.50 + 3.75 * avg_fp8_param`.
- **No clamping & pure single-copy serving (AG2, AG3):** Retire `clamp_chosen` on all unified allocators (`measured`, `global_var`, `var_uniform`). All serving and Table 5 runs enforce `PROMIX_DECODE_GEMV=0`.
- **MMLU protocol (AG1):** `Llama-3.2-1B-Instruct`, `Llama-3.2-3B`, `Llama-3-8B`, and `Qwen3-8B/14B/32B` (plus Qwen3 `BF16/FP8/NVFP4` vLLM anchors) assert `n_samples_total == 14042` (`--limit None`). Only `Llama-3-70B` uses `lim25` (`n = 1425`) to match all committed 70B baselines.
- **GB10 shared-GPU & same-boot etiquette (AG4):** On Spark GB10 (`ssh -p 42762 luofan@111.229.66.102`), always use `wait_and_run.sh` + `/home/luofan/gpu.lock` and log `boot_id` per serving point.

## Review Focus

1. **Qwen3-32B non-square attention width (`H * d_head = 8192 != hidden_size = 5120`) and 1B small head (`head_dim = 64`):** `ring_r2` and `o_proj` macro-grouping must derive `K_in` from `o_proj.weight.shape[1]` and `head_dim` from `config_head_dim(config)`, never `hidden_size` or hardcoded `128`. *(Pinned in Task 1 & Task 2 tests.)*
2. **Global cutoff falling mid-tie on merged vLLM siblings (`q/k/v` or `gate/up`):** Naive flat sorting can assign different `K_high` to `q_proj` vs `k_proj`, crashing `export.py:224`. Sibling families must be selected atomically so `q/k/v` always have identical masks and `gate/up` always have identical masks. *(Pinned in Task 2 test.)*
3. **Legacy `o_proj_pca: "full_global"` YAML key present in Llama-3-8B configs:** `llama-3-8b-mxfp8-nvfp4.yaml:34` sets `o_proj_pca: "full_global"`, which would skip per-head `rotate_ov_proj` if `o_proj_global` exists in the basis `.bin`. `ring_r2=True` must force `use_oproj_global = False` and skip `rearrange_columns`. *(Pinned in Task 1 test.)*
4. **Pure-MXFP8 (`K_low == 0`) with `reordered=False` vs `M % 128 != 0` decode batches (`M = 64`):** `MixedQuantLinear.can_gather_pack()` must return `False` when `K_low == 0`; `qpf.quant_pack_float_fp8` + `cd.single_mxfp8_gemm_prepacked` must produce `cos >= 0.9999` at both `M = 64` and `M = 8192` with zero crashes when `weight_lo_packed` is absent from safetensors. *(Pinned in Task 3 tests.)*
5. **Unclamped `var_uniform` at `r = 0.0` and `r = 1.0` & exact `o_proj` identity order:** At `r = 0.0` (`K_high == 0`) and `r = 1.0` (`K_low == 0`), `o_proj`'s constructed `column_order` must equal `torch.arange(K)` so `export.py` drops it (zero runtime gather). *(Pinned in Task 2 test.)*

---

### Task 1: Split-Independent Per-Head Rotation $R_2$ (`ring_r2`)

**Files:**
- Modify: `promix/quantize/ring_rotation.py:53-98`
- Modify: `promix/quantize/rotation.py:234-332`
- Modify: `promix/quantize/kv_quant.py:333-420`
- Test: `tests/test_unified_7proj_rotation.py`

**Interfaces:**
- Consumes: `sylvester_hadamard(ring_size: int, dtype) -> torch.Tensor` in `promix/quantize/ring_rotation.py`
- Produces:
  - `build_uniform_ring_R2(head_dim: int, head_block: int = 32, dtype=torch.float64) -> torch.Tensor`
  - `fuse_basis_to_model(..., ring_r1=False, ring_size=64, ring_r2=False, head_block=32)`
  - `setup_k_quant(model, config, basis_path, rotation_path, ring_r2=False, head_block=32)`

- [ ] **Step 1: Write failing unit tests in `tests/test_unified_7proj_rotation.py`**

```python
import torch
from promix.quantize.ring_rotation import build_uniform_ring_R2
from promix.quantize.rotation import rotate_ov_proj

def test_build_uniform_ring_R2_orthogonality_and_shapes():
    for hd in (64, 128):
        R2 = build_uniform_ring_R2(hd, head_block=32)
        assert R2.shape == (hd, hd)
        assert torch.allclose(R2 @ R2.T, torch.eye(hd, dtype=R2.dtype), atol=1e-12)
        # Verify block-diagonal: off-block entries are exact 0
        for i in range(0, hd, 32):
            for j in range(0, hd, 32):
                if i != j:
                    assert torch.equal(R2[i:i+32, j:j+32], torch.zeros(32, 32, dtype=R2.dtype))

def test_gqa_ov_rotation_invariance_qwen32b_non_square():
    # Qwen3-32B geometry: hidden=5120, H=64, KV=8, hd=128 -> o_proj in=8192 != hidden=5120
    # Use scaled-down equivalent: hidden=64, H=4, KV=2, hd=32 -> o_in=128 != 64
    torch.manual_seed(0)
    H, KV, hd, d = 4, 2, 32, 64
    v_proj = torch.nn.Linear(d, KV * hd, bias=False)
    o_proj = torch.nn.Linear(H * hd, d, bias=False)
    x = torch.randn(2, 5, d)
    # Unrotated attention output with arbitrary per-head attention weights
    V = v_proj(x).view(2, 5, KV, hd).repeat_interleave(H // KV, dim=2)
    attn = torch.softmax(torch.randn(2, H, 5, 5), dim=-1)
    y_ref = o_proj(torch.einsum("bhij,bjhd->bihd", attn, V).reshape(2, 5, H * hd))
    # Rotate with random per-KV-head orthogonal U_v @ R2 (head_block=16)
    R2 = build_uniform_ring_R2(hd, head_block=16)
    U_v = torch.stack([torch.linalg.qr(torch.randn(hd, hd, dtype=torch.float64))[0] for _ in range(KV)])
    U_eff = torch.matmul(U_v, R2)
    class DummyAttn: pass
    class DummyLayer: pass
    layer = DummyLayer(); layer.self_attn = DummyAttn()
    layer.self_attn.v_proj = v_proj; layer.self_attn.o_proj = o_proj
    rotate_ov_proj(layer, H, hd, U_eff, per_head=True)
    V_rot = v_proj(x).view(2, 5, KV, hd).repeat_interleave(H // KV, dim=2)
    y_rot = o_proj(torch.einsum("bhij,bjhd->bihd", attn, V_rot).reshape(2, 5, H * hd))
    assert (y_ref - y_rot).abs().max().item() < 1e-4

def test_fuse_basis_and_k_quant_accept_ring_r2_signature():
    import inspect
    from promix.quantize.rotation import fuse_basis_to_model
    from promix.quantize.kv_quant import setup_k_quant
    assert "ring_r2" in inspect.signature(fuse_basis_to_model).parameters
    assert "head_block" in inspect.signature(fuse_basis_to_model).parameters
    assert "ring_r2" in inspect.signature(setup_k_quant).parameters
    assert "head_block" in inspect.signature(setup_k_quant).parameters
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest /Users/luofan/plaquant/tests/test_unified_7proj_rotation.py -v`
Expected: FAIL with `ImportError: cannot import name 'build_uniform_ring_R2'`

- [ ] **Step 3: Implement `build_uniform_ring_R2` and wire `ring_r2` into `rotation.py` and `kv_quant.py`**
  - In `promix/quantize/ring_rotation.py`: implement `build_uniform_ring_R2(head_dim: int, head_block: int = 32, dtype=torch.float64) -> torch.Tensor` validating `head_dim % head_block == 0` and `_is_pow2(head_block)`, returning `torch.block_diag(*([sylvester_hadamard(head_block, dtype)] * (head_dim // head_block)))`.
  - In `promix/quantize/rotation.py`:
    - Add `ring_r2: bool = False, head_block: int = 32` to `fuse_basis_to_model`.
    - When `ring_r2=True`: build `R2 = build_uniform_ring_R2(head_dim, head_block=head_block).to(device=U_attn.device, dtype=torch.float64)` (skipping `R2_1/R2_2/R2_0` loads even in `trained_format`), and force `use_oproj_global = False` (Review Focus #3) so `rotate_ov_proj(..., per_head=True)` always runs.
    - Fix `_apply_had_to_linear` device handling if `W_` is on CPU (allow CPU testing when `not torch.cuda.is_available()`, using `module.weight.device` instead of hardcoded `.cuda()` when CUDA is unavailable).
  - In `promix/quantize/kv_quant.py`:
    - Add `ring_r2: bool = False, head_block: int = 32` to `setup_k_quant`.
    - When `ring_r2=True`: override `R2 = build_uniform_ring_R2(head_dim, head_block=head_block).to(device=U_cpk[...].device, dtype=torch.float64)` and skip per-layer `R2_1/R2_2` overrides in the layer loop.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest /Users/luofan/plaquant/tests/test_unified_7proj_rotation.py -v`
Expected: PASS (3/3)

- [ ] **Step 5: Commit**

```bash
git -C /Users/luofan/plaquant add promix/quantize/ring_rotation.py promix/quantize/rotation.py promix/quantize/kv_quant.py tests/test_unified_7proj_rotation.py
git -C /Users/luofan/plaquant commit -m "feat(rotation): add split-independent block-diagonal R2 for unified o_proj and KV4"
```

---

### Task 2: Unified 7-Projection Global $\Delta D$ Allocator & Parameter-Weighted Bit Accounting

**Files:**
- Modify: `promix/quantize/adaptive.py:166-200`
- Modify: `promix/scripts/rd_validity.py:58-340`
- Test: `tests/test_unified_7proj_alloc.py`

**Interfaces:**
- Consumes: `build_uniform_ring_R2`, `fuse_basis_to_model(..., ring_r2=True)`, `setup_k_quant(..., ring_r2=True)` from Task 1
- Produces:
  - `build_oproj_macro_groups(sub_scores: torch.Tensor, ring_size: int, head_block: int = 32) -> tuple[torch.Tensor, list[list[int]]]` in `promix/quantize/adaptive.py` (returns `(macro_scores[G], macro_subblocks[G][ring_size//head_block])`)
  - `allocate_by_budget_atomic(scores_per_layer: list[torch.Tensor], names: list[str], target_mean_fp8: float) -> list[torch.Tensor]` in `promix/quantize/adaptive.py` (selects merged sibling families `q/k/v` and `gate/up` atomically across mid-tie cutoffs; unclamped)
  - `ALLOC_7PROJ = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")` in `promix/scripts/rd_validity.py`
  - `collect_stats(model, calib, max_tokens=4096, ring=RING, alloc_oproj=False, head_block=32)` returning `stats[name]` with `deltaD`, `ring_var`, `nr`, `d`, `out_features`, plus for `o_proj`: `sub_deltaD`, `sub_var`, `head_block`
  - `measured_alloc_7proj(stats, budget_rings, total_rings, ring_size)` / `global_var_alloc_7proj(...)` / `uniform_alloc_7proj(stats, budget_frac, ring_size)` returning `(chosen_rings, oproj_orders)` (unclamped!)
  - `avg_fp8_param_fraction(model) -> tuple[float, int, int]` returning `(frac_param, hi_params, tot_params)` and `avg_linear_bits = 4.50 + 3.75 * frac_param`

- [ ] **Step 1: Write failing unit tests in `tests/test_unified_7proj_alloc.py`**

```python
import torch
from promix.quantize.adaptive import build_oproj_macro_groups, allocate_by_budget_atomic

def test_oproj_macro_groups_inter_head_freedom_and_alignment():
    # 8B o_proj: K=4096, head_block=32 -> 128 sub-blocks, ring_size=512 -> 8 macro-groups of 16 sub-blocks
    sub = torch.zeros(128)
    # Make Head 0 (sub-blocks 0..3) and Head 5 (20..23) very noisy, all other heads quiet
    sub[0:4] = torch.tensor([10.0, 9.0, 8.0, 7.0])
    sub[20:24] = torch.tensor([6.0, 5.0, 4.0, 3.0])
    sub[40:48] = torch.linspace(2.0, 1.3, 8)
    macro_scores, macro_subs = build_oproj_macro_groups(sub, ring_size=512, head_block=32)
    assert macro_scores.shape == (8,)
    assert len(macro_subs) == 8 and all(len(g) == 16 for g in macro_subs)
    # Macro-group 0 must contain all 4 blocks of Head 0 and all 4 blocks of Head 5
    assert set(range(0, 4)).issubset(set(macro_subs[0]))
    assert set(range(20, 24)).issubset(set(macro_subs[0]))
    # Macro scores strictly non-increasing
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
    # Identical scores on q/k/v and gate/up; choose target that would fall mid-tie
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
    from promix.scripts.rd_validity import build_oproj_column_order
    # 1B o_proj: K=2048, head_block=32 -> 64 sub-blocks, 4 macro-groups of 16
    macro_subs = [list(range(i*16, (i+1)*16)) for i in range(4)]
    # Reverse order macro_subs to ensure non-trivial sorting
    macro_subs = list(reversed(macro_subs))
    ord0 = build_oproj_column_order(macro_subs, selected_macros=set(), head_block=32, K=2048)
    assert torch.equal(ord0, torch.arange(2048))
    ord1 = build_oproj_column_order(macro_subs, selected_macros={0, 1, 2, 3}, head_block=32, K=2048)
    assert torch.equal(ord1, torch.arange(2048))
    ord_mid = build_oproj_column_order(macro_subs, selected_macros={0}, head_block=32, K=2048)
    assert ord_mid.shape == (2048,) and len(torch.unique(ord_mid)) == 2048
    # Unselected [0:1536] and selected [1536:2048] are each ascending for memory locality
    assert torch.all(ord_mid[:1535] < ord_mid[1:1536])
    assert torch.all(ord_mid[1536:2047] < ord_mid[1537:2048])

def test_param_weighted_avg_fp8_differs_from_channel_weighted():
    from promix.scripts.rd_validity import compute_avg_fp8_stats
    # 1 layer: gate(N=14336, K=4096, Kh=4096), down(N=4096, K=14336, Kh=0)
    # Channel frac = 4096 / 18432 = 0.2222; Param frac = (14336*4096) / (2 * 14336*4096) = 0.5000!
    layers_info = [("gate_proj", 14336, 4096, 4096), ("down_proj", 4096, 14336, 0)]
    st = compute_avg_fp8_stats(layers_info)
    assert abs(st["avg_fp8_ch"] - (4096 / 18432)) < 1e-6
    assert abs(st["avg_fp8_param"] - 0.5) < 1e-6
    assert abs(st["avg_linear_bits"] - (4.50 + 3.75 * 0.5)) < 1e-6
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest /Users/luofan/plaquant/tests/test_unified_7proj_alloc.py -v`
Expected: FAIL with `ImportError`

- [ ] **Step 3: Implement unified 7-projection macro-grouping, atomic sibling allocation, `o_proj` order builder, and parameter-weighted accounting**
  - In `promix/quantize/adaptive.py`:
    - Implement `build_oproj_macro_groups(sub_scores, ring_size, head_block=32)`: sort `sub_scores` descending, split into `G = len(sub_scores) // (ring_size // head_block)` consecutive chunks, return `(macro_scores, macro_subblocks)`.
    - Implement `allocate_by_budget_atomic(scores_per_layer, names, target_mean_fp8)`: group sibling families sharing the same prefix + (`q_proj/k_proj/v_proj` → family size 3; `gate_proj/up_proj` → family size 2; `o_proj/down_proj` → family size 1), rank atomic family-ring entries by mean family score descending, greedily add entries until adding the next entry would move total selected rings further from `round(target_mean_fp8 * total_rings)` (exact `0` at `r == 0.0` and exact `total_rings` at `r == 1.0`).
  - In `promix/scripts/rd_validity.py`:
    - Add `ALLOC_7PROJ`, `build_oproj_column_order`, `compute_avg_fp8_stats`, and `avg_fp8_param_fraction(model)` (reading actual configured `K_high` and `weight.shape = (N, K)` across all 7 linear projections).
    - Extend `build_base(..., ring_r2=False, head_block=32, alloc_oproj=False)`: pass `ring_r2, head_block` to `fuse_basis_to_model` and skip `rearrange_columns` when `alloc_oproj=True`.
    - Extend `collect_stats(..., alloc_oproj=False, head_block=32)`: include `o_proj` when `alloc_oproj=True`, computing `sub_deltaD` and `sub_var` at `head_block=32` granularity on `o_proj` (alongside `b`-channel stats on the other 6 projections).
    - Extend `build_eval(..., ring_r2=False, head_block=32, alloc_oproj=False, oproj_orders=None)`: apply `o_proj`'s custom `column_order` + `W[:, order]` + `_edriven_khigh` identically to the other 6 projections, pass `ring_r2, head_block` to `setup_k_quant`, and never call `clamp_chosen` when `alloc_oproj=True`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest /Users/luofan/plaquant/tests/test_unified_7proj_alloc.py -v`
Expected: PASS (4/4)

- [ ] **Step 5: Commit**

```bash
git -C /Users/luofan/plaquant add promix/quantize/adaptive.py promix/scripts/rd_validity.py tests/test_unified_7proj_alloc.py
git -C /Users/luofan/plaquant commit -m "feat(alloc): unify all 7 projections into global b=512 pool with atomic siblings and param-weighted bits"
```

---

### Task 3: Single-Phase Pure-MXFP8 (`K_low == 0`) Serving Dispatch (Zero CUDA Edits)

**Files:**
- Modify: `promix/quantize/weight_pack.py:270-360`
- Modify: `promix/quantize/mixed_linear.py:385-415, 670-715, 1070-1095`
- Modify: `promix/vllm_integ/export.py:195-235`
- Modify: `promix/vllm_integ/plugin.py:185-315, 390-440`
- Test: `tests/test_klow_zero_mxfp8.py`

**Interfaces:**
- Consumes: `cd.single_mxfp8_gemm_prepacked(A, physSFA, B, physSFB, M, N, K, alpha)` (`codesign_fused_ext.cu:845`) and `qpf.quant_pack_float_fp8(x, M, N, K)` (`quant_pack_float_ext.cu`)
- Produces:
  - `pack_weight_mixed(..., K_low=0, K_high=K, ...)` returning `PackedWeight` with `W_lo_packed=empty(N,0)`, `physSFB_lo=empty(0)`, `W_hi_bytes`, `physSFB_hi`, `g_w=1.0`
  - `MixedQuantLinear.forward(x)` cleanly routing `K_low == 0` → `qpf.quant_pack_float_fp8` → `cd.single_mxfp8_gemm_prepacked`
  - `export.py` & `plugin.py` cleanly saving/loading checkpoints with `K_low == 0` layers (omitting `weight_lo_packed` / `weight_lo_scale`)

- [ ] **Step 1: Write failing tests in `tests/test_klow_zero_mxfp8.py`**

```python
import pytest
import torch
from promix.quantize.weight_pack import PackedWeight

def test_plugin_register_weights_allows_klow_zero():
    # Verify PromixLinearMethod.create_weights handles K_low == 0 (no weight_lo_* registered)
    # and K_high == 0 (no weight_hi_* registered) cleanly on CPU
    from promix.vllm_integ.plugin import PromixLinearMethod
    class FakeCfg:
        k_high_map = {"layers.0.self_attn.o_proj": 4096}
        reordered_prefixes = set()
        hadamard_down_proj = False
        fold_had_scale = True
        weight_two_level = True
        out_dtype = "float16"
    m = PromixLinearMethod.__new__(PromixLinearMethod)
    m.cfg = FakeCfg(); m.key = "layers.0.self_attn.o_proj"; m.kind = "o_proj"
    m.k_high = 4096; m.reordered = False
    layer = torch.nn.Module()
    m.create_weights(layer, input_size_per_partition=4096, output_partition_sizes=[4096],
                     input_size=4096, output_size=4096, params_dtype=torch.float16,
                     weight_loader=lambda *a, **kw: None)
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
    mql = MixedQuantLinear(pk, cd=cd, qpf=qpf, out_dtype=torch.float16)
    assert not mql.can_gather_pack()
    for M in (64, 128, 256):
        x = torch.randn(M, K, device="cuda", dtype=torch.float16) * 0.5
        y_real = mql(x).float()
        y_ref = (qu.fake_quantize_mxfp8(x.float()) @ qu.fake_quantize_mxfp8(W.float()).T)
        cos = torch.nn.functional.cosine_similarity(y_real.flatten(), y_ref.flatten(), dim=0).item()
        assert cos >= 0.9995, f"M={M}: cos={cos}"
```

- [ ] **Step 2: Run CPU test to verify it fails**

Run: `pytest /Users/luofan/plaquant/tests/test_klow_zero_mxfp8.py::test_plugin_register_weights_allows_klow_zero -v`
Expected: FAIL with `AssertionError` (`assert K_low > 0` in `plugin.py:189`)

- [ ] **Step 3: Implement `K_low == 0` support across `weight_pack.py`, `mixed_linear.py`, `export.py`, `plugin.py`**
  - `promix/quantize/weight_pack.py`: remove `if K_low == 0: raise ValueError(...)`; branch `if K_low > 0:` around NVFP4 packing, else set `W_lo_packed = torch.empty((N, 0), dtype=torch.uint8, device=dev)`, `physSFB_lo = torch.empty((0,), dtype=torch.uint8, device=dev)`, `g_w = 1.0`.
  - `promix/quantize/mixed_linear.py`: remove `if self.K_low == 0: raise ValueError(...)`; in `can_gather_pack()` require `self.K_low > 0`; in `forward(x)` add `if self.K_low == 0:` branch packing activations with `self._qpf.quant_pack_float_fp8(x_2d, M, self.N, self.K_high_pad)` and running `self._cd.single_mxfp8_gemm_prepacked(A_hi, pSFA_hi, self.W_hi_bytes, self.physSFB_hi, M, self.N, self.K_high_pad, self.g_w)` → `.to(self.out_dtype)` (+ bias if present).
  - `promix/vllm_integ/export.py`: guard `weight_lo_packed` and `weight_lo_scale` writes with `if pk.K_low > 0:`; note `shared_g` skips `K_low == 0` layers (`g_w = 1.0`).
  - `promix/vllm_integ/plugin.py`: relax line 189 to `assert K_low >= 0 and K_low % 16 == 0 and K_high % 32 == 0 and (K_low > 0 or K_high > 0)`; guard `weight_lo_packed` / `weight_lo_scale` parameter registration and `prepack_sf_fp4_b` with `if K_low > 0:`; derive `dev` from `layer.weight_lo_packed.device if K_low > 0 else layer.weight_hi_bytes.device`.

- [ ] **Step 4: Run CPU tests locally (and GPU test on Pro6000 after push)**

Run: `pytest /Users/luofan/plaquant/tests/test_klow_zero_mxfp8.py -v`
Expected: CPU test PASS (GPU test skipped on Mac, verified on Pro6000 in Task 5 Step 2)

- [ ] **Step 5: Commit**

```bash
git -C /Users/luofan/plaquant add promix/quantize/weight_pack.py promix/quantize/mixed_linear.py promix/vllm_integ/export.py promix/vllm_integ/plugin.py tests/test_klow_zero_mxfp8.py
git -C /Users/luofan/plaquant commit -m "feat(serving): support K_low==0 pure-MXFP8 via cd.single_mxfp8_gemm_prepacked"
```

---

### Task 4: Unified Evaluation Scripts, Contiguity Analyzer (`EXP8`), & 70B Harness

**Files:**
- Modify: `promix/scripts/rd_mmlu.py:130-291`
- Modify: `promix/vllm_integ/export.py:70-190` (wire `--unified_7proj` export path)
- Create: `promix/scripts/rd_contiguity_analysis.py` (EXP8 analyzer)
- Test: `tests/test_rd_mmlu_and_contiguity.py`

**Interfaces:**
- Consumes: Task 2 (`build_base`, `collect_stats`, `measured_alloc_7proj`, `global_var_alloc_7proj`, `uniform_alloc_7proj`, `build_eval`, `avg_fp8_param_fraction`) and Task 3 (`K_low == 0` export)
- Produces:
  - `rd_mmlu.py --unified_7proj [--head_block 32]` writing `avg_fp8_ch`, `avg_fp8_param`, `avg_linear_bits` (parameter-weighted!), `n_samples_total` (asserting `== 14042` whenever `--mmlu` is set and `--limit` is `None`)
  - `promix/scripts/rd_contiguity_analysis.py --config <yaml> --ring_size <b> --unified_7proj --out <json>` outputting `pca_projs / o_proj / down_proj` zero-gather rates (`all_layers` & `mixed_only`), Spearman $\rho$, Top-1/Top-2 tail hit rates, `measured` vs `global_var` Jaccard overlap, and `o_proj` per-head block count histogram

- [ ] **Step 1: Write failing tests in `tests/test_rd_mmlu_and_contiguity.py`**

```python
import torch
from promix.scripts.rd_contiguity_analysis import analyze_allocation_contiguity

def test_contiguity_analyzer_dual_denominators_and_spearman():
    # Mock 1 layer with 2 pca_projs (1 contiguous tail, 1 non-contiguous), 1 down_proj (0 FP8), 1 o_proj (mixed)
    stats = {
        "model.layers.0.self_attn.q_proj": {"deltaD": torch.tensor([1., 2., 3., 4.]), "ring_var": torch.tensor([1., 2., 3., 4.]), "nr": 4, "d": 2048},
        "model.layers.0.self_attn.k_proj": {"deltaD": torch.tensor([1., 5., 2., 3.]), "ring_var": torch.tensor([1., 2., 3., 4.]), "nr": 4, "d": 2048},
        "model.layers.0.mlp.down_proj": {"deltaD": torch.tensor([0.1]*8), "ring_var": torch.tensor([0.1]*8), "nr": 8, "d": 4096},
    }
    chosen = {
        "model.layers.0.self_attn.q_proj": {3},       # contiguous tail -> zero_gather=True
        "model.layers.0.self_attn.k_proj": {1},       # non-tail -> zero_gather=False
        "model.layers.0.mlp.down_proj": set(),        # 0 FP8 -> zero_gather=True, not mixed
    }
    res = analyze_allocation_contiguity(stats, chosen)
    assert res["pca_projs"]["all_layers"]["zero_gather_rate"] == 0.5
    assert res["pca_projs"]["mixed_only"]["zero_gather_rate"] == 0.5
    assert res["down_proj"]["all_layers"]["zero_gather_rate"] == 1.0
    assert res["down_proj"]["mixed_only"]["total"] == 0
    assert res["rank_alignment"]["spearman_deltaD_idx_mean"] > 0.5
    assert res["rank_alignment"]["top1_tail_hit_rate"] == 0.5
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest /Users/luofan/plaquant/tests/test_rd_mmlu_and_contiguity.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `--unified_7proj` in `rd_mmlu.py` / `export.py` and create `promix/scripts/rd_contiguity_analysis.py`**
  - In `promix/scripts/rd_mmlu.py`:
    - Add `--unified_7proj` (`action="store_true"`) and `--head_block` (`type=int, default=32`).
    - When `--unified_7proj`: call Task 2's 7-projection `build_base / collect_stats / *_alloc_7proj / build_eval` with zero clamping; record `avg_fp8_ch`, `avg_fp8_param`, and `avg_linear_bits = 4.50 + 3.75 * avg_fp8_param`.
    - Hard gate in `extract_mmlu`: compute real `n_samples_total` from `lm-eval` task sample counts and assert `n_samples_total == 14042` whenever `args.mmlu and args.limit is None`.
  - In `promix/vllm_integ/export.py`: wire `--unified_7proj` (`--head_block 32`, `--budget_frac <r>`) using the exact same `build_newrecipe` path so exported vLLM checkpoints are byte-consistent with `rd_mmlu.py`.
  - Create `promix/scripts/rd_contiguity_analysis.py` implementing `analyze_allocation_contiguity(stats, chosen)` and a CLI driver covering both Part A (`b = 512`, `r ∈ {0.05, 0.10, 0.125, 0.20, 0.30, 0.50, 0.75}`, `measured` vs `global_var` Jaccard + `o_proj` per-head distribution) and Part B (`b ∈ {32, 64, 128, 256, 512}` at `r = 0.125`).

- [ ] **Step 4: Run all local unit tests**

Run: `pytest /Users/luofan/plaquant/tests/test_unified_7proj_rotation.py /Users/luofan/plaquant/tests/test_unified_7proj_alloc.py /Users/luofan/plaquant/tests/test_klow_zero_mxfp8.py /Users/luofan/plaquant/tests/test_rd_mmlu_and_contiguity.py -v`
Expected: All CPU unit tests PASS (0 failures)

- [ ] **Step 5: Commit & push (including Spark `gb10_kda/` sync commit)**

```bash
git -C /Users/luofan/plaquant add kernels/mixed_gemm_sm120/gb10_kda/
git -C /Users/luofan/plaquant commit -m "chore(gb10): import Spark gb10_kda tuning scripts into git"
git -C /Users/luofan/plaquant add promix/scripts/rd_mmlu.py promix/vllm_integ/export.py promix/scripts/rd_contiguity_analysis.py tests/test_rd_mmlu_and_contiguity.py docs/superpowers/specs/2026-12-07-unified-7proj-adamix-design.md docs/superpowers/plans/2026-12-07-unified-7proj-adamix.md
git -C /Users/luofan/plaquant commit -m "feat(eval): wire unified 7-proj into rd_mmlu, export, and EXP8 contiguity analyzer"
git -C /Users/luofan/plaquant pull --rebase origin feat/rd-alloc && git -C /Users/luofan/plaquant push origin feat/rd-alloc
```

---

### Task 5: Gate-0 Validation Spike (Pro6000) & Synchronized Execution Playbook (Stages 1–4)

**Files:**
- Remote sync on Pro6000 (`luofan-plaquant:/home/luofan/plaquant`) and Spark GB10 (`~/plaquant`)
- Output artifacts: `docs/rd_atc27_unified/gate0/`, `docs/rd_atc27_unified/stage1_acc/`, `docs/rd_atc27_unified/stage2_ablations/`, `docs/rd_atc27_unified/stage3_pro6000_serving/`, `docs/rd_atc27_unified/stage4_gb10_serving/`

**Interfaces:**
- Consumes: Pushed `feat/rd-alloc` branch with Tasks 1–4 passing
- Produces: Gate-0 pass report (`gate0_summary.md`) unlocking Stages 1–4 across Pro6000 (SM120) and Spark GB10 (SM121)

- [ ] **Step 1: Sync Pro6000 container and run GPU unit test (`test_klow_zero_mxfp8.py`)**
  - Pull `feat/rd-alloc` inside `luofan-plaquant`; run `pytest tests/test_klow_zero_mxfp8.py -v` on an idle GPU (`<2GB` used).
  - Expected: `test_mixed_linear_klow_zero_gpu_cosine_and_m64` PASS (`cos >= 0.9995` for `M ∈ {64, 128, 256}`).

- [ ] **Step 2: Run Gate-0 WikiText-2 Validation Spike (~25 min on idle Pro6000 GPUs)**
  - Run `rd_mmlu.py --unified_7proj --ring_size 512 --head_block 32 --gptq_nsamples 512 --percdamp 0.01` (`PROMIX_WEIGHT_MSE_STEPS=7 PROMIX_ACT_MSE_STEPS_UP=2`, wiki-only) on **Llama-3.2-3B** and **Llama-3-8B** for `r ∈ {0.0, 0.05, 0.125, 0.5, 1.0}` × `{KV16, KV4}` (plus 1 point at `percdamp 0.025` on 3B `r=0.125` to verify `0.01` vs `0.025`).
  - Export 3B unified 7-proj checkpoints at `r = 0.125` and `r = 1.0`, run vLLM `gate_t2` (`PROMIX_DECODE_GEMV=0`).
  - **Hard Stop Gate:** Verify (1) 3B `r=0.125 <= 8.24`, 8B `<= 6.58`; (2) 3B `r=1.0 <= 7.88`, 8B `<= 6.21`; (3) `r=0.0` `avg_fp8_param == 0.0`, `r=1.0` `avg_fp8_param == 1.0`; (4) `gate_t2 |ΔPPL| <= 0.005` on both `r=0.125` and `r=1.0`. If `b_h = 32` misses Criterion (1) by `> 0.03`, run 10-min `b_h = 16` A/B before proceeding.

- [ ] **Step 3: Execute Stage 2 fast ablations first (~2h total) + Stage 1 Accuracy Main Curves (Pro6000)**
  - **Stage 2:** Run EXP8 contiguity (`rd_contiguity_analysis.py` on 3B, 8B, Qwen3-8B, Qwen3-14B, ~10 min), EXP6 unified 7-proj unclamped (`measured`, `global_var`, `var_uniform` + exact low-budget param-bit matched points), and `b`-sweep (`b ∈ {32, 64, 128, 256, 512}`).
  - **Stage 1:** Launch parallel lanes across idle GPUs (respecting host RAM limits: max 2 concurrent 70B/32B runs!):
    - `Llama-3.2-1B-Instruct`, `Llama-3.2-3B`, `Llama-3-8B` (`venv_acl44`, full `14,042` MMLU + WikiText-2 + C4, KV16 & KV4);
    - `Llama-3-70B` (updated `rd_scale70b_lmeval.py --unified_7proj`, 2-GPU `accelerate`, `lim25` `n = 1425`, 7 budgets KV16);
    - `Qwen3-8B`, `Qwen3-14B`, `Qwen3-32B` (`baselines/venv` tf 5.17, full `14,042` MMLU for AdaMix `r ∈ {0.0, 0.1, 0.125, 0.5, 1.0}` KV16 + `r = 0.1` KV4, plus fast vLLM full `14,042` anchors for `BF16`, `FP8 W8A8` incl. 32B, and `NVFP4`).

- [ ] **Step 4: Execute Stage 3 Pro6000 Serving & Table 5 (`PROMIX_DECODE_GEMV=0`)**
  - Export unified 7-proj 3B (`r=0.125`) and 8B (`r ∈ {0.0, 0.1, 0.125, 0.2, 0.5, 0.8, 1.0}`) vLLM checkpoints, pass `gate_t2` on every checkpoint.
  - Run controlled workloads (`bs ∈ {64, 128, 256}`), ShareGPT trace, 7-point 8B `r`-sweep, single-copy VRAM audit, and 5-row real measured Table 5 (`bs = 128, 256`).

- [ ] **Step 5: Sync Spark GB10 & Execute Stage 4 GB10 Serving (`PROMIX_DECODE_GEMV=0`, same-boot)**
  - Sync clean `feat/rd-alloc` source to Spark `~/plaquant` (removing the 4 stale root copies, preserving `~/plaquant-spark-snapshot/` backup).
  - Using `wait_and_run.sh` + `/home/luofan/gpu.lock` and logging `boot_id`, export and benchmark unified 7-proj 3B (`r ∈ {0.0, 0.1, 0.125, 0.2, 0.5, 0.8, 1.0}`, `b64 / b128` + ShareGPT), same-boot 5-way peer comparison (`BF16 / FP8 / NVFP4 / GPTQ-W4A16 / AdaMix`), and `fk_smallk` vs `nofk` prefill verification.

- [ ] **Step 6: Forensic JSON Audit & Final Commit**
  - Run automated audit script over every harvested JSON verifying `n_samples_total == 14042` (except 70B `1425`), exact `avg_fp8_param` / `avg_linear_bits`, monotonicity, zero NaNs, `gate_t2 <= 0.005`, and same-boot GB10 `boot_id`, then commit verified summaries to `feat/rd-alloc`.
