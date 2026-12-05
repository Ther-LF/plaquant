# ATC27 Exp6 — `uniform` + `global_var` allocators: implementation design

Branch: `feat/rd-alloc`. All paths absolute under `/Users/luofan/plaquant/`.

## 0. TL;DR

The repo already has the full machinery. The Global-ΔD allocator is
`rv.measured_alloc` and it delegates the *global top-r ranking* to
`adaptive.allocate_by_budget`. Adding the two new strategies is small:

1. **`global_var`** — a 6-line clone of `measured_alloc` that feeds
   `stats[n]["ring_var"]` (already collected) into the SAME
   `allocate_by_budget` global ranker instead of `deltaD`.
2. **`uniform`** — a budget-aware per-Linear top-r-by-variance selector. The
   function already exists as `per_linear_uniform_chosen` in `rd_acctune.py:52`
   but hard-codes `k = round(0.125 * nr)`; it needs a `budget_frac` parameter
   and should move into the shared `rd_validity.py` so every driver can call it.

Then wire `--alloc` choices + dispatch branches in the driver(s).

Important semantic trap (see §4): the string `uniform` ALREADY exists in every
driver's `--alloc` choices, but there it means **`chosen=None`** (the shipped
positional eigen-tail at the config's fixed `high_fraction=0.125`) — it is
**NOT** budget-aware and **NOT** the spec's per-layer variance top-r. We must
not silently change that. Design uses a new name **`var_uniform`** (already a
choice in `rd_acctune.py`) as the spec's `Uniform`, OR repurposes `uniform`
explicitly; recommendation in §4.

---

## 1. Existing Global-ΔD allocator — exact location & signature

**Entry point (the allocator):**
`/Users/luofan/plaquant/promix/scripts/rd_validity.py:195`

```python
def measured_alloc(stats, budget_rings, total_rings):
    """Global ΔD single-threshold allocation via allocate_by_budget."""
    names = list(stats)
    dd = [stats[n]["deltaD"] for n in names]
    target = budget_rings / total_rings
    masks = allocate_by_budget(dd, target_mean_fp8=target)   # <-- global ranker
    chosen = {}
    for n, m in zip(names, masks):
        chosen[n] = set(torch.nonzero(m).flatten().tolist())
    return chosen
```

- Returns `{linear_name: set(fp8_ring_indices)}`.
- Callers wrap it in `rv.clamp_chosen(...)` (rd_validity.py:207) to keep ≥1
  NVFP4 ring per Linear at high budgets (needed for the fused kernel).

**The global ranking + top-r selection actually happens here:**
`/Users/luofan/plaquant/promix/quantize/adaptive.py:166`

```python
def allocate_by_budget(deltaD_per_layer, target_mean_fp8, deltaC_per_layer=None):
    flat = []                       # (score, layer_idx, ring_idx)
    for li, dd in enumerate(deltaD_per_layer):
        ... score = dd (or dd/dc)
        for ri in range(score.numel()):
            flat.append((float(score[ri]), li, ri))
    total_rings = len(flat)
    n_fp8 = int(round(target_mean_fp8 * total_rings))
    flat.sort(key=lambda t: t[0], reverse=True)       # GLOBAL rank
    masks = [zeros(bool) per layer]
    for _, li, ri in flat[:n_fp8]:                    # top-r across ALL layers
        masks[li][ri] = True
    return masks
```

This function is **metric-agnostic** — it ranks whatever score list it is
given. That is why `global_var` is trivial: pass `ring_var` as the score.

**Where per-group ΔD and variance are measured:**
`/Users/luofan/plaquant/promix/scripts/rd_validity.py:95-154` (`collect_stats`;
offload twin at `rd_scale.py:118` `collect_stats_offload`). Per Linear it builds:

```python
stats[name] = dict(deltaD=deltaD,      # mse4 - mse8, per ring   (Global-ΔD key)
                   ring_var=ring_var,   # per-ring activation L2 variance (energy)
                   nr=..., d=..., ntok=...)
```

So **the variance stats `global_var` needs are already collected** —
`ring_var` at rd_validity.py:151 (`var.reshape(nr, ring).mean(dim=1)`). No new
measurement pass required.

**Budget plumbing at each call site** (consistent pattern):
```python
total_rings = sum(stats[n]["nr"] for n in stats)
budget = int(round(args.budget_frac * total_rings))
chosen = rv.clamp_chosen(rv.measured_alloc(stats, budget, total_rings), stats)
```

---

## 2. Two new functions to add (in `rd_validity.py`, the shared module)

Add both next to `measured_alloc` (after rd_validity.py:204) so every driver
(`rd_acctune`, `rd_mmlu`, `rd_scale`, `rd_ron`) imports them as `rv.*`.

### 2a. `global_var` — global ranking by activation L2 variance

```python
def global_var_alloc(stats, budget_rings, total_rings):
    """Global single-threshold allocation ranked by per-ring activation L2
    variance (energy proxy) instead of measured ΔD. Reuses the SAME global
    top-r machinery as measured_alloc (adaptive.allocate_by_budget), so the
    ONLY difference vs Global-ΔD is the ranking key. (Spec Exp6 'Global-Var'.)"""
    names = list(stats)
    scores = [stats[n]["ring_var"] for n in names]        # swap deltaD -> ring_var
    target = budget_rings / total_rings
    masks = allocate_by_budget(scores, target_mean_fp8=target)
    chosen = {}
    for n, m in zip(names, masks):
        chosen[n] = set(torch.nonzero(m).flatten().tolist())
    return chosen
```

Note: do NOT reuse the existing `variance_alloc` (rd_validity.py:165). That one
is a per-layer **energy-threshold** proxy (`derive_khigh` with a single
globally-tuned `tau`), i.e. a per-layer cut, NOT a pure cross-layer global
ranking. The spec's `Global-Var` is explicitly "跨层...全局排序升级前 r 比例" =
flat global top-r, which is what `allocate_by_budget` does. Keep
`variance_alloc` untouched (still used by `rd_ron.py:228`).

### 2b. `uniform` — per-Linear fixed fraction r, top-r by variance

Generalize `per_linear_uniform_chosen` (`rd_acctune.py:52`, currently
`k = round(0.125 * nr)`) with a `budget_frac` argument:

```python
def uniform_alloc(stats, budget_frac, metric="ring_var"):
    """Per-Linear fixed-fraction allocation (ResQ-style, NO cross-layer
    ranking): each allocatable Linear upgrades its OWN round(budget_frac * nr)
    highest-`metric` rings to MXFP8. metric='ring_var' = activation L2 energy
    (spec Exp6 'Uniform'). Goes through the same reorder_before_quant build
    path as measured/global_var, so A/B/C differ only in WHICH rings. """
    chosen = {}
    for n, st in stats.items():
        k = int(round(budget_frac * st["nr"]))
        v = torch.as_tensor(st[metric])
        chosen[n] = set(torch.topk(v, k).indices.tolist()) if k > 0 else set()
    return chosen
```

- Per-layer (not global): each Linear gets `round(r * nr)` of its own rings.
- Rounding rule is `round` (spec §3.2 asks this be recorded; report
  `r_group_actual = sum(len(chosen[n])) / total_rings`).
- Then refactor `rd_acctune.per_linear_uniform_chosen` to delegate:
  `return rv.uniform_alloc(stats, 0.125, metric)` — preserves existing
  `var_uniform`/`dd_uniform` behavior digit-for-digit.

Both new allocations should be wrapped in `rv.clamp_chosen(..., stats)` at the
call sites, exactly like `measured` (keeps ≥1 NVFP4 ring so the fused kernel /
two-level NVFP4 weight quantizer never sees K_low==0, and makes the r→1.0
endpoint honest). For `uniform` at low r this is a no-op; harmless to always
wrap.

---

## 3. Dispatch branches + `--alloc` flag changes (file:line by driver)

The build path is shared: `rv.build_eval(config, r1_off=False, chosen=chosen,
ring_r1=ring_r1, ring_size=S)` consumes `chosen = {name: set(rings)}` for all
non-None allocators (rd_validity.py:231). `o_proj` is excluded from reallocation
and held at uniform 1/8 in ALL strategies (ALLOC tuple at rd_validity.py:61 +
`_is_alloc_target` at :64) — this already satisfies the spec's "o_proj handled
identically across strategies" controlled-variable requirement.

### 3a. `rd_acctune.py` — primary wiki+C4 point driver (3B/8B P0)

- **argparse choices** — `/Users/luofan/plaquant/promix/scripts/rd_acctune.py:85-87`
  ```python
  ap.add_argument("--alloc", default="measured",
      choices=["uniform", "measured", "var_uniform", "dd_uniform",
               "global_var", "none"])            # + "global_var"
  ```
- **dispatch** — insert into the `if args.alloc != "uniform":` block at
  `rd_acctune.py:230-237` (after the `measured`/`var_uniform`/`dd_uniform`
  branches):
  ```python
  elif args.alloc == "global_var":
      budget = int(round(args.budget_frac * total_rings))
      chosen = rv.clamp_chosen(
          rv.global_var_alloc(stats, budget, total_rings), stats)
  ```
- **For the spec's `Uniform` (budget-aware per-layer variance top-r):** the
  existing `var_uniform` branch at rd_acctune.py:234-235 already does this but
  only at r=0.125. Make it budget-aware:
  ```python
  elif args.alloc == "var_uniform":
      chosen = rv.clamp_chosen(
          rv.uniform_alloc(stats, args.budget_frac, "ring_var"), stats)
  ```
  (Use `--alloc var_uniform` as the spec's `Uniform` row — see §4.)

### 3b. `rd_mmlu.py` — MMLU driver (3B/8B at r∈{0.10,0.125,0.20})

- **argparse choices** — `/Users/luofan/plaquant/promix/scripts/rd_mmlu.py:167-169`
  ```python
  ap.add_argument("--alloc", default="measured",
      choices=["measured", "uniform", "var_uniform", "global_var", "none"])
  ```
- **dispatch** — `build_newrecipe` at `rd_mmlu.py:129-158` only handles
  `alloc=="measured"` (everything else → `chosen=None`). Generalize its body
  (replace the `if args.alloc == "measured":` block at rd_mmlu.py:135-153):
  ```python
  if args.alloc not in ("uniform", "none"):
      ... collect stats (lines 136-147 unchanged) ...
      total_rings = sum(stats[n]["nr"] for n in stats)
      budget = int(round(args.budget_frac * total_rings))
      if args.alloc == "measured":
          chosen = rv.clamp_chosen(rv.measured_alloc(stats, budget, total_rings), stats)
      elif args.alloc == "global_var":
          chosen = rv.clamp_chosen(rv.global_var_alloc(stats, budget, total_rings), stats)
      elif args.alloc == "var_uniform":
          chosen = rv.clamp_chosen(rv.uniform_alloc(stats, args.budget_frac, "ring_var"), stats)
      ...
  ```
  (`rd_mmlu` already has `--budget_frac` at :178.)

### 3c. `rd_scale.py` — offload driver (70B P1, wiki+C4)

- **argparse choices** — `/Users/luofan/plaquant/promix/scripts/rd_scale.py:190-192`
  add `"var_uniform", "global_var"`.
- **dispatch** — the `if args.alloc == "measured":` block at
  `rd_scale.py:262-293` collects stats via `collect_stats_offload`. Broaden the
  guard to `if args.alloc not in ("uniform", "none"):` and add the same two
  `elif` branches as §3b (budget line already at rd_scale.py:284). Reuse
  `rv.clamp_chosen` + `rv.global_var_alloc` / `rv.uniform_alloc`.

### 3d. (optional) `rd_ron.py` 3-way comparator — already has a `variance`
row via `rv.variance_alloc` (rd_ron.py:228). If the ablation figure is built
from `rd_ron`, add a `global_var` run with `rv.global_var_alloc` next to it
(rd_ron.py:228-231). Not required if Exp6 uses the per-point drivers above.

---

## 4. Naming decision (the one real design choice)

`uniform` is already a `--alloc` value in every driver and means **the shipped
positional eigen-tail** (`chosen=None` → `configure_quantizers` uses the config
`high_fraction=0.125` fixed split). That path is **not** budget-aware and is a
different allocation from the spec's `Uniform` (per-layer *variance* top-r at
the sweep's r). Two options:

- **RECOMMENDED — map spec `Uniform` → existing `var_uniform` (made budget-
  aware).** Zero collision, zero break to existing reproduction points. The
  Exp6 JSON field `"allocator": "uniform"` is just a label; the CLI flag is
  `--alloc var_uniform --budget_frac r`. Record in meta. Three Exp6 rows become:
  - `Uniform`   → `--alloc var_uniform --budget_frac r`
  - `Global-Var`→ `--alloc global_var  --budget_frac r`
  - `Global-ΔD` → `--alloc measured    --budget_frac r`
- **Alternative — repurpose `uniform` to the spec meaning.** Cleaner CLI but
  changes what `--alloc uniform` produces in `rd_mmlu`/`rd_scale`/`rd_acctune`
  for all other experiments → breaks reproduction gates (e.g. the acctune
  `1b ring512 uniform wiki 14.8557` anchor in rd_scale.py:22). Only do this if
  you also rename the old behavior to e.g. `postail`. More blast radius.

Go with the recommended option: it needs only the one-line budget-aware edit to
the `var_uniform` branch + the new `global_var` branch, and leaves `uniform`
(positional tail) intact for the rest of the suite.

---

## 5. Reporting hooks the spec requires (not allocator logic, but same drivers)

- `r_group_actual = sum(len(chosen[n]) for n) / total_rings` — already printed
  as `nsel/total_rings` (e.g. rd_acctune.py:239-241); dump to JSON `alloc_meta`.
- `r_bytes_actual = Σ N_ℓ·K_high,ℓ / Σ N_ℓ·K_ℓ` — byte-weighted, NOT ring-
  weighted. `rv.avg_fp8_fraction` (rd_validity.py:269) returns the
  channel-weighted `tot_hi/tot` over ALLOC+o_proj — that is already a
  byte-proxy if N_ℓ (out-features) weighting is added; extend it to multiply by
  `w.module.weight.shape[0]` (N) per Linear to get the exact `r_bytes`. Then
  `avg_linear_bits = 4.5 + 3.75 * r_bytes_actual`.
- `alloc_profile.json` (per-proj K_high/K) — iterate the configured quantizers
  (same loop as `avg_fp8_fraction`), bucket by `name.split('.')[-1]`.
- `online_gather_layer_frac` — count layers whose `chosen[n]` ring set is
  non-contiguous (Π_ℓ ≠ I). At ring_size=512 expected ≈0.

---

## 6. Minimal change set (summary)

| File | Line(s) | Change |
|---|---|---|
| `promix/scripts/rd_validity.py` | after 204 | add `global_var_alloc(stats, budget_rings, total_rings)` |
| `promix/scripts/rd_validity.py` | after 204 | add `uniform_alloc(stats, budget_frac, metric="ring_var")` |
| `promix/scripts/rd_acctune.py` | 52-63 | `per_linear_uniform_chosen` → delegate to `rv.uniform_alloc(stats, 0.125, metric)` |
| `promix/scripts/rd_acctune.py` | 85-87 | add `"global_var"` to `--alloc` choices |
| `promix/scripts/rd_acctune.py` | 230-237 | add `global_var` branch; make `var_uniform` use `args.budget_frac` |
| `promix/scripts/rd_mmlu.py` | 167-169 | add `"var_uniform","global_var"` to choices |
| `promix/scripts/rd_mmlu.py` | 135-153 | broaden `build_newrecipe` dispatch (measured/global_var/var_uniform) |
| `promix/scripts/rd_scale.py` | 190-192 | add `"var_uniform","global_var"` to choices |
| `promix/scripts/rd_scale.py` | 262-293 | broaden offload dispatch (same 3 branches) |
| (report) `rv.avg_fp8_fraction` rd_validity.py:269 | — | add N-weighting for exact `r_bytes` |

Core allocator logic = the two new functions in §2 (~12 lines total); everything
else is flag/dispatch wiring. No change to `adaptive.allocate_by_budget`,
`build_eval`, `collect_stats`, or `clamp_chosen`.
