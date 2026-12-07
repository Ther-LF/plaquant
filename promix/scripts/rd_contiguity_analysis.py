"""ATC27 EXP8 — ΔD allocation vs PCA-sort contiguity / zero-gather analysis.

STATISTICS-ONLY. One `build_base + collect_stats` forward per (model, ring b);
NO GPTQ, NO PPL/MMLU eval. All (r, allocator) contiguity metrics are computed
on CPU from the single stats dict, mirroring the shipped allocation + export
decision bit-for-bit (rd_validity.build_eval:274-278 + vllm_integ/export.py:211-215).

is_zero_gather (Π_ℓ = I): reconstruct the EXACT ring_order the shipped builder
emits (`non_selected + selected`) and check `order == arange(d)`. True iff k==0
OR S == the top-k TAIL block {nr-k,...,nr-1} (highest-variance rings; PCA basis
orders channels ASCENDING by variance, so FP8 goes to the tail).

Clamp: mirror rd_mmlu.build_newrecipe — measured is NOT clamped (shipped), only
global_var is `clamp_chosen`-ed. clamp_fired recorded regardless.

Run once per (model, b); emits docs/rd_atc27_contiguity/data/{short}_b{b}.json.
"""
import argparse
import json
import math
import os
import sys

import torch

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "promix", "scripts"))

import transformers

from promix.utils import DEV, cleanup_memory
from promix.eval import ptq as ptqmod
from promix.eval.data import get_wikitext2

import rd_validity as rv
import rd_ron

PCA_PROJS = ("q_proj", "k_proj", "v_proj", "gate_proj", "up_proj")
R_LIST_FULL = [0.05, 0.10, 0.125, 0.20, 0.30, 0.50, 0.75]


def short_name(name):
    return name.split(".")[-1]


def layer_idx(name):
    parts = name.split(".")
    for i, p in enumerate(parts):
        if p == "layers":
            return int(parts[i + 1])
    return -1


# ---------------------------------------------------------------------------
# Shipped builder's ring_order (rd_validity.build_eval:274-278) + export rule
# (export.py:214): identity order == no runtime gather == zero-gather.
# ---------------------------------------------------------------------------
def ring_order_of(S, nr):
    non_s = [r for r in range(nr) if r not in S]
    s_lst = [r for r in range(nr) if r in S]
    return non_s + s_lst


def is_zero_gather(S, nr):
    """Π_ℓ = I iff the emitted ring_order is the identity permutation."""
    return ring_order_of(S, nr) == list(range(nr))


def num_segments(S):
    s = sorted(S)
    if not s:
        return 0
    seg = 1
    for a, b in zip(s, s[1:]):
        if b != a + 1:
            seg += 1
    return seg


def is_tail_block(S, nr):
    k = len(S)
    return k > 0 and S == set(range(nr - k, nr))


# ---------------------------------------------------------------------------
# Spearman (average ranks for ties) + pearson on ranks.
# ---------------------------------------------------------------------------
def _ranks(x):
    order = sorted(range(len(x)), key=lambda i: x[i])
    ranks = [0.0] * len(x)
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and x[order[j + 1]] == x[order[i]]:
            j += 1
        avg = (i + j) / 2.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def spearman(a, b):
    if len(a) < 2:
        return float("nan")
    ra, rb = _ranks(a), _ranks(b)
    n = len(a)
    ma = sum(ra) / n
    mb = sum(rb) / n
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    va = sum((x - ma) ** 2 for x in ra)
    vb = sum((y - mb) ** 2 for y in rb)
    if va == 0 or vb == 0:
        return float("nan")
    return cov / math.sqrt(va * vb)


def agg(vals):
    v = sorted(x for x in vals if not math.isnan(x))
    if not v:
        return dict(mean=None, median=None, p10=None, min=None, n=0)
    n = len(v)
    mean = sum(v) / n
    median = v[n // 2] if n % 2 else 0.5 * (v[n // 2 - 1] + v[n // 2])
    p10 = v[max(0, int(math.ceil(0.10 * n)) - 1)]
    return dict(mean=mean, median=median, p10=p10, min=v[0], n=n)


# ---------------------------------------------------------------------------
# Contiguity metrics for one allocation {name: set(fp8 ring idx)}.
# ---------------------------------------------------------------------------
def contiguity_metrics(chosen, stats):
    groups = {"pca_projs": PCA_PROJS, "down_proj": ("down_proj",),
              "all_alloc": PCA_PROJS + ("down_proj",)}
    per_layer = {}
    for name, S in chosen.items():
        nr = stats[name]["nr"]
        k = len(S)
        per_layer[name] = dict(
            short=short_name(name), layer=layer_idx(name), nr=nr, k=k,
            k_high=k * (stats[name]["d"] // nr),
            zero_gather=is_zero_gather(S, nr),
            mixed=(0 < k < nr), tail=is_tail_block(S, nr),
            num_segments=num_segments(S), rings=sorted(S))

    out = {}
    for gname, shorts in groups.items():
        members = [p for p in per_layer.values() if p["short"] in shorts]
        total = len(members)
        mixed = [p for p in members if p["mixed"]]
        zg_all = sum(1 for p in members if p["zero_gather"])
        zg_mix = sum(1 for p in mixed if p["zero_gather"])
        non_contig = total - zg_all          # not zero-gather
        single_block_nontail = sum(
            1 for p in mixed if not p["zero_gather"] and p["num_segments"] == 1)
        fp8_rings = sum(p["k"] for p in members)
        out[gname] = dict(
            total_layers=total, mixed_layers=len(mixed),
            zero_gather_all=zg_all, zero_gather_mixed=zg_mix,
            zg_rate_all=(zg_all / total if total else None),
            zg_rate_mixed=(zg_mix / len(mixed) if mixed else None),
            non_contig_layers=non_contig,
            non_contig_rate=(non_contig / total if total else None),
            single_block_nontail=single_block_nontail,
            fp8_rings=fp8_rings)

    # non-tail breakdown by projection (over mixed, not-zero-gather units)
    breakdown = {}
    for p in per_layer.values():
        if p["mixed"] and not p["zero_gather"]:
            breakdown[p["short"]] = breakdown.get(p["short"], 0) + 1
    out["non_tail_breakdown"] = breakdown
    out["per_layer"] = {k: v for k, v in per_layer.items()}
    return out


def spearman_metrics(stats):
    """Metric 3 on pca_projs only (r-independent)."""
    rho_idx, rho_var, top1, top2 = [], [], 0, 0
    n_units = 0
    for name, st in stats.items():
        if short_name(name) not in PCA_PROJS:
            continue
        dd = st["deltaD"].tolist()
        rv_ = st["ring_var"].tolist()
        nr = st["nr"]
        n_units += 1
        rho_idx.append(spearman(dd, list(range(nr))))
        rho_var.append(spearman(dd, rv_))
        order = sorted(range(nr), key=lambda g: dd[g], reverse=True)
        if order[0] == nr - 1:
            top1 += 1
        if set(order[:2]) == {nr - 1, nr - 2}:
            top2 += 1
    return dict(rho_idx=agg(rho_idx), rho_var=agg(rho_var),
                top1_tail_hit=(top1 / n_units if n_units else None),
                top2_tail_hit=(top2 / n_units if n_units else None),
                n_units=n_units)


def jaccard_and_khigh(ch_m, ch_g, stats):
    inter = union = 0
    khigh_agree = total = 0
    for name in stats:
        Sm, Sg = ch_m.get(name, set()), ch_g.get(name, set())
        inter += len(Sm & Sg)
        union += len(Sm | Sg)
        total += 1
        if len(Sm) == len(Sg):
            khigh_agree += 1
    return dict(jaccard=(inter / union if union else 1.0),
                khigh_agree_frac=(khigh_agree / total if total else None),
                khigh_agree_layers=khigh_agree, total_layers=total)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ring_size", type=int, default=512)
    ap.add_argument("--collect_tokens", type=int, default=4096)
    ap.add_argument("--calib_samples", type=int, default=16)
    ap.add_argument("--rs", type=str, default=None,
                    help="comma list of r budgets; default full 7-point grid")
    ap.add_argument("--out_dir",
                    default="/home/luofan/plaquant/docs/rd_atc27_contiguity/data")
    ap.add_argument("--model_override", default=None,
                    help="local model dir (keeps basename-keyed artifacts; used "
                         "for Qwen whose HF weights are not cached)")
    args = ap.parse_args()

    b = args.ring_size
    r_list = ([float(x) for x in args.rs.split(",")] if args.rs
              else list(R_LIST_FULL))

    config = ptqmod.load_config(os.path.join(REPO, args.config))
    if args.model_override:
        config["model"]["name"] = args.model_override
    config = rd_ron.resolve_paths(config)
    for p in (config["paths"]["basis"], config["paths"]["rotation"]):
        assert os.path.exists(p), f"missing artifact: {p}"

    ptqmod.init_distributed_for_ptq_main_if_needed()
    transformers.set_seed(config["calibration"].get("seed", 0))
    model_name = config["model"]["name"]
    short = os.path.basename(model_name.rstrip("/"))
    print(f"START exp8 model={model_name} b={b} rs={r_list} "
          f"basis={os.path.basename(config['paths']['basis'])}", flush=True)

    # --- single forward: build_base(ring_r1=True) + collect_stats -----------
    tok = transformers.AutoTokenizer.from_pretrained(model_name)
    calib = get_wikitext2(nsamples=args.calib_samples,
                          seed=config["calibration"].get("seed", 0),
                          seqlen=2048, tokenizer=tok, eval_mode=False)
    cmodel = rv.build_base(config, r1_off=False, ring_r1=True, ring_size=b)
    cmodel.to(DEV)
    stats = rv.collect_stats(cmodel, calib, max_tokens=args.collect_tokens,
                             ring=b)
    del cmodel
    cleanup_memory()

    total_rings = sum(stats[n]["nr"] for n in stats)
    n_alloc_units = len(stats)
    print(f"stats units={n_alloc_units} total_rings={total_rings}", flush=True)

    spear = spearman_metrics(stats)
    print(f"SPEARMAN rho_idx.mean={spear['rho_idx']['mean']:.3f} "
          f"top1_tail={spear['top1_tail_hit']:.3f}", flush=True)

    results = {"measured": {}, "global_var": {}}
    jacc = {}
    budgets = {}
    for r in r_list:
        budget = int(round(r * total_rings))
        budgets[f"{r}"] = budget
        # shipped: measured unclamped; global_var clamped (rd_mmlu.build_newrecipe)
        ch_m = rv.measured_alloc(stats, budget, total_rings)
        clamp_m = any(len(ch_m[n]) >= stats[n]["nr"] for n in ch_m)
        ch_g_raw = rv.global_var_alloc(stats, budget, total_rings)
        clamp_g = any(len(ch_g_raw[n]) >= stats[n]["nr"] for n in ch_g_raw)
        ch_g = rv.clamp_chosen(ch_g_raw, stats)

        mm = contiguity_metrics(ch_m, stats)
        gm = contiguity_metrics(ch_g, stats)
        mm["clamp_fired"] = clamp_m
        gm["clamp_fired"] = clamp_g
        mm["budget_rings"] = budget
        gm["budget_rings"] = budget
        results["measured"][f"{r}"] = mm
        results["global_var"][f"{r}"] = gm
        jacc[f"{r}"] = jaccard_and_khigh(ch_m, ch_g, stats)

        aa = mm["all_alloc"]
        dp = mm["down_proj"]
        print(f"r={r}: measured all_alloc non_contig="
              f"{aa['non_contig_layers']}/{aa['total_layers']} "
              f"({(aa['non_contig_rate'] or 0)*100:.1f}%) "
              f"down_fp8_rings={dp['fp8_rings']} | jaccard={jacc[f'{r}']['jaccard']:.4f}",
              flush=True)

    # raw per-layer stats for reproducibility
    stats_raw = {n: dict(short=short_name(n), layer=layer_idx(n),
                         nr=st["nr"], d=st["d"], ntok=st["ntok"],
                         deltaD=[float(x) for x in st["deltaD"]],
                         ring_var=[float(x) for x in st["ring_var"]])
                 for n, st in stats.items()}

    out = dict(
        meta=dict(model=model_name, short=short, ring_size=b,
                  total_rings=total_rings, n_alloc_units=n_alloc_units,
                  budgets=budgets, r_list=r_list,
                  basis=os.path.basename(config["paths"]["basis"]),
                  collect_tokens=args.collect_tokens,
                  calib_samples=args.calib_samples,
                  act_mse=dict(scale_search=qu_flag("ACT_MSE_SCALE_SEARCH"),
                               steps=qu_flag("ACT_MSE_STEPS"),
                               steps_up=qu_flag("ACT_MSE_STEPS_UP")),
                  env=dict(PROMIX_ACT_MSE=os.environ.get("PROMIX_ACT_MSE"),
                           PROMIX_ACT_MSE_FAST=os.environ.get("PROMIX_ACT_MSE_FAST"),
                           PROMIX_ACT_MSE_STEPS=os.environ.get("PROMIX_ACT_MSE_STEPS"),
                           PROMIX_ACT_MSE_STEPS_UP=os.environ.get("PROMIX_ACT_MSE_STEPS_UP"))),
        spearman=spear, results=results, jaccard=jacc, stats=stats_raw)

    os.makedirs(args.out_dir, exist_ok=True)
    out_path = os.path.join(args.out_dir, f"{short}_b{b}.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"WROTE {out_path}", flush=True)
    print("RD_CONTIG_DONE", flush=True)


def qu_flag(name):
    from promix.quantize import quant_utils as qu
    return getattr(qu, name, None)


if __name__ == "__main__":
    main()
