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
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import torch

from promix.quantize.adaptive import compute_avg_fp8_stats

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "promix", "scripts"))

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


def _oproj_physical_subblocks(S, st, metric="deltaD"):
    """Map selected o_proj macro-group indices back to physical 32-ch sub-block IDs."""
    key = "macro_subs_deltaD" if metric == "deltaD" else "macro_subs_var"
    macro_subs = st.get(key)
    if macro_subs is None:
        return None
    phys = set()
    for m in S:
        phys.update(macro_subs[m])
    return phys


def allocation_bit_stats(chosen, stats):
    """Compute channel- and parameter-weighted FP8 fractions and linear bits from chosen + stats."""
    layers_info = []
    for name, st in stats.items():
        d = int(st["d"])
        nr = int(st["nr"])
        out_f = int(st.get("out_features", d))
        k_high = len(chosen.get(name, set())) * (d // nr)
        layers_info.append((name, out_f, d, k_high))
    return compute_avg_fp8_stats(layers_info)


def oproj_per_head_histogram(chosen, stats, head_dim=128, metric="deltaD"):
    """Compute per-head FP8 sub-block counts & global histogram across all o_proj layers."""
    per_layer = {}
    global_hist = {}
    for name, st in stats.items():
        if short_name(name) != "o_proj":
            continue
        hb = int(st.get("head_block", 32))
        subs_per_head = head_dim // hb
        num_heads = int(st["d"]) // head_dim
        phys = _oproj_physical_subblocks(chosen.get(name, set()), st, metric=metric)
        if phys is None:
            continue
        counts = [0] * num_heads
        for s_idx in phys:
            h = s_idx // subs_per_head
            if 0 <= h < num_heads:
                counts[h] += 1
        l_hist = {}
        for c in counts:
            k = str(c)
            l_hist[k] = l_hist.get(k, 0) + 1
            global_hist[k] = global_hist.get(k, 0) + 1
        per_layer[name] = dict(
            layer=layer_idx(name),
            num_heads=num_heads,
            subs_per_head=subs_per_head,
            head_fp8_blocks=counts,
            histogram=l_hist,
            min_blocks=min(counts) if counts else 0,
            max_blocks=max(counts) if counts else 0,
        )
    return dict(head_dim=head_dim, global_histogram=global_hist, per_layer=per_layer)


# ---------------------------------------------------------------------------
# Contiguity metrics for one allocation {name: set(fp8 ring idx)}.
# ---------------------------------------------------------------------------
def contiguity_metrics(chosen, stats, oproj_orders=None, metric="deltaD"):
    has_oproj = any(short_name(n) == "o_proj" for n in stats)
    groups = {
        "pca_projs": PCA_PROJS,
        "down_proj": ("down_proj",),
        "all_alloc": PCA_PROJS + (("o_proj",) if has_oproj else ()) + ("down_proj",),
    }
    if has_oproj:
        groups["o_proj"] = ("o_proj",)
    per_layer = {}
    for name, S in chosen.items():
        nr = stats[name]["nr"]
        k = len(S)
        phys_sub = _oproj_physical_subblocks(S, stats[name], metric=metric)
        if oproj_orders is not None and name in oproj_orders:
            ord_t = oproj_orders[name]
            zg = bool(torch.equal(ord_t.cpu(), torch.arange(ord_t.numel(), dtype=ord_t.dtype)))
        elif phys_sub is not None:
            nb = stats[name]["d"] // int(stats[name].get("head_block", 32))
            zg = is_zero_gather(phys_sub, nb)
        else:
            zg = is_zero_gather(S, nr)
        if phys_sub is not None:
            nb = stats[name]["d"] // int(stats[name].get("head_block", 32))
            tail_flag = is_tail_block(phys_sub, nb)
            n_seg = num_segments(phys_sub)
        else:
            tail_flag = is_tail_block(S, nr)
            n_seg = num_segments(S)
        per_layer[name] = dict(
            short=short_name(name), layer=layer_idx(name), nr=nr, k=k,
            k_high=k * (stats[name]["d"] // nr),
            zero_gather=zg,
            mixed=(0 < k < nr), tail=tail_flag,
            num_segments=n_seg, rings=sorted(S))
        if phys_sub is not None:
            per_layer[name]["physical_subblocks"] = sorted(phys_sub)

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


def jaccard_overlap(ch_a, ch_b):
    """Global Jaccard overlap over all (layer_name, ring_idx) pairs."""
    keys = set(ch_a) | set(ch_b)
    inter = sum(len(ch_a.get(k, set()) & ch_b.get(k, set())) for k in keys)
    union = sum(len(ch_a.get(k, set()) | ch_b.get(k, set())) for k in keys)
    return inter / union if union else 1.0


def analyze_allocation_contiguity(stats, chosen, oproj_orders=None):
    """Structured summary of dual-denominator zero-gather rates and PCA rank alignment."""
    cm = contiguity_metrics(chosen, stats, oproj_orders=oproj_orders)
    sp = spearman_metrics(stats)
    out = {}
    for gname in ("pca_projs", "o_proj", "down_proj", "all_alloc"):
        if gname not in cm:
            continue
        g = cm[gname]
        out[gname] = {
            "all_layers": {
                "zero_gather": g["zero_gather_all"],
                "total": g["total_layers"],
                "zero_gather_rate": g["zg_rate_all"],
            },
            "mixed_only": {
                "zero_gather": g["zero_gather_mixed"],
                "total": g["mixed_layers"],
                "zero_gather_rate": g["zg_rate_mixed"],
            },
            "fp8_rings": g["fp8_rings"],
        }
    out["rank_alignment"] = {
        "spearman_deltaD_idx_mean": sp["rho_idx"]["mean"],
        "spearman_deltaD_var_mean": sp["rho_var"]["mean"],
        "top1_tail_hit_rate": sp["top1_tail_hit"],
        "top2_tail_hit_rate": sp["top2_tail_hit"],
    }
    return out


def jaccard_and_khigh(ch_m, ch_g, stats):
    """Channel-weighted physical Jaccard overlap and K_high agreement.

    For o_proj macro-groups (macro_subs_deltaD vs macro_subs_var), maps selected
    macro-group indices back to physical head_block sub-block IDs before
    intersecting so disjoint head/sub-block selections are never confounded by
    rank-index collisions. Standard rings are weighted by ring width (d // nr)
    and o_proj sub-blocks by head_block so every channel has equal weight.
    """
    inter_ch = union_ch = 0
    op_inter_ch = op_union_ch = 0
    khigh_agree = total = 0
    for name, st in stats.items():
        Sm, Sg = ch_m.get(name, set()), ch_g.get(name, set())
        phys_m = _oproj_physical_subblocks(Sm, st, metric="deltaD")
        phys_g = _oproj_physical_subblocks(Sg, st, metric="var")
        if phys_m is not None and phys_g is not None:
            hb = int(st.get("head_block", 32))
            ic = len(phys_m & phys_g) * hb
            uc = len(phys_m | phys_g) * hb
            inter_ch += ic
            union_ch += uc
            op_inter_ch += ic
            op_union_ch += uc
        else:
            rw = int(st["d"]) // int(st["nr"])
            inter_ch += len(Sm & Sg) * rw
            union_ch += len(Sm | Sg) * rw
        total += 1
        if len(Sm) == len(Sg):
            khigh_agree += 1
    out = dict(jaccard=(inter_ch / union_ch if union_ch else 1.0),
               khigh_agree_frac=(khigh_agree / total if total else None),
               khigh_agree_layers=khigh_agree, total_layers=total)
    if op_union_ch > 0:
        out["oproj_jaccard"] = op_inter_ch / op_union_ch
    return out


def main():
    import transformers
    from promix.utils import DEV, cleanup_memory
    from promix.eval import ptq as ptqmod
    from promix.eval.data import get_wikitext2
    import rd_validity as rv
    import rd_ron

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ring_size", type=int, default=512)
    ap.add_argument("--unified_7proj", action="store_true",
                    help="use unified 7-proj ring_r2 + o_proj macro-grouping (unclamped)")
    ap.add_argument("--head_block", type=int, default=32)
    ap.add_argument("--collect_tokens", type=int, default=4096)
    ap.add_argument("--calib_samples", type=int, default=16)
    ap.add_argument("--rs", type=str, default=None,
                    help="comma list of r budgets; default full 7-point grid")
    ap.add_argument("--out_dir",
                    default="/home/luofan/plaquant/docs/rd_atc27_contiguity/data")
    ap.add_argument("--out", default=None,
                    help="explicit output JSON path (overrides --out_dir default filename)")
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
    print(f"START exp8 model={model_name} b={b} unified_7proj={args.unified_7proj} "
          f"rs={r_list} basis={os.path.basename(config['paths']['basis'])}", flush=True)

    # --- single forward: build_base(ring_r1=True) + collect_stats -----------
    from promix.quantize.rotation import config_head_dim
    tok = transformers.AutoTokenizer.from_pretrained(model_name)
    calib = get_wikitext2(nsamples=args.calib_samples,
                          seed=config["calibration"].get("seed", 0),
                          seqlen=2048, tokenizer=tok, eval_mode=False)
    cmodel = rv.build_base(config, r1_off=False, ring_r1=True, ring_size=b,
                           ring_r2=args.unified_7proj, head_block=args.head_block,
                           alloc_oproj=args.unified_7proj)
    head_dim = config_head_dim(cmodel.config)
    cmodel.to(DEV)
    stats = rv.collect_stats(cmodel, calib, max_tokens=args.collect_tokens,
                             ring=b, alloc_oproj=args.unified_7proj,
                             head_block=args.head_block)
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
        if args.unified_7proj:
            ch_m, ord_m = rv.measured_alloc_7proj(stats, r)
            ch_g, ord_g = rv.global_var_alloc_7proj(stats, r)
            clamp_m = clamp_g = False
        else:
            ch_m = rv.measured_alloc(stats, budget, total_rings)
            clamp_m = any(len(ch_m[n]) >= stats[n]["nr"] for n in ch_m)
            ch_g_raw = rv.global_var_alloc(stats, budget, total_rings)
            clamp_g = any(len(ch_g_raw[n]) >= stats[n]["nr"] for n in ch_g_raw)
            ch_g = rv.clamp_chosen(ch_g_raw, stats)
            ord_m = ord_g = None

        mm = contiguity_metrics(ch_m, stats, oproj_orders=ord_m, metric="deltaD")
        gm = contiguity_metrics(ch_g, stats, oproj_orders=ord_g, metric="var")
        mm["clamp_fired"] = clamp_m
        gm["clamp_fired"] = clamp_g
        mm["budget_rings"] = budget
        gm["budget_rings"] = budget
        mm.update(allocation_bit_stats(ch_m, stats))
        gm.update(allocation_bit_stats(ch_g, stats))
        if args.unified_7proj:
            mm["oproj_head_histogram"] = oproj_per_head_histogram(
                ch_m, stats, head_dim=head_dim, metric="deltaD")
            gm["oproj_head_histogram"] = oproj_per_head_histogram(
                ch_g, stats, head_dim=head_dim, metric="var")
        results["measured"][f"{r}"] = mm
        results["global_var"][f"{r}"] = gm
        jacc[f"{r}"] = jaccard_and_khigh(ch_m, ch_g, stats)

        aa = mm["all_alloc"]
        dp = mm["down_proj"]
        print(f"r={r}: measured all_alloc non_contig="
              f"{aa['non_contig_layers']}/{aa['total_layers']} "
              f"({(aa['non_contig_rate'] or 0)*100:.1f}%) "
              f"bits={mm['avg_linear_bits']:.3f} "
              f"down_fp8_rings={dp['fp8_rings']} | jaccard={jacc[f'{r}']['jaccard']:.4f}",
              flush=True)

    # raw per-layer stats for reproducibility
    stats_raw = {}
    for n, st in stats.items():
        entry = dict(short=short_name(n), layer=layer_idx(n),
                     nr=st["nr"], d=st["d"],
                     out_features=int(st.get("out_features", st["d"])),
                     ntok=st["ntok"],
                     deltaD=[float(x) for x in st["deltaD"]],
                     ring_var=[float(x) for x in st["ring_var"]])
        if "sub_deltaD" in st:
            entry["head_block"] = int(st.get("head_block", args.head_block))
            entry["sub_deltaD"] = [float(x) for x in st["sub_deltaD"]]
            entry["sub_var"] = [float(x) for x in st["sub_var"]]
            entry["macro_subs_deltaD"] = [list(g) for g in st["macro_subs_deltaD"]]
            entry["macro_subs_var"] = [list(g) for g in st["macro_subs_var"]]
        stats_raw[n] = entry

    out = dict(
        meta=dict(model=model_name, short=short, ring_size=b,
                  unified_7proj=args.unified_7proj, head_block=args.head_block,
                  head_dim=head_dim,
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

    if args.out:
        out_path = args.out
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    else:
        os.makedirs(args.out_dir, exist_ok=True)
        suffix = "_7proj" if args.unified_7proj else ""
        out_path = os.path.join(args.out_dir, f"{short}_b{b}{suffix}.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"WROTE {out_path}", flush=True)
    print("RD_CONTIG_DONE", flush=True)


def qu_flag(name):
    from promix.quantize import quant_utils as qu
    return getattr(qu, name, None)


if __name__ == "__main__":
    main()
