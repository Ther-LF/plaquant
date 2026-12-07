"""Task 3 — THE VALIDITY GATE for rate-distortion mixed-precision allocation.

Compares three per-Linear FP8/FP4 allocations at a MATCHED average FP8
ring-fraction, in the cheapest regime (R1-off = pure PCA, identity main
rotation), and reports wikitext-2 PPL for each:

  (A) uniform       : every Linear K_high = 1/8 * d          (current shipped)
  (B) variance-proxy: adaptive.derive_khigh on per-ring activation variance,
                      tau tuned so mean FP8 == target                (energy proxy)
  (C) measured-MSE  : adaptive.allocate_by_budget on per-ring MEASURED ΔD
                      (D_fp4 - D_fp8) of the R1-off-rotated activations

GATE (spec §9, plan Task 3): PASS iff PPL(C) < PPL(B) AND PPL(C) <= PPL(A).
FAIL iff C ≈ B ≈ A (measured-MSE allocation buys nothing over the proxy).

This is a MEASUREMENT experiment (no pytest asserts) — the verdict is the PPL
comparison. It reuses the proven R1-off build (round11_sensitivity) and the
reorder + weight-permute + GPTQ-edriven machinery (ablation_acc_per_bit) so no
new quantization logic is introduced; the only thing that varies across A/B/C
is WHICH 64-rings each Linear routes to FP8.

o_proj is held at uniform 1/8 in ALL THREE configs (controlled constant): its
per-head PCA rotation uses the reorder path already, and re-selecting its rings
would entangle the comparison; keeping it fixed isolates the signal on the
q/k/v/gate/up/down_proj units that are reallocated.
"""
import argparse
import json
import os
import sys
import time

import torch

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "promix", "scripts"))

import transformers

import ablation_acc_per_bit as abl  # proven reorder + GPTQ-edriven helpers
from promix.utils import DEV, cleanup_memory
from promix.eval import ptq as ptqmod
from promix.eval.evaluator import evaluate_ppl
from promix.eval.data import get_wikitext2
from promix.quantize import quant_utils as qu
from promix.quantize import gptq as gptqmod
from promix.models.loader import load_model, install_column_order_hooks
from promix.quantize.fuse_norm import fuse_layer_norms
from promix.quantize.rotation import fuse_basis_to_model, rearrange_columns
from promix.quantize.quant_utils import add_actquant, find_qlayers, ActQuantWrapper
from promix.quantize.kv_quant import setup_k_quant
from promix.quantize.adaptive import (
    ring_mse, ring_deltaD, allocate_by_budget, masks_to_khigh, derive_khigh,
    build_oproj_macro_groups, allocate_by_budget_atomic,
    build_oproj_column_order, compute_avg_fp8_stats,
)

RING = 64
# Legacy 6-projection pool (o_proj excluded and held at uniform 1/8).
ALLOC = ("q_proj", "k_proj", "v_proj", "gate_proj", "up_proj", "down_proj")
# Unified 7-projection pool (all Transformer linear projections, incl. o_proj).
ALLOC_7PROJ = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def _is_alloc_target(name, alloc_oproj=False):
    short = name.split(".")[-1]
    targets = ALLOC_7PROJ if alloc_oproj else ALLOC
    return ".layers." in name and short in targets


# ---------------------------------------------------------------------------
# Model build (mirrors round11_sensitivity.build_model up to GPTQ, R1-off).
# ---------------------------------------------------------------------------
def build_base(config, r1_off, ring_r1=False, ring_size=64,
               ring_r2=False, head_block=32, alloc_oproj=False):
    model = load_model(config["model"]["name"], dtype=torch.float16)
    fuse_layer_norms(model)
    fuse_basis_to_model(model, basis_path=config["paths"]["basis"],
                        rotation_path=config["paths"]["rotation"],
                        high_fraction=0.125, low_fraction=0.0,
                        identity_main_rotation=r1_off, ring_r1=ring_r1,
                        ring_size=ring_size, ring_r2=ring_r2,
                        head_block=head_block)
    if not alloc_oproj:
        rearrange_columns(model, high_fraction=0.125, low_fraction=0.0,
                          o_proj_pca=config["quantize"].get("o_proj_pca", "per_head"))
    cleanup_memory()
    add_actquant(model)
    ptqmod.setup_down_proj_hadamard(model)
    install_column_order_hooks(model)
    return model


# ---------------------------------------------------------------------------
# Collect R1-off-rotated activation statistics (per-ring ΔD + per-ring variance)
# for the reallocated Linears, via forward-pre hooks on the inner nn.Linear
# (= post-online-Hadamard for down_proj, pre-quant for all). No GPTQ: fp16
# weights give the clean rotated calibration activation the allocation reads.
# ---------------------------------------------------------------------------
@torch.no_grad()
def collect_stats(model, calib, max_tokens=4096, ring=RING,
                  alloc_oproj=False, head_block=32):
    qlayers = find_qlayers(model, layers=[ActQuantWrapper])
    acc = {}
    handles = []

    def make_hook(name, out_features):
        is_oproj = alloc_oproj and name.split(".")[-1] == "o_proj"
        blk = head_block if is_oproj else ring

        def hook(_module, inp):
            x = inp[0]
            if x.dim() == 3:
                x = x.reshape(-1, x.shape[-1])
            x = x.detach().float()
            st = acc.get(name)
            d = x.shape[1]
            if st is None:
                nb = d // blk
                st = dict(n=0, e4=torch.zeros(nb), e8=torch.zeros(nb),
                          csum=torch.zeros(d), csq=torch.zeros(d), d=d,
                          nb=nb, blk=blk, nr=d // ring, is_oproj=is_oproj,
                          out_features=out_features)
                acc[name] = st
            if st["n"] >= max_tokens:
                return
            take = min(x.shape[0], max_tokens - st["n"])
            x = x[:take]
            q4 = qu.fake_quantize_nvfp4(x)
            q8 = qu.fake_quantize_mxfp8(x)
            e4 = (x - q4).pow(2).reshape(take, st["nb"], blk).sum(dim=(0, 2))
            e8 = (x - q8).pow(2).reshape(take, st["nb"], blk).sum(dim=(0, 2))
            st["e4"] += e4.cpu()
            st["e8"] += e8.cpu()
            st["csum"] += x.sum(0).cpu()
            st["csq"] += x.pow(2).sum(0).cpu()
            st["n"] += take
        return hook

    for name, w in qlayers.items():
        if _is_alloc_target(name, alloc_oproj=alloc_oproj):
            out_f = int(w.module.weight.shape[0])
            handles.append(w.module.register_forward_pre_hook(make_hook(name, out_f)))

    model.eval()
    for batch in calib:
        ids = batch[0].to(DEV)
        model(ids)
        if all(acc.get(n, {"n": 0})["n"] >= max_tokens
               for n, w in qlayers.items() if _is_alloc_target(n, alloc_oproj=alloc_oproj)):
            break
    for h in handles:
        h.remove()

    stats = {}
    for name, st in acc.items():
        n = max(st["n"], 1)
        blk = st["blk"]
        mse4 = st["e4"] / (n * blk)
        mse8 = st["e8"] / (n * blk)
        dd_raw = mse4 - mse8
        mean = st["csum"] / n
        var = (st["csq"] / n - mean.pow(2)).clamp_min(0)
        if st["is_oproj"]:
            sub_var = var.reshape(st["nb"], blk).mean(dim=1)
            macro_dd, macro_subs_dd = build_oproj_macro_groups(dd_raw, ring, head_block=blk)
            macro_var, macro_subs_var = build_oproj_macro_groups(sub_var, ring, head_block=blk)
            stats[name] = dict(
                deltaD=macro_dd, ring_var=macro_var,
                sub_deltaD=dd_raw, sub_var=sub_var,
                macro_subs_deltaD=macro_subs_dd, macro_subs_var=macro_subs_var,
                head_block=blk, nr=st["nr"], d=st["d"],
                out_features=st["out_features"], ntok=st["n"],
            )
        else:
            ring_var = var.reshape(st["nr"], ring).mean(dim=1)
            stats[name] = dict(
                deltaD=dd_raw, ring_var=ring_var, nr=st["nr"], d=st["d"],
                out_features=st["out_features"], ntok=st["n"],
            )
    return stats


# ---------------------------------------------------------------------------
# Allocations (all at matched total FP8-ring budget over the ALLOC units).
# ---------------------------------------------------------------------------
def uniform_rings(stats):
    """K_high = round(1/8 * d) in rings, per reallocated Linear."""
    return {n: int(round(0.125 * stats[n]["d"] / RING)) for n in stats}


def variance_alloc(stats, budget_rings):
    """Per-layer energy-threshold proxy: derive_khigh on each Linear's
    ascending-sorted per-ring variance, single global tau tuned to the budget.
    Returns {name: set(fp8 ring indices)} (highest-variance rings)."""
    names = list(stats)

    def count_for(name, tau):
        v = stats[name]["ring_var"]
        v_asc, _ = torch.sort(v)                 # ascending -> tail = high var
        return derive_khigh(v_asc, tau, align=1, hidden_dim=stats[name]["nr"])

    def total(tau):
        return sum(count_for(n, tau) for n in names)

    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if total(mid) < budget_rings:
            lo = mid
        else:
            hi = mid
    tau = hi
    chosen = {}
    for n in names:
        c = count_for(n, tau)
        topk = torch.topk(stats[n]["ring_var"], c).indices.tolist() if c > 0 else []
        chosen[n] = set(topk)
    return chosen, tau


def measured_alloc(stats, budget_rings, total_rings):
    """Global ΔD single-threshold allocation via allocate_by_budget."""
    names = list(stats)
    dd = [stats[n]["deltaD"] for n in names]
    target = budget_rings / total_rings
    masks = allocate_by_budget(dd, target_mean_fp8=target)
    chosen = {}
    for n, m in zip(names, masks):
        chosen[n] = set(torch.nonzero(m).flatten().tolist())
    return chosen


def global_var_alloc(stats, budget_rings, total_rings):
    """ATC27 Exp6: GLOBAL ranking by per-ring activation L2 variance (not
    measured ΔD). Reuses the identical cross-layer allocate_by_budget ranker
    (metric-agnostic) with ring_var as the score — isolates "global vs
    per-layer" from "ΔD vs variance proxy". Variance is already collected in
    collect_stats (ring_var), so no extra measurement pass."""
    names = list(stats)
    scores = [stats[n]["ring_var"] for n in names]
    target = budget_rings / total_rings
    masks = allocate_by_budget(scores, target_mean_fp8=target)
    chosen = {}
    for n, m in zip(names, masks):
        chosen[n] = set(torch.nonzero(m).flatten().tolist())
    return chosen


def uniform_alloc(stats, budget_frac, metric="ring_var"):
    """ATC27 Exp6: PER-LAYER fixed-fraction allocation (ResQ-style). Each
    Linear independently upgrades its own top round(r*nr) highest-variance
    rings to MXFP8 — NO cross-layer ranking. Isolates "per-layer uniform"
    as the control vs the global allocators above."""
    chosen = {}
    for n, st in stats.items():
        k = int(round(budget_frac * st["nr"]))
        if k <= 0:
            chosen[n] = set()
            continue
        v = torch.as_tensor(st[metric])
        chosen[n] = set(torch.topk(v, k).indices.tolist())
    return chosen


def _build_oproj_orders_from_chosen(stats, chosen, macro_key):
    oproj_orders = {}
    for name, st in stats.items():
        if name.split(".")[-1] != "o_proj" or macro_key not in st:
            continue
        oproj_orders[name] = build_oproj_column_order(
            st[macro_key], chosen.get(name, set()), st["head_block"], st["d"]
        )
    return oproj_orders


def measured_alloc_7proj(stats, budget_frac):
    """Unified 7-proj unclamped global deltaD allocation with atomic siblings."""
    names = list(stats)
    scores = [stats[n]["deltaD"] for n in names]
    masks = allocate_by_budget_atomic(scores, names, target_mean_fp8=budget_frac)
    chosen = {n: set(torch.nonzero(m).flatten().tolist()) for n, m in zip(names, masks)}
    return chosen, _build_oproj_orders_from_chosen(stats, chosen, "macro_subs_deltaD")


def global_var_alloc_7proj(stats, budget_frac):
    """Unified 7-proj unclamped global ring_var allocation with atomic siblings."""
    names = list(stats)
    scores = [stats[n]["ring_var"] for n in names]
    masks = allocate_by_budget_atomic(scores, names, target_mean_fp8=budget_frac)
    chosen = {n: set(torch.nonzero(m).flatten().tolist()) for n, m in zip(names, masks)}
    return chosen, _build_oproj_orders_from_chosen(stats, chosen, "macro_subs_var")


def uniform_alloc_7proj(stats, budget_frac, metric="ring_var"):
    """Unified 7-proj unclamped per-layer fixed-fraction allocation."""
    chosen = uniform_alloc(stats, budget_frac, metric=metric)
    macro_key = "macro_subs_deltaD" if metric == "deltaD" else "macro_subs_var"
    return chosen, _build_oproj_orders_from_chosen(stats, chosen, macro_key)


def clamp_chosen(chosen, stats):
    """rd-densesweep: keep >=1 NVFP4 (low) ring per Linear so K_low is never 0.
    A fully-FP8 Linear crashes the two-level NVFP4 weight quantizer (empty
    `amax` reduce) and the fused kernel rejects K_low==0 (pack_weight_mixed /
    plugin assert). At high budgets the global deltaD threshold can fill a
    small Linear completely; we drop its lowest-deltaD FP8 ring(s) back to
    NVFP4, so budget_frac=1.0 realizes "all-but-one-ring MXFP8" (honest
    near-pure-FP8 endpoint; pure MXFP8 has no fused-kernel path). Identity
    at the shipped 1/8 budget (no Linear is full there). Mirrors
    rd_sweep._clamp_chosen."""
    for name, S in chosen.items():
        nr = stats[name]["nr"]
        if len(S) >= nr:
            dd = stats[name]["deltaD"]
            drop = len(S) - (nr - 1)
            for r in sorted(S, key=lambda r: float(dd[r]))[:drop]:
                S.discard(r)
    return chosen


# ---------------------------------------------------------------------------
# Apply an allocation to a freshly-built base model (reorder + weight-permute +
# GPTQ-edriven tag + activation override), run GPTQ, configure, KV, return model.
# ---------------------------------------------------------------------------
def build_eval(config, r1_off, chosen, ring_r1=False, ring_size=64,
               ring_r2=False, head_block=32, alloc_oproj=False, oproj_orders=None):
    """chosen = None -> uniform shipped path. Else {name: set(fp8 ring idx)}."""
    model = build_base(config, r1_off, ring_r1=ring_r1, ring_size=ring_size,
                       ring_r2=ring_r2, head_block=head_block, alloc_oproj=alloc_oproj)

    override = {}
    if chosen is not None:
        for name, w in find_qlayers(model, layers=[ActQuantWrapper]).items():
            if not _is_alloc_target(name, alloc_oproj=alloc_oproj):
                continue
            S = chosen.get(name, set())
            nr = w.module.weight.shape[1] // ring_size
            if oproj_orders is not None and name in oproj_orders:
                order = oproj_orders[name].to(w.module.weight.device)
                kh = len(S) * ring_size
            else:
                non_s = [r for r in range(nr) if r not in S]
                s_lst = [r for r in range(nr) if r in S]
                ring_order = non_s + s_lst
                order = torch.cat([torch.arange(r * ring_size, (r + 1) * ring_size)
                                   for r in ring_order]).to(w.module.weight.device)
                kh = len(s_lst) * ring_size
            W = w.module.weight.data
            w.module.weight.data = W[:, order].contiguous()
            w._column_order = order
            w.reorder_before_quant = True
            w.module._edriven_khigh = int(kh)
            override[name] = int(kh)
        model._rd_khigh_override = override

    gptq_restore = abl.patch_gptq_edriven() if chosen is not None else None
    try:
        ptqmod.run_gptq_if_enabled(model, config, DEV)
    finally:
        if gptq_restore is not None:
            gptqmod.GPTQ.__init__ = gptq_restore

    ptqmod.configure_quantizers(model, config)
    setup_k_quant(model, config, basis_path=config["paths"]["basis"],
                  rotation_path=config["paths"]["rotation"],
                  ring_r2=ring_r2, head_block=head_block)
    return model


def avg_fp8_stats(model):
    """Realized channel- and parameter-weighted FP8 stats over all 7 target Linears."""
    info = []
    for name, w in find_qlayers(model, layers=[ActQuantWrapper]).items():
        short = name.split(".")[-1]
        if ".layers." not in name or short not in ALLOC_7PROJ:
            continue
        q = w.quantizer
        if not isinstance(getattr(q, "bits", None), str):
            continue
        N, K = int(w.module.weight.shape[0]), int(w.module.weight.shape[1])
        info.append((name, N, K, int(q.high_bits_length)))
    return compute_avg_fp8_stats(info)


def avg_fp8_param_fraction(model):
    """Realized parameter/FLOPs-weighted FP8 fraction over all 7 target Linears."""
    st = avg_fp8_stats(model)
    return st["avg_fp8_param"], st["hi_params"], st["tot_params"]


def avg_fp8_fraction(model):
    """Realized mean FP8 fraction = total FP8 activation channels / total
    channels over ALL 7 target Linears (reads the configured quantizers)."""
    st = avg_fp8_stats(model)
    return st["avg_fp8_ch"], st["hi_ch"], st["tot_ch"]


def eval_ppl(model, config):
    model.to(DEV)
    model.seqlen = config["eval"]["max_length"]
    tok = transformers.AutoTokenizer.from_pretrained(config["model"]["name"])
    testloader = get_wikitext2(seed=config["calibration"].get("seed", 0),
                               seqlen=model.seqlen, tokenizer=tok, eval_mode=True)
    bs = config["eval"]["batch_size"]
    return float(evaluate_ppl(model, testloader, DEV, batch_size=bs))


def bf16_bridge(config):
    """Pure bf16 baseline (no rotation, no quant) — must reproduce 3B=7.82."""
    model = transformers.AutoModelForCausalLM.from_pretrained(
        config["model"]["name"], torch_dtype=torch.bfloat16).to(DEV)
    return eval_ppl(model, config)


def resolve_paths(config):
    """Force the EXISTING, proven R1-off artifacts (per-head PCA basis) and the
    local model, regardless of which 3B config file was passed. The mxfp8-nvfp4
    config points at a basis that was never generated; the fp-perhead
    `-Llama-3.2-3B` basis/rotation + local model are what exist on disk and are
    what round11_sensitivity's R1-off path uses."""
    name = config["model"]["name"]
    short = "Llama-3.2-3B" if "3B" in name or "3b" in name else os.path.basename(name)
    local = "/home/luofan/models/Llama-3.2-3B"
    if "3B" in name and os.path.isdir(local):
        config["model"]["name"] = local
    rotdir = os.path.dirname(config["paths"]["rotation"])
    config["paths"]["basis"] = os.path.join(rotdir, f"U-wikitext-512-{short}.bin")
    config["paths"]["rotation"] = os.path.join(
        rotdir, f"R-high-0.125-low-0.0-sparse-0.0-{short}.bin")
    config["quantize"]["o_proj_pca"] = "per_head"   # matches the existing basis
    config["quantize"]["high_fraction"] = 0.125
    return config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--r1_off", action="store_true")
    ap.add_argument("--target_mean_fp8", type=float, default=0.125)
    ap.add_argument("--collect_tokens", type=int, default=4096)
    ap.add_argument("--calib_samples", type=int, default=16)
    ap.add_argument("--calib_seed", type=int, default=None,
                    help="E6 error bars: override the calibration seed "
                         "(set_seed + calib loader + GPTQ). Wiki eval is the "
                         "full test set (seed-independent).")
    ap.add_argument("--out", default="/home/luofan/RD_VALIDITY.json")
    args = ap.parse_args()

    config = ptqmod.load_config(os.path.join(REPO, args.config))
    config = resolve_paths(config)
    for p in (config["paths"]["basis"], config["paths"]["rotation"]):
        assert os.path.exists(p), f"missing artifact: {p}"

    ptqmod.init_distributed_for_ptq_main_if_needed()
    if args.calib_seed is not None:
        config["calibration"]["seed"] = args.calib_seed
    transformers.set_seed(config["calibration"].get("seed", 0))

    print(f"START rd_validity r1_off={args.r1_off} target={args.target_mean_fp8} "
          f"model={config['model']['name']} basis={os.path.basename(config['paths']['basis'])}",
          flush=True)

    results = {"meta": dict(r1_off=args.r1_off, target=args.target_mean_fp8,
                            calib_seed=config["calibration"].get("seed", 0),
                            model=config["model"]["name"],
                            basis=os.path.basename(config["paths"]["basis"]),
                            act_mse=qu.ACT_MSE_SCALE_SEARCH,
                            weight_mse=qu.WEIGHT_MSE_SCALE_SEARCH,
                            weight_two_level=qu.WEIGHT_TWO_LEVEL)}

    # --- bf16 bridge (sanity: must reproduce ~7.82) --------------------------
    t0 = time.time()
    ppl_bf16 = bf16_bridge(config)
    print(f"BF16_BRIDGE ppl={ppl_bf16:.4f} ({time.time()-t0:.0f}s)", flush=True)
    results["bf16_bridge"] = ppl_bf16
    cleanup_memory()

    # --- collect R1-off rotated activation stats -----------------------------
    tok = transformers.AutoTokenizer.from_pretrained(config["model"]["name"])
    calib = get_wikitext2(nsamples=args.calib_samples,
                          seed=config["calibration"].get("seed", 0),
                          seqlen=2048, tokenizer=tok, eval_mode=False)
    cmodel = build_base(config, args.r1_off)
    cmodel.to(DEV)
    stats = collect_stats(cmodel, calib, max_tokens=args.collect_tokens)
    del cmodel
    cleanup_memory()

    total_rings = sum(stats[n]["nr"] for n in stats)
    uni = uniform_rings(stats)
    budget_rings = sum(uni.values())            # exact matched budget
    print(f"ALLOC units={len(stats)} total_rings={total_rings} "
          f"budget_fp8_rings={budget_rings} "
          f"(target_frac={budget_rings/total_rings:.4f})", flush=True)

    chosen_var, tau = variance_alloc(stats, budget_rings)
    chosen_mse = measured_alloc(stats, budget_rings, total_rings)
    n_var = sum(len(v) for v in chosen_var.values())
    n_mse = sum(len(v) for v in chosen_mse.values())
    print(f"VARIANCE tau={tau:.4f} fp8_rings={n_var}", flush=True)
    print(f"MEASURED fp8_rings={n_mse}", flush=True)
    # overlap of the two allocations (how much they actually differ)
    overlap = sum(len(chosen_var[n] & chosen_mse[n]) for n in stats)
    print(f"VAR∩MSE ring overlap={overlap}/{budget_rings} "
          f"({overlap/max(budget_rings,1)*100:.1f}%)", flush=True)
    results["alloc"] = dict(total_rings=total_rings, budget_rings=budget_rings,
                            tau=tau, n_var=n_var, n_mse=n_mse, overlap=overlap)

    configs = [("A_uniform", None), ("B_variance", chosen_var),
               ("C_measured", chosen_mse)]
    for tag, chosen in configs:
        t0 = time.time()
        model = build_eval(config, args.r1_off, chosen)
        frac, hi, tot = avg_fp8_fraction(model)
        ppl = eval_ppl(model, config)
        dt = time.time() - t0
        print(f"RESULT {tag} ppl={ppl:.4f} avg_fp8={frac:.4f} "
              f"({hi}/{tot} ch) ({dt:.0f}s)", flush=True)
        results[tag] = dict(ppl=ppl, avg_fp8=frac, hi_ch=hi, tot_ch=tot)
        del model
        cleanup_memory()

    a = results["A_uniform"]["ppl"]
    b = results["B_variance"]["ppl"]
    c = results["C_measured"]["ppl"]
    gate_pass = (c < b) and (c <= a + 1e-6)
    results["gate"] = dict(A=a, B=b, C=c, bf16=ppl_bf16,
                           verdict="PASS" if gate_pass else "FAIL")
    print("=" * 64, flush=True)
    print(f"GATE  bf16={ppl_bf16:.3f} | A_uniform={a:.4f}  "
          f"B_variance={b:.4f}  C_measured={c:.4f}", flush=True)
    print(f"GATE  C<B: {c < b}  C<=A: {c <= a + 1e-6}  -> "
          f"{'PASS' if gate_pass else 'FAIL'}", flush=True)
    print("=" * 64, flush=True)

    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"WROTE {args.out}", flush=True)
    print("RD_VALIDITY_DONE", flush=True)


if __name__ == "__main__":
    main()
