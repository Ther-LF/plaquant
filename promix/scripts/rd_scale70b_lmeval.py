#!/usr/bin/env python3
"""ProMix-70B downstream harness: WikiText-2 + C4 + MMLU (lim25) + 0-shot (lim25).

Supports both legacy 6-proj and `--unified_7proj` (all 7/7 projections, ring_r2
head_block=32, unclamped atomic allocation, parameter-weighted bit reporting).
Builds via the offload-safe `rd_scale.py` flow, then dispatches the fake-quant
70B model across TWO 96 GB RTX Pro 6000 GPUs via `accelerate` for lm-eval HFLM.

Run inside container with /usr/bin/python (TF 4.48.1 + lm-eval 0.4.5),
CUDA_VISIBLE_DEVICES=6,7, PYTHONPATH=<repo>.
"""
from __future__ import annotations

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

MMLU_GROUPS = ("mmlu", "mmlu_humanities", "mmlu_other",
               "mmlu_social_sciences", "mmlu_stem")
ZS_TASKS = ["piqa", "arc_easy", "arc_challenge", "hellaswag",
            "winogrande", "lambada_openai"]
ZS_ACC_ONLY = {"winogrande", "lambada_openai"}


def extract_mmlu_70b(res):
    mm = {"groups": {}, "subtasks": {}}
    for k, v in res["results"].items():
        if k == "mmlu" or k.startswith("mmlu_"):
            (mm["groups"] if k in MMLU_GROUPS else mm["subtasks"])[k] = v.get("acc,none")
    ns = res.get("n-samples") or {}
    wsum = wtot = 0.0
    for k, a in mm["subtasks"].items():
        n = (ns.get(k) or {}).get("effective") or (ns.get(k) or {}).get("original")
        if a is not None and n:
            wsum += a * n
            wtot += n
    mm["micro_avg"] = (wsum / wtot) if wtot else None
    mm["n_subtasks"] = len(mm["subtasks"])
    mm["n_samples_total"] = int(wtot)
    return mm


def main():
    import transformers
    import rd_scale as S
    from promix.eval import ptq as ptqmod
    from promix.quantize import quant_utils as qu
    from promix.eval.data import get_wikitext2
    from promix.utils import cleanup_memory
    import rd_ron
    import rd_validity as rv

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--point", default=None)
    ap.add_argument("--ring_size", type=int, default=512)
    ap.add_argument("--unified_7proj", action="store_true",
                    help="unified 7-projection ring_r2 + o_proj global pool (unclamped)")
    ap.add_argument("--head_block", type=int, default=32)
    ap.add_argument("--alloc", default="measured",
                    choices=["measured", "global_var", "var_uniform", "none"])
    ap.add_argument("--budget_frac", type=float, default=0.125)
    ap.add_argument("--stats_cache", default=None,
                    help="optional path to cache/load offload stats .pt")
    ap.add_argument("--collect_tokens", type=int, default=4096)
    ap.add_argument("--calib_samples", type=int, default=16)
    ap.add_argument("--gptq_nsamples", type=int, default=512)
    ap.add_argument("--percdamp", type=float, default=0.01)
    ap.add_argument("--expect_wiki", type=float, default=None,
                    help="optional wikitext PPL reproduction gate (+/- 0.05)")
    ap.add_argument("--c4", action="store_true", help="also evaluate C4 PPL")
    ap.add_argument("--skip_zeroshot", action="store_true")
    ap.add_argument("--limit", type=int, default=25,
                    help="lm-eval per-task doc limit (default 25 => 1425 MMLU docs)")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    config = ptqmod.load_config(os.path.join(REPO, args.config))
    config = rd_ron.resolve_paths(config)
    config["calibration"]["nsamples"] = args.gptq_nsamples
    config["quantize"]["percdamp"] = args.percdamp
    ptqmod.init_distributed_for_ptq_main_if_needed()
    transformers.set_seed(config["calibration"].get("seed", 0))

    unified = bool(args.unified_7proj)
    hb = int(args.head_block)
    point = args.point or (
        f"70b_{'7proj' if unified else 'ring'}{args.ring_size}_{args.alloc}_r{args.budget_frac}"
    )

    results = {
        "meta": dict(
            point=point,
            model=config["model"]["name"],
            substrate="ring",
            ring_size=args.ring_size,
            unified_7proj=unified,
            head_block=hb,
            alloc=args.alloc,
            budget_frac=args.budget_frac,
            collect_tokens=args.collect_tokens,
            gptq_nsamples=args.gptq_nsamples,
            percdamp=args.percdamp,
            act_mse_steps=qu.ACT_MSE_STEPS,
            act_mse_steps_up=qu.ACT_MSE_STEPS_UP,
            weight_mse_steps=qu._MSE_STEPS,
            lm_eval_batch_size=args.batch,
            limit=args.limit,
            driver="rd_scale70b_lmeval (rd_scale build + 2-GPU dispatch HFLM)",
        )
    }

    def save():
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2)

    print("START", json.dumps(results["meta"]), flush=True)

    tok = transformers.AutoTokenizer.from_pretrained(config["model"]["name"])
    if args.alloc == "none":
        model = transformers.AutoModelForCausalLM.from_pretrained(
            config["model"]["name"], torch_dtype=torch.bfloat16
        )
    else:
        t0 = time.time()
        if args.stats_cache and os.path.exists(args.stats_cache):
            stats = torch.load(args.stats_cache, weights_only=False)
            print("STATS_CACHE loaded", args.stats_cache, flush=True)
        else:
            calib = get_wikitext2(
                nsamples=args.calib_samples,
                seed=config["calibration"].get("seed", 0),
                seqlen=2048,
                tokenizer=tok,
                eval_mode=False,
            )
            cmodel = rv.build_base(
                config, r1_off=False, ring_r1=True, ring_size=args.ring_size,
                ring_r2=unified, head_block=hb, alloc_oproj=unified,
            )
            stats = S.collect_stats_offload(
                cmodel, calib, max_tokens=args.collect_tokens,
                ring=args.ring_size, alloc_oproj=unified, head_block=hb,
            )
            del cmodel
            cleanup_memory()
            if args.stats_cache:
                os.makedirs(os.path.dirname(os.path.abspath(args.stats_cache)), exist_ok=True)
                tmp = args.stats_cache + f".tmp{os.getpid()}"
                torch.save(stats, tmp)
                os.replace(tmp, args.stats_cache)
                print("STATS_CACHE saved", args.stats_cache, flush=True)

        total_rings = sum(stats[n]["nr"] for n in stats)
        oproj_orders = None
        if unified:
            if args.alloc == "measured":
                chosen, oproj_orders = rv.measured_alloc_7proj(stats, args.budget_frac)
            elif args.alloc == "global_var":
                chosen, oproj_orders = rv.global_var_alloc_7proj(stats, args.budget_frac)
            else:
                chosen, oproj_orders = rv.uniform_alloc_7proj(stats, args.budget_frac)
        else:
            budget = int(round(args.budget_frac * total_rings))
            if args.alloc == "measured":
                chosen = rv.clamp_chosen(rv.measured_alloc(stats, budget, total_rings), stats)
            elif args.alloc == "global_var":
                chosen = rv.clamp_chosen(rv.global_var_alloc(stats, budget, total_rings), stats)
            else:
                chosen = rv.clamp_chosen(rv.uniform_alloc(stats, args.budget_frac), stats)
        nsel = sum(len(v) for v in chosen.values())
        results["alloc_meta"] = dict(
            total_rings=total_rings, sel_rings=nsel, budget_frac=args.budget_frac
        )
        print(f"ALLOC[{args.alloc},unified={unified}] sel={nsel}/{total_rings} "
              f"({time.time()-t0:.0f}s)", flush=True)
        save()

        t0 = time.time()
        model = rv.build_eval(
            config, r1_off=False, chosen=chosen, ring_r1=True,
            ring_size=args.ring_size, ring_r2=unified, head_block=hb,
            alloc_oproj=unified, oproj_orders=oproj_orders,
        )
        st = rv.avg_fp8_stats(model)
        results["avg_fp8"] = st["avg_fp8_ch"]
        results["avg_fp8_ch"] = st["avg_fp8_ch"]
        results["avg_fp8_param"] = st["avg_fp8_param"]
        results["avg_linear_bits"] = st["avg_linear_bits"]
        print(f"BUILT avg_fp8_ch={st['avg_fp8_ch']:.4f} "
              f"avg_fp8_param={st['avg_fp8_param']:.4f} "
              f"avg_linear_bits={st['avg_linear_bits']:.4f} ({time.time()-t0:.0f}s)",
              flush=True)
        save()

    t0 = time.time()
    ppl = S.eval_ppl_offload(model, config, "wikitext")
    results["wikitext"] = float(ppl)
    results["wiki_gate"] = float(ppl)
    print(f"WIKI={ppl:.4f} ({time.time()-t0:.0f}s)", flush=True)
    if args.expect_wiki is not None:
        results["wiki_gate_expect"] = args.expect_wiki
        if abs(ppl - args.expect_wiki) > 0.05:
            results["gate_status"] = "FAIL"
            save()
            sys.exit(f"GATE FAIL: got {ppl:.4f}, expected {args.expect_wiki:.4f}")
        results["gate_status"] = "PASS"
    save()

    if args.c4:
        t0 = time.time()
        c4 = S.eval_ppl_offload(model, config, "c4")
        results["c4"] = float(c4)
        print(f"C4={c4:.4f} ({time.time()-t0:.0f}s)", flush=True)
        save()

    t0 = time.time()
    from accelerate import dispatch_model, infer_auto_device_map
    model.tie_weights = lambda *a, **k: None
    cleanup_memory()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    dm = infer_auto_device_map(
        model, max_memory={0: "58GiB", 1: "88GiB"},
        no_split_module_classes=["LlamaDecoderLayer"],
    )
    print("DEVICE_MAP devices:", sorted(set(map(str, dm.values()))), flush=True)
    model = dispatch_model(model, device_map=dm)
    print(f"DISPATCHED ({time.time()-t0:.0f}s) "
          f"gpu0={torch.cuda.memory_allocated(0)/2**30:.1f}GB "
          f"gpu1={torch.cuda.memory_allocated(1)/2**30:.1f}GB", flush=True)

    from lm_eval.models.huggingface import HFLM
    from lm_eval import evaluator as lm_evaluator
    lm = HFLM(pretrained=model, tokenizer=tok, batch_size=args.batch)
    lm._device = torch.device("cuda:0")

    t0 = time.time()
    res = lm_evaluator.simple_evaluate(
        lm, tasks=["mmlu"], num_fewshot=5, batch_size=args.batch, limit=args.limit
    )
    mm = extract_mmlu_70b(res)
    results["mmlu_5shot"] = mm
    print(f"MMLU micro={mm['groups'].get('mmlu')} n={mm['n_samples_total']} "
          f"({time.time()-t0:.0f}s)", flush=True)
    save()

    if not args.skip_zeroshot:
        t0 = time.time()
        res = lm_evaluator.simple_evaluate(
            lm, tasks=ZS_TASKS, num_fewshot=0, batch_size=args.batch, limit=args.limit
        )
        zs, accs = {}, []
        for tname in ZS_TASKS:
            v = res["results"][tname]
            zs[tname] = {"acc": v.get("acc,none"), "acc_norm": v.get("acc_norm,none")}
            accs.append(v.get("acc,none") if tname in ZS_ACC_ONLY else v.get("acc_norm,none"))
        zs["average"] = sum(accs) / len(accs)
        results["zeroshot"] = zs
        print(f"ZEROSHOT AVG6={zs['average']:.4f} ({time.time()-t0:.0f}s)", flush=True)
        save()

    print("RDSCALE70B_LMEVAL_DONE", flush=True)


if __name__ == "__main__":
    main()
