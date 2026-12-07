"""JIT loader for the SM120 exts inside the vLLM venv (torch 2.13 / py3.12).

Loads only what PromixLinearMethod needs per forward:
  cd  codesign_fused_ext      fused dual-format GEMM + load-time SF prepack
  qpf quant_pack_float_ext    fused float->packed codes + interleaved SF

Build flags mirror promix/eval/full_network_realkernel.py (including the
act-MSE defaults, which live in compile flags) so the vLLM path quantizes
activations EXACTLY like the promix reference. First build takes minutes and is
cached under TORCH_EXTENSIONS_DIR (keyed by torch version).
"""

import os

_HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(_HERE, "..", ".."))
KERN = os.path.join(REPO, "kernels", "mixed_gemm_sm120")
CUTLASS = os.path.join(REPO, "third_party", "cutlass")

_cache = {}


def act_mse_cflags():
    """MUST stay in sync with promix/eval/full_network_realkernel.act_mse_cflags
    (duplicated here to avoid importing promix.eval.* in the vLLM venv)."""
    if os.environ.get("PROMIX_ACT_MSE", "1") == "0":
        return []
    fast = 0 if os.environ.get("PROMIX_ACT_MSE_FAST", "1") == "0" else 1
    steps = int(os.environ.get("PROMIX_ACT_MSE_STEPS", "3"))
    steps_up = int(os.environ.get("PROMIX_ACT_MSE_STEPS_UP", "0"))
    return ["-DPROMIX_ACT_MSE=1", f"-DPROMIX_ACT_MSE_FAST={fast}",
            f"-DPROMIX_ACT_MSE_STEPS={steps}",
            f"-DPROMIX_ACT_MSE_STEPS_UP={steps_up}"]


def _std_flag():
    """torch >= 2.13 headers require C++20 (GB10 torch 2.14); older torch
    (Pro6000 2.11) keeps c++17 so its build caches stay byte-stable."""
    import torch
    v = tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2])
    return "-std=c++20" if v >= (2, 13) else "-std=c++17"


def load_kernels():
    """Returns (cd, qpf). Cached per process."""
    if "cd" in _cache:
        return _cache["cd"], _cache["qpf"]
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "12.0a")
    # Keep the venv's ext cache separate from the container base env's: both are
    # py3.12+cu130 so the default cache dir name collides across torch versions.
    import torch
    os.environ.setdefault(
        "TORCH_EXTENSIONS_DIR",
        os.path.expanduser(f"~/.cache/torch_ext_promix_{torch.__version__.split('+')[0]}"))
    from torch.utils.cpp_extension import load
    inc = [KERN, os.path.join(CUTLASS, "include"),
           os.path.join(CUTLASS, "tools/util/include"),
           os.path.join(CUTLASS, "examples/common")]
    flags = [_std_flag(), "--expt-relaxed-constexpr", "--expt-extended-lambda", "-O3"]
    cd = load(name="codesign_fused_ext",
              sources=[os.path.join(KERN, "codesign_fused_ext.cu")],
              extra_include_paths=inc, extra_cuda_cflags=flags, verbose=False)
    qpf = load(name="quant_pack_float_ext",
               sources=[os.path.join(KERN, "quant_pack_float_ext.cu")],
               extra_include_paths=inc, extra_cuda_cflags=flags + act_mse_cflags(),
               verbose=False)
    _cache["cd"], _cache["qpf"] = cd, qpf
    return cd, qpf


def _load_ext(key, fname, extra_flags=(), with_inc=True, extra_ldflags=()):
    """Generic cached JIT load sharing load_kernels' build env."""
    if key in _cache:
        return _cache[key]
    load_kernels()  # ensures TORCH_CUDA_ARCH_LIST / TORCH_EXTENSIONS_DIR are set
    from torch.utils.cpp_extension import load
    inc = [KERN, os.path.join(CUTLASS, "include"),
           os.path.join(CUTLASS, "tools/util/include"),
           os.path.join(CUTLASS, "examples/common")] if with_inc else []
    flags = [_std_flag(), "--expt-relaxed-constexpr", "--expt-extended-lambda", "-O3"]
    mod = load(name=fname.replace(".cu", ""),
               sources=[os.path.join(KERN, fname)],
               extra_include_paths=inc,
               extra_cuda_cflags=flags + list(extra_flags),
               extra_ldflags=list(extra_ldflags) or None, verbose=False)
    _cache[key] = mod
    return mod


def load_smallm():
    """vllm-perf r2 lever 1: small-M fused-GEMM config variants (128x64 tiles).
    Returns None when disabled via PROMIX_SMALLM=0 (restores the fixed 128x128
    all-M behavior)."""
    if os.environ.get("PROMIX_SMALLM", "1") == "0":
        return None
    return _load_ext("sm", "cd_smallm_ext.cu")


def load_qpfm():
    """vllm-perf r2 lever 2c: single-launch fused NVFP4+MXFP8 activation pack
    (quant_pack_float_mixed) — halves the per-Linear pack launch count.
    Bit-exact to the two-launch qpf path (verbatim device quant code).
    Disabled via PROMIX_QPFM=0. Must carry the same act-MSE flags as qpf."""
    if os.environ.get("PROMIX_QPFM", "1") == "0":
        return None
    return _load_ext("qpfm", "quant_pack_fused_ext.cu", extra_flags=act_mse_cflags())


def load_splitk():
    """vllm-perf r3 lever 1: stream-K/split-K dual-format fused GEMM
    (cd_splitk_ext) for the latency-bound small-M regime — partitions the
    UNION k-tile domain [NV | MX] across CTAs and reduces the shared FP32
    accumulator once via the CUTLASS SM90 stream-K workspace fixup.
    Disabled via PROMIX_SPLITK=0 (routing additionally gated by the measured
    per-shape window table in mixed_linear)."""
    if os.environ.get("PROMIX_SPLITK", "1") == "0":
        return None
    return _load_ext("sk", "cd_splitk_ext.cu")


def load_norm_pack():
    """vllm-perf r3 lever 2: fused vLLM-RMSNorm + NVFP4/MXFP8 quant/pack
    producer (vllm_rms_quant_pack_ext). The norm stage is a bit-exact replica
    of vLLM's fused_add_rms_norm CUDA kernel (same vec8 loops, cub BlockReduce,
    block-size rule), the pack stage is the verbatim qpf device code.
    MEASURED NET-NEGATIVE AT DECODE, DEFAULT-OFF (PROMIX_NORM_FUSE=1 opts in):
    the fused kernel beats the [CUDA-norm + qpfm] chain standalone (1.04-1.11x
    at M<=64, norm_pack_probe) but the REAL unfused baseline lowers the norm to
    inductor-NATIVE triton fused with neighboring elementwise ops — same-session
    serve isolation (iso*_nf vs iso*_nonf, r3) measured decode TPOT +3.8..+4.0%
    (3B) / +1.0..+1.6% (8B) at b1/b4 with ~0 contribution at b8/16, vs only
    -1..-2% prefill TTFT. Opt-in may pay on prefill-heavy workloads; it also
    requires VLLM_DISABLE_COMPILE_CACHE=1 (the vLLM AOT compile cache key does
    not see the out-of-tree pass, so a cached unfused graph silently bypasses
    the fusion). Must carry the same act-MSE flags as qpf."""
    if os.environ.get("PROMIX_NORM_FUSE", "0") != "1":
        return None
    return _load_ext("vrq", "vllm_rms_quant_pack_ext.cu", extra_flags=act_mse_cflags())


def load_cd_bias():
    """vllm-perf r5 lever 2: GEMM epilogue output-cast (+bias) fold
    (codesign_fused_bias_ext, the round-26 lever-A ext). The r5 prefill
    decomposition profile measured the per-Linear `D.to(fp16)` cast at 3.3 ms
    (3B) / 6.8 ms (8B) per L2048 prefill step (112/128 direct_copy launches —
    12% of kernel time); the ext folds it into the GEMM epilogue as
    half(float(bf16(acc)) + float(bias)), BIT-IDENTICAL to the two-step
    bf16-store + .to(fp16) (+ bias) path (bias-less layers use an internal
    zero buffer; r26 probe bit-gated). Disabled via PROMIX_CAST_FOLD=0.
    Routing: only outside the r2/r3 small-M/split-K windows (those exts keep
    their measured wins + the small cast)."""
    if os.environ.get("PROMIX_CAST_FOLD", "1") == "0":
        return None
    return _load_ext("cdb", "codesign_fused_bias_ext.cu")


def load_fk_smallk():
    """KDA-GB10 round 10: ForgeKernel-evolved dual-phase fused GEMM
    (fk_smallk_ext) for the GB10 small-K / output-write-bound window. Its
    structural win is the epilogue: the whole output tile is staged in smem and
    one bulk TMA store group is left in flight ACROSS tile boundaries, so the
    DRAM write stream overlaps the next tile's mainloop (the recon-measured
    failure mode of the shipping kernel at these shapes was a serialized
    write + mainloop sum). Same packed-code inputs and physical SF layout as
    every codesign entry (run_prepacked). Only built/used on <=72-SM SM12x
    devices via the measured _FK_TABLE_GB10 windows in mixed_linear.
    Disabled via PROMIX_FK=0; a failed build (non-SM12x toolchain) returns
    None and the shipping routes are untouched."""
    if os.environ.get("PROMIX_FK", "1") == "0":
        return None
    try:
        return _load_ext("fk", "fk_smallk_ext.cu", extra_ldflags=["-lcuda"])
    except Exception:
        return None


def load_fk_spg():
    """KDA-4 r17: ForgeKernel-evolved SINGLE-phase NVFP4 GEMM (fk_spg_ext) for
    the GB10 r=0 (pure-NVFP4) column — the regime the dual-phase fk kernel
    cannot serve (it requires K_high >= 128). Evolved by the promix_spg_nvfp4
    run against the shipping castfold kernel (confirmed e2e 1.07-1.19x on its
    task shapes); the merge entry (run_prepacked) consumes the pipeline's
    physical 32_4_4 SF buffers directly (verified byte-exact index remap), so
    steady state is ONE launch, CUDA-graph capturable. Routed only inside the
    measured _FK_SPG_TABLE_GB10 windows (low-SM gate). Disabled via
    PROMIX_FK=0; a failed build returns None (shipping routes untouched)."""
    if os.environ.get("PROMIX_FK", "1") == "0":
        return None
    try:
        return _load_ext("fkspg", "fk_spg_ext.cu", extra_ldflags=["-lcuda"])
    except Exception:
        return None


def load_had_pack():
    """vllm-perf r2 lever 2a: fused online-Hadamard + NVFP4/MXFP8 quant/pack for
    the down_proj input (hadamard_pack_mixed / hadamard28_pack_mixed).
    MEASURED NEGATIVE (r2_pack_probe.json, graph-replay): the fused one-CTA-per-
    row kernel LOSES to the fast_hadamard_transform fp16 kernel + qpfm chain —
    3B K=8192 0.82-0.97x, 8B K=14336 0.26-0.34x — so it is DEFAULT-OFF
    (PROMIX_HAD_PACK=1 opts in for experiments). Numerics were green (bit-exact
    vs the fp32-trait reference, GEMM cos >= 0.99998 vs the current chain); the
    loss is pure kernel efficiency: FHT's dedicated fp16 kernel is ~4x faster
    than the hpk transform stage at these shapes. Returns (hpk, hpk28)."""
    if os.environ.get("PROMIX_HAD_PACK", "0") != "1":
        return None, None
    hpk = _load_ext("hpk", "hadamard_pack_ext.cu", extra_flags=act_mse_cflags())
    hpk28 = _load_ext("hpk28", "hadamard28_pack_ext.cu", extra_flags=act_mse_cflags())
    return hpk, hpk28


def load_naive_baseline():
    """ATC27 Exp7 Part B: stock-CUTLASS naive two-launch baseline ext
    (naive_cutlass_baseline_ext). Two 100%-official SM120 block-scaled GEMMs —
    NVFP4 (example 79a) for the low slice + MXFP8xMXFP8 (example 79c builder
    config, both operands mx_float8_t) with the official epilogue residual-add
    (beta=1, source=Y_low) for the high slice + reduction. Only loaded when
    PROMIX_NAIVE_TWO_LAUNCH=1 (the Table-5 Row-1 measured baseline); default
    OFF returns None so production never builds/uses it."""
    if os.environ.get("PROMIX_NAIVE_TWO_LAUNCH", "0") != "1":
        return None
    return _load_ext("naive_base", "naive_cutlass_baseline_ext.cu")


def load_decode_gemv():
    """Decode GEMV ext (vllm-perf r1): weight-only W4A16 / legacy W4A4 GEMVs for
    small-M (captured decode batch) steps. Returns None when disabled via
    PROMIX_DECODE_GEMV=0 (restores the Phase-2/3 all-M fused-GEMM behavior).
    Cached per process; same build env as load_kernels."""
    if os.environ.get("PROMIX_DECODE_GEMV", "1") == "0":
        return None
    if "dg" in _cache:
        return _cache["dg"]
    load_kernels()  # ensures TORCH_CUDA_ARCH_LIST / TORCH_EXTENSIONS_DIR are set
    from torch.utils.cpp_extension import load
    flags = [_std_flag(), "--expt-relaxed-constexpr", "--expt-extended-lambda", "-O3"]
    dg = load(name="decode_gemv_ext",
              sources=[os.path.join(KERN, "decode_gemv_ext.cu")],
              extra_cuda_cflags=flags, verbose=False)
    _cache["dg"] = dg
    return dg
