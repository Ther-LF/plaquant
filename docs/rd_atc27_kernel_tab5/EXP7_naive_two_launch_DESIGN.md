# ATC27 Exp7 Part B — `PROMIX_NAIVE_TWO_LAUNCH` design (read-only investigation)

Target: Table 5 Row 1 "Naive two-launch GEMM (measured)" must be a REAL vLLM
run, not analytic. Add a read-only eval env switch to the forward path.

## 1. Where the single fused kernel is called in forward()

Dispatch chain (vLLM apply -> opaque custom op -> MixedQuantLinear.forward):

- `promix/vllm_integ/plugin.py:428` `PromixLinearMethod.apply()` ->
  `torch.ops.vllm.promix_linear(x, layer.promix_handle)` (plugin.py:432).
  Escape hatch `PROMIX_EAGER_APPLY=1` (plugin.py:68) calls `_apply_eager` directly.
- `promix/vllm_integ/ops.py:48` `_promix_linear(x, handle)` -> registry `"run"` ->
  `PromixLinearMethod._apply_eager` (plugin.py:394) -> `mql(x)` (plugin.py:426).
- `promix/quantize/mixed_linear.py:760` **`MixedQuantLinear.forward(self, x)`** —
  THIS is the forward to patch. Today it routes marlin / gemv / else, and the
  "else" (mixed GEMM) is:
    - `mixed_linear.py:794` `A_lo,pSFA_lo,A_hi,pSFA_hi = self._pack_activation(x2d)`
    - `mixed_linear.py:795` `return self._gemm(A_lo,pSFA_lo,A_hi,pSFA_hi,M)...`
  The single fused dual-format launch is inside `_gemm` (mixed_linear.py:663),
  ultimately `cd.fused_gemm_prepacked(...)` (mixed_linear.py:750) or the
  cast-fold / splitk / smallm variants.

Everything runs INSIDE the opaque `torch.ops.vllm.promix_linear` op, so ALL
Python branching in `forward` happens at op-execution time — Dynamo never
traces it (ops.py docstring lines 10-14). Every existing route (`gemv_route`,
`marlin_route`, `_smallm_cfg`, `_splitk_cfg`) already branches on static
`self.N/self.K/self.K_high` + static-per-captured-graph `M`. The new switch
follows the exact same capture-safe pattern.

## 2. Template: how PROMIX_DECODE_GEMV is read

- Read site: `promix/vllm_integ/kernels.py:217`
  `if os.environ.get("PROMIX_DECODE_GEMV", "1") == "0": return None`
  (`load_decode_gemv()`), i.e. env read ONCE at load, returns the ext module or
  `None`.
- Wired at `promix/vllm_integ/plugin.py:234` `dg = load_decode_gemv()` and passed
  into `MixedQuantLinear(..., dg=dg, ...)` (plugin.py:328). The constructor stores
  `self._dg = dg` (mixed_linear.py:415); `gemv_route()` (mixed_linear.py:837)
  gates on `self._dg is not None`. So "env -> None-or-module at load -> static
  bool on the layer -> branch in forward" is the template.

New switch mirrors this with default OFF:
`os.environ.get("PROMIX_NAIVE_TWO_LAUNCH", "0") == "1"` read ONCE, cached as a
static bool on the layer (`self._naive_two_launch`).

## 3. Existing ops to reuse

Loaded module `cd` = `codesign_fused_ext` (kernels.py:60, `load_kernels()`), stored
`self._cd` (mixed_linear.py:412). Relevant entry points (verified in
`kernels/mixed_gemm_sm120/codesign_fused_ext.cu`):

PURE NVFP4 GEMM (low slice), prepacked, g on epilogue alpha — ALREADY USED:
  `cd.single_nvfp4_gemm_prepacked(A, physSFA, B, physSFB, M, N, K, alpha=1.0) -> bf16[M,N]`
  (ext line 741 / pybind 797). Called today at mixed_linear.py:691.

PURE MXFP8 GEMM (high slice), prepacked: **DOES NOT EXIST in `cd`.**
  - `GemmSingle = FusedKernel<false>` (ext line 339) is hardwired to phase-1
    `ForkNV` / NVFP4 (ext lines 716-722, `arguments.mainloop_nv=...; K_high=0`).
    No MXFP8 single-phase entry. The class even refuses pure-MXFP8 layers
    (mixed_linear.py:388 `if self.K_low == 0: raise ValueError(...)`).
  - Standalone exts exist but are NOT loaded by the plugin and take NATURAL
    (non-interleaved) SF, doing their own fill internally:
      `mxfp8_gemm_ext.cu:193` `mxfp8_gemm(A,SFA,B,SFB,M,N,K) -> bf16`
      `nvfp4_gemm_ext.cu:192`  `nvfp4_gemm(A_packed,SFA,B_packed,SFB,M,N,K) -> bf16`

Activation quant + pack (per format), prepacked/interleaved — reuse as-is:
  `self._pack_activation(x2d)` (mixed_linear.py:544) returns
  `(A_lo_packed, pSFA_lo, A_hi_bytes, pSFA_hi)`. When `self._qpfm is None`
  (Row 1 sets `PROMIX_QPFM=0`) it takes the TWO-LAUNCH qpf path
  (mixed_linear.py:574-585): two separate kernels
    `qpf.quant_pack_float_fp4(x2d, M, N, K_low_pad, row_stride=K, col_off=0, K_valid=K_low)`
    `qpf.quant_pack_float_fp8(x2d, M, N, K_high_pad, row_stride=K, col_off=K_low, K_valid=K_high)`
  i.e. the "independent NVFP4 pack + independent MXFP8 pack" the spec asks for.
  (`qpfm.quant_pack_float_mixed` at mixed_linear.py:572 is the FUSED single-launch
  pack — must NOT be used on the naive path.)

Per-tensor weight global `self.g_w` (mixed_linear.py:397) rides the GEMM epilogue
alpha; shared across low+high (shared-g checkpoint, enforced plugin.py:267).

## 4. Where K_low/K_high live and static-ness

On the layer object (`MixedQuantLinear`), set once in `__init__`:
  - `self.K_low` (mixed_linear.py:369), `self.K_high` (370)   [NOTE: capital K,
    not `k_low/k_high` as the spec text wrote]
  - `self.K_low_pad` (380), `self.K_high_pad` (385)  <- the PHYSICAL GEMM widths
    (128-pad); GEMM + qpf pack use `_pad`, logical slicing uses K_low/K_high.
  - `self.is_pure_nvfp4 = (self.K_high == 0)` (376)  <- static.
Mirror on the vLLM layer at plugin.py:192 `layer.promix_K_low, layer.promix_K_high`.
All derived from checkpoint `k_high[prefix]` (plugin.py:187-192), fixed before any
compile/capture. 100% static at graph-capture time -> branching on them is
capture-safe (same guarantee the shipped routes already rely on).

## 5. Exact branch to add (reviewable pseudocode, real fn names)

### 5a. Constructor flag (mixed_linear.py `__init__`, near line 397)
```python
# ATC27 Exp7 Part B: read-only measured two-launch baseline (Table 5 Row 1).
# Env read ONCE here (mirrors load_decode_gemv's PROMIX_DECODE_GEMV); default
# OFF => zero impact on production. Static bool => capture-safe branch.
self._naive_two_launch = os.environ.get("PROMIX_NAIVE_TWO_LAUNCH", "0") == "1"
```

### 5b. Early return at the TOP of forward() (mixed_linear.py:760, right after M)
```python
def forward(self, x):
    in_shape = x.shape
    x2d = x.reshape(-1, in_shape[-1])
    M = x2d.shape[0]
    if self._naive_two_launch:                       # Table 5 Row 1
        return self._forward_naive_two_launch(x2d, in_shape, M)
    ...                                              # existing marlin/gemv/else
```
Placed BEFORE marlin/gemv so the baseline is pure two-launch GEMM (Row 1 env
also disables those: DECODE_GEMV=0, MARLIN unset, SMALLM=0, SPLITK=0, CAST_FOLD=0).

### 5c. The two-launch body (new method)
```python
def _forward_naive_two_launch(self, x2d, in_shape, M):
    """ATC27 Exp7 Part B measured 'naive two-launch' baseline. Unfused pack +
    separate NVFP4 (low) / MXFP8 (high) GEMM launches + HBM add. Branches ONLY
    on static self.is_pure_nvfp4 / self.K_high -> CUDA-graph + torch.compile safe
    (runs inside the opaque promix_linear op; same pattern as every route)."""
    # (1) unfused activation prep: TWO independent pack launches (qpf path).
    #     Row-1 env sets PROMIX_QPFM=0 so _pack_activation already takes the
    #     two-launch qpf branch; assert to make the baseline explicit.
    assert self._qpfm is None, "naive two-launch requires PROMIX_QPFM=0"
    A_lo, pSFA_lo, A_hi, pSFA_hi = self._pack_activation(x2d)

    if self.is_pure_nvfp4:                           # K_high==0: ONE NVFP4 GEMM
        Y = self._cd.single_nvfp4_gemm_prepacked(    #   (no empty kernel -> fair)
            A_lo, pSFA_lo, self.W_lo_packed, self.physSFB_lo,
            M, self.N, self.K_low_pad, self.g_w)     # bf16 [M,N], g in alpha
    else:                                            # mixed: TWO GEMMs + HBM add
        # Launch 1: NVFP4 low slice (g folded via epilogue alpha)
        Y_lo = self._cd.single_nvfp4_gemm_prepacked(
            A_lo, pSFA_lo, self.W_lo_packed, self.physSFB_lo,
            M, self.N, self.K_low_pad, self.g_w)     # bf16 [M,N]
        # Launch 2: MXFP8 high slice (g folded via epilogue alpha)
        Y_hi = self._cd.single_mxfp8_gemm_prepacked( # <-- NEW ext entry (see 6)
            A_hi, pSFA_hi, self.W_hi_bytes, self.physSFB_hi,
            M, self.N, self.K_high_pad, self.g_w)    # bf16 [M,N]
        # Launch 3: HBM elementwise add
        Y = Y_lo + Y_hi
    D = Y.to(self.out_dtype)                         # bf16 -> fp16 (Row-2 numerics class)
    if self.bias is not None:
        D = D + self.bias.to(D.dtype)
    return D.reshape(*in_shape[:-1], self.N)
```
Note on g/rounding: fused does `g*(acc_lo+acc_hi)` in one epilogue; two-launch
does `round(g*acc_lo)+round(g*acc_hi)` — algebraically equal, cosine ~1.0, well
within the |PPL(Row1)-PPL(Row5)| <= 0.02 gate. This IS the honest naive impl.

## 6. The ONE missing piece: `single_mxfp8_gemm_prepacked`

There is no prepacked single-phase MXFP8 GEMM. Two ways to supply the high-slice
launch; (A) is recommended (bit-faithful, reuses the exact prepacked buffers).

(A) RECOMMENDED — add `cd.single_mxfp8_gemm_prepacked` to
    `codesign_fused_ext.cu` as a mirror of `cd_single_nvfp4_gemm_prepacked`
    (ext line 741): define a second single-phase adapter whose phase-1 collective
    is `ForkMX`/`BSConfigMX` instead of `ForkNV`:
      using FusedKernelMX = CodesignFusedKernel<Shape, ForkMX, ForkNV, Epilogue, /*Dual=*/false>;
      using GemmSingleMX  = GemmUniversalAdapter<FusedKernelMX>;
      // body identical to single_nvfp4, swap make_mainloop_args_pre<ForkMX,BSConfigMX>,
      //   K%32 check, pass M,N,K_high_pad, alpha=g_w.
    Consumes the SAME `A_hi` packed bytes, interleaved `pSFA_hi`, and the
    load-time-prepacked `physSFB_hi` the fused kernel already uses -> the high
    result is numerically identical to the fused phase-2. RISK to validate: the
    SM120 tile/SF-atom config is tuned for NV-phase-1; confirm the MX-phase-1
    single instantiation builds and is byte/cosine-correct (khigh0_probe.py style
    gate). ~40 lines of CUDA, no Python-side plumbing beyond the forward branch.

(B) NO-NEW-CUDA fallback — load the standalone `mxfp8_gemm` (+ `nvfp4_gemm`) exts
    via a new `load_naive_two_launch()` in kernels.py (gated by the same env),
    which take NATURAL (non-interleaved) act+weight SF and do their own fill. This
    requires: keeping `weight_lo_scale`/`weight_hi_scale` resident when NAIVE is
    on (they are deleted at plugin.py:383-386), and producing NATURAL activation
    SF (quantize_nvfp4_spec/quantize_mxfp8_spec + `cd.quant_pack_fp4(..,ilv=False)`),
    which drags in the slow torch quantizers. Lower fidelity + more plumbing;
    only pick this if touching the .cu is undesirable.

## 7. Wiring the flag (plugin side, optional but cleaner)

`self._naive_two_launch` is read inside `MixedQuantLinear.__init__`, so NO plugin
change is strictly required. If you prefer the kernels.py symmetry, add a trivial
`load_naive_two_launch()` returning a bool and thread it to the constructor like
`dg`; not necessary for option (A).

## 8. How it is benched (so the switch can be exercised)

- Serving: `promix/vllm_integ/bench_serve.py` (one vLLM 0.32 engine per config,
  graphs+compile ON, prefix caching OFF). Row env is applied per-process; e.g.
  `PROMIX_DECODE_GEMV=0 PROMIX_NAIVE_TWO_LAUNCH=1 ... python -m
  promix.vllm_integ.bench_serve --model <ckpt> --batches 128 --cases 128:1024
  --prefill-len 2048 ...`. TPOT/TTFT/tok-s emitted per case (bench_serve.py:128-136).
- The Table 5 ladder driver is `promix/vllm_integ/run_buildup_perf.sh`: add a
  Row-1 step `S1="PROMIX_DECODE_GEMV=0 PROMIX_NAIVE_TWO_LAUNCH=1 PROMIX_SMALLM=0
  PROMIX_SPLITK=0 PROMIX_QPFM=0 PROMIX_GATHER_PACK=0 PROMIX_CAST_FOLD=0
  PROMIX_MARLIN=0 PROMIX_MARLIN_HI=0"` and a `serve_step $ck pb_${m}_s1_naive "$S1"`
  before `s2_fused_r0`. (The existing S2..S6 already map Rows 2-5.)
- PPL equivalence gate (Row1 vs Row5, <=0.02): run the repo's served-WikiText-2
  PPL path on both envs; the bf16-store+fp16-cast numerics class of 5c matches
  Row 5, so the gate is expected to pass by construction.
