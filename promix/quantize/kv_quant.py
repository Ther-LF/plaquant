"""KV cache quantization — online rotation + mixed-precision quantization for K cache.

K cache: requires runtime rotation (RoPE blocks fuse), then per-head mixed 4/8-bit.
V cache: handled by out_quantizer on v_proj (already in quant_utils.py).
"""

import copy
import functools
import math
import types

import torch
import torch.nn as nn

from promix.quantize.quant_utils import (
    ActQuantizer, AsymSTEQuantize, STEQuantize, _quant_enabled, get_minq_maxq,
    kv_fp_high_length,
)
from promix.utils import HadamardTransform, config_head_dim


class WeightQuantizer(nn.Module):
    """Weight/matrix quantizer supporting per-channel, MSE optimization, and INT output."""

    def __init__(self, shape=1):
        super().__init__()
        self.register_buffer("maxq", torch.tensor(0))
        self.register_buffer("scale", torch.zeros(shape))
        self.register_buffer("zero", torch.zeros(shape))

    def configure(self, bits, perchannel=False, sym=True, mse=False,
                  norm=2.4, grid=100, maxshrink=0.8):
        self.bits = bits
        self.perchannel = perchannel
        self.sym = sym
        self.mse = mse
        self.norm = norm
        self.grid = grid
        self.maxshrink = maxshrink
        # When bits is the string identifier "mxfp8" / "nvfp4" (block-scaled
        # FP), skip the INT maxq computation entirely. Block scales are
        # computed inside the spec-derived fake_quantize_* helpers; there's
        # no per-channel scale fitting at the WeightQuantizer level for FP.
        if isinstance(bits, str):
            return
        if sym:
            self.maxq = torch.tensor(2 ** (bits - 1) - 1)
        else:
            self.maxq = torch.tensor(2**bits - 1)

    def ready(self):
        return torch.any(self.scale != 0)

    def find_params(self, x, global_scale=None):
        if self.bits == 16:
            return
        # FP block-scaled formats: compute & freeze the per-row-per-block
        # scale up front. Section-11-style FP GPTQ then rounds each
        # column's Hessian-corrected value against the SAME frozen scale,
        # rather than recomputing the scale on every per-column round
        # (which is impossible anyway because per-column quant violates
        # block alignment). Mark `ready()` True by also setting a non-zero
        # `scale` buffer for legacy callers that only check that.
        if isinstance(self.bits, str):
            from promix.quantize import quant_utils as _qu
            from promix.quantize.quant_utils import (
                select_block_scales_mxfp8,
                select_block_scales_nvfp4,
            )
            # Round-6 two-level weight scale: stash the per-tensor global `g` so
            # the offline packer can store micro=eff/g in the SFB and carry `g`
            # on the fused-GEMM epilogue alpha. The NVFP4 low segment derives `g`;
            # the MXFP8 high segment reuses it (passed as `global_scale`).
            self.frozen_global = None
            if self.bits == "mxfp8":
                if _qu.WEIGHT_TWO_LEVEL and global_scale is not None:
                    xf = x.to(torch.float32)
                    *p, k = xf.shape
                    xb = xf.reshape(*p, k // 32, 32)
                    self.frozen_scales = _qu._weight_two_level_mxfp8_eff(
                        xb, xb.abs().amax(-1), global_scale)
                    self.frozen_global = global_scale
                else:
                    self.frozen_scales = select_block_scales_mxfp8(x, block_size=32)
                self.frozen_block_size = 32
            elif self.bits == "nvfp4":
                if _qu.WEIGHT_TWO_LEVEL:
                    xf = x.to(torch.float32)
                    *p, k = xf.shape
                    xb = xf.reshape(*p, k // 16, 16)
                    self.frozen_scales, self.frozen_global = _qu._weight_two_level_nvfp4_eff(
                        xb, xb.abs().amax(-1))
                else:
                    self.frozen_scales = select_block_scales_nvfp4(x, block_size=16)
                self.frozen_block_size = 16
            else:
                raise NotImplementedError(
                    f"WeightQuantizer.find_params: unknown FP format {self.bits!r}"
                )
            self.scale = torch.ones((x.shape[0], 1), device=x.device, dtype=x.dtype)
            self.zero = torch.zeros_like(self.scale)
            return
        dev = x.device
        self.maxq = self.maxq.to(dev)
        shape = x.shape

        if self.perchannel:
            x = x.flatten(1)
        else:
            x = x.flatten().unsqueeze(0)

        tmp = torch.zeros(x.shape[0], device=dev)
        xmin = torch.minimum(x.min(1)[0], tmp)
        xmax = torch.maximum(x.max(1)[0], tmp)

        if self.sym:
            xmax = torch.maximum(torch.abs(xmin), xmax).clamp(min=1e-5)
            self.scale = xmax / self.maxq
            self.zero = torch.zeros_like(self.scale)
        else:
            tmp = (xmin == 0) & (xmax == 0)
            xmin[tmp] = -1
            xmax[tmp] = 1
            self.scale = (xmax - xmin).clamp(min=1e-5) / self.maxq
            self.zero = torch.round(-xmin / self.scale)

        if self.mse:
            best = torch.full([x.shape[0]], float("inf"), device=dev)
            for i in range(int(self.maxshrink * self.grid)):
                p = 1 - i / self.grid
                xmin1 = p * xmin
                xmax1 = p * xmax
                if self.sym:
                    scale1 = xmax1 / self.maxq
                    zero1 = torch.zeros_like(scale1)
                    q = STEQuantize.apply(x, scale1.unsqueeze(1), self.maxq)
                else:
                    scale1 = (xmax1 - xmin1) / self.maxq
                    zero1 = torch.round(-xmin1 / scale1)
                    q = AsymSTEQuantize.apply(x, scale1.unsqueeze(1), zero1.unsqueeze(1), self.maxq)
                q -= x
                q.abs_()
                q.pow_(self.norm)
                err = torch.sum(q, 1)
                tmp = err < best
                if torch.any(tmp):
                    best[tmp] = err[tmp]
                    self.scale[tmp] = scale1[tmp]
                    self.zero[tmp] = zero1[tmp]

        if not self.perchannel:
            tmp = shape[0]
            self.scale = self.scale.repeat(tmp)
            self.zero = self.zero.repeat(tmp)

        shape = [-1] + [1] * (len(shape) - 1)
        self.scale = self.scale.reshape(shape)
        self.zero = self.zero.reshape(shape)

    def quantize_column_with_frozen_scale(self, w_col, col_idx):
        """Round one column to nearest FP representable using the frozen
        block scale set by `find_params(W)`. FP-only.

        Used by Section 11 GPTQ: the block scale is frozen up-front from
        the original (uncorrected) weight; the per-column Hessian-corrected
        value is then rounded against that frozen scale so block scales
        and Hessian correction compose cleanly.
        """
        from promix.quantize.quant_utils import quantize_column_with_frozen_scale
        if not isinstance(self.bits, str):
            raise RuntimeError(
                "quantize_column_with_frozen_scale is FP-only; got numeric bits "
                f"{self.bits!r}"
            )
        if not hasattr(self, "frozen_scales"):
            raise RuntimeError(
                "quantize_column_with_frozen_scale requires find_params(W) first"
            )
        return quantize_column_with_frozen_scale(
            w_col, self.frozen_scales, col_idx, fmt=self.bits
        )

    def quantize(self, x):
        # FP block-scaled formats: dispatch to the spec-derived fake
        # quantizer; no scale/maxq machinery used.
        if isinstance(self.bits, str):
            from promix.quantize.quant_utils import _apply_fp_format
            return _apply_fp_format(x, self.bits)
        if self.ready() and self.bits < 16:
            if self.sym:
                return STEQuantize.apply(x, self.scale, self.maxq)
            return AsymSTEQuantize.apply(x, self.scale, self.zero, self.maxq)
        return x

    def quantize_to_int(self, x):
        """Return raw integer values and scale/zero (INT path only).

        For FP block-scaled formats this is intentionally a no-op: real
        packing of FP weights into an INT-style buffer happens in the
        kernel-side weight packer, not at the GPTQ output stage. Returns
        (None, None, None) for FP so the caller skips integer storage and
        relies on `quantize()` (fake-FP) for fake-quant PPL eval.
        """
        if isinstance(self.bits, str):
            return None, None, None
        if self.ready() and self.bits < 16:
            scale = self.scale.to(x.device)
            if self.sym:
                q = torch.clamp(torch.round(x / scale), -(self.maxq + 1), self.maxq)
                return q.to(torch.int16), scale, torch.zeros_like(scale)
            else:
                zero = self.zero.to(x.device)
                q = torch.clamp(torch.round(x / scale) + zero, 0, self.maxq)
                return q.to(torch.int16), scale, zero
        return None, None, None


class QKRotationWrapper(nn.Module):
    """Wraps apply_rotary_pos_emb to add post-RoPE rotation and K quantization.

    After RoPE:
    1. Pre-quantize q,k to 8-bit (reduce rotation error)
    2. Rotate q,k by k_rotation (U_key_pos @ R2)
    3. Quantize K to mixed 4/8-bit per-head
    """

    def __init__(self, func, config, k_rotation, k_had, **kwargs):
        super().__init__()
        self.config = config
        num_heads = config.num_attention_heads
        model_dim = config.hidden_size
        head_dim = config_head_dim(config)
        self.num_kv_groups = num_heads // config.num_key_value_heads
        self.func = func
        self.k_quantizer = ActQuantizer()
        self.pre_rotation_quantizer = ActQuantizer()
        self.k_bits = 16
        self.k_rotation = k_rotation
        self.k_had = k_had

        if kwargs:
            self.k_bits = kwargs["k_bits"]
            self.k_groupsize = kwargs["k_groupsize"]
            self.high_bits_length = kwargs["high_bits_length"]

            self.k_quantizer.configure(
                bits=self.k_bits,
                groupsize=-1,
                sym=kwargs["k_sym"],
                clip_ratio=kwargs["k_clip_ratio"],
                high_bits_length=kwargs["high_bits_length"],
                high_bits=kwargs["k_bits_high"],
                low_bits_length=kwargs["low_bits_length"],
                low_bits=kwargs["k_bits_low"],
            )
            self.pre_rotation_quantizer.configure(
                bits=8,
                groupsize=-1,
                sym=kwargs["k_sym"],
            )

    def forward(self, *args, **kwargs):
        q, k = self.func(*args, **kwargs)
        dtype = q.dtype

        if self.k_had:
            q = (HadamardTransform.apply(q.float()) / math.sqrt(q.shape[-1])).to(dtype)
            k = (HadamardTransform.apply(k.float()) / math.sqrt(k.shape[-1])).to(dtype)
        else:
            self.pre_rotation_quantizer.find_params(q)
            q = self.pre_rotation_quantizer(q).to(dtype)
            q = torch.matmul(q, self.k_rotation.to(q))
            self.pre_rotation_quantizer.free()

            self.pre_rotation_quantizer.find_params(k)
            k = self.pre_rotation_quantizer(k).to(dtype)
            k = torch.matmul(k, self.k_rotation.to(k))

        (bsz, num_heads, seq_len, head_dim) = k.shape

        if self.k_groupsize == -1:
            token_wise_k = k.transpose(1, 2).reshape(-1, num_heads * head_dim)
            self.k_quantizer.find_params(token_wise_k)
            k = (
                self.k_quantizer(token_wise_k)
                .reshape((bsz, seq_len, num_heads, head_dim))
                .transpose(1, 2)
                .to(q)
            )
        else:
            per_head_k = k.contiguous().view(-1, head_dim)
            self.k_quantizer.find_params(per_head_k)
            k = (
                self.k_quantizer(per_head_k)
                .reshape((bsz, num_heads, seq_len, head_dim))
                .to(q)
            )

        self.pre_rotation_quantizer.free()
        self.k_quantizer.free()
        return q, k


def _copy_func_with_new_globals(f, globals=None):
    """Copy a function with new globals dict."""
    if globals is None:
        globals = f.__globals__
    g = types.FunctionType(
        f.__code__, globals, name=f.__name__,
        argdefs=f.__defaults__, closure=f.__closure__,
    )
    g = functools.update_wrapper(g, f)
    g.__module__ = f.__module__
    g.__kwdefaults__ = copy.copy(f.__kwdefaults__)
    return g


def add_qk_rotation_wrapper(module, function_name, **kwargs):
    """Inject QKRotationWrapper after apply_rotary_pos_emb in the attention forward.

    Uses monkeypatch: replaces the function in the method's globals so that
    when forward() calls apply_rotary_pos_emb(), it actually calls our wrapper.
    """
    original_method = getattr(module, "forward").__func__
    method_globals = dict(original_method.__globals__)
    wrapper = QKRotationWrapper(method_globals[function_name], **kwargs)
    method_globals[function_name] = wrapper
    new_method = _copy_func_with_new_globals(original_method, globals=method_globals)
    setattr(module, "forward", new_method.__get__(module))
    setattr(module, f"{function_name}_qk_rotation_wrapper", wrapper)


def setup_k_quant(model, config, basis_path, rotation_path,
                  ring_r2=False, head_block=32):
    """Setup K cache quantization with per-layer rotation + mixed-precision.

    Args:
        model: Model after fuse_basis + add_actquant
        config: YAML config dict
        basis_path: Path to U file
        rotation_path: Path to R file
        ring_r2: If True, use split-independent block-diagonal Hadamard R2
            of width ``head_block`` matching ``fuse_basis_to_model``.
    """
    qcfg = config['quantize']
    k_bits = qcfg.get('k_bits', 16)
    # Use the shared FP-aware predicate (`_quant_enabled`) instead of
    # a numeric `k_bits >= 16` comparison so string FP-format
    # identifiers like "nvfp4" don't TypeError. Skip behavior for
    # `k_bits == 16` (or any other numeric >= 16) is preserved
    # because `_quant_enabled(16)` is False.
    if not _quant_enabled(k_bits):
        return

    head_dim = config_head_dim(model.config)
    high_fraction = qcfg['high_fraction']
    low_fraction = qcfg.get('low_fraction', 0.0)
    if isinstance(k_bits, str):
        # FP block-scaled K cache (rd-kv4): align the per-head high segment
        # to the MXFP8/NVFP4 block grid (lever-6 blocker: int(head_dim*hf)
        # = 16 or 8 < the MXFP8 block of 32). Same policy knob as the
        # V path in configure_quantizers.
        high_bits_length = kv_fp_high_length(
            head_dim, high_fraction, qcfg.get('kv_fp_high', 'up'))
        low_bits_length = 0
    else:
        high_bits_length = int(high_fraction * head_dim)
        low_bits_length = int(low_fraction * head_dim)

    k_quant_config = {
        "k_bits": k_bits,
        "k_bits_high": qcfg['high_bits'],
        "k_bits_low": qcfg['low_bits'],
        "k_groupsize": qcfg.get('k_groupsize', 64),
        "k_sym": not qcfg.get('k_asym', True),
        "k_clip_ratio": 1.0,
        "high_bits_length": high_bits_length,
        "low_bits_length": low_bits_length,
    }

    U_cpk = torch.load(basis_path, weights_only=False)
    R_dict = torch.load(rotation_path, weights_only=False)

    # Build R2 for key rotation
    if ring_r2:
        from .ring_rotation import build_uniform_ring_R2
        R2 = build_uniform_ring_R2(head_dim, head_block=head_block).cuda().to(torch.float64)
    elif "R2_1" in R_dict:
        R2_1 = R_dict["R2_1"].cuda().to(torch.float64)
        R2_2 = R_dict["R2_2"].cuda().to(torch.float64)
        R2 = torch.block_diag(R2_1, R2_2)
        R2_0 = R_dict.get("R2_0")
        if R2_0 is not None:
            R2 = torch.block_diag(R2_0.cuda().to(torch.float64), R2)
    else:
        R2_1 = R_dict["model.layers.0.self_attn.R2_1"].cuda().to(torch.float64)
        R2_2 = R_dict["model.layers.0.self_attn.R2_2"].cuda().to(torch.float64)
        R2 = torch.block_diag(R2_1, R2_2)

    rope_function_name = "apply_rotary_pos_emb"
    layers = model.model.layers

    for idx, layer in enumerate(layers):
        # Per-layer key rotation = U_key_pos @ R2
        k_rotation = U_cpk[f"layer.{idx}.self_attn.key_pos"].cuda()

        # Handle per-layer R2 (trained format)
        if (not ring_r2) and ("R2_1" not in R_dict):
            r2_key = f"model.layers.{idx}.self_attn.R2_1"
            if r2_key in R_dict:
                R2_1 = R_dict[r2_key].cuda().to(torch.float64)
                R2_2 = R_dict[f"model.layers.{idx}.self_attn.R2_2"].cuda().to(torch.float64)
                R2 = torch.block_diag(R2_1, R2_2)

        k_rotation = torch.matmul(k_rotation, R2)

        # Quantize rotation matrix to INT8 (saves compute at runtime)
        quantizer = WeightQuantizer()
        quantizer.configure(8)
        quantizer.find_params(k_rotation)
        k_rotation = quantizer.quantize(k_rotation)

        add_qk_rotation_wrapper(
            layer.self_attn,
            rope_function_name,
            config=model.config,
            k_rotation=k_rotation,
            k_had=False,
            **k_quant_config,
        )
