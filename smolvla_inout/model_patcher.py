"""
model_patcher.py
----------------
Two patching systems for SmolVLA:

1. nn.Linear replacement (patch_model / unpatch_model)
   ─────────────────────────────────────────────────────
   Walks the module tree and replaces every nn.Linear with QuantLinear.
   Covers all weight-activation matmuls.

2. Attention score patching
   ─────────────────────────
   Two attention patchers, one per attention mechanism in SmolVLA:

   a) patch_attn_smolvla / unpatch_attn_smolvla
      Patches SmolVLMWithExpertModel.eager_attention_forward as an
      instance method via types.MethodType. This covers ALL VLM text
      and expert attention layers — they share a single method.

      Signature of the original:
        eager_attention_forward(self, attention_mask, batch_size, head_dim,
                                query_states, key_states, value_states)
      Inputs already have Q/K/V projected and reshaped; GQA expansion
      and the actual matmuls are done inside.

   b) patch_attn_idefics3_eager / unpatch_attn_idefics3_eager
      Patches transformers.models.idefics3.modeling_idefics3.eager_attention_forward
      at module level. Covers the SigLIP-based vision encoder.
      Signature matches SigLIP: (module, query, key, value, attention_mask,
                                  scaling, dropout, **kwargs)

QuantGroup — hardware-realistic ablation boundaries
----------------------------------------------------
  VISION        Idefics3 ViT vision encoder — independent forward pass
  TRANSFORMER   SmolVLM text model + expert — co-attention coupled
  LANGUAGE      SmolVLM text model only (software analysis)
  ACTION_EXPERT Action expert only (software analysis)
  ACTION_HEAD   Thin input/output projection MLPs at VLAFlowMatching root

Component tagging for SmolVLA
------------------------------
  VLAFlowMatching
  ├── vlm_with_expert: SmolVLMWithExpertModel
  │   ├── vlm: SmolVLMForConditionalGeneration
  │   │   └── model: SmolVLMModel
  │   │       ├── vision_model         → VISION       → QuantGroup.VISION
  │   │       ├── connector            → LANGUAGE     → QuantGroup.TRANSFORMER
  │   │       └── text_model.layers.N  → LANGUAGE     → QuantGroup.TRANSFORMER
  │   └── lm_expert: LlamaModel        → ACTION_EXPERT → QuantGroup.TRANSFORMER
  ├── state_proj                        → ACTION_HEAD  → QuantGroup.ACTION_HEAD
  ├── action_in_proj                    → ACTION_HEAD  → QuantGroup.ACTION_HEAD
  ├── action_out_proj                   → ACTION_HEAD  → QuantGroup.ACTION_HEAD
  ├── action_time_mlp_in                → ACTION_HEAD  → QuantGroup.ACTION_HEAD
  └── action_time_mlp_out               → ACTION_HEAD  → QuantGroup.ACTION_HEAD
"""

from __future__ import annotations

import threading
import types
from enum import Enum
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .quant_linear import QuantLinear
from .rel_noise import NoiseMode
from .quant_types import QuantFormat, quant
from .stats_tracker import Component, StatsTracker
from ._dispatch_guards import _in_quant_guard
from .hw_float_ops import quantize_bf16_to_e4m3


# ---------------------------------------------------------------------------
# Component tagging
# ---------------------------------------------------------------------------

# (path_substring, Component) — checked in order; first match wins.
_COMPONENT_RULES: list[tuple[str, Component]] = [
    # Action-head projections live directly on VLAFlowMatching root (no dots)
    ("action_in_proj",        Component.ACTION_HEAD),
    ("action_out_proj",       Component.ACTION_HEAD),
    ("action_time_mlp_in",    Component.ACTION_HEAD),
    ("action_time_mlp_out",   Component.ACTION_HEAD),
    ("state_proj",            Component.ACTION_HEAD),
    # Expert must come before text_model / vlm to avoid false matches
    ("lm_expert",             Component.ACTION_EXPERT),
    # Vision encoder
    ("vision_model",          Component.VISION),
    # VLM text decoder (and connector)
    ("text_model",            Component.LANGUAGE),
    # Fallback for any Linear inside vlm_with_expert (connector, embed, etc.)
    ("vlm_with_expert",       Component.LANGUAGE),
]


def _infer_component(path: str) -> Component:
    """
    Determine the architectural component for a layer given its full module path.

    Args:
        path: Dot-separated module path, e.g.
              "vlm_with_expert.vlm.model.text_model.layers.7.self_attn.q_proj"

    Returns:
        The matching Component enum value.
    """
    for substr, component in _COMPONENT_RULES:
        if substr in path:
            return component
    return Component.UNKNOWN


# ---------------------------------------------------------------------------
# QuantGroup — hardware-realistic three-way ablation grouping
# ---------------------------------------------------------------------------

class QuantGroup(str, Enum):
    VISION        = "vision"         # Idefics3 ViT — independent, cleanly separable
    TRANSFORMER   = "transformer"    # SmolVLM text + expert — co-attention coupled
    LANGUAGE      = "language"       # SmolVLM text model only (software analysis)
    ACTION_EXPERT = "action_expert"  # Expert model only (software analysis)
    ACTION_HEAD   = "action_head"    # Thin MLPs at VLAFlowMatching root


# Maps each QuantGroup to the fine-grained Components it covers.
_GROUP_TO_COMPONENTS: dict[QuantGroup, frozenset[Component]] = {
    QuantGroup.VISION:        frozenset({Component.VISION}),
    QuantGroup.TRANSFORMER:   frozenset({Component.LANGUAGE, Component.ACTION_EXPERT}),
    QuantGroup.LANGUAGE:      frozenset({Component.LANGUAGE}),
    QuantGroup.ACTION_EXPERT: frozenset({Component.ACTION_EXPERT}),
    QuantGroup.ACTION_HEAD:   frozenset({Component.ACTION_HEAD}),
}

ALL_GROUPS: list[QuantGroup] = list(QuantGroup)


# ---------------------------------------------------------------------------
# OpScope
# ---------------------------------------------------------------------------

class OpScope(str, Enum):
    LINEAR    = "linear"     # nn.Linear weight-activation matmuls
    CONV2D    = "conv2d"     # Conv2d patch-embedding (vision encoder)
    ATTENTION = "attention"  # Attention score matmuls: Q@K^T and attn_weights@V

ALL_SCOPES: list[OpScope] = list(OpScope)


def _active_components(active_groups: set[QuantGroup]) -> set[Component]:
    """Return the set of Components covered by the given groups."""
    result: set[Component] = set()
    for g in active_groups:
        result |= _GROUP_TO_COMPONENTS[g]
    return result


# ---------------------------------------------------------------------------
# Main patching entry point
# ---------------------------------------------------------------------------

def patch_model(
    model: nn.Module,
    mx_input_fmt: QuantFormat,
    mx_output_fmt: QuantFormat,
    tracker: Optional[StatsTracker] = None,
    active_groups: Optional[set[QuantGroup]] = None,
    functional_model_factory=None,
    op_scopes: Optional[set["OpScope"]] = None,
    reference_store=None,
    matmul_io_store=None,
    ref_input_store=None,
    noise_injection: float = 0.0,
    noise_mode: NoiseMode = NoiseMode.UNIFORM,
    verbose: bool = False,
    trace: bool = False,
    estimated_total: int = 0,
) -> nn.Module:
    """
    Replace every nn.Linear in `model` with a QuantLinear in-place.

    Returns the modified model (same object).
    """
    if op_scopes is None:
        op_scopes = {OpScope.LINEAR}

    if OpScope.LINEAR not in op_scopes:
        print("[patch_model] 'linear' not in op_scopes — skipping nn.Linear patching.")
        return model

    use_functional = functional_model_factory is not None
    _mx_in  = QuantFormat.BFLOAT16 if use_functional else mx_input_fmt
    _mx_out = QuantFormat.BFLOAT16 if use_functional else mx_output_fmt

    if active_groups is None:
        skip_components: set[Component] = set()
    else:
        skip_components = set(Component) - _active_components(active_groups)
    n_replaced = 0
    n_skipped  = 0

    for name, module in list(_iter_named_linear(model)):
        component = _infer_component(name)

        if component in skip_components:
            n_skipped += 1
            if verbose:
                print(f"  SKIP  {name}  [{component.value}]")
            continue

        fm = (functional_model_factory(module.in_features, module.out_features)
              if use_functional else None)

        quant_layer = QuantLinear(
            linear=module,
            mx_input_fmt=_mx_in,
            mx_output_fmt=_mx_out,
            component=component,
            layer_name=name,
            tracker=tracker,
            noise_injection=noise_injection,
            noise_mode=noise_mode,
            functional_model=fm,
            reference_store=reference_store,
            matmul_io_store=matmul_io_store,
            ref_input_store=ref_input_store,
            trace=trace,
            estimated_total=estimated_total,
        )

        if tracker is not None:
            tracker.register(
                name=name,
                component=component,
                in_features=module.in_features,
                out_features=module.out_features,
            )

        _set_module(model, name, quant_layer)

        n_replaced += 1
        if verbose:
            print(
                f"  QUANT {name}  [{component.value}]  "
                f"in={module.in_features} out={module.out_features}"
            )

    mode = (f"functional_model={functional_model_factory}"
            if use_functional
            else f"mx_input_fmt={mx_input_fmt.value}  mx_output_fmt={mx_output_fmt.value}")
    print(
        f"[patch_model] Replaced {n_replaced} nn.Linear layers "
        f"(skipped {n_skipped}).  {mode}"
    )
    return model


def unpatch_model(model: nn.Module) -> nn.Module:
    """Reverse patch_model: replace every QuantLinear back to a plain nn.Linear."""
    n_restored = 0
    for name, module in list(_iter_named_quant_linear(model)):
        plain = nn.Linear(
            in_features=module.in_features,
            out_features=module.out_features,
            bias=module.bias is not None,
        )
        plain.weight = module.weight
        plain.bias   = module.bias
        _set_module(model, name, plain)
        n_restored += 1

    print(f"[unpatch_model] Restored {n_restored} QuantLinear → nn.Linear.")
    return model


# ---------------------------------------------------------------------------
# Conv2d format-flag patching
# ---------------------------------------------------------------------------

class QuantConv2d(nn.Conv2d):
    """
    Drop-in nn.Conv2d replacement with two modes:

    Format-flag mode (functional_model is None):
        Quantizes input and weight to mx_input_fmt, runs F.conv2d, then
        quantizes the output to mx_output_fmt.

    Functional model mode (functional_model is set):
        Converts the convolution to an equivalent GEMM via im2col (F.unfold),
        calls the functional model exactly as QuantLinear does, then reshapes
        the output back to the expected spatial layout.
        Only valid for groups=1 convolutions.
    """

    def __init__(
        self,
        conv: nn.Conv2d,
        mx_input_fmt: "QuantFormat",
        mx_output_fmt: "QuantFormat",
        component: "Component",
        layer_name: str,
        tracker: Optional["StatsTracker"] = None,
        functional_model=None,
        reference_store=None,
    ) -> None:
        super().__init__(
            in_channels=conv.in_channels,
            out_channels=conv.out_channels,
            kernel_size=conv.kernel_size,
            stride=conv.stride,
            padding=conv.padding,
            dilation=conv.dilation,
            groups=conv.groups,
            bias=conv.bias is not None,
            padding_mode=conv.padding_mode,
        )
        self.weight = conv.weight
        if conv.bias is not None:
            self.bias = conv.bias
        self.mx_input_fmt    = mx_input_fmt
        self.mx_output_fmt   = mx_output_fmt
        self.component       = component
        self.layer_name      = layer_name
        self.tracker         = tracker
        self.functional_model = functional_model
        self.reference_store  = reference_store

        if isinstance(self.padding, str):
            if self.padding == 'valid':
                self.padding = (0, 0)
            else:
                raise ValueError(
                    f"QuantConv2d does not support padding='{self.padding}' "
                    f"(layer '{layer_name}'). Only integer or 'valid' padding is supported."
                )

        if functional_model is not None and conv.groups != 1:
            raise ValueError(
                f"QuantConv2d functional model path requires groups=1 "
                f"(got groups={conv.groups} for layer '{layer_name}')"
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight
        b = self.bias

        if self.functional_model is not None:
            B, C_in, H, W = x.shape
            out_H = (H + 2 * self.padding[0] - self.dilation[0] * (self.kernel_size[0] - 1) - 1) // self.stride[0] + 1
            out_W = (W + 2 * self.padding[1] - self.dilation[1] * (self.kernel_size[1] - 1) - 1) // self.stride[1] + 1

            x_col = F.unfold(x, kernel_size=self.kernel_size, stride=self.stride,
                             padding=self.padding, dilation=self.dilation)
            x_flat = x_col.permute(0, 2, 1).reshape(B * out_H * out_W, -1).to(w.dtype)
            w_flat = w.reshape(self.out_channels, -1)

            _in_quant_guard.active = True
            try:
                x_fp8, sx = quantize_bf16_to_e4m3(x_flat)
                w_fp8, sw = quantize_bf16_to_e4m3(w_flat)
            finally:
                _in_quant_guard.active = False

            x_norm = x_fp8.view(torch.float8_e4m3fn).to(torch.float32)
            w_norm = w_fp8.view(torch.float8_e4m3fn).to(torch.float32)

            y_unscaled = self.functional_model(x_norm, w_norm, None)
            scale = 2.0 ** (sx + sw)
            y_out = (y_unscaled * scale).to(dtype=w.dtype, device=x.device)
            y_out = y_out.reshape(B, out_H * out_W, self.out_channels).permute(0, 2, 1)
            y_out = y_out.reshape(B, self.out_channels, out_H, out_W)
            if b is not None:
                y_out = y_out + b.view(1, -1, 1, 1).to(dtype=w.dtype, device=x.device)

            if self.tracker is not None:
                _in_quant_guard.active = True
                try:
                    with torch.no_grad():
                        y_fp = F.conv2d(x, w, b, self.stride, self.padding, self.dilation, self.groups)
                        y_clean_ref = (self.reference_store.get(self.layer_name)
                                       if self.reference_store is not None else None)
                        self.tracker.record(
                            name=self.layer_name,
                            component=self.component,
                            y_fp=y_fp,
                            y_quant=y_out,
                            y_clean_ref=y_clean_ref,
                        )
                finally:
                    _in_quant_guard.active = False

            return y_out

        x = x.to(w.dtype)
        y_out = F.conv2d(x, w, b, self.stride, self.padding, self.dilation, self.groups)

        if self.tracker is not None:
            with torch.no_grad():
                y_clean_ref = (self.reference_store.get(self.layer_name)
                               if self.reference_store is not None else None)
                self.tracker.record(
                    name=self.layer_name,
                    component=self.component,
                    y_fp=y_out,
                    y_quant=y_out,
                    y_clean_ref=y_clean_ref,
                )

        return y_out


def patch_conv2d(
    model: nn.Module,
    mx_input_fmt: "QuantFormat",
    mx_output_fmt: "QuantFormat",
    tracker: Optional["StatsTracker"] = None,
    active_groups: Optional[set[QuantGroup]] = None,
    functional_model_factory=None,
    reference_store=None,
) -> nn.Module:
    """Replace every nn.Conv2d in `model` with a QuantConv2d in-place."""
    use_functional = functional_model_factory is not None
    _mx_in  = QuantFormat.BFLOAT16 if use_functional else mx_input_fmt
    _mx_out = QuantFormat.BFLOAT16 if use_functional else mx_output_fmt

    if active_groups is None:
        skip_components: set[Component] = set()
    else:
        skip_components = set(Component) - _active_components(active_groups)

    n_replaced = 0
    for name, module in list(_iter_named_conv2d(model)):
        component = _infer_component(name)
        if component in skip_components:
            continue

        fm = functional_model_factory(module.in_channels, module.out_channels) if use_functional else None

        quant_layer = QuantConv2d(
            conv=module,
            mx_input_fmt=_mx_in,
            mx_output_fmt=_mx_out,
            component=component,
            layer_name=name,
            tracker=tracker,
            functional_model=fm,
            reference_store=reference_store,
        )
        if tracker is not None:
            tracker.register(
                name=name,
                component=component,
                in_features=module.in_channels,
                out_features=module.out_channels,
            )
        _set_module(model, name, quant_layer)
        n_replaced += 1

    mode = (f"functional_model={functional_model_factory}" if use_functional
            else f"mx_input_fmt={_mx_in.value}  mx_output_fmt={_mx_out.value}")
    print(f"[patch_conv2d] Replaced {n_replaced} nn.Conv2d layers.  {mode}")
    return model


def unpatch_conv2d(model: nn.Module) -> nn.Module:
    """Reverse patch_conv2d: restore every QuantConv2d to a plain nn.Conv2d."""
    n_restored = 0
    for name, module in list(_iter_named_quant_conv2d(model)):
        plain = nn.Conv2d(
            in_channels=module.in_channels,
            out_channels=module.out_channels,
            kernel_size=module.kernel_size,
            stride=module.stride,
            padding=module.padding,
            dilation=module.dilation,
            groups=module.groups,
            bias=module.bias is not None,
            padding_mode=module.padding_mode,
        )
        plain.weight = module.weight
        if module.bias is not None:
            plain.bias = module.bias
        _set_module(model, name, plain)
        n_restored += 1

    print(f"[unpatch_conv2d] Restored {n_restored} QuantConv2d → nn.Conv2d.")
    return model


# ---------------------------------------------------------------------------
# Helpers: module tree traversal
# ---------------------------------------------------------------------------

def _iter_named_linear(model: nn.Module):
    for name, module in model.named_modules():
        if type(module) is nn.Linear:
            yield name, module


def _iter_named_quant_linear(model: nn.Module):
    for name, module in model.named_modules():
        if isinstance(module, QuantLinear):
            yield name, module


def _iter_named_conv2d(model: nn.Module):
    for name, module in model.named_modules():
        if type(module) is nn.Conv2d:
            yield name, module


def _iter_named_quant_conv2d(model: nn.Module):
    for name, module in model.named_modules():
        if isinstance(module, QuantConv2d):
            yield name, module


def _set_module(root: nn.Module, name: str, new_module: nn.Module) -> None:
    parts = name.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], new_module)


# ---------------------------------------------------------------------------
# Inspection utilities
# ---------------------------------------------------------------------------

def count_layers(model: nn.Module) -> dict[str, int]:
    counts: dict[str, int] = {c.value: 0 for c in Component}
    for name, module in model.named_modules():
        if isinstance(module, (nn.Linear, QuantLinear)):
            comp = _infer_component(name)
            counts[comp.value] += 1
    return {k: v for k, v in counts.items() if v > 0}


def list_linear_layers(model: nn.Module) -> list[dict]:
    rows = []
    for name, module in model.named_modules():
        if isinstance(module, (nn.Linear, QuantLinear)):
            comp = _infer_component(name)
            rows.append({
                "name":         name,
                "component":    comp.value,
                "in_features":  module.in_features,
                "out_features": module.out_features,
                "type":         type(module).__name__,
            })
    return rows


# ---------------------------------------------------------------------------
# SmolVLA attention patching
# ---------------------------------------------------------------------------
# SmolVLA has two distinct attention mechanisms:
#
#   1. SmolVLMWithExpertModel.eager_attention_forward (instance method)
#      — shared by ALL VLM text layers and expert layers.
#      — receives already-projected Q/K/V; does GQA expansion + matmuls.
#      — patched via types.MethodType on the model instance.
#
#   2. transformers.models.idefics3.modeling_idefics3.eager_attention_forward
#      — used by the Idefics3VisionTransformer (SigLIP-based vision encoder).
#      — standard (module, query, key, value, attention_mask, scaling) signature.
#      — patched at module level, same pattern as Pi0's patch_attn_siglip_eager.
# ---------------------------------------------------------------------------


def patch_attn_smolvla(
    model: nn.Module,
    active_groups: set[QuantGroup],
    tracker: Optional[StatsTracker] = None,
    functional_model_factory=None,
    reference_store=None,
) -> None:
    """
    Patch SmolVLMWithExpertModel.eager_attention_forward as an instance method
    to simulate VLM text + expert attention score matmuls (Q@K^T and attn@V)
    with the functional model.

    The original signature:
        eager_attention_forward(self, attention_mask, batch_size, head_dim,
                                query_states, key_states, value_states)

    Inputs before the patch:
        query_states:  [B, Sq,  H,   D]  (not transposed; H = num_att_heads)
        key_states:    [B, Skv, Hkv, D]  (not expanded)
        value_states:  [B, Skv, Hkv, D]
        attention_mask: [B, Sq, Skv] bool — torch.where mask (True = attend)

    The patched method:
        1. GQA expansion of K, V → [B, Skv, H, D] (same as original)
        2. Transpose → [B, H, Sq/Skv, D]
        3. For each (batch b, head h):
           a. Q[b,h], K[b,h] → po2-quantize → E4M3 → FM → rescale → scores
           b. Scale by head_dim**-0.5
           c. torch.where mask (same bool logic as original)
           d. softmax in BF16 (VRF intercepts this as an unfused aten op)
           e. attn_probs, V[b,h] → po2-quantize → FM → rescale → output
        4. Reshape output → [B, Sq, H*D]

    When functional_model_factory is None, passes through to original.
    Restored via unpatch_attn_smolvla().
    """
    active_comps = _active_components(set(active_groups))
    # Only patch if LANGUAGE or ACTION_EXPERT are in active components
    if not (Component.LANGUAGE in active_comps or Component.ACTION_EXPERT in active_comps):
        print("[patch_attn_smolvla] No text/expert components active — skipping.")
        return

    # Get the SmolVLMWithExpertModel instance
    vwe = model.vlm_with_expert

    fm_qk = functional_model_factory(0, 0) if functional_model_factory is not None else None
    fm_av = functional_model_factory(0, 0) if functional_model_factory is not None else None
    call_count = [0]

    _orig_unbound = type(vwe).eager_attention_forward  # unbound class method

    def _patched(self_inner, attention_mask, batch_size, head_dim,
                 query_states, key_states, value_states):
        if fm_qk is None:
            return _orig_unbound(self_inner, attention_mask, batch_size, head_dim,
                                 query_states, key_states, value_states)

        num_att_heads       = self_inner.num_attention_heads
        num_key_value_heads = self_inner.num_key_value_heads
        num_kv_groups       = num_att_heads // num_key_value_heads
        sequence_length     = key_states.shape[1]
        scaling             = head_dim ** -0.5

        # Save originals (pre-expansion) for reference call in tracker
        key_states_orig   = key_states
        value_states_orig = value_states

        # GQA expansion — same as original
        key_states = key_states[:, :, :, None, :].expand(
            batch_size, sequence_length, num_key_value_heads, num_kv_groups, head_dim
        ).reshape(batch_size, sequence_length, num_att_heads, head_dim)
        value_states = value_states[:, :, :, None, :].expand(
            batch_size, sequence_length, num_key_value_heads, num_kv_groups, head_dim
        ).reshape(batch_size, sequence_length, num_att_heads, head_dim)

        # Transpose to [B, H, S, D]
        q = query_states.transpose(1, 2).to(torch.bfloat16)   # [B, H, Sq,  D]
        k = key_states.transpose(1, 2).to(torch.bfloat16)     # [B, H, Skv, D]
        v = value_states.transpose(1, 2).to(torch.bfloat16)   # [B, H, Skv, D]

        B, H, Sq, D  = q.shape
        Skv          = k.shape[2]
        Dv           = v.shape[3]
        y_out = torch.zeros(B, H, Sq, Dv, dtype=torch.bfloat16, device=q.device)

        big_neg = torch.finfo(torch.float32).min

        for b in range(B):
            for h in range(H):
                q_bh = q[b, h]   # [Sq,  D]
                k_bh = k[b, h]   # [Skv, D]
                v_bh = v[b, h]   # [Skv, Dv]

                # Q @ K^T — po2 quantize → FM → rescale
                _in_quant_guard.active = True
                try:
                    q_fp8, sq = quantize_bf16_to_e4m3(q_bh)
                    k_fp8, sk = quantize_bf16_to_e4m3(k_bh)
                finally:
                    _in_quant_guard.active = False
                q_norm = q_fp8.view(torch.float8_e4m3fn).to(torch.float32)
                k_norm = k_fp8.view(torch.float8_e4m3fn).to(torch.float32)
                scores = (fm_qk(q_norm, k_norm, None) * (2.0 ** (sq + sk)) * scaling).to(
                    dtype=torch.float32, device=q.device
                )  # [Sq, Skv]

                # Bool mask (True = attend, matching original torch.where logic)
                mask_bh = attention_mask[b]  # [Sq, Skv]
                scores = torch.where(mask_bh, scores, torch.full_like(scores, big_neg))

                # Softmax — VRF will intercept this as an unfused aten op
                attn_w = torch.softmax(scores, dim=-1).to(torch.bfloat16)

                # attn_w @ V — po2 quantize → FM → rescale
                _in_quant_guard.active = True
                try:
                    attn_w_fp8, satw = quantize_bf16_to_e4m3(attn_w)
                    v_fp8, sv = quantize_bf16_to_e4m3(v_bh)
                finally:
                    _in_quant_guard.active = False
                attn_w_norm = attn_w_fp8.view(torch.float8_e4m3fn).to(torch.float32)
                v_norm = v_fp8.view(torch.float8_e4m3fn).to(torch.float32)

                out_bh = (fm_av(attn_w_norm, v_norm.T.contiguous(), None) * (2.0 ** (satw + sv))).to(
                    dtype=torch.bfloat16, device=q.device
                )  # [Sq, Dv]
                y_out[b, h] = out_bh

        # Determine current component from VRF layer-tag stack if available
        try:
            from .quant_vector import _current_layer
            current_comp, _ = _current_layer()
        except ImportError:
            current_comp = Component.UNKNOWN

        if tracker is not None:
            with torch.no_grad():
                ref_out = _orig_unbound(self_inner, attention_mask, batch_size, head_dim,
                                        query_states, key_states_orig, value_states_orig)
                call_count[0] += 1
                # ref_out shape: [B, Sq, H*Dv] — match y_out after reshape
                y_out_t = y_out.permute(0, 2, 1, 3).reshape(batch_size, -1, num_att_heads * Dv)
                tracker.record(
                    name=f"smolvla_attn.{current_comp.value}.{call_count[0]}",
                    component=current_comp,
                    y_fp=ref_out,
                    y_quant=y_out_t,
                )

        # Return [B, Sq, H*Dv] — same shape as original
        return y_out.permute(0, 2, 1, 3).reshape(batch_size, -1, num_att_heads * Dv)

    vwe.eager_attention_forward = types.MethodType(_patched, vwe)
    vwe._orig_eager_attention_forward = _orig_unbound

    mode = f"functional_model={functional_model_factory}" if functional_model_factory else "passthrough"
    print(f"[patch_attn_smolvla] Patched eager_attention_forward on SmolVLMWithExpertModel instance.  {mode}")


def unpatch_attn_smolvla(model: nn.Module) -> None:
    """Remove the instance-level eager_attention_forward patch, restoring class method."""
    vwe = model.vlm_with_expert
    if hasattr(vwe, "eager_attention_forward") and hasattr(vwe, "_orig_eager_attention_forward"):
        del vwe.eager_attention_forward
        del vwe._orig_eager_attention_forward
        print("[unpatch_attn_smolvla] Restored original eager_attention_forward.")
    else:
        print("[unpatch_attn_smolvla] Nothing to unpatch.")


# ---------------------------------------------------------------------------
# Idefics3 vision encoder attention patching
# ---------------------------------------------------------------------------

_orig_idefics3_eager_attn = None


def patch_attn_idefics3_eager(
    model: nn.Module,
    active_groups: set[QuantGroup],
    tracker: Optional[StatsTracker] = None,
    functional_model_factory=None,
    reference_store=None,
) -> None:
    """
    Patch transformers.models.idefics3.modeling_idefics3.eager_attention_forward
    to simulate vision encoder attention score matmuls (Q@K^T and attn@V) with
    the functional model.

    Signature (same as SigLIP):
        eager_attention_forward(module, query, key, value, attention_mask,
                                scaling, dropout=0.0, **kwargs)
        Returns (output [B, Sq, H, D], attn_weights or None)

    query/key/value: [B, H, Sq, D] (already transposed, no GQA in SigLIP).
    attention_mask:  None or additive float mask.
    """
    global _orig_idefics3_eager_attn

    from transformers.models.smolvlm import modeling_smolvlm

    active_comps = _active_components(set(active_groups))
    if Component.VISION not in active_comps:
        print("[patch_attn_idefics3_eager] VISION not in active components — skipping.")
        return

    # Build id(self_attn_module) → Component for SmolVLM vision attention modules
    module_to_comp: dict[int, Component] = {}
    for name, module in model.named_modules():
        if name.split(".")[-1] != "self_attn":
            continue
        comp = _infer_component(name)
        if comp != Component.VISION:
            continue
        if "SmolVLMVision" not in type(module).__name__:
            continue
        module_to_comp[id(module)] = comp

    fm_qk = functional_model_factory(0, 0) if functional_model_factory is not None else None
    fm_av = functional_model_factory(0, 0) if functional_model_factory is not None else None

    call_count = [0]
    _orig = modeling_smolvlm.eager_attention_forward
    _orig_idefics3_eager_attn = _orig

    def _quant_idefics3_eager(
        module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs
    ):
        comp = module_to_comp.get(id(module))
        if comp is None:
            return _orig(module, query, key, value, attention_mask, scaling, dropout, **kwargs)

        if fm_qk is None:
            return _orig(module, query, key, value, attention_mask, scaling, dropout, **kwargs)

        # query/key/value: [B, H, Sq, D]  (SigLIP self-attention, no GQA)
        B, H, Sq, D = query.shape
        y_out = torch.zeros(B, H, Sq, D, dtype=torch.bfloat16, device=query.device)

        for b in range(B):
            mask_b = attention_mask[b] if attention_mask is not None else None
            for h in range(H):
                q_bh = query[b, h].to(torch.bfloat16)
                k_bh = key[b, h].to(torch.bfloat16)
                v_bh = value[b, h].to(torch.bfloat16)

                _in_quant_guard.active = True
                try:
                    q_fp8, sq = quantize_bf16_to_e4m3(q_bh)
                    k_fp8, sk = quantize_bf16_to_e4m3(k_bh)
                finally:
                    _in_quant_guard.active = False
                q_norm = q_fp8.view(torch.float8_e4m3fn).to(torch.float32)
                k_norm = k_fp8.view(torch.float8_e4m3fn).to(torch.float32)
                scores = (fm_qk(q_norm, k_norm, None) * (2.0 ** (sq + sk)) * scaling).to(
                    dtype=torch.bfloat16, device=query.device
                )

                if mask_b is not None:
                    h_idx = h if mask_b.shape[0] > 1 else 0
                    scores = scores + mask_b[h_idx]

                # Softmax in float32, cast back (matches original Idefics3 / SigLIP behavior)
                attn_w = torch.softmax(scores.float(), dim=-1).to(torch.bfloat16)

                _in_quant_guard.active = True
                try:
                    attn_w_fp8, satw = quantize_bf16_to_e4m3(attn_w)
                    v_fp8, sv = quantize_bf16_to_e4m3(v_bh)
                finally:
                    _in_quant_guard.active = False
                attn_w_norm = attn_w_fp8.view(torch.float8_e4m3fn).to(torch.float32)
                v_norm = v_fp8.view(torch.float8_e4m3fn).to(torch.float32)

                out_bh = (fm_av(attn_w_norm, v_norm.T.contiguous(), None) * (2.0 ** (satw + sv))).to(
                    dtype=torch.bfloat16, device=query.device
                )
                y_out[b, h] = out_bh

        y_out = y_out.to(query.dtype)
        y_out_t = y_out.transpose(1, 2).contiguous()  # [B, Sq, H, D]

        if tracker is not None:
            with torch.no_grad():
                ref_out, _ = _orig(module, query, key, value, attention_mask, scaling, dropout, **kwargs)
                call_count[0] += 1
                tracker.record(
                    name=f"idefics3_attn.{comp.value}.{call_count[0]}",
                    component=comp,
                    y_fp=ref_out,
                    y_quant=y_out_t,
                )

        return y_out_t, None

    modeling_smolvlm.eager_attention_forward = _quant_idefics3_eager

    mode = f"functional_model={functional_model_factory}" if functional_model_factory else "passthrough"
    print(
        f"[patch_attn_idefics3_eager] Patched smolvlm vision eager_attention_forward for "
        f"{len(module_to_comp)} self_attn modules.  {mode}"
    )


def unpatch_attn_idefics3_eager() -> None:
    """Restore the original smolvlm modeling_smolvlm.eager_attention_forward."""
    global _orig_idefics3_eager_attn
    if _orig_idefics3_eager_attn is None:
        return
    from transformers.models.smolvlm import modeling_smolvlm
    modeling_smolvlm.eager_attention_forward = _orig_idefics3_eager_attn
    _orig_idefics3_eager_attn = None
    print("[unpatch_attn_idefics3_eager] Restored original idefics3 eager_attention_forward.")


# ---------------------------------------------------------------------------
# Legacy QuantAttnContext (generic, kept for testing)
# ---------------------------------------------------------------------------

_orig_sdpa = F.scaled_dot_product_attention


class QuantAttnContext:
    """
    Context manager: quantizes ALL F.scaled_dot_product_attention calls globally.
    Kept for compatibility and testing; not used in SmolVLA inference (no SDPA).
    """

    def __init__(
        self,
        mx_input_fmt: QuantFormat,
        mx_output_fmt: QuantFormat,
        tracker: Optional[StatsTracker] = None,
    ) -> None:
        self.mx_input_fmt  = mx_input_fmt
        self.mx_output_fmt = mx_output_fmt
        self.tracker       = tracker
        self._call_count   = 0

    def __enter__(self) -> "QuantAttnContext":
        mx_input_fmt  = self.mx_input_fmt
        mx_output_fmt = self.mx_output_fmt
        tracker       = self.tracker
        ctx           = self

        def _quant_sdpa(
            query, key, value,
            attn_mask=None, dropout_p=0.0, is_causal=False, scale=None,
        ):
            q_q = quant(query.float(), mx_input_fmt).to(query.dtype)
            k_q = quant(key.float(),   mx_input_fmt).to(key.dtype)
            v_q = quant(value.float(), mx_input_fmt).to(value.dtype)
            out = _orig_sdpa(q_q, k_q, v_q, attn_mask, dropout_p, is_causal, scale=scale)
            out_q = quant(out.float(), mx_output_fmt).to(out.dtype)

            if tracker is not None:
                with torch.no_grad():
                    out_fp = _orig_sdpa(query, key, value, attn_mask, dropout_p, is_causal, scale=scale)
                    ctx._call_count += 1
                    tracker.record(
                        name=f"sdpa.{ctx._call_count}",
                        component=Component.UNKNOWN,
                        y_fp=out_fp,
                        y_quant=out_q,
                    )
            return out_q

        F.scaled_dot_product_attention = _quant_sdpa
        return self

    def __exit__(self, *_) -> None:
        F.scaled_dot_product_attention = _orig_sdpa
