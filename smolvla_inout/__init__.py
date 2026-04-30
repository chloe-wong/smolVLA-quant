"""
smolvla_inout
-------------
Matmul input/output quantization framework for SmolVLA.

Quantizes:
  - INPUTS  to each matmul (activation + weight) → input_fmt
  - OUTPUTS of each matmul                        → output_fmt

Distinguishes vision / language / action_expert / action_head components.

Quick start:

    from smolvla_inout import patch_model, StatsTracker, QuantFormat

    tracker = StatsTracker()
    model   = load_smolvla(device)          # VLAFlowMatching

    patch_model(
        model,
        mx_input_fmt=QuantFormat.FLOAT8_E4M3,
        mx_output_fmt=QuantFormat.FLOAT16,
        tracker=tracker,
    )

    # run your evaluation ...

    tracker.summary().print()
"""

from .quant_types   import QuantFormat, quant, TORCH_DTYPE, FORMAT_BITS, all_formats, sweep_pairs, set_fp8_mode, get_fp8_mode
from .quant_linear  import QuantLinear
from .rel_noise     import RelNoiseConfig, NoiseMode, inject_rel_noise
from .model_patcher import (
    patch_model, unpatch_model, count_layers, list_linear_layers,
    QuantAttnContext,
    QuantGroup, ALL_GROUPS,
    OpScope, ALL_SCOPES,
    patch_conv2d, unpatch_conv2d,
    patch_attn_smolvla, unpatch_attn_smolvla,
    patch_attn_idefics3_eager, unpatch_attn_idefics3_eager,
)
from .quant_vector import (
    patch_vector_ops, unpatch_vector_ops,
    VectorQuantMode, TARGET_OPS,
)
from .vector_io_store import VectorIOStore
from .functional_models import (
    register_functional_model,
    get_functional_model_factory,
    list_functional_models,
)
from .stats_tracker import StatsTracker, Component, StatsReport

__all__ = [
    # Types
    "QuantFormat", "quant", "TORCH_DTYPE", "FORMAT_BITS",
    "all_formats", "sweep_pairs", "set_fp8_mode", "get_fp8_mode",
    # Core modules
    "QuantLinear",
    # Noise injection
    "RelNoiseConfig", "NoiseMode", "inject_rel_noise",
    # Patching
    "patch_model", "unpatch_model", "count_layers", "list_linear_layers",
    "QuantAttnContext",
    "QuantGroup", "ALL_GROUPS",
    "OpScope", "ALL_SCOPES",
    "patch_conv2d", "unpatch_conv2d",
    "patch_attn_smolvla", "unpatch_attn_smolvla",
    "patch_attn_idefics3_eager", "unpatch_attn_idefics3_eager",
    # Vector ops
    "patch_vector_ops", "unpatch_vector_ops",
    "VectorQuantMode", "TARGET_OPS",
    "VectorIOStore",
    # Functional model registry
    "register_functional_model",
    "get_functional_model_factory",
    "list_functional_models",
    # Stats
    "StatsTracker", "Component", "StatsReport",
]
