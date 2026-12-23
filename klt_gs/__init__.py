"""KLT-GS: JND Perceptual Prior-Guided Compression modules for HAC++."""
from .klt_cpc import compute_patchwise_klt_lmap, compute_image_klt_cpc, weibull_pdf

__all__ = [
    "compute_patchwise_klt_lmap",
    "compute_image_klt_cpc",
    "weibull_pdf",
]

try:
    from .pruning_and_ddt import (
        compute_api_prune_mask,
        compute_ddt_dimensions,
        build_ddt_binary_mask,
        update_aps_ema,
    )
    __all__ += [
        "compute_api_prune_mask",
        "compute_ddt_dimensions",
        "build_ddt_binary_mask",
        "update_aps_ema",
    ]
except ImportError:
    # Allow running CPU-only L-map precomputation without PyTorch installed
    pass
