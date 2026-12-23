"""Core KLT-GS anchor pruning (AAP) and dynamic dimension truncation (DDT) algorithms.

Exact implementations of KLT-GS (ACM MM 2026):
  - Section 4.2: Anchor Perceptual Importance (API) & Cumulative Importance Adaptive Pruning (Eq. 1-4)
  - Section 4.3: Anchor Perceptual Sensitivity (APS), EMA Update, CPC-to-Dimension Prior,
                 and Dynamic Dimension Truncation Masking (Eq. 8-11)
"""
import math
import torch


def compute_api_prune_mask(
    api_final: torch.Tensor,
    eta: float = 0.9,
) -> torch.Tensor:
    """Compute boolean PRUNE mask (True = remove anchor, False = keep) via Eq. (4).

    Retains the smallest set of top-M anchors whose cumulative API exceeds
    fraction `eta` of total API across all N anchors:
        sum_{j=1}^M API_(j) >= eta * sum_{j=1}^N API_(j).
    """
    api = api_final.view(-1).float()
    n = api.numel()
    if n == 0:
        return torch.zeros(0, dtype=torch.bool, device=api.device)

    total_api = api.sum()
    if total_api <= 0.0:
        # Safety guard: if no API was accumulated, prune nothing
        return torch.zeros(n, dtype=torch.bool, device=api.device)

    sorted_vals, sorted_idx = torch.sort(api, descending=True)
    cum_vals = torch.cumsum(sorted_vals, dim=0)
    threshold = eta * total_api

    # Smallest M such that cum_vals[M-1] >= threshold
    reached = torch.nonzero(cum_vals >= threshold, as_tuple=False)
    if reached.numel() == 0:
        keep_count = n
    else:
        keep_count = int(reached[0].item()) + 1
    keep_count = max(1, min(keep_count, n))

    prune_mask = torch.ones(n, dtype=torch.bool, device=api.device)
    prune_mask[sorted_idx[:keep_count]] = False
    return prune_mask


def compute_ddt_dimensions(
    aps: torch.Tensor,
    max_dim: int = 50,
    min_dim: int = 1,
    c0: float = 16.5,
    c1: float = 0.8,
    c2: float = 0.055,
) -> torch.Tensor:
    """Map anchor perceptual sensitivity (APS) to effective feature dimension d via Eq. (8).

        D(L) = 16.5 + 0.8 * exp(0.055 * L)

    Args:
        aps: (N,) or (N, 1) tensor of final anchor perceptual sensitivities (APS^T).
        max_dim: Full anchor feature dimension in HAC++ (default 50).
        min_dim: Lower clamp bound for effective dimension (default 1).
    Returns:
        dims: int64 tensor of shape (N,) with values in [min_dim, max_dim].
    """
    aps_flat = aps.view(-1).float()
    # Clamp input APS to [1, 64] (valid 8x8 KLT CPC range) to avoid exp overflow
    aps_clamped = torch.clamp(aps_flat, min=0.0, max=64.0)
    d_float = c0 + c1 * torch.exp(c2 * aps_clamped)
    d_int = torch.round(d_float).long()
    return torch.clamp(d_int, min=min_dim, max=max_dim)


def build_ddt_binary_mask(
    dims: torch.Tensor,
    feat_dim: int = 50,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Construct (N, feat_dim) binary truncation mask (Section 4.3.3).

    For each anchor with effective dimension d:
      - First d entries are 1.0
      - Remaining (feat_dim - d) trailing entries are 0.0
    """
    dims_flat = dims.view(-1, 1)  # (N, 1)
    ch_idx = torch.arange(feat_dim, device=dims.device).unsqueeze(0)  # (1, feat_dim)
    mask = (ch_idx < dims_flat).to(dtype)
    return mask


def update_aps_ema(
    aps_ema: torch.Tensor,
    aps_observed: torch.Tensor,
    avg_gps: torch.Tensor,
    valid_anchor_mask: torch.Tensor,
    alpha: float = 0.2,
) -> tuple:
    """Update anchor perceptual sensitivity via EMA (Eq. 11).

        APS^t = Avg_GPS                                if anchor first observed
              = (1 - alpha) * APS^{t-1} + alpha * Avg_GPS   otherwise

    Only anchors with valid_anchor_mask == True (N_valid > 0) are updated.
    """
    aps_new = aps_ema.clone()
    obs_new = aps_observed.clone()

    first_obs = valid_anchor_mask & (~obs_new)
    repeat_obs = valid_anchor_mask & obs_new

    if first_obs.any():
        aps_new[first_obs] = avg_gps[first_obs]
        obs_new[first_obs] = True
    if repeat_obs.any():
        aps_new[repeat_obs] = (1.0 - alpha) * aps_new[repeat_obs] + alpha * avg_gps[repeat_obs]

    return aps_new, obs_new
