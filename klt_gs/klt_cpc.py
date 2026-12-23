"""Patch-wise KLT-based Critical Perceptual Component (CPC) prior (L-map) for KLT-GS.

Follows:
  - Jiang et al., "Toward Top-Down Just Noticeable Difference Estimation of Natural Images",
    IEEE TIP 2022 (KLT-JND, Weibull parameters beta=894.16, eta=0.99805).
  - Xiong et al., "KLT-GS: Just Noticeable Difference Perceptual Prior-Guided Compression
    for 3D Gaussian Splatting", ACM MM 2026 (Section 4.1: non-overlapping 8x8 patch-wise CPC).
"""
import numpy as np


WEIBULL_BETA = 894.16
WEIBULL_ETA = 0.99805


def weibull_pdf(x: np.ndarray, beta: float = WEIBULL_BETA, eta: float = WEIBULL_ETA) -> np.ndarray:
    """Weibull PDF fitted to cumulative normalized KLT energy at critical perceptual points."""
    x_safe = np.clip(x, 1e-12, 1.0)
    ratio = x_safe / eta
    # Guard against underflow/overflow when raising to beta=894.16
    log_ratio = np.log(ratio)
    pow_term = np.exp(np.clip(beta * log_ratio, -700.0, 50.0))
    pow_m1 = np.exp(np.clip((beta - 1.0) * log_ratio, -700.0, 50.0))
    return (beta / eta) * pow_m1 * np.exp(-pow_term)


def rgb_to_luminance(rgb: np.ndarray) -> np.ndarray:
    """Convert RGB image (H, W, 3) in [0, 255] or [0, 1] to float64 luminance in [0, 255]."""
    raw = np.asarray(rgb)
    arr = raw.astype(np.float64)
    if arr.ndim == 2:
        lum = arr
    elif arr.ndim == 3 and arr.shape[2] >= 3:
        lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    else:
        raise ValueError(f"Expected 2D grayscale or 3D RGB image, got shape {arr.shape}")
    if raw.dtype != np.uint8 and lum.max() <= 1.0 + 1e-6:
        lum = lum * 255.0
    return lum


def _extract_non_overlapping_patches(lum: np.ndarray, patch_size: int = 8):
    """Pad luminance with edge reflection to multiples of patch_size and extract (K, N) patch matrix."""
    H, W = lum.shape
    pad_h = (patch_size - H % patch_size) % patch_size
    pad_w = (patch_size - W % patch_size) % patch_size
    if pad_h > 0 or pad_w > 0:
        lum_pad = np.pad(lum, ((0, pad_h), (0, pad_w)), mode="edge")
    else:
        lum_pad = lum

    Hp, Wp = lum_pad.shape
    nh, nw = Hp // patch_size, Wp // patch_size
    # Shape: (nh, nw, patch_size, patch_size) -> (patch_size*patch_size, nh*nw)
    patches = lum_pad.reshape(nh, patch_size, nw, patch_size).transpose(0, 2, 1, 3)
    patch_matrix = patches.reshape(nh * nw, patch_size * patch_size).T  # (K, N_patches)
    return patch_matrix, nh, nw


def _klt_basis(patch_matrix: np.ndarray) -> np.ndarray:
    """Compute KLT basis eigenvectors (K, K) sorted by descending eigenvalue."""
    # patch_matrix: (K, N_patches)
    mean = np.mean(patch_matrix, axis=1, keepdims=True)
    centered = patch_matrix - mean
    cov = np.cov(centered, rowvar=True)  # (K, K)
    cov = 0.5 * (cov + cov.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    return eigvecs[:, order]


def _cpc_from_energy(energy: np.ndarray) -> np.ndarray:
    """Compute Critical Perceptual Component (CPC) count L in [1, K] via KLT-JND Eq. (8)-(11).

    Matches Jiang et al., IEEE TIP 2022 (official KLT_JND.m / weibull_com.m):
        p_k = E_k / sum_j E_j
        P_k = sum_{j=1}^k p_j                 (1-based k = 1..K)
        L   = ceil( sum_{k=1}^K k * f(P_k) / sum_{k=1}^K f(P_k) )
    """
    K = energy.shape[0]
    total_e = np.sum(energy, axis=0, keepdims=True)
    flat_mask = (total_e[0] < 1e-8)
    p = energy / np.maximum(total_e, 1e-12)
    p_cum = np.clip(np.cumsum(p, axis=0), 0.0, 1.0)

    weights = weibull_pdf(p_cum)
    idx = np.arange(1, K + 1, dtype=np.float64).reshape((K,) + (1,) * (energy.ndim - 1))
    w_sum = np.sum(weights, axis=0)
    fallback_L = np.argmax(p_cum >= WEIBULL_ETA, axis=0).astype(np.float64) + 1.0

    valid_w = w_sum > 1e-15
    cpc = np.where(valid_w, np.ceil(np.sum(idx * weights, axis=0) / np.maximum(w_sum, 1e-15)), fallback_L)
    cpc = np.where(flat_mask, 1.0, cpc)
    return np.clip(cpc, 1.0, float(K)).astype(np.float32)


def compute_image_klt_cpc(rgb_or_lum: np.ndarray, patch_size: int = 8) -> float:
    """Original image-level KLT-JND critical point L (Jiang et al. TIP 2022)."""
    lum = rgb_to_luminance(rgb_or_lum)
    patch_matrix, _, _ = _extract_non_overlapping_patches(lum, patch_size=patch_size)
    if patch_matrix.shape[1] <= 1:
        return 1.0
    basis = _klt_basis(patch_matrix)
    coeffs = basis.T @ patch_matrix  # (K, N)
    energy = np.mean(coeffs ** 2, axis=1)  # (K,)
    return float(_cpc_from_energy(energy))


def compute_patchwise_klt_lmap(
    rgb_or_lum: np.ndarray,
    patch_size: int = 8,
) -> np.ndarray:
    """Compute dense patch-wise CPC map (L-map) of exact spatial resolution (H, W).

    Section 4.1 of KLT-GS:
      1. Convert RGB view to luminance channel.
      2. Partition into non-overlapping 8x8 patches.
      3. Project patches onto the image KLT basis and compute per-patch CPC count L in [1, 64]
         via the KLT-JND Weibull cumulative energy model (Eq. 8-11).
      4. Assign each patch's L value to all pixels within that patch -> dense (H, W) L-map.

    Args:
        rgb_or_lum: (H, W, 3) RGB or (H, W) grayscale image.
        patch_size: Patch side length (default 8 -> K=64 KLT components).
    Returns:
        l_map: float32 array of shape (H, W) with values in [1.0, patch_size^2].
    """
    lum = rgb_to_luminance(rgb_or_lum)
    H, W = lum.shape
    patch_matrix, nh, nw = _extract_non_overlapping_patches(lum, patch_size=patch_size)
    if patch_matrix.shape[1] <= 1:
        return np.ones((H, W), dtype=np.float32)

    basis = _klt_basis(patch_matrix)
    # Exact KLT-JND projection without removing patch DC so smooth patches compact into early components
    coeffs = basis.T @ patch_matrix  # (K, N_patches)
    patch_energy = coeffs ** 2       # (K, N_patches)

    patch_L = _cpc_from_energy(patch_energy)  # (N_patches,)
    # Constant patches (e.g. uniform black/white background) always have minimal complexity L = 1
    patch_var = np.var(patch_matrix, axis=0)
    patch_L = np.where(patch_var < 1e-6, 1.0, patch_L).astype(np.float32)

    # Expand each 8x8 patch value back to full (H, W) resolution
    grid_L = patch_L.reshape(nh, nw)
    l_map_pad = np.repeat(np.repeat(grid_L, patch_size, axis=0), patch_size, axis=1)
    l_map = l_map_pad[:H, :W].astype(np.float32)
    return l_map
