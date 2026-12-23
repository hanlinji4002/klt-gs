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
    arr = np.asarray(rgb, dtype=np.float64)
    if arr.ndim == 2:
        lum = arr
    elif arr.ndim == 3 and arr.shape[2] >= 3:
        lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    else:
        raise ValueError(f"Expected 2D grayscale or 3D RGB image, got shape {arr.shape}")
    if lum.max() <= 1.0 + 1e-6:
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
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    return eigvecs[:, order]


def _cpc_from_energy(energy: np.ndarray, riemann_weighted: bool = True) -> np.ndarray:
    """Compute Critical Perceptual Component (CPC) count L in [1, K] from component energies.

    Args:
        energy: shape (K, ...) non-negative KLT component energies (axis 0 = KLT components 0..K-1).
        riemann_weighted: If True (recommended for patch-wise L-map), weight each KLT component
            by both Weibull PDF and its energy mass dP = p_k so saturated trailing zero-energy
            components do not inflate L on smooth/flat patches.
    Returns:
        L: float32 array of shape (...) with values in [1, K].
    """
    K = energy.shape[0]
    total_e = np.sum(energy, axis=0, keepdims=True)
    flat_mask = (total_e[0] < 1e-8)
    p = energy / np.maximum(total_e, 1e-12)

    if riemann_weighted:
        p_cum = np.cumsum(p, axis=0)
        p_mid = p_cum - 0.5 * p
        weights = weibull_pdf(p_mid) * p
        idx = np.arange(1, K + 1, dtype=np.float64).reshape((K,) + (1,) * (energy.ndim - 1))
        ac_ratio = 1.0 - p[0]
        flat_mask = flat_mask | (ac_ratio < 1e-7)
        fallback_L = np.argmax(p_cum >= WEIBULL_ETA, axis=0).astype(np.float64) + 1.0
    else:
        # Exact original Zhentao-Liu/KLT-JND image-level loop
        p_cum = np.zeros_like(p)
        p_cum[1:] = np.cumsum(p[:-1], axis=0)
        weights = weibull_pdf(p_cum)
        idx = np.arange(K, dtype=np.float64).reshape((K,) + (1,) * (energy.ndim - 1))
        fallback_L = np.argmax(p_cum >= WEIBULL_ETA, axis=0).astype(np.float64)
        fallback_L = np.where(fallback_L == 0, 1.0, fallback_L)

    w_sum = np.sum(weights, axis=0)
    valid_w = w_sum > 1e-15
    cpc = np.where(valid_w, np.ceil(np.sum(idx * weights, axis=0) / np.maximum(w_sum, 1e-15)), fallback_L)
    cpc = np.where(flat_mask, 1.0, cpc)
    cpc = np.clip(cpc, 1.0, float(K)).astype(np.float32)
    return cpc


def compute_image_klt_cpc(rgb_or_lum: np.ndarray, patch_size: int = 8) -> float:
    """Original image-level KLT-JND critical point L (Jiang et al. TIP 2022)."""
    lum = rgb_to_luminance(rgb_or_lum)
    patch_matrix, _, _ = _extract_non_overlapping_patches(lum, patch_size=patch_size)
    basis = _klt_basis(patch_matrix)
    coeffs = basis.T @ patch_matrix  # (K, N)
    energy = np.mean(coeffs ** 2, axis=1)  # (K,)
    return float(_cpc_from_energy(energy, riemann_weighted=False))


def compute_patchwise_klt_lmap(
    rgb_or_lum: np.ndarray,
    patch_size: int = 8,
) -> np.ndarray:
    """Compute dense patch-wise CPC map (L-map) of exact spatial resolution (H, W).

    Section 4.1 of KLT-GS:
      1. Convert RGB view to luminance channel.
      2. Partition into non-overlapping 8x8 patches.
      3. Project patches onto the image KLT basis and compute per-patch CPC count L in [1, 64]
         via the KLT-JND Weibull cumulative energy model.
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

    basis = _klt_basis(patch_matrix)
    # Exact KLT-JND projection without removing patch DC so smooth patches compact into early components
    coeffs = basis.T @ patch_matrix  # (K, N_patches)
    patch_energy = coeffs ** 2       # (K, N_patches)

    patch_L = _cpc_from_energy(patch_energy, riemann_weighted=True)  # (N_patches,)
    # Constant patches (e.g. uniform white/black background) always have minimal complexity L = 1
    patch_var = np.var(patch_matrix, axis=0)
    patch_L = np.where(patch_var < 1e-6, 1.0, patch_L).astype(np.float32)

    # Expand each 8x8 patch value back to full (H, W) resolution
    grid_L = patch_L.reshape(nh, nw)
    l_map_pad = np.repeat(np.repeat(grid_L, patch_size, axis=0), patch_size, axis=1)
    l_map = l_map_pad[:H, :W].astype(np.float32)
    return l_map


def compute_klt_jnd_map(rgb_or_lum, patch_size=8, sigma_smooth=1.5, mode="image"):
    """Return the smoothed Patch-DC-preserved CPL residual in [0, 1], float32 [H, W].

    Defaults to ``mode="image"`` (matching TIP 2022 global Weibull calibration) and
    computes the reconstruction residual in patch-AC space so flat patches of any
    luminance (including pure white 255 backgrounds) strictly yield zero JND,
    while dark and bright textures receive consistent perceptual thresholds.
    """
    if mode not in ("patch", "image"):
        raise ValueError("mode must be 'patch' or 'image'")
    if patch_size < 1 or sigma_smooth < 0:
        raise ValueError("Expected positive patch_size and nonnegative sigma_smooth")
    data = np.asarray(rgb_or_lum)
    # Even very dark uint8 frames (e.g. only values 0 and 1) use byte units.
    lum = rgb_to_luminance(data / 255.0 if data.dtype == np.uint8 else data)
    h, w = lum.shape
    # A constant image has zero residual regardless of the degenerate KLT basis.
    if np.ptp(lum) == 0 or patch_size == 1:
        return np.zeros((h, w), dtype=np.float32)
    patches, nh, nw = _extract_non_overlapping_patches(lum, patch_size)
    if patches.shape[1] == 1:
        # No sample covariance. The single patch spans its own rank-one basis.
        return np.zeros((h, w), dtype=np.float32)
    # Separate patch DC before AC-KLT reconstruction to prevent DC leakage on flat patches.
    ac = patches - patches.mean(axis=0, keepdims=True)
    if np.max(np.abs(ac)) < 1e-12:
        return np.zeros((h, w), dtype=np.float32)

    # Determine critical component count L using full-energy spectrum (Weibull-calibrated).
    basis_full = _klt_basis(patches)
    coeffs_full = basis_full.T @ patches
    energy_full = coeffs_full ** 2
    if mode == "patch":
        levels = _cpc_from_energy(energy_full, riemann_weighted=True)
        levels[np.var(patches, axis=0) < 1e-6] = 1
    else:
        levels = _cpc_from_energy(energy_full.mean(axis=1), riemann_weighted=False)

    # Reconstruct AC subspace keeping (L - 1) AC components (1 DC + (L - 1) AC = L DoFs).
    basis_ac = _klt_basis(ac)
    coeffs_ac = basis_ac.T @ ac
    ac_keep = np.maximum(levels - 1.0, 0.0)
    coeffs_ac_trunc = coeffs_ac * (np.arange(coeffs_ac.shape[0])[:, None] < ac_keep)
    ac_recon = basis_ac @ coeffs_ac_trunc
    ac_err = np.abs(ac - ac_recon).T.reshape(nh, nw, patch_size, patch_size)
    residual = ac_err.transpose(0, 2, 1, 3).reshape(nh * patch_size, nw * patch_size)[:h, :w] / 255.0

    # Separable Gaussian with symmetric boundaries, also for very small images.
    if sigma_smooth > 0:
        radius = int(4 * sigma_smooth + 0.5)
        x = np.arange(-radius, radius + 1, dtype=np.float64)
        kernel = np.exp(-0.5 * (x / sigma_smooth) ** 2)
        kernel /= kernel.sum()
        for axis in (0, 1):
            pad = [(0, 0), (0, 0)]
            pad[axis] = (radius, radius)
            residual = np.apply_along_axis(
                np.convolve, axis, np.pad(residual, pad, mode="symmetric"), kernel, "valid"
            )
    return np.clip(residual, 0.0, 1.0).astype(np.float32)
