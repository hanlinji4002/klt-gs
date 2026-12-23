"""Encoder-side 3D-CDZQ. Only the camera probe needs the rasterizer extension."""
from pathlib import Path

import numpy as np
import torch

from .klt_cpc import compute_klt_jnd_map


def _cache_filename(name, shape):
    clean = str(name).replace("\\", "/").strip("/")
    stem = str(Path(clean).with_suffix("")).replace("/", "__")
    return f"{stem}_{shape[0]}x{shape[1]}.npy"


def prepare_jnd_maps(cameras, cache_dir=None):
    """Keep normalized maps on the CPU between views. Cache per scene and resolution."""
    directory = Path(cache_dir) if cache_dir else None
    if directory:
        directory.mkdir(parents=True, exist_ok=True)
    maps = {}
    for cam in cameras:
        name = cam.image_name
        shape = (cam.image_height, cam.image_width)
        path = directory / _cache_filename(name, shape) if directory else None
        tm = np.load(path, allow_pickle=False) if path and path.is_file() else None
        if (tm is None or tm.shape != shape or not np.isfinite(tm).all()
                or tm.min() < 0 or tm.max() > 1):
            rgb = cam.original_image[:3].detach().cpu().permute(1, 2, 0).numpy()
            tm = compute_klt_jnd_map(rgb)
            if path:
                np.save(path, tm)
        maps[name] = torch.from_numpy(np.ascontiguousarray(tm, dtype=np.float32))
    return maps


def leaky_jnd_l1(image, target, tm, alpha_in=0.2):
    """Continuous RGB L1 with slope alpha_in inside the per-pixel luminance tube."""
    error = (image - target).abs()
    return (alpha_in * error + (1.0 - alpha_in) * torch.relu(error - tm)).mean()


@torch.no_grad()
def _blending_mass(pkg, n_offsets):
    # At beta=0, GPI equals sum_p T_p * alpha_i(p) directly (alpha already includes O_i).
    w_active = pkg["gpi"].detach().reshape(-1)
    w_pos = w_active.new_zeros(pkg["the_mask"].shape)
    w_pos[pkg["the_mask"]] = w_active
    w_all = w_active.new_zeros(pkg["mask"].shape)
    w_all[pkg["mask"]] = w_pos
    return w_all.view(-1, n_offsets).sum(dim=1)


@torch.no_grad()
def _unit_radius(hessian, mass, views, dim_mask, K_probe):
    live = dim_mask == 1 if dim_mask is not None else torch.ones_like(hessian, dtype=torch.bool)
    dims = live.sum(dim=1, keepdim=True).clamp(min=1)
    avg = hessian.masked_fill(~live, 0).sum(dim=1, keepdim=True) / dims
    safe = torch.maximum(hessian, 0.05 * avg + 1e-12)
    kappa = (1 - 2.0 / (K_probe * views.clamp(min=1))).clamp(min=0.25).sqrt()
    unit = kappa[:, None] * (mass[:, None] / (dims * safe)).sqrt()
    return unit.masked_fill(~live | (views[:, None] < 3), 0)


@torch.no_grad()
def _feature_steps(pc):
    # The grid predicts a single feature step per anchor. Avoid materializing
    # grid contexts for the entire scene at once.
    steps = []
    for anchors in pc.get_anchor.split(3000):
        context = pc.get_grid_mlp(pc.calc_interp_feat(anchors))
        steps.append(1.0 + torch.tanh(context[:, -3:-2]))
    return torch.cat(steps, dim=0)


@torch.enable_grad()
def _probe_view(pc, cam, pipe, background, tm, visible, first_round):
    from gaussian_renderer import render

    pkg = render(cam, pc, pipe, background, visible_mask=visible, probe_jnd_grad=True)
    mass = _blending_mass(pkg, pc.n_offsets) if first_round else None
    if not pkg["opacity"].numel():
        return mass, None
    rgb = pkg["render"]
    y = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
    z = torch.randint_like(y, 0, 2).mul_(2).sub_(1)
    score = (z * y / (torch.as_tensor(tm, device=y.device, dtype=y.dtype) + 1e-4)).sum()
    # A single VJP frees this view's graph without accumulating gradients in
    # any training parameter, even when called inside the final no_grad report.
    grad, = torch.autograd.grad(score, pc._anchor_feat)
    return mass, grad.detach()


@torch.no_grad()
def compute_jnd_deadzone_basis(pc, train_cameras, pipe, background, tm_dict, K_probe=4):
    """Return the unclipped unit-gamma radius and Q for a common-random-number sweep."""
    from gaussian_renderer import prefilter_voxel

    cameras = list(train_cameras)
    if K_probe < 1 or not cameras:
        raise ValueError("JND probing requires K_probe >= 1 and training cameras")
    feat = pc._anchor_feat
    hessian = torch.zeros_like(feat)
    mass = feat.new_zeros(feat.shape[0])
    views = torch.zeros_like(mass)
    was_training = pc.get_color_mlp.training
    pc.eval()
    try:
        for r in range(K_probe):
            for cam in cameras:
                visible = prefilter_voxel(cam, pc, pipe, background)
                if not visible.any():
                    continue
                m_vis, grad = _probe_view(
                    pc, cam, pipe, background, tm_dict[cam.image_name], visible, r == 0
                )
                if r == 0:
                    mass[visible] += m_vis
                    views[visible] += (m_vis > 1e-8).float()
                if grad is not None:
                    hessian.addcmul_(grad, grad, value=1.0 / K_probe)
                del grad
        dim_mask = pc.klt_dim_mask if pc.klt_ddt_active else None
        return _unit_radius(hessian, mass, views, dim_mask, K_probe), _feature_steps(pc)
    finally:
        if was_training:
            pc.train()


def compute_jnd_deadzone_radius(pc, train_cameras, pipe, background, tm_dict,
                                gamma=0.3, K_probe=4, K_max=2.0):
    if gamma < 0 or K_max < 0:
        raise ValueError("gamma and K_max must be nonnegative")
    unit, q = compute_jnd_deadzone_basis(pc, train_cameras, pipe, background, tm_dict, K_probe)
    return torch.minimum(gamma * unit, K_max * q)


def apply_smooth_3d_cdzq(feat_in, mean, scale, prob, Q_feat, delta_3d, dim_mask, deform_mlp):
    """Causally shrink toward the two modes using posterior responsibilities and STE."""
    with torch.no_grad():
        mean_scale = torch.cat([mean, scale, prob], dim=-1)
        scale = scale.clamp(min=1e-9)
        radius = (delta_3d - 0.5 * Q_feat).clamp(min=0)
        f_shrunk = torch.zeros_like(feat_in)
        for cc in range(5):
            sl = slice(10 * cc, 10 * (cc + 1))
            mean_adj, scale_adj, prob_adj = deform_mlp(f_shrunk, mean_scale, to_dec=cc)
            f = feat_in[:, sl]
            diff = torch.stack([mean[:, sl], mean_adj], dim=-1) - f.unsqueeze(-1)
            sigma = torch.stack([scale[:, sl], scale_adj.clamp(min=1e-9)], dim=-1)
            logits = torch.stack([prob[:, sl], prob_adj], dim=-1)
            # Both log-softmax normalization and log(sqrt(2*pi)) cancel.
            log_density = logits - sigma.log() - 0.5 * (diff / sigma).square()
            resp = torch.softmax(log_density, dim=-1)
            shift = diff.sign() * torch.minimum(diff.abs(), radius[:, sl, None])
            result = f + (resp * shift).sum(dim=-1)
            # Monotonicity guard prevents asymmetric-variance bimodal peak drag (sigma_0 << sigma_1).
            log_p_old = torch.logsumexp(log_density, dim=-1)
            diff_new = torch.stack([mean[:, sl], mean_adj], dim=-1) - result.unsqueeze(-1)
            log_p_new = torch.logsumexp(
                logits - sigma.log() - 0.5 * (diff_new / sigma).square(), dim=-1
            )
            result = torch.where(log_p_new >= log_p_old, result, f)
            if dim_mask is not None:
                result = result.masked_fill(dim_mask[:, sl] == 0, 0)
            f_shrunk[:, sl] = result
    return feat_in + (f_shrunk - feat_in).detach()


@torch.no_grad()
def rdoq_segment(feat_raw, k0, q, delta, dim_mask, mean, mean_adj, scale, scale_adj,
                 probs, entropy_model, feat_global_mean, kmax=2, eta_dist=0.5):
    """Choose symbols for one causal block at fixed context. Never search DDT zeros."""
    if kmax < 0 or eta_dist < 0:
        raise ValueError("kmax and eta_dist must be nonnegative")
    live = dim_mask == 1
    final = (k0 * q).masked_fill(~live, 0)
    active = live & (delta > 0.5 * q)
    step = q[active].unsqueeze(-1)
    if step.numel() == 0 or kmax == 0:
        return final
    offsets = torch.arange(-kmax, kmax + 1, device=q.device, dtype=q.dtype)
    candidates = (k0[active].unsqueeze(-1) + offsets) * step

    def expand(x):
        return x[active].unsqueeze(-1).expand_as(candidates)

    bits = entropy_model(
        candidates, expand(mean), expand(mean_adj), expand(scale), expand(scale_adj),
        expand(probs[..., 0]), expand(probs[..., 1]),
        Q=step.expand_as(candidates), x_mean=feat_global_mean,
    )
    radius = delta[active].unsqueeze(-1)
    dist = candidates - feat_raw[active].unsqueeze(-1)
    valid = dist.abs() <= torch.maximum(radius, 0.5 * step) + 1e-6
    valid[:, kmax] = True
    # Re-center bits per element before adding tie-breaker so float32 ULP at ~30 bits never swallows 1e-6.
    bits_valid = bits.masked_fill(~valid, float("inf"))
    bits_rel = bits_valid - bits_valid.amin(dim=-1, keepdim=True)
    tie_weight = max(float(eta_dist), 1e-6)
    cost = bits_rel + tie_weight * dist.square() / (radius.square() + 1e-8)
    best = cost.masked_fill(~valid, float("inf")).argmin(dim=-1, keepdim=True)
    final[active] = candidates.gather(1, best).squeeze(1)
    return final
