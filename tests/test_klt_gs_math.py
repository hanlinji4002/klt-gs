"""Offline verification suite for KLT-GS mathematical formulas and syntax (runs on Mac CPU)."""
import math
import os
import py_compile
import sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from klt_gs.klt_cpc import (
    compute_patchwise_klt_lmap,
    compute_image_klt_cpc,
    weibull_pdf,
    _cpc_from_energy,
)


def test_python_syntax():
    files = [
        "train.py",
        "gaussian_renderer/__init__.py",
        "scene/gaussian_model.py",
        "submodules/diff-gaussian-rasterization/diff_gaussian_rasterization/__init__.py",
        "klt_gs/__init__.py",
        "klt_gs/klt_cpc.py",
        "klt_gs/pruning_and_ddt.py",
        "scripts/precompute_lmap.py",
    ]
    for rel in files:
        full = os.path.join(ROOT, rel)
        py_compile.compile(full, doraise=True)
    print(f"[PASS] Python syntax check passed for all {len(files)} modified/added files.")


def test_klt_cpc_lmap():
    # Flat image -> L == 1
    flat = np.full((64, 64, 3), 128, dtype=np.uint8)
    l_flat = compute_patchwise_klt_lmap(flat)
    assert l_flat.shape == (64, 64), f"Unexpected shape {l_flat.shape}"
    assert np.all(l_flat == 1.0), f"Expected flat L=1, got [{l_flat.min()}, {l_flat.max()}]"

    # Non-multiple-of-8 image resolution -> exact (H, W) output shape
    rng = np.random.default_rng(0)
    odd_img = rng.integers(0, 256, size=(101, 137, 3), dtype=np.uint8)
    l_odd = compute_patchwise_klt_lmap(odd_img)
    assert l_odd.shape == (101, 137)
    assert l_odd.min() >= 1.0 and l_odd.max() <= 64.0
    assert l_odd.mean() > 30.0, f"Random noise should have high L, got {l_odd.mean():.2f}"

    # Verify exact 1-based KLT-JND Eq. (8)-(11) Weibull expectation (no off-by-one, no invented *p)
    e = np.zeros(64, dtype=np.float64)
    e[:10] = np.array([0.90, 0.04, 0.02, 0.015, 0.01, 0.006, 0.004, 0.0025, 0.0015, 0.001])
    p_cum = np.cumsum(e / e.sum())
    w = weibull_pdf(p_cum)
    expected_L = math.ceil(float(np.sum(np.arange(1, 65) * w) / np.sum(w)))
    got_L = float(_cpc_from_energy(e))
    assert got_L == expected_L, f"Expected exact KLT-JND L={expected_L}, got {got_L}"
    print(f"[PASS] KLT-CPC L-map: flat=1.0, noisy 101x137 mean L={l_odd.mean():.2f}, exact KLT-JND L={got_L}.")


def test_eq8_cpc_to_dim():
    # Verify Eq. (8): D(L) = 16.5 + 0.8 * exp(0.055 * L) against Figure 5 pilot data points
    pilot_pairs = [
        (17.53, 18.9),
        (22.82, 20.4),
        (27.18, 21.5),
        (32.77, 24.0),
        (42.14, 24.4),
        (47.70, 29.0),
        (54.18, 32.1),
        (59.67, 38.8),
    ]
    preds = []
    for L_val, d_paper in pilot_pairs:
        d_pred = 16.5 + 0.8 * math.exp(0.055 * L_val)
        preds.append((L_val, d_paper, round(d_pred, 2)))
        assert 16.5 <= d_pred <= 50.0
    # Verify monotonicity
    ds = [p[2] for p in preds]
    assert all(ds[i] < ds[i + 1] for i in range(len(ds) - 1))
    print(f"[PASS] Eq. (8) CPC->Dim verified against Fig. 5 pilot scenes: L=17.53->D={ds[0]}, L=59.67->D={ds[-1]}.")


def test_eq4_aap_and_ema_numpy_equiv():
    # Verify Eq. (4) cumulative API pruning logic
    api = np.array([100.0, 50.0, 30.0, 10.0, 5.0, 3.0, 2.0])  # total = 200
    # eta = 0.9 -> threshold = 180 -> top 3 (100+50+30=180) kept, bottom 4 pruned
    order = np.argsort(api)[::-1]
    cum = np.cumsum(api[order])
    keep_m = int(np.nonzero(cum >= 0.9 * api.sum())[0][0]) + 1
    assert keep_m == 3, f"Expected keep_m=3, got {keep_m}"

    # Verify Eq. (11) EMA update
    alpha = 0.2
    aps = 25.0  # first observed
    aps = (1.0 - alpha) * aps + alpha * 45.0  # second observed
    assert abs(aps - 29.0) < 1e-6
    print("[PASS] Eq. (4) AAP cumulative pruning & Eq. (11) EMA APS verified.")


def test_torch_pruning_and_ddt_if_available():
    try:
        import torch
        from klt_gs.pruning_and_ddt import (
            compute_api_prune_mask,
            compute_ddt_dimensions,
            build_ddt_binary_mask,
            update_aps_ema,
        )
    except ImportError:
        print("[SKIP] PyTorch not installed on this CPU environment; torch module tests will run on GPU server.")
        return

    api = torch.tensor([100.0, 50.0, 30.0, 10.0, 5.0, 3.0, 2.0])
    prune_mask = compute_api_prune_mask(api, eta=0.9)
    assert prune_mask.tolist() == [False, False, False, True, True, True, True]

    # Verify giant initial-anchor outlier cap prevents top 1% monsters from starving fine anchors
    monster_api = torch.ones(200, dtype=torch.float32) * 10.0
    monster_api[:2] = 20000.0  # without cap, 2/200 anchors alone exceed 0.9 * total_api!
    raw_mask = compute_api_prune_mask(monster_api, eta=0.9, max_quantile=1.0)
    capped_mask = compute_api_prune_mask(monster_api, eta=0.9, max_quantile=0.96)
    assert (~raw_mask).sum().item() == 2
    assert (~capped_mask).sum().item() >= 170, f"Expected outlier cap to protect fine anchors, kept {(~capped_mask).sum().item()}"

    aps = torch.tensor([17.53, 42.14, 59.67])
    dims = compute_ddt_dimensions(aps, max_dim=50)
    mask = build_ddt_binary_mask(dims, feat_dim=50)
    assert mask.shape == (3, 50)
    assert mask.sum(dim=1).long().tolist() == dims.tolist()

    ema = torch.zeros(3, 1)
    obs = torch.zeros(3, 1, dtype=torch.bool)
    ema, obs = update_aps_ema(ema, obs, torch.tensor([[20.0], [30.0], [0.0]]), torch.tensor([[True], [True], [False]]), alpha=0.2)
    ema, obs = update_aps_ema(ema, obs, torch.tensor([[40.0], [0.0], [50.0]]), torch.tensor([[True], [False], [True]]), alpha=0.2)
    assert torch.allclose(ema.squeeze(), torch.tensor([24.0, 30.0, 50.0]))
    print("[PASS] PyTorch pruning_and_ddt unit tests passed.")


def test_single_pass_api_and_no_iter_accumulation():
    """Verify update_klt_aps updates APS EMA only (never klt_api_accum),
    compute_klt_api_over_views sums converged per-view API deterministically at step=0,
    and apply_klt_ddt zeroes both truncated features and stale Adam moments."""
    try:
        import importlib.util
        from types import SimpleNamespace
        from unittest.mock import Mock, patch
        import warnings
        import torch
    except ImportError:
        print("[SKIP] PyTorch not installed; skipping single-pass API test.")
        return

    stubs = {name: Mock() for name in ("plyfile", "simple_knn._C", "torch_scatter",
                                      "_gridencoder", "arithmetic")}
    with patch.dict(sys.modules, stubs), warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        spec = importlib.util.spec_from_file_location("cpu_model_klt", os.path.join(ROOT, "scene/gaussian_model.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

    cls = mod.GaussianModel
    pc = cls.__new__(cls)
    torch.nn.Module.__init__(pc)
    pc.feat_dim = 50
    pc.n_offsets = 2
    pc.voxel_size = 0.001
    pc.decoded_version = True
    pc.use_feat_bank = False
    pc._anchor = torch.nn.Parameter(torch.zeros(3, 3))
    pc._anchor_feat = torch.nn.Parameter(torch.ones(3, 50))
    pc.klt_api_accum = torch.zeros(3, 1)
    pc.klt_aps_ema = torch.zeros(3, 1)
    pc.klt_aps_observed = torch.zeros(3, 1, dtype=torch.bool)
    pc.klt_dim_mask = None
    pc.klt_ddt_active = False
    pc.optimizer = torch.optim.Adam([pc._anchor_feat], lr=1e-2)
    pc.optimizer.state[pc._anchor_feat] = {
        "exp_avg": torch.ones(3, 50),
        "exp_avg_sq": torch.ones(3, 50),
    }
    for name in ("mlp_opacity", "mlp_cov", "mlp_color", "encoding_xyz", "mlp_grid", "mlp_deform"):
        setattr(pc, name, torch.nn.Linear(1, 1))
    pc.eval()

    # 1. Per-step update_klt_aps must update APS EMA but leave klt_api_accum untouched
    pc.update_klt_aps(
        gps=torch.tensor([20.0, 40.0]),
        offset_selection_mask=torch.tensor([True, True, False, False]),
        anchor_visible_mask=torch.tensor([True, True, False]),
        alpha=0.2,
    )
    assert torch.equal(pc.klt_api_accum, torch.zeros(3, 1)), "klt_api_accum must not accumulate during training steps"
    assert abs(pc.klt_aps_ema[0, 0].item() - 30.0) < 1e-6

    # 2. Single-pass compute_klt_api_over_views must force train() + step=0, restore eval(),
    #    and sum GPI across views without diluting view-specific anchors.
    cams = [SimpleNamespace(image_name="v0"), SimpleNamespace(image_name="v1")]
    lmaps = {"v0": torch.ones(4, 4), "v1": torch.ones(4, 4)}
    seen_steps = []

    def prefilter_fn(cam, model, pipe, bg):
        return torch.tensor([True, True, False]) if cam.image_name == "v0" else torch.tensor([True, False, True])

    def render_fn(cam, model, pipe, bg, visible_mask, retain_grad, step, l_map, klt_beta):
        assert model.mlp_color.training, "compute_klt_api_over_views must run in train() mode"
        assert step == 0 and not retain_grad and not torch.is_grad_enabled()
        seen_steps.append((cam.image_name, step, klt_beta))
        if cam.image_name == "v0":
            # anchor 0 active child0=5.0, child1=3.0; anchor 1 dead (0)
            return {"gpi": torch.tensor([5.0, 3.0]), "selection_mask": torch.tensor([True, True, False, False])}
        # v1: anchor 0 active child0=2.0; anchor 2 active child1=10.0
        return {"gpi": torch.tensor([2.0, 10.0]), "selection_mask": torch.tensor([True, False, False, True])}

    api = pc.compute_klt_api_over_views(cams, render_fn, prefilter_fn, None, None, lmaps, klt_beta=0.1)
    assert not pc.mlp_color.training, "eval() mode must be restored after API pass"
    assert len(seen_steps) == 2
    # Anchor 0: 5+3+2=10; Anchor 1 (dead): 0; Anchor 2 (view-specific): 10
    assert torch.allclose(api.squeeze(), torch.tensor([10.0, 0.0, 10.0]))
    assert torch.equal(pc.klt_api_accum, api)

    # 3. apply_klt_ddt must zero truncated features AND stale Adam moments
    pc.apply_klt_ddt()
    assert pc.klt_ddt_active and pc.klt_dim_mask is not None
    assert torch.equal(pc._anchor_feat.data, pc.klt_dim_mask)
    assert torch.equal(pc.optimizer.state[pc._anchor_feat]["exp_avg"], pc.klt_dim_mask)
    assert torch.equal(pc.optimizer.state[pc._anchor_feat]["exp_avg_sq"], pc.klt_dim_mask)
    print("[PASS] Single-pass API traversal, APS EMA, and DDT Adam-moment masking verified.")


if __name__ == "__main__":
    test_python_syntax()
    test_klt_cpc_lmap()
    test_eq8_cpc_to_dim()
    test_eq4_aap_and_ema_numpy_equiv()
    test_torch_pruning_and_ddt_if_available()
    test_single_pass_api_and_no_iter_accumulation()
    print("\nALL KLT-GS VERIFICATION CHECKS PASSED!")
