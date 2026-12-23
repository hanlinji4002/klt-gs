"""Small deterministic CPU checks. No datasets, rasterizer, GPCC or entropy coding."""
import importlib.util
import math
from pathlib import Path
import py_compile
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import warnings

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from klt_gs.klt_cpc import compute_klt_jnd_map
from klt_gs.cdzq import (apply_smooth_3d_cdzq, compute_jnd_deadzone_radius,
                         leaky_jnd_l1, prepare_jnd_maps, rdoq_segment)
from scripts.run_cdzq_stage1_probe import _infer_ddt


def _cpu_model_module():
    # Import the real channel context, STE and GMM without loading native extensions
    # or constructing a CUDA GaussianModel. No mocked operation is used in the math.
    stubs = {name: Mock() for name in ("plyfile", "simple_knn._C", "torch_scatter",
                                      "_gridencoder", "arithmetic")}
    with patch.dict(sys.modules, stubs), warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        spec = importlib.util.spec_from_file_location("cpu_model", ROOT / "scene/gaussian_model.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module


class CDZQMath(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = _cpu_model_module()

    def test_compile(self):
        paths = ["klt_gs/klt_cpc.py", "klt_gs/cdzq.py", "gaussian_renderer/__init__.py",
                 "scene/gaussian_model.py", "utils/encodings.py", "train.py",
                 "scripts/run_cdzq_stage1_probe.py", "tests/test_cdzq_math.py"]
        with tempfile.TemporaryDirectory() as tmp:
            for i, path in enumerate(paths):
                py_compile.compile(str(ROOT / path), cfile=str(Path(tmp) / f"{i}.pyc"), doraise=True)

    def test_jnd_map(self):
        rgb = np.random.default_rng(13).integers(0, 256, (77, 85, 3), dtype=np.uint8)
        for mode in ("patch", "image"):
            for flat in (np.zeros((3, 5)), np.full((24, 21, 3), 127, dtype=np.uint8),
                         np.ones((16, 16))):
                self.assertFalse(compute_klt_jnd_map(flat, mode=mode).any())
            tm = compute_klt_jnd_map(rgb, mode=mode)
            self.assertEqual(tm.dtype, np.float32)
            self.assertEqual(tm.shape, (77, 85))
            self.assertTrue(0 <= tm.min() < tm.max() <= 1)
            np.testing.assert_allclose(tm, compute_klt_jnd_map(rgb / 255., mode=mode))
            raw = compute_klt_jnd_map(rgb, sigma_smooth=0, mode=mode)
            self.assertLess(tm.std(), raw.std())
        with self.assertRaises(ValueError):
            compute_klt_jnd_map(rgb, mode="unknown")

    def test_cache_and_leaky_loss(self):
        cam = SimpleNamespace(image_name="view", image_height=9, image_width=11,
                              original_image=torch.ones(3, 9, 11))
        with tempfile.TemporaryDirectory() as directory:
            prepare_jnd_maps([cam], directory)
            del cam.original_image
            self.assertEqual(prepare_jnd_maps([cam], directory)["view"].shape, (9, 11))
        image = torch.tensor([0.05, 0.3], requires_grad=True)
        loss = leaky_jnd_l1(image, torch.zeros(2), torch.full((2,), 0.1))
        loss.backward()
        torch.testing.assert_close(image.grad, torch.tensor([0.1, 0.5]))

    def _smooth(self, x, mu0=-2., mu1=2., mask=None):
        calls = []
        mean, scale = torch.full_like(x, mu0), torch.full_like(x, 0.5)
        prob = torch.zeros_like(x)

        def deform(prefix, context, to_dec):
            calls.append((to_dec, prefix.clone()))
            self.assertFalse(torch.is_grad_enabled())
            self.assertTrue(torch.equal(context, torch.cat([mean, scale, prob], -1)))
            return torch.full_like(x[:, :10], mu1), scale[:, :10], prob[:, :10]

        result = apply_smooth_3d_cdzq(
            x, mean, scale, prob, torch.ones_like(x[:, :1]), torch.ones_like(x), mask, deform
        )
        self.assertEqual([i for i, _ in calls], list(range(5)))
        for i, prefix in calls:
            torch.testing.assert_close(prefix[:, :10*i], result[:, :10*i])
        return result

    def test_bimodal_valley_and_continuity(self):
        x = torch.tensor([-.3, -1e-6, 0., 1e-6, .3], dtype=torch.float64)[:, None].repeat(1, 50)
        y = self._smooth(x)
        self.assertTrue((y[x < 0] < x[x < 0]).all() and (y[x > 0] > x[x > 0]).all())
        self.assertTrue((y[2] == 0).all())
        self.assertLess(float((y[3] - y[1]).abs().max()), 2e-5)

    def test_unimodal_eq16_and_ste(self):
        x = torch.linspace(-2, 2, 50).reshape(1, -1).requires_grad_()
        y = self._smooth(x, 0.2, 0.2)
        expected = 0.2 + (x - 0.2).sign() * ((x - 0.2).abs() - 0.5).relu()
        torch.testing.assert_close(y, expected)
        y.sum().backward()
        torch.testing.assert_close(x.grad, torch.ones_like(x))
        mask = torch.ones_like(x)
        mask[:, 17:] = 0
        self.assertTrue((self._smooth(x, mask=mask)[:, 17:] == 0).all())
        for args in [(x, torch.ones_like(x)), (x, torch.ones_like(x), x.mean().detach())]:
            grad, = torch.autograd.grad(self.model.STE_multistep.apply(*args).sum(), x)
            torch.testing.assert_close(grad, torch.ones_like(x))

    def test_probe_mass_visibility_floor_and_cap(self):
        # Three anchors, two channels, two children. Only the first and third
        # anchors pass the frustum, the third contributes in two views only.
        feat = torch.nn.Parameter(torch.ones(3, 2))
        net = torch.nn.Linear(1, 1)
        pc = SimpleNamespace(
            _anchor_feat=feat, get_color_mlp=net, train=net.train, eval=net.eval,
            get_anchor=torch.ones(3, 3), n_offsets=2, klt_ddt_active=True,
            klt_dim_mask=torch.tensor([[1, 1], [1, 0], [1, 0]]),
            calc_interp_feat=lambda x: x, get_grid_mlp=lambda x: torch.zeros_like(x),
        )
        cams = [SimpleNamespace(image_name=str(i)) for i in range(3)]
        maps = {cam.image_name: torch.full((1, 1), 0.9999) for cam in cams}

        def render(cam, model, pipe, bg, visible_mask, probe_jnd_grad):
            self.assertTrue(probe_jnd_grad and not net.training)
            self.assertTrue(torch.is_grad_enabled())
            rgb = feat[0, 0].expand(3, 1, 1)
            return dict(render=rgb, mask=torch.tensor([False, True, True, True]),
                        the_mask=torch.tensor([True, False, True]),
                        opacity=torch.tensor([[.5], [.25]]),
                        gpi=torch.tensor([.5, .5 if cam != cams[-1] else 0.]))

        renderer = SimpleNamespace(render=render, prefilter_voxel=lambda *a: torch.tensor([1, 0, 1]).bool())
        with patch.dict(sys.modules, {"gaussian_renderer": renderer}), torch.no_grad():
            delta = compute_jnd_deadzone_radius(pc, cams, None, None, maps, gamma=1, K_probe=2)
        # M=1.5, H=(3,0), d=2, kappa=sqrt(2/3), floor=0.075, cap=2.
        self.assertAlmostEqual(delta[0, 0].item(), math.sqrt(1 / 6), places=6)
        self.assertEqual(delta[0, 1].item(), 2.)
        self.assertEqual(delta[1:].count_nonzero().item(), 0)
        self.assertTrue(net.training)
        self.assertIsNone(feat.grad)

    @torch.no_grad()
    def test_five_causal_segments(self):
        # Simulate only the prefix and symbol choices. No files or codec calls.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(5)
            deform = self.model.Channel_CTX_fea()
        entropy = self.model.Entropy_gaussian_mix_prob_2()
        raw = torch.full((3, 50), 1.8)
        mask = torch.arange(50)[None, :] < torch.tensor([[17], [31], [50]])
        delta = torch.full_like(raw, 2.)
        delta[:, ::7] = 0.5
        q = torch.ones_like(raw)
        mean, scale, prob = torch.zeros_like(raw), torch.ones_like(raw), torch.ones_like(raw)
        scale[:, 0] = -0.3
        context = torch.cat([mean, scale, prob], -1)
        scale = scale.clamp(min=1e-9)
        k0 = torch.round(raw / q)
        nn = k0 * q * mask
        enc, dec = nn.clone(), torch.zeros_like(raw)
        global_mean = (raw * mask).mean()
        savings = 0.
        for cc in range(5):
            sl = slice(10*cc, 10*(cc+1))
            torch.testing.assert_close(enc[:, :10*cc], dec[:, :10*cc])
            m, s, p = deform(enc, context, to_dec=cc)
            for a, b in zip((m, s, p), deform(dec, context, to_dec=cc)):
                torch.testing.assert_close(a, b, atol=0, rtol=0)
            weights = torch.softmax(torch.stack([prob[:, sl], p], -1), -1)
            active = mask[:, sl] & (delta[:, sl] > 0.5 * q[:, sl])

            def candidate_bits(x, *params, Q, x_mean):
                self.assertIs(x_mean, global_mean)
                self.assertEqual(x.shape, (int(active.sum()), 5))
                return entropy(x, *params, Q=Q, x_mean=x_mean)

            final = rdoq_segment(raw[:, sl], k0[:, sl], q[:, sl], delta[:, sl], mask[:, sl],
                                 mean[:, sl], m, scale[:, sl], s, weights, candidate_bits, global_mean)
            enc[:, sl] = final
            dec[:, sl] = torch.round(final / q[:, sl]) * q[:, sl]
            torch.testing.assert_close(final[~active], nn[:, sl][~active])

            def rate(x):
                return entropy(x, mean[:, sl], m, scale[:, sl], s, weights[..., 0], weights[..., 1],
                               Q=q[:, sl], x_mean=global_mean)

            # Compare at the same causal prefix, including the nearest grid point.
            saved = rate(nn[:, sl]) - rate(final)
            self.assertTrue((saved >= -1e-6).all())
            savings += saved.sum().item()
        self.assertGreater(savings, 0)
        self.assertTrue((enc[~mask] == 0).all())
        torch.testing.assert_close(enc, dec, atol=0, rtol=0)

    def test_checkpoint_and_legacy_mask(self):
        # Construct only the small state used by capture/restore, bypass CUDA setup.
        cls = self.model.GaussianModel
        pc = cls.__new__(cls)
        torch.nn.Module.__init__(pc)
        for name in ("_anchor", "_offset", "_mask", "_scaling", "_rotation", "_opacity"):
            setattr(pc, name, torch.nn.Parameter(torch.ones(2, 3)))
        pc._anchor_feat = torch.nn.Parameter(torch.tensor([[1., 0., 2., 0.], [0., 0., 0., 0.]]))
        pc.x_bound_min, pc.x_bound_max = torch.zeros(1, 3), torch.ones(1, 3)
        pc.spatial_lr_scale, pc.voxel_size = 1., 0.01
        pc.optimizer, pc.max_radii2D = None, torch.zeros(2)
        _infer_ddt(pc)
        expected = torch.tensor([[1., 1., 1., 0.], [0., 0., 0., 0.]])
        torch.testing.assert_close(pc.klt_dim_mask, expected)
        saved = pc.capture()
        pc.klt_dim_mask, pc.klt_ddt_active = None, False
        pc.restore(saved)
        self.assertTrue(pc.klt_ddt_active)
        torch.testing.assert_close(pc.klt_dim_mask, expected)
        del saved["klt_dim_mask"], saved["klt_ddt_active"]
        pc.restore(saved)
        self.assertFalse(pc.klt_ddt_active)
        self.assertIsNone(pc.klt_dim_mask)

    def test_jnd_map_quadrant_and_white_bg_no_inversion(self):
        rng = np.random.default_rng(42)
        # 4-quadrant synthetic test: pure white 255 flat, smooth ramp, dark texture, bright texture
        img = np.zeros((128, 128), dtype=np.float64)
        img[:64, :64] = 255.0
        img[:64, 64:] = np.linspace(50.0, 200.0, 64)[None, :]
        img[64:, :64] = np.clip(50.0 + rng.normal(0.0, 25.0, (64, 64)), 0.0, 255.0)
        img[64:, 64:] = np.clip(180.0 + rng.normal(0.0, 25.0, (64, 64)), 0.0, 255.0)
        tm = compute_klt_jnd_map(img)
        # Interior regions away from quadrant boundaries (Gaussian sigma=1.5 -> radius=6)
        flat_mean = float(tm[10:54, 10:54].mean())
        ramp_mean = float(tm[10:54, 74:118].mean())
        dark_mean = float(tm[74:118, 10:54].mean())
        bright_mean = float(tm[74:118, 74:118].mean())
        self.assertEqual(flat_mean, 0.0)
        self.assertGreater(dark_mean, 5.0 * max(ramp_mean, 1e-6))
        self.assertGreater(bright_mean, 5.0 * max(ramp_mean, 1e-6))
        self.assertTrue(0.7 <= dark_mean / bright_mean <= 1.4)
        # White-background textured-center image (NeRF_Synthetic-like)
        obj = np.full((128, 128), 255.0, dtype=np.float64)
        obj[40:88, 40:88] = np.clip(120.0 + rng.normal(0.0, 30.0, (48, 48)), 0.0, 255.0)
        tm_obj = compute_klt_jnd_map(obj)
        self.assertEqual(float(tm_obj[:24, :24].max()), 0.0)
        self.assertGreater(float(tm_obj[48:80, 48:80].mean()), 0.01)

    def test_cache_subdirectory_and_resolution_isolation(self):
        rng = np.random.default_rng(7)
        c1 = SimpleNamespace(image_name="cam0/0001.png", image_height=16, image_width=16,
                             original_image=torch.from_numpy(rng.random((3, 16, 16), dtype=np.float32)))
        c2 = SimpleNamespace(image_name="cam1/0001.png", image_height=16, image_width=16,
                             original_image=torch.from_numpy(rng.random((3, 16, 16), dtype=np.float32)))
        c3 = SimpleNamespace(image_name="cam0/0001.png", image_height=32, image_width=32,
                             original_image=torch.from_numpy(rng.random((3, 32, 32), dtype=np.float32)))
        with tempfile.TemporaryDirectory() as d:
            m1 = prepare_jnd_maps([c1, c2], d)
            m3 = prepare_jnd_maps([c3], d)
            self.assertEqual(len(list(Path(d).glob("*.npy"))), 3)
            self.assertFalse(torch.equal(m1["cam0/0001.png"], m1["cam1/0001.png"]))
            self.assertEqual(m3["cam0/0001.png"].shape, (32, 32))

    def test_asymmetric_bimodal_density_monotonic(self):
        x = torch.linspace(-0.5, 2.5, 31, dtype=torch.float64)[:, None].repeat(1, 50)
        mean = torch.zeros_like(x)
        scale = torch.full_like(x, 0.1)
        prob = torch.zeros_like(x)

        def deform(prefix, context, to_dec):
            return torch.full_like(x[:, :10], 2.0), torch.full_like(x[:, :10], 3.0), torch.zeros_like(x[:, :10])

        y = apply_smooth_3d_cdzq(
            x, mean, scale, prob, torch.ones_like(x[:, :1]), torch.full_like(x, 2.5), None, deform
        )
        # Density at y must be >= density at x everywhere, and peak at x=0 must not be dragged off.
        def log_mix(val):
            s0, s1 = torch.full_like(val, 0.1), torch.full_like(val, 3.0)
            lp0 = -s0.log() - 0.5 * ((val - 0.0) / s0).square()
            lp1 = -s1.log() - 0.5 * ((val - 2.0) / s1).square()
            return torch.logsumexp(torch.stack([lp0, lp1], dim=-1), dim=-1)

        self.assertTrue((log_mix(y) >= log_mix(x) - 1e-10).all())
        peak_row = torch.where(x[:, 0].abs() < 1e-9)[0].item()
        torch.testing.assert_close(y[peak_row], x[peak_row])

    @torch.no_grad()
    def test_rdoq_eta_zero_far_tail_tie_keeps_k0(self):
        entropy = self.model.Entropy_gaussian_mix_prob_2()
        raw = torch.full((4, 10), 50.0)
        q = torch.ones_like(raw)
        k0 = torch.round(raw / q)
        delta = torch.full_like(raw, 2.0)
        mask = torch.ones_like(raw)
        mean = torch.zeros_like(raw)
        scale = torch.full_like(raw, 0.1)
        probs = torch.full((4, 10, 2), 0.5)
        out = rdoq_segment(
            raw, k0, q, delta, mask, mean, mean, scale, scale, probs,
            entropy, raw.mean(), kmax=2, eta_dist=0.0,
        )
        torch.testing.assert_close(out, k0 * q)

    def test_stage2_materialize_cdzq_features(self):
        cls = self.model.GaussianModel
        pc = cls.__new__(cls)
        torch.nn.Module.__init__(pc)
        pc.feat_dim = 50
        pc.n_offsets = 10
        pc.voxel_size = 0.01
        pc.decoded_version = False
        pc._anchor = torch.nn.Parameter(torch.zeros(3, 3))
        raw_feat = torch.full((3, 50), 1.6)
        pc._anchor_feat = torch.nn.Parameter(raw_feat.clone())
        pc.klt_dim_mask = (torch.arange(50)[None, :] < torch.tensor([[17], [25], [50]])).float()
        pc.klt_ddt_active = True
        pc.enable_cdzq_train = True
        pc.delta_3d_cache = torch.full((3, 50), 1.5)
        pc.calc_interp_feat = lambda a: a
        out_dim = 50 * 3 + 6 + 6 + 30 + 30 + 3
        pc.mlp_grid = lambda x: torch.zeros(x.shape[0], out_dim, dtype=x.dtype, device=x.device)
        pc.mlp_deform = lambda prefix, ctx, to_dec=-1: (
            torch.zeros(prefix.shape[0], 10),
            torch.ones(prefix.shape[0], 10),
            torch.zeros(prefix.shape[0], 10),
        )
        changed = pc.materialize_cdzq_features()
        self.assertTrue(changed)
        self.assertIsNone(pc.delta_3d_cache)
        self.assertFalse(pc.enable_cdzq_train)
        # Q_feat = 1.0, radius = delta - 0.5 = 1.0, target = 0.0 -> 1.6 shrinks to 0.6 on live channels, 0 on masked.
        expected = torch.full((3, 50), 0.6) * pc.klt_dim_mask
        torch.testing.assert_close(pc._anchor_feat.data, expected)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
