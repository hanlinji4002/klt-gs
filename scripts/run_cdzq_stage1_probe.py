"""Sweep 3D-CDZQ on a trained HAC++/KLT-GS model without running training."""
import argparse
import ast
import copy
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from arguments import ModelParams, PipelineParams
from klt_gs.cdzq import compute_jnd_deadzone_basis, prepare_jnd_maps


def _saved_args(path):
    """Read the literal Namespace written by train.py without executing cfg_args."""
    if not path.is_file():
        return {}
    node = ast.parse(path.read_text().strip(), mode="eval").body
    if not isinstance(node, ast.Call) or getattr(node.func, "id", "") != "Namespace":
        raise ValueError(f"Unexpected configuration in {path}")
    return {kw.arg: ast.literal_eval(kw.value) for kw in node.keywords}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    model = ModelParams(parser)
    pipeline = PipelineParams(parser)
    parser.add_argument("--checkpoint", type=Path, help="Training .pth, or an MLP checkpoint beside its PLY")
    parser.add_argument("--iteration", type=int, default=30000)
    parser.add_argument("--output_dir", type=Path, help="Defaults to <model>/cdzq_stage1")
    parser.add_argument("--gammas", type=float, nargs="+", default=[0., 0.2, 0.4, 0.7, 1.])
    parser.add_argument("--cdzq_k_probe", type=int, default=4)
    parser.add_argument("--cdzq_kmax_rdoq", type=int, default=2)
    parser.add_argument("--cdzq_eta_dist", type=float, default=0.5)
    parser.add_argument("--cdzq_tm_dir", type=Path)
    parser.add_argument("--infer_ddt", action="store_true",
                        help="Infer DDT mask from trailing zero channels when loading legacy PLY/checkpoints without klt_dim_mask.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log2", type=int)
    parser.add_argument("--log2_2D", type=int)
    parser.add_argument("--n_features", type=int)
    parsed = parser.parse_args()
    if not (parsed.model_path or parsed.checkpoint):
        parser.error("Specify a model directory with -m, or a .pth with --checkpoint")
    source = Path(parsed.model_path or parsed.checkpoint).expanduser().resolve()
    if source.suffix == ".pth":
        parsed.checkpoint = source
        source = source.parent
    if source.name.startswith("iteration_") and source.parent.name == "point_cloud":
        parsed.iteration = int(source.name.split("_")[-1])
        source = source.parent.parent
    saved = _saved_args(source / "cfg_args")
    parser.set_defaults(**{k: v for k, v in saved.items() if k in vars(model) or "_" + k in vars(model)})
    args = parser.parse_args()
    args.model_path = str(source)
    args.checkpoint = parsed.checkpoint
    args.iteration = parsed.iteration
    args.output_dir = args.output_dir or source / "cdzq_stage1"
    args.cdzq_tm_dir = args.cdzq_tm_dir or args.output_dir / "tm"
    if not args.source_path:
        parser.error("Specify the original scene with -s when cfg_args lacks source_path")
    if any(g < 0 or not math.isfinite(g) for g in args.gammas):
        parser.error("gammas must be finite and nonnegative")
    if args.cdzq_k_probe < 1 or args.cdzq_kmax_rdoq < 0 or args.cdzq_eta_dist < 0:
        parser.error("Use positive probe count and nonnegative kmax and eta_dist")
    return args, model.extract(args), pipeline.extract(args)


def _read_weights(args):
    root = Path(args.model_path)
    iteration = args.iteration
    capture = root / f"chkpnt{iteration}.pth"
    path = args.checkpoint or (capture if capture.is_file() else None)
    if path:
        obj = torch.load(path, map_location="cpu", weights_only=False)
        if isinstance(obj, (tuple, list)) and len(obj) == 2:
            obj, iteration = obj
        if isinstance(obj, dict) and "model" in obj:
            print(f"[CDZQ] Loading trainable weights from {path}")
            obj.pop("optimizer", None)
            obj.pop("stats", None)
            return obj, None
        if isinstance(obj, dict) and "encoding_xyz" in obj:
            return obj, path.with_name("point_cloud.ply")
        if not isinstance(obj, (list, tuple)):
            raise ValueError(f"Unrecognized checkpoint format in {path}")
        print("[CDZQ] Legacy tuple omits features and networks. Loading its paired PLY and MLPs.")
    folder = root / "point_cloud" / f"iteration_{iteration}"
    if not (folder / "checkpoint.pth").is_file() or not (folder / "point_cloud.ply").is_file():
        raise FileNotFoundError(f"Need point_cloud.ply and checkpoint.pth in {folder}")
    return torch.load(folder / "checkpoint.pth", map_location="cpu", weights_only=False), folder / "point_cloud.ply"


@torch.no_grad()
def _infer_ddt(pc):
    # Preserve interior zeros. Only the all-zero suffix can be inferred from a PLY.
    feat = pc._anchor_feat
    channels = torch.arange(1, feat.shape[1] + 1, device=feat.device)
    last = ((feat.abs() > 0) * channels).amax(dim=1, keepdim=True)
    pc.klt_dim_mask = (channels <= last).to(feat.dtype)
    pc.klt_ddt_active = True
    print("[CDZQ] Missing klt_dim_mask. Inferred DDT from trailing zeros "
          f"(mean live dimensions {last.float().mean().item():.2f}).")


def _log_indicates_ddt(model_dir: Path) -> bool:
    log_path = model_dir / "outputs.log"
    if not log_path.is_file():
        return False
    try:
        text = log_path.read_text(errors="ignore")
    except OSError:
        return False
    return ("DDT Activated" in text) or ("use_klt_gs=True" in text) or ("enable_ddt=True" in text)


def _hash_log2(grid, name):
    offsets = grid[name + ".offsets_list"]
    largest = int((offsets[1:] - offsets[:-1]).max())
    return (largest - 1).bit_length()


def load_model(args, dataset, synthetic):
    from scene import GaussianModel

    weights, ply = _read_weights(args)
    if ply is None:
        grid = {k[len("encoding_xyz."):]: v for k, v in weights["model"].items()
                if k.startswith("encoding_xyz.")}
    else:
        grid = weights["encoding_xyz"]
    pc = GaussianModel(
        dataset.feat_dim, dataset.n_offsets, dataset.voxel_size, dataset.update_depth,
        dataset.update_init_factor, dataset.update_hierachy_factor, dataset.use_feat_bank,
        n_features_per_level=args.n_features or grid["encoding_xyz.params"].shape[1],
        log2_hashmap_size=args.log2 or _hash_log2(grid, "encoding_xyz"),
        log2_hashmap_size_2D=args.log2_2D or _hash_log2(grid, "encoding_xy"),
        is_synthetic_nerf=synthetic,
    )
    if ply is None:
        pc.restore(weights)
    else:
        if not ply.is_file():
            raise FileNotFoundError(f"MLP-only checkpoint needs its matching {ply}")
        pc.load_ply_sparse_gaussian(str(ply))
        pc.load_mlp_checkpoints(weights)
        # Original train.py may save *after* decoding. Those scales and binary
        # masks are already in physical units, and must bypass exp and sigmoid.
        pc.decoded_version = bool(((pc._mask == 0) | (pc._mask == 1)).all()
                                  and (pc._mask[:, -1] == 0).all())
        if pc.decoded_version:
            print("[CDZQ] Post-decode PLY detected. Sweeping from already quantized features.")
        streams = Path(args.model_path) / "bitstreams"
        if (streams / "xyz_gpcc.npz").is_file():
            with np.load(streams / "xyz_gpcc.npz") as geo:
                pc.voxel_size = float(geo["voxel_size"])
        if pc.voxel_size <= 0:
            raise ValueError(
                f"Invalid voxel_size={pc.voxel_size}. Pass --voxel_size explicitly or provide bitstreams/xyz_gpcc.npz."
            )
        if all((streams / f"x_bound_{side}.pkl").exists() for side in ("min", "max")):
            pc.x_bound_min = torch.load(streams / "x_bound_min.pkl", map_location="cuda", weights_only=False)
            pc.x_bound_max = torch.load(streams / "x_bound_max.pkl", map_location="cuda", weights_only=False)
        else:
            print("[CDZQ] No saved grid bounds. Recomputing from PLY coordinates.")
            pc.update_anchor_bound()
        if weights.get("klt_dim_mask") is not None:
            pc.klt_dim_mask = weights["klt_dim_mask"].to(pc._anchor_feat)
            pc.klt_ddt_active = bool(weights.get("klt_ddt_active", True))
            pc.enforce_ddt_mask()
    if pc.klt_dim_mask is None and weights.get("klt_ddt_active") is not False:
        if args.infer_ddt or _log_indicates_ddt(Path(args.model_path)):
            _infer_ddt(pc)
        else:
            print("[CDZQ] No saved klt_dim_mask and DDT not indicated in outputs.log; "
                  "treating all channels as active (pass --infer_ddt for legacy KLT-GS PLYs).")
    pc.eval()
    return pc


def load_cameras(dataset, synthetic):
    from scene.dataset_readers import readCamerasFromTransforms, readColmapSceneInfo
    from utils.camera_utils import cameraList_from_camInfos

    # Avoid Scene's training initialization and any write to the input model.
    if synthetic:
        train, test = [readCamerasFromTransforms(dataset.source_path, f"transforms_{split}.json",
                                                 dataset.white_background)
                       for split in ("train", "test")]
    else:
        info = readColmapSceneInfo(dataset.source_path, dataset.images, True, dataset.lod)
        train, test = info.train_cameras, info.test_cameras
    if not train or not test:
        raise ValueError("Both training and test cameras are required")
    return (cameraList_from_camInfos(train, 1.0, dataset),
            cameraList_from_camInfos(test, 1.0, dataset))


@torch.no_grad()
def evaluate(pc, cameras, pipe, background, lpips_fn, reference):
    from gaussian_renderer import prefilter_voxel, render
    from utils.image_utils import psnr
    from utils.loss_utils import ssim

    totals = torch.zeros(3, dtype=torch.float64, device=background.device)
    decoded_feat = pc._anchor_feat
    reference_feat = torch.nn.Parameter(reference.to(decoded_feat.device), requires_grad=False)
    max_render_error = background.new_zeros(())
    for cam in cameras:
        visible = prefilter_voxel(cam, pc, pipe, background)
        image = render(cam, pc, pipe, background, visible_mask=visible)["render"]
        # Same decoded geometry and network, substituting the encoder's exact symbols.
        try:
            pc._anchor_feat = reference_feat
            expected = render(cam, pc, pipe, background, visible_mask=visible)["render"]
        finally:
            pc._anchor_feat = decoded_feat
        max_render_error = torch.maximum(max_render_error, (image - expected).abs().max())
        image = image.clamp(0, 1).unsqueeze(0)
        gt = cam.original_image[:3].to(image.device).clamp(0, 1).unsqueeze(0)
        # Use the same metric conventions as train.evaluate.
        totals += torch.stack([psnr(image, gt).mean(), ssim(image, gt).mean(),
                               lpips_fn(image, gt, normalize=False).mean()])
    if not max_render_error.item() < 1e-6:
        raise RuntimeError(f"Render mismatch: {max_render_error.item()}")
    metrics = dict(zip(("PSNR", "SSIM", "LPIPS"), (totals / len(cameras)).tolist()))
    metrics["max_render_error"] = max_render_error.item()
    return metrics


def main():
    args, dataset, pipe = parse_args()
    import lpips

    torch.manual_seed(args.seed)
    synthetic = (Path(dataset.source_path) / "transforms_train.json").is_file()
    pc = load_model(args, dataset, synthetic)
    train, test = load_cameras(dataset, synthetic)
    background = torch.full((3,), float(dataset.white_background), device="cuda")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if any(args.gammas):
        maps = prepare_jnd_maps(train, args.cdzq_tm_dir)
        unit, q = compute_jnd_deadzone_basis(pc, train, pipe, background, maps, args.cdzq_k_probe)
        cap = args.cdzq_kmax_rdoq * q
        del maps
    lpips_fn = lpips.LPIPS(net="vgg").to(background.device).eval()
    summary = {"model": str(args.checkpoint or args.model_path), "seed": args.seed,
               "input_quantized": pc.decoded_version, "k_probe": args.cdzq_k_probe,
               "kmax": args.cdzq_kmax_rdoq, "eta_dist": args.cdzq_eta_dist, "results": []}
    baseline = None
    for gamma in args.gammas:
        folder = args.output_dir / f"gamma_{gamma}"
        folder.mkdir(parents=True, exist_ok=True)
        delta = None if gamma == 0 else torch.minimum(gamma * unit, cap)
        log, reference, sizes = pc.conduct_encoding(
            str(folder), delta_3d=delta, rdoq_kmax=args.cdzq_kmax_rdoq,
            rdoq_eta_dist=args.cdzq_eta_dist, return_features=True,
        )
        print(log)
        del delta
        # Decoding replaces tensors in-place. Never feed a previous gamma into the next.
        decoded = copy.deepcopy(pc)
        print(decoded.conduct_decoding(str(folder)))
        actual = decoded._anchor_feat.detach().cpu()
        if actual.shape != reference.shape:
            raise RuntimeError(f"gamma={gamma} feature shapes differ: {actual.shape} vs {reference.shape}")
        error = (actual - reference).abs().max().item()
        if not error < 1e-6:
            raise RuntimeError(f"gamma={gamma} feature mismatch: max_abs_error={error}")
        metrics = evaluate(decoded, test, pipe, background, lpips_fn, reference)
        row = {"gamma": gamma, "max_feature_error": error, **sizes, **metrics}
        if gamma == 0:
            baseline = sizes
        if baseline is not None:
            for key in ("Total MB", "feat MB"):
                row["delta " + key] = sizes[key] - baseline[key]
        summary["results"].append(row)
        print(json.dumps(row, indent=2))
        (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        del decoded, actual, reference


if __name__ == "__main__":
    main()
