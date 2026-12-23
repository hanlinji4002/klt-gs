"""Offline precomputation of patch-wise KLT-CPC perceptual maps (L-maps) for KLT-GS.

Usage (works on Mac CPU or Linux GPU server):
    python scripts/precompute_lmap.py --image_dir /path/to/scene/images --out_dir /path/to/scene/klt_lmaps
"""
import argparse
import os
import sys
import time
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from klt_gs.klt_cpc import compute_patchwise_klt_lmap


SUPPORTED_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def main():
    parser = argparse.ArgumentParser(description="Precompute 8x8 patch-wise KLT-CPC L-maps for KLT-GS.")
    parser.add_argument("--image_dir", type=str, required=True, help="Directory of training RGB images.")
    parser.add_argument("--out_dir", type=str, required=True, help="Output directory for .npy L-maps.")
    parser.add_argument("--patch_size", type=int, default=8, help="Patch size (default: 8).")
    parser.add_argument("--white_background", action="store_true", help="Composite RGBA images onto white background (default: black, matching HAC++).")
    parser.add_argument("--save_vis", action="store_true", help="Also save jet colormap PNG visualizations.")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    files = sorted([
        f for f in os.listdir(args.image_dir)
        if os.path.splitext(f)[1].lower() in SUPPORTED_EXTS
    ])
    if not files:
        raise FileNotFoundError(f"No supported images found in {args.image_dir}")

    t0 = time.time()
    means = []
    bg_val = 255.0 if args.white_background else 0.0
    for idx, fname in enumerate(files, 1):
        in_path = os.path.join(args.image_dir, fname)
        stem = os.path.splitext(fname)[0]
        pil_im = Image.open(in_path)
        if pil_im.mode == "RGBA":
            rgba = np.array(pil_im, dtype=np.float64)
            alpha = rgba[:, :, 3:4] / 255.0
            img = rgba[:, :, :3] * alpha + bg_val * (1.0 - alpha)
        else:
            img = np.array(pil_im.convert("RGB"))
        l_map = compute_patchwise_klt_lmap(img, patch_size=args.patch_size)
        np.save(os.path.join(args.out_dir, f"{stem}.npy"), l_map)
        means.append(float(l_map.mean()))

        if args.save_vis:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            vis_path = os.path.join(args.out_dir, f"{stem}_lmap.png")
            plt.imsave(vis_path, l_map, cmap="turbo", vmin=1.0, vmax=float(args.patch_size ** 2))

        if idx % 20 == 0 or idx == len(files):
            print(f"[{idx}/{len(files)}] {fname}: mean L = {means[-1]:.2f}, range = [{l_map.min():.1f}, {l_map.max():.1f}]")

    elapsed = time.time() - t0
    print(f"Done! {len(files)} L-maps saved to {args.out_dir} in {elapsed:.2f}s | Scene avg L = {np.mean(means):.2f}")


if __name__ == "__main__":
    main()
