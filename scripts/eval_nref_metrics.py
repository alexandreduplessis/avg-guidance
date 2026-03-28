"""No-reference image quality metrics for inpainting evaluation.

Metrics:
  - NIQE: Natural Image Quality Evaluator (lower = more natural)
  - CLIP-IQA: CLIP-based perceptual quality (higher = better)
  - MUSIQ: Multi-scale Image Quality Transformer (higher = better)

All are per-image, no ground truth needed. Works with any sample count.
"""

import os
import sys
import glob
import torch
import numpy as np
from PIL import Image
from torchvision import transforms
import pyiqa

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_recon_images(folder):
    """Load reconstructed images, excluding _ori and _deg variants."""
    # FFHQ style: samples/sample_0.png
    pattern = os.path.join(folder, "samples", "sample_*.png")
    paths = sorted(glob.glob(pattern))
    paths = [p for p in paths if "_ori_" not in p and "_deg_" not in p]
    if not paths:
        # ImageNet style: samples/n01234567/ILSVRC*.png (subdirs per class)
        pattern = os.path.join(folder, "samples", "**", "*.png")
        paths = sorted(glob.glob(pattern, recursive=True))
        paths = [p for p in paths if "_ori" not in os.path.basename(p)
                 and "_deg" not in os.path.basename(p)]
    if not paths:
        pattern = os.path.join(folder, "sample_*.png")
        paths = sorted(glob.glob(pattern))
        paths = [p for p in paths if "_ori_" not in p and "_deg_" not in p]
    return paths


def evaluate_folder(folder, metrics):
    paths = load_recon_images(folder)
    if not paths:
        return None, 0

    to_tensor = transforms.ToTensor()
    results = {name: [] for name in metrics}

    for p in paths:
        img = Image.open(p).convert("RGB")
        tensor = to_tensor(img).unsqueeze(0).to(DEVICE)
        for name, metric_fn in metrics.items():
            with torch.no_grad():
                score = metric_fn(tensor).item()
            results[name].append(score)

    means = {name: np.mean(vals) for name, vals in results.items()}
    return means, len(paths)


def main():
    # Build metrics
    print("Loading metrics...")
    metrics = {}
    metrics["niqe"] = pyiqa.create_metric("niqe", device=DEVICE)       # lower = better
    metrics["clipiqa"] = pyiqa.create_metric("clipiqa", device=DEVICE)  # higher = better
    metrics["musiq"] = pyiqa.create_metric("musiq", device=DEVICE)      # higher = better
    print("Metrics loaded.\n")

    # Folders to evaluate
    if len(sys.argv) > 1:
        folders = sys.argv[1:]
    else:
        # Default: evaluate key comparison folders
        base_ffhq = "/mnt/data/slurm-storage/alamak/MolDiffplots/oc-guidance-revisited/data/exps/ffhq"
        base_inet = "/mnt/data/slurm-storage/alamak/MolDiffplots/oc-guidance-revisited/data/exps/imagenet"
        folders = [
            # FFHQ square inpainting - key methods (50 img)
            f"{base_ffhq}/square_inp_50img/sq_baseline",
            f"{base_ffhq}/square_inp_50img/sq_eta07",
            f"{base_ffhq}/square_inp_50img/sq_resample",
            f"{base_ffhq}/square_inp_50img/sq_cf_init",
            f"{base_ffhq}/square_inp_50img/sq_cf_init_eta07",
            f"{base_ffhq}/square_inp_50img/sq_cf_eta07_resample",
            f"{base_ffhq}/square_inp_50img/sq_M10_eta07",
            # FFHQ AVG variants (10 img)
            f"{base_ffhq}/avg_resample_10img/avg_eta07_noresample",
            f"{base_ffhq}/avg_resample_10img/avg_eta07_j1",
            f"{base_ffhq}/avg_resample_10img/avg_eta07_j2",
            # FFHQ AVG + color (10 img)
            f"{base_ffhq}/avg_color/no_color",
            f"{base_ffhq}/avg_color/color_0.1",
            f"{base_ffhq}/avg_color/color_0.3",
            f"{base_ffhq}/avg_color/color_0.5",
            # FFHQ DPS
            f"{base_ffhq}/dps_sq128/dps_ffhq",
            # ImageNet
            f"{base_inet}/avg_sq128/ndtm_baseline",
            f"{base_inet}/avg_sq128/ndtm_eta07",
            f"{base_inet}/avg_sq128/avg_best",
            f"{base_inet}/avg_sq128/avg_no_color",
            f"{base_inet}/avg_moresteps/steps50",
            f"{base_inet}/avg_moresteps/steps100",
            f"{base_inet}/avg_moresteps/steps50_no_color",
            f"{base_inet}/avg_1000steps/uncond_1000steps_eta1_nocolor",
            f"{base_inet}/avg_1000steps/uncond_1000steps_eta1",
            f"{base_inet}/avg_combined/cond_100steps_eta1_50img",
            f"{base_inet}/dps_sq128/dps_imagenet",
        ]

    # Print header
    print(f"{'Folder':<55} {'N':>3}  {'NIQE':>7}  {'CLIPIQA':>8}  {'MUSIQ':>7}")
    print("-" * 90)

    for folder in folders:
        if not os.path.isdir(folder):
            continue
        label = folder.split("/exps/")[-1] if "/exps/" in folder else folder
        means, n = evaluate_folder(folder, metrics)
        if means is None:
            continue
        print(f"{label:<55} {n:>3}  {means['niqe']:>7.3f}  {means['clipiqa']:>8.4f}  {means['musiq']:>7.2f}")

    print("\nNote: NIQE lower=better, CLIP-IQA higher=better, MUSIQ higher=better")


if __name__ == "__main__":
    main()
