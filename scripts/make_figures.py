"""Generate comparison figures for the paper."""
import os
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
import numpy as np

BASE = "/mnt/data/slurm-storage/alamak/MolDiffplots/oc-guidance-revisited/data/exps"
OUT = "/mnt/data/slurm-storage/alamak/MolDiffplots/oc-guidance-revisited/paper/figures"
os.makedirs(OUT, exist_ok=True)


def load_img(path):
    return np.array(Image.open(path).convert("RGB"))


def get_ffhq_samples(folder, idx):
    """Get sample, original, degraded for FFHQ."""
    base = os.path.join(BASE, "ffhq", folder, "samples")
    sample = os.path.join(base, f"sample_{idx}.png")
    ori = os.path.join(base, f"sample_ori_{idx}.png")
    deg = os.path.join(base, f"sample_deg_{idx}.png")
    return sample, ori, deg


def get_inet_samples(folder, idx):
    """Get sample, original, degraded for ImageNet (class-subfolder structure)."""
    base = os.path.join(BASE, "imagenet", folder, "samples")
    # Find all class folders and enumerate
    all_samples = []
    for cls in sorted(os.listdir(base)):
        cls_dir = os.path.join(base, cls)
        if not os.path.isdir(cls_dir):
            continue
        for f in sorted(os.listdir(cls_dir)):
            if f.endswith(".png") and "_ori" not in f and "_deg" not in f:
                name = f.replace(".png", "")
                all_samples.append((
                    os.path.join(cls_dir, f),
                    os.path.join(cls_dir, f"{name}_ori.png"),
                    os.path.join(cls_dir, f"{name}_deg.png"),
                ))
    if idx < len(all_samples):
        return all_samples[idx]
    return None, None, None


def fig_ffhq_main_comparison(indices=[0, 5, 7, 9]):
    """Main figure: compare NDTM baseline vs CF-init+resample vs AVG vs AVG+color."""
    methods = [
        ("square_inp_50img/sq_baseline", "NDTM\n(M=5, \u03b7=0)"),
        ("square_inp_50img/sq_cf_eta07_resample", "CF-init+\u03b7=0.7\n+Resample"),
        ("avg_resample_10img/avg_eta07_j2", "AVG+j=2\n(\u03b7=0.7)"),
        ("avg_color/color_0.3", "AVG+j=2+color\n(Best)"),
    ]

    n_rows = len(indices)
    n_cols = len(methods) + 2  # +original, +degraded

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 2.5, n_rows * 2.5))
    if n_rows == 1:
        axes = axes[np.newaxis, :]

    for row, idx in enumerate(indices):
        # Original and degraded from baseline
        _, ori_path, deg_path = get_ffhq_samples(methods[0][0], idx)
        if os.path.exists(ori_path):
            axes[row, 0].imshow(load_img(ori_path))
        axes[row, 0].set_title("Original" if row == 0 else "", fontsize=10)
        axes[row, 0].axis("off")

        if os.path.exists(deg_path):
            axes[row, 1].imshow(load_img(deg_path))
        axes[row, 1].set_title("Degraded" if row == 0 else "", fontsize=10)
        axes[row, 1].axis("off")

        for col, (folder, label) in enumerate(methods):
            sample_path, _, _ = get_ffhq_samples(folder, idx)
            if os.path.exists(sample_path):
                axes[row, col + 2].imshow(load_img(sample_path))
            axes[row, col + 2].set_title(label if row == 0 else "", fontsize=9)
            axes[row, col + 2].axis("off")

    plt.tight_layout(pad=0.5)
    plt.savefig(os.path.join(OUT, "ffhq_main_comparison.pdf"), bbox_inches="tight", dpi=150)
    plt.savefig(os.path.join(OUT, "ffhq_main_comparison.png"), bbox_inches="tight", dpi=150)
    plt.close()
    print(f"Saved ffhq_main_comparison")


def fig_imagenet_comparison(indices=[0, 1, 2, 3]):
    """ImageNet comparison: NDTM baseline vs AVG variants."""
    methods = [
        ("avg_sq128/ndtm_baseline", "NDTM\nBaseline"),
        ("avg_sq128/ndtm_eta07", "NDTM\n\u03b7=0.7"),
        ("avg_moresteps/steps50", "AVG\n(50 steps)"),
        ("avg_jsweep/j2_freq1_eta07", "AVG j=2\nfreq=1"),
        ("avg_jsweep/fullgrad_j1_freq1_eta07", "AVG\nFull Grad"),
    ]

    n_rows = len(indices)
    n_cols = len(methods) + 2

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 2.5, n_rows * 2.5))
    if n_rows == 1:
        axes = axes[np.newaxis, :]

    for row, idx in enumerate(indices):
        s, ori, deg = get_inet_samples(methods[0][0], idx)
        if ori and os.path.exists(ori):
            axes[row, 0].imshow(load_img(ori))
        axes[row, 0].set_title("Original" if row == 0 else "", fontsize=10)
        axes[row, 0].axis("off")

        if deg and os.path.exists(deg):
            axes[row, 1].imshow(load_img(deg))
        axes[row, 1].set_title("Degraded" if row == 0 else "", fontsize=10)
        axes[row, 1].axis("off")

        for col, (folder, label) in enumerate(methods):
            sample, _, _ = get_inet_samples(folder, idx)
            if sample and os.path.exists(sample):
                axes[row, col + 2].imshow(load_img(sample))
            axes[row, col + 2].set_title(label if row == 0 else "", fontsize=9)
            axes[row, col + 2].axis("off")

    plt.tight_layout(pad=0.5)
    plt.savefig(os.path.join(OUT, "imagenet_comparison.pdf"), bbox_inches="tight", dpi=150)
    plt.savefig(os.path.join(OUT, "imagenet_comparison.png"), bbox_inches="tight", dpi=150)
    plt.close()
    print(f"Saved imagenet_comparison")


def fig_ablation_resampling(indices=[0, 5]):
    """Ablation: effect of resampling j on FFHQ."""
    methods = [
        ("avg_resample_10img/avg_eta07_noresample", "No resample"),
        ("avg_resample_10img/avg_eta07_j1", "j=1, freq=10"),
        ("avg_resample_10img/avg_eta07_j2", "j=2, freq=10"),
        ("avg_resample_10img/avg_eta07_j1_freq1", "j=1, freq=1"),
        ("avg_color/color_0.3", "j=2 + color"),
    ]

    n_rows = len(indices)
    n_cols = len(methods) + 1  # +degraded

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 2.5, n_rows * 2.5))
    if n_rows == 1:
        axes = axes[np.newaxis, :]

    for row, idx in enumerate(indices):
        _, _, deg_path = get_ffhq_samples(methods[0][0], idx)
        if os.path.exists(deg_path):
            axes[row, 0].imshow(load_img(deg_path))
        axes[row, 0].set_title("Degraded" if row == 0 else "", fontsize=10)
        axes[row, 0].axis("off")

        for col, (folder, label) in enumerate(methods):
            sample_path, _, _ = get_ffhq_samples(folder, idx)
            if os.path.exists(sample_path):
                axes[row, col + 1].imshow(load_img(sample_path))
            axes[row, col + 1].set_title(label if row == 0 else "", fontsize=9)
            axes[row, col + 1].axis("off")

    plt.tight_layout(pad=0.5)
    plt.savefig(os.path.join(OUT, "ablation_resampling.pdf"), bbox_inches="tight", dpi=150)
    plt.savefig(os.path.join(OUT, "ablation_resampling.png"), bbox_inches="tight", dpi=150)
    plt.close()
    print(f"Saved ablation_resampling")


def fig_color_ablation(indices=[0, 5]):
    """Color harmonization ablation."""
    methods = [
        ("avg_color/no_color", "No color"),
        ("avg_color/color_0.1", "w=0.1"),
        ("avg_color/color_0.3", "w=0.3"),
        ("avg_color/color_0.5", "w=0.5"),
        ("avg_color/color_1.0", "w=1.0"),
    ]

    n_rows = len(indices)
    n_cols = len(methods) + 1

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 2.2, n_rows * 2.2))
    if n_rows == 1:
        axes = axes[np.newaxis, :]

    for row, idx in enumerate(indices):
        _, ori, _ = get_ffhq_samples(methods[0][0], idx)
        if os.path.exists(ori):
            axes[row, 0].imshow(load_img(ori))
        axes[row, 0].set_title("Original" if row == 0 else "", fontsize=10)
        axes[row, 0].axis("off")

        for col, (folder, label) in enumerate(methods):
            sample_path, _, _ = get_ffhq_samples(folder, idx)
            if os.path.exists(sample_path):
                axes[row, col + 1].imshow(load_img(sample_path))
            axes[row, col + 1].set_title(label if row == 0 else "", fontsize=9)
            axes[row, col + 1].axis("off")

    plt.tight_layout(pad=0.5)
    plt.savefig(os.path.join(OUT, "color_ablation.pdf"), bbox_inches="tight", dpi=150)
    plt.savefig(os.path.join(OUT, "color_ablation.png"), bbox_inches="tight", dpi=150)
    plt.close()
    print(f"Saved color_ablation")


if __name__ == "__main__":
    fig_ffhq_main_comparison()
    fig_imagenet_comparison()
    fig_ablation_resampling()
    fig_color_ablation()
    print(f"\nAll figures saved to {OUT}")
