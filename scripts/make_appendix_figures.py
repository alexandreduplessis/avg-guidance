"""Generate appendix figures for the paper."""
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
import numpy as np

BASE = "/mnt/data/slurm-storage/alamak/MolDiffplots/oc-guidance-revisited/data/exps"
OUT = "/mnt/data/slurm-storage/alamak/MolDiffplots/oc-guidance-revisited/paper/figures"


def load_img(path):
    return np.array(Image.open(path).convert("RGB"))


def get_ffhq(folder, idx):
    p = os.path.join(BASE, "ffhq", folder, "samples", f"sample_{idx}.png")
    return load_img(p) if os.path.exists(p) else None


def grid_figure(methods, indices, filename, title=""):
    n_rows = len(indices)
    n_cols = len(methods)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 2.2, n_rows * 2.2))
    if n_rows == 1:
        axes = axes[np.newaxis, :]
    for row, idx in enumerate(indices):
        for col, (folder, label) in enumerate(methods):
            img = get_ffhq(folder, idx)
            if img is not None:
                axes[row, col].imshow(img)
            axes[row, col].set_title(label if row == 0 else "", fontsize=8)
            axes[row, col].axis("off")
    if title:
        fig.suptitle(title, fontsize=11, y=1.02)
    plt.tight_layout(pad=0.3)
    plt.savefig(os.path.join(OUT, filename), bbox_inches="tight", dpi=150)
    plt.close()
    print(f"Saved {filename}")


# Eta effect on square inpainting
grid_figure(
    [("eta_sweep/square_inp_eta_0.0", "η=0.0"),
     ("eta_sweep/square_inp_eta_0.3", "η=0.3"),
     ("eta_sweep/square_inp_eta_0.5", "η=0.5"),
     ("eta_sweep/square_inp_eta_0.7", "η=0.7"),
     ("eta_sweep/square_inp_eta_1.0", "η=1.0")],
    [0, 5, 7], "appendix_eta_sweep.pdf"
)

# Beta sweep
grid_figure(
    [("avg_test/range_only_lam001", "β=0"),
     ("avg_test/b0.1_lam001", "β=0.1"),
     ("avg_test/b0.5_lam001", "β=0.5"),
     ("avg_test/b1.0_lam001", "β=1.0"),
     ("avg_test/b5.0_lam001", "β=5.0")],
    [0, 1], "appendix_beta_sweep.pdf"
)

# Resampling progression (more samples)
grid_figure(
    [("avg_resample_10img/avg_eta07_noresample", "No resamp."),
     ("avg_resample_10img/avg_eta07_j1", "j=1, f=10"),
     ("avg_resample_10img/avg_eta07_j2", "j=2, f=10"),
     ("avg_resample_10img/avg_eta07_j1_freq1", "j=1, f=1"),
     ("avg_color/color_0.3", "j=2 + color")],
    [0, 5, 7, 9], "appendix_resampling_full.pdf"
)

# Color weight sweep (more samples)
grid_figure(
    [("avg_color/no_color", "w=0"),
     ("avg_color/color_0.1", "w=0.1"),
     ("avg_color/color_0.3", "w=0.3"),
     ("avg_color/color_0.5", "w=0.5"),
     ("avg_color/color_1.0", "w=1.0"),
     ("avg_color/color_2.0", "w=2.0")],
    [0, 5, 7, 9], "appendix_color_full.pdf"
)

# AVG vs NDTM with DDRM
grid_figure(
    [("square_inp_50img/sq_baseline", "NDTM\nη=0"),
     ("square_inp_50img/sq_eta07", "NDTM\nη=0.7"),
     ("baselines/ddrm_sq128", "DDRM"),
     ("avg_resample_10img/avg_eta07_noresample", "AVG\nno resamp."),
     ("avg_color/color_0.3", "AVG\nfull")],
    [0, 5, 7, 9], "appendix_all_methods.pdf"
)

# ImageNet comparison (expanded)
def get_inet(folder, idx):
    base = os.path.join(BASE, "imagenet", folder, "samples")
    if not os.path.isdir(base):
        return None
    all_imgs = []
    for cls in sorted(os.listdir(base)):
        cls_dir = os.path.join(base, cls)
        if not os.path.isdir(cls_dir):
            continue
        for f in sorted(os.listdir(cls_dir)):
            if f.endswith(".png") and "_ori" not in f and "_deg" not in f:
                all_imgs.append(os.path.join(cls_dir, f))
    return load_img(all_imgs[idx]) if idx < len(all_imgs) else None


inet_methods = [
    ("avg_sq128/ndtm_baseline", "NDTM"),
    ("avg_moresteps/steps50", "AVG\n50 steps"),
    ("avg_jsweep/j2_freq1_eta07", "AVG\nj=2, f=1"),
    ("avg_jsweep/fullgrad_j1_freq1_eta07", "AVG\nFull Grad"),
]

n_rows, n_cols = 4, len(inet_methods)
fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 2.5, n_rows * 2.5))
for row in range(n_rows):
    for col, (folder, label) in enumerate(inet_methods):
        img = get_inet(folder, row)
        if img is not None:
            axes[row, col].imshow(img)
        axes[row, col].set_title(label if row == 0 else "", fontsize=9)
        axes[row, col].axis("off")
plt.tight_layout(pad=0.3)
plt.savefig(os.path.join(OUT, "appendix_imagenet.pdf"), bbox_inches="tight", dpi=150)
plt.close()
print("Saved appendix_imagenet.pdf")

print("\nAll appendix figures saved.")
