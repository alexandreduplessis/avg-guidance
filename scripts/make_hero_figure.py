"""Generate hero figure (3 panels) and method diagram for paper."""
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from PIL import Image
import numpy as np

BASE = "/mnt/data/slurm-storage/alamak/MolDiffplots/oc-guidance-revisited/data/exps/ffhq"
OUT = "/mnt/data/slurm-storage/alamak/MolDiffplots/oc-guidance-revisited/paper/figures"


def load(path):
    return np.array(Image.open(path).convert("RGB"))


def hero_figure():
    """3-panel hero: Original | NDTM (rainbow) | AVG (ours)"""
    idx = 5
    ori = load(f"{BASE}/square_inp_50img/sq_baseline/samples/sample_ori_{idx}.png")
    deg = load(f"{BASE}/square_inp_50img/sq_baseline/samples/sample_deg_{idx}.png")
    ndtm = load(f"{BASE}/square_inp_50img/sq_baseline/samples/sample_{idx}.png")
    avg = load(f"{BASE}/avg_color/color_0.3/samples/sample_{idx}.png")

    fig, axes = plt.subplots(1, 4, figsize=(14, 3.5))

    for ax, img, title in zip(axes,
        [ori, deg, ndtm, avg],
        ["Ground Truth", "Masked Input", "NDTM (LPIPS 0.193)", "AVG (Ours, LPIPS 0.063)"]):
        ax.imshow(img)
        ax.set_title(title, fontsize=13, fontweight='bold' if 'AVG' in title else 'normal')
        ax.axis("off")

    # Add colored borders
    for spine in axes[2].spines.values():
        spine.set_edgecolor('#cc3333')
        spine.set_linewidth(3)
        spine.set_visible(True)
    for spine in axes[3].spines.values():
        spine.set_edgecolor('#2277aa')
        spine.set_linewidth(3)
        spine.set_visible(True)

    plt.tight_layout(pad=0.5)
    plt.savefig(os.path.join(OUT, "hero_figure.pdf"), bbox_inches="tight", dpi=200)
    plt.savefig(os.path.join(OUT, "hero_figure.png"), bbox_inches="tight", dpi=200)
    plt.close()
    print("Saved hero_figure")


def method_diagram():
    """Method overview diagram showing range-null decomposition."""
    fig = plt.figure(figsize=(14, 5))
    gs = gridspec.GridSpec(2, 6, hspace=0.4, wspace=0.3,
                           height_ratios=[1, 0.8])

    # Colors
    C_RANGE = '#2277aa'
    C_NULL = '#cc7722'
    C_RESAMP = '#668844'
    C_COLOR = '#aa4488'
    C_BG = '#f8f8f8'
    C_ARROW = '#333333'

    # Top row: pipeline flow
    # Panel 1: x_t + epsilon -> x0_hat
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_xlim(0, 1); ax1.set_ylim(0, 1)
    ax1.add_patch(mpatches.FancyBboxPatch((0.05, 0.15), 0.9, 0.7,
        boxstyle="round,pad=0.1", facecolor=C_BG, edgecolor='#999'))
    ax1.text(0.5, 0.65, r'$\epsilon_\theta(\mathbf{x}_t, t)$', ha='center', va='center', fontsize=12)
    ax1.text(0.5, 0.35, r'$\hat{\mathbf{x}}_0$', ha='center', va='center', fontsize=14, fontweight='bold')
    ax1.set_title('1. Denoise\n(1 NFE)', fontsize=10, fontweight='bold')
    ax1.axis('off')

    # Panel 2: Range solver
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_xlim(0, 1); ax2.set_ylim(0, 1)
    ax2.add_patch(mpatches.FancyBboxPatch((0.05, 0.15), 0.9, 0.7,
        boxstyle="round,pad=0.1", facecolor='#ddeeff', edgecolor=C_RANGE, linewidth=2))
    ax2.text(0.5, 0.65, 'Wiener Filter', ha='center', va='center', fontsize=10, color=C_RANGE, fontweight='bold')
    ax2.text(0.5, 0.40, r'$\mathbf{u}_{\mathrm{range}}$', ha='center', va='center', fontsize=13, color=C_RANGE)
    ax2.text(0.5, 0.18, 'closed-form', ha='center', va='center', fontsize=8, color='#666', style='italic')
    ax2.set_title('2. Range Space\n(0 NFE)', fontsize=10, fontweight='bold', color=C_RANGE)
    ax2.axis('off')

    # Panel 3: JVP
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.set_xlim(0, 1); ax3.set_ylim(0, 1)
    ax3.add_patch(mpatches.FancyBboxPatch((0.05, 0.15), 0.9, 0.7,
        boxstyle="round,pad=0.1", facecolor='#fff3dd', edgecolor=C_NULL, linewidth=2))
    ax3.text(0.5, 0.65, 'JVP Cross-Talk', ha='center', va='center', fontsize=10, color=C_NULL, fontweight='bold')
    ax3.text(0.5, 0.40, r'$\mathbf{u}_{\mathrm{null}}$', ha='center', va='center', fontsize=13, color=C_NULL)
    ax3.text(0.5, 0.18, 'finite diff.', ha='center', va='center', fontsize=8, color='#666', style='italic')
    ax3.set_title('3. Null Space\n(1 NFE)', fontsize=10, fontweight='bold', color=C_NULL)
    ax3.axis('off')

    # Panel 4: Combine + color
    ax4 = fig.add_subplot(gs[0, 3])
    ax4.set_xlim(0, 1); ax4.set_ylim(0, 1)
    ax4.add_patch(mpatches.FancyBboxPatch((0.05, 0.15), 0.9, 0.7,
        boxstyle="round,pad=0.1", facecolor='#f0ddf0', edgecolor=C_COLOR, linewidth=2))
    ax4.text(0.5, 0.68, 'Combine +', ha='center', va='center', fontsize=10, color=C_COLOR, fontweight='bold')
    ax4.text(0.5, 0.48, 'Color Harm.', ha='center', va='center', fontsize=10, color=C_COLOR, fontweight='bold')
    ax4.text(0.5, 0.28, r'$\mathbf{u}_t = \mathbf{u}_r + \beta\hat{\mathbf{u}}_n$', ha='center', va='center', fontsize=11)
    ax4.set_title('4. Combine\n(0 NFE)', fontsize=10, fontweight='bold', color=C_COLOR)
    ax4.axis('off')

    # Panel 5: Controlled denoise
    ax5 = fig.add_subplot(gs[0, 4])
    ax5.set_xlim(0, 1); ax5.set_ylim(0, 1)
    ax5.add_patch(mpatches.FancyBboxPatch((0.05, 0.15), 0.9, 0.7,
        boxstyle="round,pad=0.1", facecolor=C_BG, edgecolor='#999'))
    ax5.text(0.5, 0.65, r'$\epsilon_\theta(\mathbf{x}_t + \gamma\mathbf{u}_t)$', ha='center', va='center', fontsize=11)
    ax5.text(0.5, 0.35, r'DDIM $\to \mathbf{x}_{t-1}$', ha='center', va='center', fontsize=11)
    ax5.set_title('5. Step\n(1 NFE)', fontsize=10, fontweight='bold')
    ax5.axis('off')

    # Panel 6: Resample
    ax6 = fig.add_subplot(gs[0, 5])
    ax6.set_xlim(0, 1); ax6.set_ylim(0, 1)
    ax6.add_patch(mpatches.FancyBboxPatch((0.05, 0.15), 0.9, 0.7,
        boxstyle="round,pad=0.1", facecolor='#ddf0dd', edgecolor=C_RESAMP, linewidth=2, linestyle='--'))
    ax6.text(0.5, 0.65, 'Re-noise', ha='center', va='center', fontsize=10, color=C_RESAMP, fontweight='bold')
    ax6.text(0.5, 0.45, r'$\mathbf{x}_t^\prime$', ha='center', va='center', fontsize=13, color=C_RESAMP)
    ax6.text(0.5, 0.25, 'repeat 1-5', ha='center', va='center', fontsize=8, color='#666', style='italic')
    ax6.set_title('6. Resample\n(optional)', fontsize=10, fontweight='bold', color=C_RESAMP)
    ax6.axis('off')

    # Arrows between panels (top row)
    for i in range(5):
        fig.patches.append(mpatches.FancyArrowPatch(
            posA=(0.14 + i * 0.143, 0.55), posB=(0.17 + i * 0.143, 0.55),
            arrowstyle='->', mutation_scale=15, color=C_ARROW, linewidth=1.5,
            transform=fig.transFigure
        ))

    # Curved arrow from panel 6 back to panel 1
    fig.patches.append(mpatches.FancyArrowPatch(
        posA=(0.92, 0.35), posB=(0.08, 0.35),
        arrowstyle='->', mutation_scale=15, color=C_RESAMP, linewidth=1.5,
        linestyle='--', connectionstyle='arc3,rad=-0.3',
        transform=fig.transFigure
    ))

    # Bottom row: conceptual illustration
    ax_bot = fig.add_subplot(gs[1, :])
    ax_bot.set_xlim(0, 10); ax_bot.set_ylim(0, 2)

    # Draw image with mask
    # Observed region (left/right)
    ax_bot.add_patch(mpatches.Rectangle((0.5, 0.2), 1.5, 1.6, facecolor='#bbddff', edgecolor='#666', linewidth=1))
    ax_bot.text(1.25, 1.0, 'Observed\n(Range)', ha='center', va='center', fontsize=9, color=C_RANGE, fontweight='bold')

    # Masked region (center)
    ax_bot.add_patch(mpatches.Rectangle((2.0, 0.2), 1.5, 1.6, facecolor='#ffeecc', edgecolor='#666', linewidth=1))
    ax_bot.text(2.75, 1.0, 'Masked\n(Null)', ha='center', va='center', fontsize=9, color=C_NULL, fontweight='bold')

    # Observed region (right)
    ax_bot.add_patch(mpatches.Rectangle((3.5, 0.2), 1.5, 1.6, facecolor='#bbddff', edgecolor='#666', linewidth=1))
    ax_bot.text(4.25, 1.0, 'Observed\n(Range)', ha='center', va='center', fontsize=9, color=C_RANGE, fontweight='bold')

    # Arrow: Wiener filter
    ax_bot.annotate('', xy=(1.25, 0.05), xytext=(1.25, -0.1),
                    arrowprops=dict(arrowstyle='->', color=C_RANGE, lw=2))

    # Descriptions
    ax_bot.text(6.0, 1.5, r'$\mathbf{u}_{\mathrm{range}}$: Wiener filter corrects observed pixels (closed-form)',
                fontsize=10, color=C_RANGE, fontweight='bold', va='center')
    ax_bot.text(6.0, 1.0, r'$\mathbf{u}_{\mathrm{null}}$: JVP propagates structure into masked region',
                fontsize=10, color=C_NULL, fontweight='bold', va='center')
    ax_bot.text(6.0, 0.5, r'Resampling extends cross-talk frontier inward ($j$ jumps)',
                fontsize=10, color=C_RESAMP, fontweight='bold', va='center')

    # Cross-talk arrows from observed into masked
    for y_off in [0.5, 1.0, 1.5]:
        ax_bot.annotate('', xy=(2.3, y_off), xytext=(1.9, y_off),
                        arrowprops=dict(arrowstyle='->', color=C_NULL, lw=1.5, alpha=0.7))
        ax_bot.annotate('', xy=(3.2, y_off), xytext=(3.6, y_off),
                        arrowprops=dict(arrowstyle='->', color=C_NULL, lw=1.5, alpha=0.7))

    ax_bot.axis('off')

    plt.savefig(os.path.join(OUT, "method_diagram.pdf"), bbox_inches="tight", dpi=200)
    plt.savefig(os.path.join(OUT, "method_diagram.png"), bbox_inches="tight", dpi=200)
    plt.close()
    print("Saved method_diagram")


if __name__ == "__main__":
    hero_figure()
    method_diagram()
