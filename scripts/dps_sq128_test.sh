#!/bin/bash
cd /mnt/data/slurm-storage/alamak/MolDiffplots/oc-guidance-revisited
source .venv/bin/activate
export DATA_ROOT=/mnt/data/slurm-storage/alamak/MolDiffplots/oc-guidance-revisited/data

GPU=${1:-2}
export CUDA_VISIBLE_DEVICES=$GPU

CKPT=/mnt/data/slurm-storage/alamak/MolDiffplots/oc-guidance-revisited/ckpts

PORT=9300
run_exp() {
  local name=$1
  local dataset=$2
  local config=$3
  local exproot=$4
  shift 4
  PORT=$((PORT + 1))
  echo "===== $name ($dataset) ====="
  echo "  Started: $(date)"
  python main.py \
    --config-name=$config diffusion=ddpm classifier=none algo=dps \
    algo.eta=0.5 algo.sigma_y=0.005 algo.grad_term_weight=1.0 algo.original=True \
    deg=in2_square_128 \
    loader=imagenet256_ddrm loader.batch_size=1 loader.num_workers=2 \
    dist.num_processes_per_node=1 dist.port=$PORT \
    exp.t_start=0 exp.t_end=1000 exp.num_steps=1000 \
    exp.seed=0 exp.stride=ddpm_uniform \
    exp.root=$exproot exp.name=samples exp.ckpt_root=$CKPT \
    exp.samples_root="$name" exp.overwrite=True exp.use_wandb=False \
    exp.save_ori=True exp.save_deg=True \
    "$@" 2>&1 | grep -E "PSNR|LPIPS|SSIM" | tail -3
  echo "  Finished: $(date)"
  echo ""
}

FFHQ_ROOT=/mnt/data/slurm-storage/alamak/MolDiffplots/oc-guidance-revisited/data/exps/ffhq/dps_sq128
INET_ROOT=/mnt/data/slurm-storage/alamak/MolDiffplots/oc-guidance-revisited/data/exps/imagenet/dps_sq128

echo "=== DPS on Square Inpainting 128x128 (10 images) ==="

# FFHQ: 10 images
run_exp "dps_ffhq" "ffhq" "ffhq256_uncond" "$FFHQ_ROOT" exp.smoke_test=2

# ImageNet: 10 images
run_exp "dps_imagenet" "imagenet" "imagenet256_uncond" "$INET_ROOT" exp.smoke_test=2

# Also try with grad_term_weight sweep on FFHQ (DPS paper uses different weights for different tasks)
run_exp "dps_ffhq_w05" "ffhq" "ffhq256_uncond" "$FFHQ_ROOT" exp.smoke_test=2 algo.grad_term_weight=0.5
run_exp "dps_ffhq_w2" "ffhq" "ffhq256_uncond" "$FFHQ_ROOT" exp.smoke_test=2 algo.grad_term_weight=2.0

echo "=== DONE ==="
