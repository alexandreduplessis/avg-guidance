#!/bin/bash
cd /mnt/data/slurm-storage/alamak/MolDiffplots/oc-guidance-revisited
source .venv/bin/activate
export DATA_ROOT=/mnt/data/slurm-storage/alamak/MolDiffplots/oc-guidance-revisited/data

GPU=${1:-1}
export CUDA_VISIBLE_DEVICES=$GPU

CKPT=/mnt/data/slurm-storage/alamak/MolDiffplots/oc-guidance-revisited/ckpts
EXPROOT=/mnt/data/slurm-storage/alamak/MolDiffplots/oc-guidance-revisited/data/exps/imagenet/avg_sq128

COMMON="--config-name=imagenet256_uncond diffusion=ddpm classifier=none algo=ndtm \
  algo.denoise=False algo.sigma_y=0.005 algo.u_lr=0.01 algo.u_lr_scheduler=linear \
  algo.w_score=zero algo.w_control=zero algo.init_xT=guided algo.init_control=zero \
  algo.log_jvp=False algo.loss_type=proxy algo.plot_u=False \
  +algo.rndc=False +algo.ensemble=False +algo.adaptive_M=False +algo.wt_schedule=constant \
  +algo.gauss_newton=False +algo.hybrid=False +algo.reuse_forward=False \
  +algo.preconditioned=False +algo.precond_lam_floor=0.01 \
  +algo.gamma_obs=null +algo.gamma_mask=null +algo.cf_init_lam=0.0 \
  loader=imagenet256_ddrm loader.batch_size=5 loader.num_workers=2 \
  dist.num_processes_per_node=1 exp.t_start=0 exp.t_end=600 exp.num_steps=50 \
  exp.seed=0 exp.stride=ddpm_uniform exp.name=samples \
  exp.root=$EXPROOT exp.ckpt_root=$CKPT exp.overwrite=True exp.use_wandb=False \
  exp.save_ori=True exp.save_deg=True exp.smoke_test=2 \
  algo.w_terminal=50.0 algo.M=5 \
  algo.combine_fn.name=additive algo.combine_fn.gamma_t=1.0 \
  deg=in2_square_128"

PORT=9100
run_exp() {
  local name=$1
  shift
  PORT=$((PORT + 1))
  echo "===== $name ====="
  echo "  Started: $(date)"
  python main.py $COMMON "$@" exp.samples_root="$name" dist.port=$PORT 2>&1 | grep -E "PSNR|LPIPS|SSIM" | tail -3
  echo "  Finished: $(date)"
  echo ""
}

echo "=== ImageNet Square Inpainting 128x128 (10 images) ==="

# NDTM baseline
run_exp "ndtm_baseline" algo.eta=0.0

# NDTM + eta=0.7
run_exp "ndtm_eta07" algo.eta=0.7

# AVG best (eta=0.7, j=2, color=0.3)
run_exp "avg_best" algo.eta=0.7 +algo.avg=True +algo.avg_beta=0.1 +algo.avg_lambda=0.01 \
  +algo.avg_resample_jumps=2 +algo.avg_resample_freq=10 +algo.avg_color_weight=0.3

# AVG no color (for ablation)
run_exp "avg_no_color" algo.eta=0.7 +algo.avg=True +algo.avg_beta=0.1 +algo.avg_lambda=0.01 \
  +algo.avg_resample_jumps=2 +algo.avg_resample_freq=10 +algo.avg_color_weight=0.0

echo "=== DONE ==="
