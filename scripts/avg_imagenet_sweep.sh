#!/bin/bash
cd /mnt/data/slurm-storage/alamak/MolDiffplots/oc-guidance-revisited
source .venv/bin/activate
export DATA_ROOT=/mnt/data/slurm-storage/alamak/MolDiffplots/oc-guidance-revisited/data

GPU=${1:-1}
export CUDA_VISIBLE_DEVICES=$GPU

CKPT=/mnt/data/slurm-storage/alamak/MolDiffplots/oc-guidance-revisited/ckpts
EXPROOT=/mnt/data/slurm-storage/alamak/MolDiffplots/oc-guidance-revisited/data/exps/imagenet/avg_sweep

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
  deg=in2_square_128 +algo.avg=True +algo.avg_resample_jumps=2 +algo.avg_resample_freq=10"

PORT=9200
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

echo "=== ImageNet AVG Hyperparameter Sweep (10 images) ==="

# Beta sweep (with color=0.3, eta=0.7)
run_exp "b0.05_c03" algo.eta=0.7 +algo.avg_beta=0.05 +algo.avg_lambda=0.01 +algo.avg_color_weight=0.3
run_exp "b0.1_c03"  algo.eta=0.7 +algo.avg_beta=0.1  +algo.avg_lambda=0.01 +algo.avg_color_weight=0.3
run_exp "b0.2_c03"  algo.eta=0.7 +algo.avg_beta=0.2  +algo.avg_lambda=0.01 +algo.avg_color_weight=0.3
run_exp "b0.5_c03"  algo.eta=0.7 +algo.avg_beta=0.5  +algo.avg_lambda=0.01 +algo.avg_color_weight=0.3

# Color weight sweep (with best beta from FFHQ=0.1, eta=0.7)
run_exp "b01_c01"   algo.eta=0.7 +algo.avg_beta=0.1 +algo.avg_lambda=0.01 +algo.avg_color_weight=0.1
run_exp "b01_c05"   algo.eta=0.7 +algo.avg_beta=0.1 +algo.avg_lambda=0.01 +algo.avg_color_weight=0.5
run_exp "b01_c10"   algo.eta=0.7 +algo.avg_beta=0.1 +algo.avg_lambda=0.01 +algo.avg_color_weight=1.0

# Lambda sweep
run_exp "lam0001"   algo.eta=0.7 +algo.avg_beta=0.1 +algo.avg_lambda=0.001 +algo.avg_color_weight=0.3
run_exp "lam01"     algo.eta=0.7 +algo.avg_beta=0.1 +algo.avg_lambda=0.1   +algo.avg_color_weight=0.3

# Jumps sweep
run_exp "j1"        algo.eta=0.7 +algo.avg_beta=0.1 +algo.avg_lambda=0.01 +algo.avg_color_weight=0.3 +algo.avg_resample_jumps=1
run_exp "j3"        algo.eta=0.7 +algo.avg_beta=0.1 +algo.avg_lambda=0.01 +algo.avg_color_weight=0.3 +algo.avg_resample_jumps=3

# Eta sweep
run_exp "eta05"     algo.eta=0.5 +algo.avg_beta=0.1 +algo.avg_lambda=0.01 +algo.avg_color_weight=0.3
run_exp "eta10"     algo.eta=1.0 +algo.avg_beta=0.1 +algo.avg_lambda=0.01 +algo.avg_color_weight=0.3

echo "=== DONE ==="
