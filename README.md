# Anisotropic Variational Guidance for Diffusion Inverse Problems

**Authors:** Alexandre Duplessis (ENS Paris), Oussama Zouhry (Ecole Polytechnique)

Code for *Anisotropic Variational Guidance: Structure-Aware Control for Diffusion Inverse Problems*.

## Overview

AVG decomposes the control problem in diffusion-based inverse problem solving along the range-null structure of the degradation operator. Instead of running an expensive inner optimization loop (as in NDTM), AVG applies the appropriate tool to each subspace:

- **Range space**: a closed-form Wiener filter (zero backpropagation, one forward pass)
- **Null space** (contiguous masks): a single Jacobian-vector product for cross-talk, extended by selective resampling
- **Null space** (scattered masks): closed-form initialization + one backpropagation step

## Tasks

- Super-resolution 4x
- Gaussian deblurring
- Random inpainting (90% masked)
- Centered square inpainting (128x128 mask)

## Setup

```bash
git clone <REPO_URL>
cd avg-guidance

conda env create -f environment.yaml
conda activate oc-guidance

# Or with pip
pip install -r requirements.txt
```

### Download checkpoints

FFHQ 256x256 (unconditional, from the DPS repository):
```bash
pip install gdown
mkdir -p ckpts/ffhq
gdown 1BGwhRWUoguF-D8wlZ65tf227gp3cDUDh -O ckpts/ffhq/model.pt
```

ImageNet 256x256 (unconditional):
```bash
mkdir -p ckpts/imagenet
wget -O ckpts/imagenet/model.pt \
    https://openaipublic.blob.core.windows.net/diffusion/jul-2021/256x256_diffusion_uncond.pt
```

### Download data

Set the data root:
```bash
export DATA_ROOT=/path/to/your/data
```

FFHQ (256x256, packed into LMDB):
```bash
python utils/download_ffhq_hf.py --lmdb_path $DATA_ROOT/datasets/ffhq_lmdb --split validation
```

ImageNet (requires HuggingFace access to ILSVRC/imagenet-1k):
```bash
huggingface-cli login
python utils/download_imagenet_hf.py --out_dir $DATA_ROOT/datasets --splits val
```

## Running AVG

### Square inpainting (best result)

```bash
export CUDA_VISIBLE_DEVICES=0
python main.py --config-name=ffhq256_uncond \
    diffusion=ddpm classifier=none algo=ndtm \
    algo.denoise=False algo.sigma_y=0.0 \
    algo.w_score=zero algo.w_control=zero \
    algo.init_xT=guided algo.init_control=zero \
    algo.w_terminal=50.0 algo.M=5 algo.eta=0.7 \
    algo.combine_fn.name=additive algo.combine_fn.gamma_t=1.0 \
    deg=in2_square_128 \
    +algo.avg=True +algo.avg_beta=0.1 +algo.avg_lambda=0.01 \
    +algo.avg_resample_jumps=2 +algo.avg_resample_freq=1 \
    +algo.avg_color_weight=0.3 \
    loader=imagenet256_ddrm loader.batch_size=5 \
    exp.num_steps=50 exp.seed=0 \
    exp.root=outputs exp.ckpt_root=ckpts \
    exp.samples_root=avg_sqinp
```

### Super-resolution (closed-form only)

```bash
python main.py --config-name=ffhq256_uncond \
    diffusion=ddpm classifier=none algo=ndtm \
    algo.denoise=False algo.sigma_y=0.0 \
    algo.w_score=zero algo.w_control=zero \
    algo.init_xT=guided algo.init_control=zero \
    algo.w_terminal=50.0 algo.M=5 algo.eta=0.7 \
    algo.combine_fn.name=additive algo.combine_fn.gamma_t=1.0 \
    deg=superres deg.factor=4 \
    +algo.avg=True +algo.avg_beta=0.0 +algo.avg_lambda=0.01 \
    +algo.avg_resample_jumps=0 \
    loader=imagenet256_ddrm loader.batch_size=5 \
    exp.num_steps=50 exp.seed=0 \
    exp.root=outputs exp.ckpt_root=ckpts \
    exp.samples_root=avg_sr
```

### Random inpainting (CF-init)

```bash
python main.py --config-name=ffhq256_uncond \
    diffusion=ddpm classifier=none algo=ndtm \
    algo.denoise=False algo.sigma_y=0.0 \
    algo.w_score=zero algo.w_control=zero \
    algo.init_xT=guided algo.init_control=zero \
    algo.w_terminal=50.0 algo.M=5 algo.eta=0.2 \
    algo.combine_fn.name=additive algo.combine_fn.gamma_t=4.0 \
    deg=in2_random deg.mask_prob=0.9 deg.mask_count=1000 \
    +algo.avg=False +algo.cf_init_lam=0.01 \
    loader=imagenet256_ddrm loader.batch_size=5 \
    exp.num_steps=50 exp.seed=0 \
    exp.root=outputs exp.ckpt_root=ckpts \
    exp.samples_root=avg_randinp
```

## Key hyperparameters

| Parameter | Description | Default |
|---|---|---|
| `avg_beta` | Null-space cross-talk weight | 0.1 |
| `avg_lambda` | Tikhonov regularization for Wiener filter | 0.01 |
| `avg_resample_jumps` | Number of time-travel jumps per resampling step | 2 |
| `avg_resample_freq` | Resampling frequency (1 = every step) | 10 |
| `avg_color_weight` | Color harmonization weight (0 to disable) | 0.3 |
| `eta` | DDIM stochasticity (0 = deterministic, 1 = DDPM) | task-dependent |
| `gamma_t` | Control injection scale | task-dependent |

## Code structure

```
├── main.py                  # Entry point (Hydra)
├── algos/
│   ├── ndtm.py              # AVG implementation (extends NDTM)
│   ├── dps.py               # DPS baseline
│   ├── ddrm.py              # DDRM baseline
│   ├── repaint.py           # RePaint baseline
│   └── ...
├── utils/
│   ├── degredations.py      # Degradation operators (SR, blur, inpainting)
│   ├── combine_fn.py        # Control injection (additive)
│   └── ...
├── models/                  # Pretrained diffusion models (ADM UNet)
├── _configs/                # Hydra configs
├── scripts/                 # Experiment scripts
└── eval/                    # Evaluation (PSNR, LPIPS, FID)
```

## Acknowledgments

Built on the [OC-Guidance](https://github.com/czi-ai/oc-guidance) codebase by Pandey et al.
