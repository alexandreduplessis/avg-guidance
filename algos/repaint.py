"""RePaint: Inpainting using Denoising Diffusion Probabilistic Models (Lugmayr et al., CVPR 2022).

At each diffusion step:
1. Denoise x_t -> x0_hat
2. Replace observed pixels in x0_hat with measurement y
3. DDIM step -> x_{t-1}
4. Optionally resample (re-noise and repeat) j times at high-noise steps
"""

import torch
from omegaconf import DictConfig
from utils import register_module
from models.classifier_guidance_model import ClassifierGuidanceModel
from utils.degredations import build_degredation_model
from .ddim import DDIM


@register_module(category="algo", name="repaint")
class RePaint(DDIM):
    def __init__(self, model: ClassifierGuidanceModel, cfg: DictConfig):
        self.model = model
        self.diffusion = model.diffusion
        self.H = build_degredation_model(cfg)
        self.cfg = cfg
        self.eta = cfg.algo.eta
        self.resample_jumps = getattr(cfg.algo, "resample_jumps", 10)
        self.resample_freq = getattr(cfg.algo, "resample_freq", 1)
        self.resample_threshold = getattr(cfg.algo, "resample_threshold", 0.5)

    def sample(self, x, y, ts, **kwargs):
        y_0 = kwargs["y_0"]
        n = x.size(0)
        H = self.H

        x = self.initialize(x, y, ts, y_0=y_0)
        ss = [-1] + list(ts[:-1])
        xt_s = [x.cpu()]
        x0_s = []

        xt = x
        for si_idx, (ti, si) in enumerate(zip(reversed(ts), reversed(ss))):
            t = torch.ones(n).to(x.device).long() * ti
            s = torch.ones(n).to(x.device).long() * si
            alpha_t = self.diffusion.alpha(t).view(-1, 1, 1, 1)
            alpha_s = self.diffusion.alpha(s).view(-1, 1, 1, 1)
            c1 = (
                (1 - alpha_t / alpha_s) * (1 - alpha_s) / (1 - alpha_t)
            ).sqrt() * self.eta
            c2 = ((1 - alpha_s) - c1**2).sqrt()

            with torch.no_grad():
                # Denoise
                et = self.model(xt, y, t)
                x0_pred = self.diffusion.predict_x_from_eps(xt, et, t)
                x0_pred = torch.clamp(x0_pred, -1, 1)

                # Replace observed pixels with measurement
                # For inpainting: mask * y + (1-mask) * x0_pred
                x0_flat = x0_pred.view(n, -1)
                y_flat = y_0.view(n, -1)
                try:
                    sigma = H.singulars()
                    if sigma.dim() == 1:
                        sigma = sigma.unsqueeze(0)
                    # mask: 1 for observed, 0 for void
                    mask = (sigma.abs() > 1e-6).float()
                    # In SVD space: replace observed components
                    x0_svd = H.Vt(x0_flat)
                    y_svd = H.Vt(y_flat)
                    x0_replaced = mask * y_svd + (1 - mask) * x0_svd
                    x0_pred = H.V(x0_replaced).view_as(x0_pred)
                except (NotImplementedError, AttributeError):
                    # Fallback: direct pixel replacement
                    x0_pred_flat = x0_flat
                    Hx0 = H.H(x0_pred_flat)
                    # Simple replacement via pseudo-inverse
                    x0_pred = (H.H_pinv(y_flat) + x0_pred_flat - H.H_pinv(Hx0)).view_as(x0_pred)

                x0_pred = torch.clamp(x0_pred, -1, 1)

                # DDIM step
                xt_next = (
                    alpha_s.sqrt() * x0_pred
                    + c1 * torch.randn_like(xt)
                    + c2 * et
                )

                # Selective resampling (time-travel)
                noise_frac = ti / max(ts[-1], 1)
                do_resample = (
                    self.resample_jumps > 0
                    and noise_frac > self.resample_threshold
                    and ti % self.resample_freq == 0
                    and si > 0
                )

                if do_resample:
                    for j in range(self.resample_jumps):
                        # Re-noise back to t
                        xt_re = alpha_t.sqrt() * x0_pred + (1 - alpha_t).sqrt() * torch.randn_like(xt)
                        # Re-denoise
                        et_re = self.model(xt_re, y, t)
                        x0_re = self.diffusion.predict_x_from_eps(xt_re, et_re, t)
                        x0_re = torch.clamp(x0_re, -1, 1)
                        # Replace observed pixels
                        x0_flat_re = x0_re.view(n, -1)
                        try:
                            x0_svd_re = H.Vt(x0_flat_re)
                            x0_replaced_re = mask * y_svd + (1 - mask) * x0_svd_re
                            x0_re = H.V(x0_replaced_re).view_as(x0_re)
                        except:
                            pass
                        x0_re = torch.clamp(x0_re, -1, 1)
                        # DDIM step
                        xt_next = (
                            alpha_s.sqrt() * x0_re
                            + c1 * torch.randn_like(xt)
                            + c2 * et_re
                        )
                        x0_pred = x0_re

                xt = xt_next

            if kwargs["dist"].get_rank() == 0 and si_idx % 10 == 0:
                residual = ((y_0 - H.H(x0_pred.view(n, -1))) ** 2).sum().item()
                print(f"RePaint step: {ti} Terminal={residual:.1f}")

        xt_s.append(xt.detach().cpu())
        x0_s.append(x0_pred.detach().cpu())
        return list(reversed(xt_s)), list(reversed(x0_s))

    def initialize(self, x, y, ts, **kwargs):
        y_0 = kwargs["y_0"]
        H = self.H
        n = x.size(0)
        x_0 = H.H_pinv(y_0).view(*x.size()).detach()
        ti = ts[-1]
        t = torch.ones(n).to(x.device).long() * ti
        alpha_t = self.diffusion.alpha(t).view(-1, 1, 1, 1)
        return alpha_t.sqrt() * x_0 + (1 - alpha_t).sqrt() * torch.randn_like(x_0)
