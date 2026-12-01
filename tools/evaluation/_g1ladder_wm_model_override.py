"""Runtime override module (NEW FILE — does NOT modify any existing driver).

Import this BEFORE building circuit C to:
  1. point fhe_lm_convert.build_student / build_teacher at the model named in env WM_MODEL
     (the existing drivers hardcode state-spaces/mamba2-130m), and
  2. make persite_rsqrt_C.fit_all_sites default to newton_iters=WM_RS_NEWTON (default 4) so the
     g0-class hard sites that a single polynomial cannot fit fall back to the task's faithful
     recipe: band-clamped deg-21 minimax SEED + 4 Newton iterations on the TRUE (unclamped) s.
     (The stock wm_persite_eval wrapper calls fit_all_sites with newton_iters=0, which would
     force those sites to a force_exact/exact rsqrt; we want the genuine NR circuit instead.)

Everything else (centers, guard bands, adaptive degree search, clamp) is the unchanged driver.
"""
import os
import functools

import fhe_lm_convert as LC
import persite_rsqrt_C as P
from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel
import mamba_ssm.modules.mamba2 as M2
from mamba_ssm.fhe.pretrained import make_fhe_mamba_config, copy_compatible_pretrained_weights
import torch

_MODEL = os.environ.get("WM_MODEL", "state-spaces/mamba2-130m")
_RS_NEWTON = int(os.environ.get("WM_RS_NEWTON", "4"))
_RS_SEED_DEG = int(os.environ.get("WM_RS_SEED_DEG", "21"))


def build_teacher(device):
    M2.causal_conv1d_fn = None
    M2.causal_conv1d_update = None
    t = MambaLMHeadModel.from_pretrained(_MODEL, device=device, dtype=torch.bfloat16).eval()
    for layer in t.backbone.layers:
        if hasattr(layer.mixer, "use_mem_eff_path"):
            layer.mixer.use_mem_eff_path = False
    for p in t.parameters():
        p.requires_grad_(False)
    return t


def build_student(device, n_layer):
    base = MambaLMHeadModel.from_pretrained(_MODEL, device="cpu", dtype=torch.float32).eval()
    overrides = {} if n_layer is None else {"n_layer": int(n_layer)}
    cfg = make_fhe_mamba_config(base.config, fhe_mode=1, **overrides)
    s = MambaLMHeadModel(cfg, device="cpu", dtype=torch.float32)
    copy_compatible_pretrained_weights(s, base)
    return s.to(device).float()


# install model override
LC.build_teacher = build_teacher
LC.build_student = build_student

# install fit_all_sites newton default (g0-class -> deg-21 seed + 4 NR on true s)
_orig_fit = P.fit_all_sites


@functools.wraps(_orig_fit)
def fit_all_sites(*a, **kw):
    kw.setdefault("newton_iters", _RS_NEWTON)
    kw.setdefault("seed_max_deg", _RS_SEED_DEG)
    return _orig_fit(*a, **kw)


P.fit_all_sites = fit_all_sites

print(f"[wm_model_override] WM_MODEL={_MODEL}  rs_newton={_RS_NEWTON}  seed_deg={_RS_SEED_DEG}",
      flush=True)
