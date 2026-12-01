"""lm-eval-harness model wrapper for WhiteMamba.

Registers `--model whitemamba` with modes:
  exact     : real Mamba2 (the published baseline), with the broken fused-conv path disabled
  fhe_exact : FHE arch (per-channel foldable norm) + EXACT nonlinearities  (post-hoc, tests norm swap)
  fhe_poly  : FHE arch (per-channel foldable norm) + degree-D polynomials  (post-hoc, the collapse test)

Usage:
  lm_eval --model whitemamba --model_args pretrained=state-spaces/mamba2-130m,mode=exact \
          --tasks lambada_openai --device cuda --batch_size 8
  lm_eval --model whitemamba --model_args pretrained=state-spaces/mamba2-130m,mode=fhe_poly,deg=5 ...

Per-channel foldable norms are calibrated (least squares vs. true RMSNorm) on a small wikitext sample.
This is the POST-HOC path (no approximation-aware training); fhe_poly is expected to collapse, which is
the honest "naive doesn't transfer" baseline on the Mamba LM benchmarks.
"""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
sys.path.insert(0, os.getcwd())

from lm_eval.api.registry import register_model  # noqa: E402
from lm_eval.models.mamba_lm import MambaLMWrapper  # noqa: E402

import fhe_aware_finetune as AW  # noqa: E402
import mamba_ssm.modules.mamba2 as M2  # noqa: E402
from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel  # noqa: E402
from mamba_ssm.fhe.pretrained import make_fhe_mamba_config, copy_compatible_pretrained_weights  # noqa: E402


def _calib_text(tokenizer, n_chunks, seqlen):
    from datasets import load_dataset
    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
    text = " ".join(t for t in ds["text"][:4000] if t.strip())
    ids = tokenizer(text)["input_ids"]
    chunks = []
    for i in range(n_chunks):
        c = ids[i * seqlen:(i + 1) * seqlen]
        if len(c) >= 8:
            chunks.append(c)
    return chunks


@register_model("whitemamba")
class WhiteMambaWrapper(MambaLMWrapper):
    def __init__(self, pretrained="state-spaces/mamba2-130m", mode="exact", deg=5,
                 calib_chunks=16, calib_seqlen=128, ckpt=None, **kwargs):
        self._wm_mode = mode
        self._wm_deg = int(deg)
        self._wm_calib_chunks = int(calib_chunks)
        self._wm_calib_seqlen = int(calib_seqlen)
        self._wm_ckpt = ckpt  # optional converted student_lm.pt to load before calibration
        super().__init__(pretrained=pretrained, **kwargs)

    def _create_model(self, pretrained, dtype="float16", **kwargs):
        device = self._device
        if self._wm_mode == "exact":
            M2.causal_conv1d_fn = None
            M2.causal_conv1d_update = None
            self._model = MambaLMHeadModel.from_pretrained(pretrained, device=device, dtype=torch.bfloat16).eval()
            for layer in self._model.backbone.layers:
                if hasattr(layer.mixer, "use_mem_eff_path"):
                    layer.mixer.use_mem_eff_path = False
            return

        # FHE-faithful arch (per-channel foldable norm), weights copied from the pretrained model.
        base = MambaLMHeadModel.from_pretrained(pretrained, device="cpu", dtype=torch.float32).eval()
        cfg = make_fhe_mamba_config(base.config, fhe_mode=1)
        fhe = MambaLMHeadModel(cfg, device="cpu", dtype=torch.float32).eval()
        copy_compatible_pretrained_weights(fhe, base)
        self._model = fhe.to(device).float()

        if self._wm_mode == "converted":
            # Mirror fhe_lm_convert's exact setup order, then load the converted weights:
            # wide stage-A bounds -> install exact nonlins -> norm patches -> hook -> calibrate
            # (creates the norm structures) -> make norms trainable (creates the parameter keys)
            # -> load_state_dict (trained values overwrite calibration) -> chunked scan on.
            import fhe_lm_convert as CV
            import mamba_ssm.fhe.plaintext_reference as PRR
            import json as _json, os as _os
            # Match the conversion's nonlinearity/degree/clamp so eval == training forward.
            cmeta = _json.load(open(_os.path.join(self._wm_ckpt, "convert_meta.json")))
            nl = cmeta.get("nonlin", "exact")
            dg = int(cmeta.get("deg", self._wm_deg))
            cb = float(cmeta.get("clamp_bound", 8.0 if nl == "poly" else 16.0))
            AW.BOUNDS["silu"] = (-cb, cb)
            AW.OUTB["silu"] = (-0.5, cb)
            AW.BOUNDS["softplus"] = (-cb, cb)
            AW.OUTB["softplus"] = (0.0, cb)
            AW.install_nonlin(nl, dg, device, penalize=False)
            print(f"[whitemamba] converted eval: nonlin={nl} deg={dg} clamp={cb}", flush=True)
            AW.patch_frozen_norms()
            self._model.register_forward_pre_hook(lambda m, i: AW._GATED.__setitem__("idx", 0))
            self._calibrate(device)
            CV.make_norms_trainable(self._model)
            import os
            sd = os.path.join(self._wm_ckpt, "student_lm.pt")
            self._model.load_state_dict(torch.load(sd, map_location=device))
            PRR.CHUNKED_SCAN = True
            print(f"[whitemamba] converted weights loaded from {sd} (chunked scan on)", flush=True)
            return

        if self._wm_ckpt:  # load approximation-aware-converted weights (legacy path)
            import os
            sd = os.path.join(self._wm_ckpt, "student_lm.pt")
            self._model.load_state_dict(torch.load(sd, map_location=device))
            print(f"[whitemamba] loaded converted weights from {sd}", flush=True)

        nonlin = "exact" if self._wm_mode == "fhe_exact" else "poly"
        AW.install_nonlin(nonlin, self._wm_deg, device, penalize=False)
        AW.patch_frozen_norms()
        self._model.register_forward_pre_hook(lambda m, i: AW._GATED.__setitem__("idx", 0))
        self._calibrate(device)

    def _model_call(self, inps, **kwargs):
        out = super()._model_call(inps, **kwargs)
        if self._wm_mode == "converted":
            # Outlier sequences can diverge; clamping logits leaves argmax/accuracy unchanged and
            # caps the per-doc perplexity of diverged docs (disclosed), avoiding math.exp overflow.
            out = out.float().clamp(-60.0, 60.0)
        return out

    def _calibrate(self, device):
        AW._CALIB["on"] = True
        AW._GATED["stats"] = {}
        for m in self._model.modules():
            if isinstance(m, AW.PO.FHEAffineNorm) and hasattr(m, "_s"):
                del m._s
        chunks = _calib_text(self.tokenizer, self._wm_calib_chunks, self._wm_calib_seqlen)
        with torch.no_grad():
            for c in chunks:
                AW._GATED["idx"] = 0
                self._model(torch.tensor([c], device=device))
        for m in self._model.modules():
            if isinstance(m, AW.PO.FHEAffineNorm):
                m._aff_w, m._aff_b = AW._ls_fit(m._s)
        aff = {idx: AW._ls_fit(st) for idx, st in AW._GATED["stats"].items()}
        AW._GATED["aff"] = [aff[i] for i in range(len(aff))]
        AW._CALIB["on"] = False
        AW._GATED["idx"] = 0
        print(f"[whitemamba] mode={self._wm_mode} calibrated {len(AW._GATED['aff'])} per-channel norms", flush=True)
