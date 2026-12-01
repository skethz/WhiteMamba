__version__ = "2.3.2.post1"

try:
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn, mamba_inner_fn
except Exception:
    selective_scan_fn, mamba_inner_fn = None, None

try:
    from mamba_ssm.modules.mamba_simple import Mamba
except Exception:
    Mamba = None

try:
    from mamba_ssm.modules.mamba2 import Mamba2
except Exception:
    Mamba2 = None

try:
    from mamba_ssm.modules.mamba3 import Mamba3
except Exception:
    Mamba3 = None

try:
    from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel
except Exception:
    MambaLMHeadModel = None

try:
    from mamba_ssm.fhe import FHEConfig, FHEMamba1, FHEMamba2, FHEMamba3
except Exception:
    FHEConfig = FHEMamba1 = FHEMamba2 = FHEMamba3 = None
