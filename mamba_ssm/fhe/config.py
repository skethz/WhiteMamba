from dataclasses import asdict, dataclass
from typing import Any, Mapping


_MODE_FLAGS: dict[int, tuple[bool, bool]] = {
    0: (False, False),
    1: (False, True),
    2: (True, False),
    3: (True, True),
}


def _mode_from_flags(fhe_training: bool, fhe_inference: bool) -> int:
    for mode, flags in _MODE_FLAGS.items():
        if flags == (bool(fhe_training), bool(fhe_inference)):
            return mode
    raise ValueError("Invalid FHE training/inference flags")


@dataclass
class FHEConfig:
    enabled: bool = False
    mode: int | None = None
    fhe_training: bool = False
    fhe_inference: bool = False
    backend: str = "openfhe_ckks"
    poly_degree: int = 2
    scale_bits: int = 40
    multiplicative_depth_budget: int = 12
    encrypted_activations: bool = True
    plaintext_weights: bool = True
    slot_count: int | None = None
    bootstrap: bool = False
    simulate_when_openfhe_missing: bool = False
    force_simulation: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.mode, str):
            self.mode = int(self.mode)
        if self.mode is not None:
            if self.mode not in _MODE_FLAGS:
                raise ValueError(f"Unsupported FHE mode {self.mode}; expected one of 0, 1, 2, 3")
            self.fhe_training, self.fhe_inference = _MODE_FLAGS[int(self.mode)]
            self.enabled = self.fhe_training or self.fhe_inference
            return

        self.fhe_training = bool(self.fhe_training)
        self.fhe_inference = bool(self.fhe_inference)
        if self.enabled and not (self.fhe_training or self.fhe_inference):
            self.fhe_inference = True
        self.enabled = bool(self.enabled or self.fhe_training or self.fhe_inference)
        self.mode = _mode_from_flags(self.fhe_training, self.fhe_inference)

    @classmethod
    def from_any(cls, value: Any) -> "FHEConfig":
        if value is None:
            return cls()
        if isinstance(value, cls):
            return value
        if isinstance(value, bool):
            return cls(mode=1 if value else 0)
        if isinstance(value, Mapping):
            fields = cls.__dataclass_fields__
            return cls(**{k: v for k, v in value.items() if k in fields})
        raise TypeError(f"Cannot build FHEConfig from {type(value)!r}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def require_supported(self) -> None:
        if not self.enabled:
            return
        if self.backend != "openfhe_ckks":
            raise ValueError(f"Unsupported FHE backend: {self.backend}")
        if not self.encrypted_activations:
            raise ValueError("The FHE path currently requires encrypted activations")
        if not self.plaintext_weights:
            raise ValueError("The FHE path currently requires plaintext weights")
        if self.poly_degree != 2:
            raise ValueError("The FHE path currently implements degree-2 polynomials")

    def require_inference_enabled(self) -> None:
        if not self.fhe_inference:
            raise NotImplementedError(
                f"FHE inference is not enabled for mode {self.mode}. "
                "Use mode 1 or mode 3 for encrypted inference."
            )

    def require_training_enabled(self) -> None:
        if not self.fhe_training:
            raise NotImplementedError(
                f"FHE training is not enabled for mode {self.mode}. "
                "Use mode 2 or mode 3 for encrypted-data training."
            )


def is_fhe_enabled(value: Any) -> bool:
    return FHEConfig.from_any(value).enabled
