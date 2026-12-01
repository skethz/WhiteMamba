from __future__ import annotations

from dataclasses import dataclass
from math import prod
from typing import Any, Iterable

import torch

from mamba_ssm.fhe.config import FHEConfig


@dataclass
class CKKSArray:
    values: Any
    encrypted: bool = True


@dataclass
class EncryptedTensor:
    values: list[CKKSArray]
    shape: tuple[int, ...]

    def __post_init__(self) -> None:
        if len(self.values) != prod(self.shape):
            raise ValueError(f"{len(self.values)} values do not match shape {self.shape}")

    def flat_index(self, index: tuple[int, ...]) -> int:
        if len(index) != len(self.shape):
            raise IndexError(f"Expected {len(self.shape)} indices, got {len(index)}")
        offset = 0
        stride = 1
        for idx, size in zip(reversed(index), reversed(self.shape)):
            if idx < 0:
                idx += size
            if idx < 0 or idx >= size:
                raise IndexError(index)
            offset += idx * stride
            stride *= size
        return offset

    def get(self, *index: int) -> CKKSArray:
        return self.values[self.flat_index(tuple(index))]

    def as_shape(self, shape: Iterable[int]) -> "EncryptedTensor":
        return EncryptedTensor(self.values, tuple(shape))


class OpenFHECKKSBackend:
    """Thin adapter around OpenFHE CKKS.

    The Python package name varies across OpenFHE builds. This adapter keeps the
    rest of the code independent from that detail and provides a plaintext
    simulation mode for development on machines without OpenFHE installed.
    """

    def __init__(self, config: FHEConfig):
        self.config = FHEConfig.from_any(config)
        self.config.require_supported()
        self._openfhe = None if self.config.force_simulation else self._import_openfhe()
        self.cc = None
        self.keys = None
        self._sum_keys_ready = False
        self._rotation_keys: set[int] = set()
        if self._openfhe is None and not self.config.simulate_when_openfhe_missing:
            raise ImportError(
                "OpenFHE Python bindings are not installed. Install OpenFHE for "
                "encrypted execution, or set simulate_when_openfhe_missing=True "
                "for plaintext development only."
            )
        if self._openfhe is not None:
            self._make_context()

    @staticmethod
    def _import_openfhe():
        for name in ("openfhe", "openfhe_python", "openfhepy"):
            try:
                return __import__(name)
            except Exception:
                continue
        return None

    @property
    def is_simulated(self) -> bool:
        return self._openfhe is None

    def encrypt_tensor(self, x: torch.Tensor) -> CKKSArray:
        if self.is_simulated:
            return CKKSArray(x.detach().clone(), encrypted=True)
        flat = x.detach().cpu().double().flatten().tolist()
        return CKKSArray(self._encrypt_slots(flat), encrypted=True)

    def decrypt_tensor(self, x: CKKSArray, shape: Iterable[int] | None = None) -> torch.Tensor:
        if self.is_simulated:
            values = x.values.detach().clone() if isinstance(x.values, torch.Tensor) else torch.tensor(x.values)
        else:
            values = torch.tensor(self._decrypt_slots(x.values), dtype=torch.float64)
        if shape is not None:
            shape = tuple(shape)
            values = values[: prod(shape)].reshape(shape)
        return values

    def encrypt_scalar(self, value: float | torch.Tensor) -> CKKSArray:
        if isinstance(value, torch.Tensor):
            value = float(value.detach().cpu().reshape(-1)[0])
        return self.encrypt_tensor(torch.tensor([float(value)], dtype=torch.float64))

    def decrypt_scalar(self, x: CKKSArray) -> float:
        return float(self.decrypt_tensor(x, shape=(1,))[0])

    def encrypt_tensor_scalarwise(self, x: torch.Tensor) -> EncryptedTensor:
        flat = x.detach().cpu().double().flatten()
        return EncryptedTensor([self.encrypt_scalar(v) for v in flat], tuple(x.shape))

    def decrypt_tensor_scalarwise(self, x: EncryptedTensor) -> torch.Tensor:
        values = [self.decrypt_scalar(v) for v in x.values]
        return torch.tensor(values, dtype=torch.float64).reshape(x.shape)

    def add(self, a: CKKSArray, b: CKKSArray | torch.Tensor | float) -> CKKSArray:
        if self.is_simulated:
            return CKKSArray(a.values + self._unwrap(b), encrypted=True)
        return CKKSArray(self.cc.EvalAdd(a.values, self._unwrap_cipher_or_plain(b)), encrypted=True)

    def add_plain(self, a: CKKSArray, b: torch.Tensor | float) -> CKKSArray:
        if isinstance(b, torch.Tensor):
            is_zero = bool(torch.all(b.detach().cpu() == 0))
        else:
            is_zero = float(b) == 0.0
        if is_zero:
            return a
        return self.add(a, b)

    def mul_plain(self, a: CKKSArray, b: torch.Tensor | float) -> CKKSArray:
        if isinstance(b, torch.Tensor):
            b_cpu = b.detach().cpu()
            if bool(torch.all(b_cpu == 1)):
                return a
            if bool(torch.all(b_cpu == 0)):
                return self.encrypt_tensor(torch.zeros_like(b_cpu, dtype=torch.float64))
        else:
            b_float = float(b)
            if b_float == 1.0:
                return a
            if b_float == 0.0:
                return self.encrypt_scalar(0.0)
        if self.is_simulated:
            return CKKSArray(a.values * b, encrypted=True)
        return CKKSArray(self.cc.EvalMult(a.values, self._encode_plain(b)), encrypted=True)

    def mul(self, a: CKKSArray, b: CKKSArray) -> CKKSArray:
        if self.is_simulated:
            return CKKSArray(a.values * b.values, encrypted=True)
        return CKKSArray(self.cc.EvalMult(a.values, b.values), encrypted=True)

    def neg(self, a: CKKSArray) -> CKKSArray:
        return self.mul_plain(a, -1.0)

    def sub(self, a: CKKSArray, b: CKKSArray) -> CKKSArray:
        return self.add(a, self.neg(b))

    def square(self, a: CKKSArray) -> CKKSArray:
        return self.mul(a, a)

    def rotate(self, a: CKKSArray, index: int) -> CKKSArray:
        if index == 0:
            return a
        if self.is_simulated:
            return CKKSArray(torch.roll(a.values, shifts=-index, dims=0), encrypted=True)
        self.ensure_rotation_keys([index])
        return CKKSArray(self.cc.EvalRotate(a.values, index), encrypted=True)

    def inner_product_plain(
        self,
        a: CKKSArray,
        weights: torch.Tensor,
        *,
        length: int | None = None,
    ) -> CKKSArray:
        weights = weights.detach().cpu().double().flatten()
        length = int(weights.numel() if length is None else length)
        if length < 1:
            return self.encrypt_scalar(0.0)
        if self.is_simulated:
            values = a.values.detach().cpu().double().flatten()
            dot = torch.dot(values[:length], weights[:length])
            return CKKSArray(torch.tensor([dot], dtype=torch.float64), encrypted=True)
        self.ensure_sum_keys()
        return CKKSArray(
            self.cc.EvalInnerProduct(a.values, self._encode_plain(weights), length),
            encrypted=True,
        )

    def ensure_rotation_keys(self, indices: Iterable[int]) -> None:
        if self.is_simulated:
            return
        missing = sorted({int(index) for index in indices if int(index) != 0} - self._rotation_keys)
        if not missing:
            return
        self.cc.EvalRotateKeyGen(self.keys.secretKey, missing)
        self._rotation_keys.update(missing)

    def ensure_sum_keys(self) -> None:
        if self.is_simulated or self._sum_keys_ready:
            return
        self.cc.EvalSumKeyGen(self.keys.secretKey)
        self._sum_keys_ready = True

    @staticmethod
    def _unwrap(value: CKKSArray | torch.Tensor | float):
        return value.values if isinstance(value, CKKSArray) else value

    def _unwrap_cipher_or_plain(self, value: CKKSArray | torch.Tensor | float):
        return value.values if isinstance(value, CKKSArray) else self._encode_plain(value)

    def _encode_plain(self, value: torch.Tensor | float):
        if self._openfhe is None:
            return value
        if isinstance(value, torch.Tensor):
            values = value.detach().cpu().double().flatten().tolist()
        else:
            values = [float(value)] * (self.config.slot_count or 1)
        return self.cc.MakeCKKSPackedPlaintext(values)

    def _encrypt_slots(self, values: list[float]):
        plaintext = self.cc.MakeCKKSPackedPlaintext(values)
        return self.cc.Encrypt(self.keys.publicKey, plaintext)

    def _decrypt_slots(self, ciphertext) -> list[float]:
        plaintext = self.cc.Decrypt(self.keys.secretKey, ciphertext)
        if hasattr(plaintext, "SetLength"):
            plaintext.SetLength(self.config.slot_count or len(plaintext.GetRealPackedValue()))
        return list(plaintext.GetRealPackedValue())

    def _make_context(self) -> None:
        ofhe = self._openfhe
        params = ofhe.CCParamsCKKSRNS()
        params.SetMultiplicativeDepth(self.config.multiplicative_depth_budget)
        params.SetScalingModSize(self.config.scale_bits)
        if self.config.slot_count is not None:
            params.SetBatchSize(self.config.slot_count)
        self.cc = ofhe.GenCryptoContext(params)
        for feature_name in ("PKE", "KEYSWITCH", "LEVELEDSHE", "ADVANCEDSHE"):
            feature = getattr(ofhe.PKESchemeFeature, feature_name, None)
            if feature is not None:
                self.cc.Enable(feature)
        self.keys = self.cc.KeyGen()
        self.cc.EvalMultKeyGen(self.keys.secretKey)
