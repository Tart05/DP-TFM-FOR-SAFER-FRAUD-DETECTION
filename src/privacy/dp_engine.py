"""Opacus Differential Privacy validation, PrivacyEngine attachment, and Rényi DP accounting."""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from typing import Any

import torch
import torch.nn as nn
from opacus import PrivacyEngine
from opacus.accountants import RDPAccountant
from opacus.validators import ModuleValidator
from torch.utils.data import DataLoader

_BATCHNORM_TYPES = (
    nn.BatchNorm1d,
    nn.BatchNorm2d,
    nn.BatchNorm3d,
    nn.SyncBatchNorm,
)
_DROPOUT_TYPES = (nn.Dropout, nn.Dropout2d, nn.Dropout3d, nn.AlphaDropout)


def validate_dp_compatibility(module: nn.Module) -> None:
    """Verify a PyTorch module is Opacus DP-SGD compatible (LayerNorm, no BatchNorm/Dropout)."""
    for name, submodule in module.named_modules():
        if isinstance(submodule, _BATCHNORM_TYPES):
            raise ValueError(
                f"BatchNorm layer '{name}' is forbidden under DP-SGD; use LayerNorm instead."
            )
        if isinstance(submodule, _DROPOUT_TYPES) and getattr(submodule, "p", 0.0) > 0.0:
            raise ValueError(
                f"Active Dropout layer '{name}' (p={submodule.p}) must have dropout=0.0 for DP-SGD."
            )

    if not ModuleValidator.is_valid(module):
        errors = ModuleValidator.validate(module, strict=False)
        raise ValueError(f"Module failed Opacus ModuleValidator checks: {errors}")


@dataclass
class DPPrivacyTracker:
    """Tracks per-stage and composed Rényi Differential Privacy `(epsilon, delta)`."""

    target_epsilon: float
    target_delta: float
    accountant_type: str = "rdp"
    stage_engines: dict[str, PrivacyEngine] = field(default_factory=dict)

    def register_engine(self, stage_name: str, engine: PrivacyEngine) -> None:
        self.stage_engines[stage_name] = engine

    def get_stage_epsilon(self, stage_name: str, delta: float | None = None) -> float:
        engine = self.stage_engines[stage_name]
        d = self.target_delta if delta is None else float(delta)
        return float(engine.get_epsilon(delta=d))

    def get_composed_epsilon(self, delta: float | None = None) -> float:
        """Compose privacy spent across all registered RDP stages via `RDPAccountant`."""
        d = self.target_delta if delta is None else float(delta)
        if not self.stage_engines:
            return 0.0

        if self.accountant_type.lower() == "rdp":
            composed = RDPAccountant()
            for engine in self.stage_engines.values():
                history = getattr(engine.accountant, "history", [])
                composed.history.extend(history)
            if not composed.history:
                return 0.0
            return float(composed.get_epsilon(delta=d))

        # Fallback conservative sequential sum for non-RDP accountants.
        return float(sum(self.get_stage_epsilon(name, delta=d) for name in self.stage_engines))

    def summary(self) -> dict[str, Any]:
        """Return a JSON-serializable summary of privacy targets and spent budgets."""
        per_stage = {
            name: self.get_stage_epsilon(name) for name in self.stage_engines
        }
        composed_eps = self.get_composed_epsilon()
        return {
            "accountant": self.accountant_type,
            "target_epsilon": float(self.target_epsilon),
            "target_delta": float(self.target_delta),
            "stage_epsilons": per_stage,
            "composed_epsilon": composed_eps,
            "within_budget": bool(
                composed_eps <= float(self.target_epsilon) + 1e-6
                and float(self.target_delta) < 1e-5
            ),
        }


SUPPORTED_GRAD_SAMPLE_MODES: tuple[str, ...] = ("hooks", "ghost")


def attach_privacy_engine(
    module: nn.Module,
    optimizer: torch.optim.Optimizer,
    data_loader: DataLoader,
    epochs: int,
    target_epsilon: float,
    target_delta: float,
    max_grad_norm: float = 1.0,
    noise_multiplier: float | None = None,
    accountant: str = "rdp",
    poisson_sampling: bool = True,
    secure_mode: bool = False,
    grad_sample_mode: str = "hooks",
) -> tuple[nn.Module, torch.optim.Optimizer, DataLoader, PrivacyEngine]:
    """Attach Opacus `PrivacyEngine` with Rényi DP accounting after strict validation.

    `grad_sample_mode="ghost"` uses ghost/fast-gradient clipping, which never
    materializes per-sample gradients and therefore keeps peak RAM independent of
    the batch size (needed for the full Sparkov window set on CPU-only machines).
    """
    if grad_sample_mode not in SUPPORTED_GRAD_SAMPLE_MODES:
        raise ValueError(
            f"Unsupported grad_sample_mode '{grad_sample_mode}'; "
            f"use one of {SUPPORTED_GRAD_SAMPLE_MODES}."
        )
    validate_dp_compatibility(module)

    if os.name == "nt" and getattr(data_loader, "num_workers", 0) != 0:
        raise ValueError("DataLoader num_workers must be 0 on Windows.")

    if target_delta >= 1e-5:
        raise ValueError(f"target_delta must be strictly < 1e-5, got {target_delta}")

    privacy_engine = PrivacyEngine(
        accountant=accountant,
        secure_mode=secure_mode,
    )

    if noise_multiplier is None:
        dp_module, dp_optimizer, dp_loader = privacy_engine.make_private_with_epsilon(
            module=module,
            optimizer=optimizer,
            data_loader=data_loader,
            epochs=max(1, int(epochs)),
            target_epsilon=float(target_epsilon),
            target_delta=float(target_delta),
            max_grad_norm=float(max_grad_norm),
            poisson_sampling=bool(poisson_sampling),
            grad_sample_mode=grad_sample_mode,
        )
    else:
        dp_module, dp_optimizer, dp_loader = privacy_engine.make_private(
            module=module,
            optimizer=optimizer,
            data_loader=data_loader,
            noise_multiplier=float(noise_multiplier),
            max_grad_norm=float(max_grad_norm),
            poisson_sampling=bool(poisson_sampling),
            grad_sample_mode=grad_sample_mode,
        )

    return dp_module, dp_optimizer, dp_loader, privacy_engine


def step_rdp_accountant(
    accountant: RDPAccountant,
    noise_multiplier: float,
    sample_rate: float,
    num_steps: int = 1,
) -> None:
    """Advance an `RDPAccountant` by `num_steps` Poisson-subsampled Gaussian steps."""
    for _ in range(int(num_steps)):
        accountant.step(noise_multiplier=float(noise_multiplier), sample_rate=float(sample_rate))
