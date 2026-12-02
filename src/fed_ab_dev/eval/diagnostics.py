"""Realistic pharma diagnostics: Membership Inference Audit (MIA) & Temperature Scaling."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import minimize_scalar
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from fed_ab_dev.eval.metrics import expected_calibration_error
from fed_ab_dev.models.esm_lora import EsmLoraDevelopabilityModel


@dataclass
class MembershipInferenceReport:
    """Loss-based Membership Inference Attack (MIA) privacy sanity check."""

    mia_auroc: float
    member_mean_loss: float
    non_member_mean_loss: float
    loss_gap: float
    num_members: int
    num_non_members: int


@dataclass
class TemperatureScalingResult:
    """Post-hoc temperature calibration parameters and ECE improvement."""

    temperature: float
    ece_before: float
    ece_after: float
    nll_before: float
    nll_after: float


@torch.no_grad()
def _collect_logits_and_targets(
    model: EsmLoraDevelopabilityModel,
    dataloader: DataLoader[dict[str, Any]],
    device: torch.device,
    use_amp_fp16: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    model.to(device)
    model.eval()
    amp_enabled = bool(use_amp_fp16 and device.type == "cuda")

    all_logits: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []
    for batch in dataloader:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)
        with torch.amp.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=amp_enabled,
        ):
            logits = model(input_ids=input_ids, attention_mask=attention_mask)
        all_logits.append(logits.detach().cpu().float().numpy())
        all_targets.append(labels.detach().cpu().float().numpy())

    if not all_logits:
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64)
    return (
        np.concatenate(all_logits, axis=0).astype(np.float64),
        np.concatenate(all_targets, axis=0).astype(np.float64),
    )


def _per_sample_bce_loss(logits: np.ndarray, targets: np.ndarray) -> np.ndarray:
    t_logits = torch.as_tensor(logits, dtype=torch.float32)
    t_targets = torch.as_tensor(targets, dtype=torch.float32)
    losses = nn.functional.binary_cross_entropy_with_logits(t_logits, t_targets, reduction="none")
    return np.asarray(losses.numpy(), dtype=np.float64)


def run_membership_inference_audit(
    model: EsmLoraDevelopabilityModel,
    member_loader: DataLoader[dict[str, Any]],
    non_member_loader: DataLoader[dict[str, Any]],
    device: torch.device,
    use_amp_fp16: bool = True,
) -> MembershipInferenceReport:
    """Run a loss-based Membership Inference Attack (Yeom et al. 2018) sanity check.

    Lower loss predicts training-set membership (score = -loss).
    An MIA AUROC near 0.50 indicates negligible sequence memorization; values approaching
    1.0 indicate severe overfitting / membership leakage.
    """
    mem_logits, mem_y = _collect_logits_and_targets(model, member_loader, device, use_amp_fp16)
    non_logits, non_y = _collect_logits_and_targets(model, non_member_loader, device, use_amp_fp16)

    mem_losses = _per_sample_bce_loss(mem_logits, mem_y)
    non_losses = _per_sample_bce_loss(non_logits, non_y)

    y_mia = np.concatenate(
        [np.ones(len(mem_losses), dtype=np.int32), np.zeros(len(non_losses), dtype=np.int32)]
    )
    scores = np.concatenate([-mem_losses, -non_losses])
    mia_auroc = float(roc_auc_score(y_mia, scores)) if len(np.unique(y_mia)) == 2 else 0.5

    mem_mean = float(np.mean(mem_losses)) if len(mem_losses) > 0 else 0.0
    non_mean = float(np.mean(non_losses)) if len(non_losses) > 0 else 0.0
    return MembershipInferenceReport(
        mia_auroc=mia_auroc,
        member_mean_loss=mem_mean,
        non_member_mean_loss=non_mean,
        loss_gap=non_mean - mem_mean,
        num_members=int(len(mem_losses)),
        num_non_members=int(len(non_losses)),
    )


def apply_temperature_scaling(logits: np.ndarray, temperature: float) -> np.ndarray:
    """Apply positive scalar temperature scaling and return calibrated probabilities."""
    temp = max(1e-3, float(temperature))
    scaled = np.clip(np.asarray(logits, dtype=np.float64) / temp, -50.0, 50.0)
    return np.asarray(1.0 / (1.0 + np.exp(-scaled)), dtype=np.float64)


def fit_temperature_scaling(
    logits: np.ndarray,
    y_true: np.ndarray,
    n_bins: int = 10,
) -> TemperatureScalingResult:
    """Fit post-hoc temperature T > 0 minimizing binary NLL for wet-lab assay calibration."""
    logits_arr = np.asarray(logits, dtype=np.float64).ravel()
    y_arr = np.asarray(y_true, dtype=np.float64).ravel()

    def _nll(temp: float) -> float:
        probs = np.clip(apply_temperature_scaling(logits_arr, temp), 1e-7, 1.0 - 1e-7)
        return float(-np.mean(y_arr * np.log(probs) + (1.0 - y_arr) * np.log(1.0 - probs)))

    nll_before = _nll(1.0)
    probs_before = apply_temperature_scaling(logits_arr, 1.0)
    ece_before = expected_calibration_error(y_arr, probs_before, n_bins=n_bins)

    res = minimize_scalar(_nll, bounds=(0.05, 10.0), method="bounded")
    best_temp = float(res.x) if res.success else 1.0

    nll_after = _nll(best_temp)
    probs_after = apply_temperature_scaling(logits_arr, best_temp)
    ece_after = expected_calibration_error(y_arr, probs_after, n_bins=n_bins)

    return TemperatureScalingResult(
        temperature=best_temp,
        ece_before=ece_before,
        ece_after=ece_after,
        nll_before=nll_before,
        nll_after=nll_after,
    )
