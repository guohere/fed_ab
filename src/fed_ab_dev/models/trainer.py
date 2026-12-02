"""Shared training and evaluation loops supporting FP16 AMP, FedProx, and DP noise."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from fed_ab_dev.config import TaskType
from fed_ab_dev.models.esm_lora import EsmLoraDevelopabilityModel


@dataclass
class TrainOutput:
    """Summary returned after local or centralized training."""

    loss: float
    num_examples: int
    steps: int


@dataclass
class EvalOutput:
    """Predictions and loss returned by model evaluation."""

    loss: float
    num_examples: int
    y_true: np.ndarray
    y_pred: np.ndarray


def resolve_device(prefer_cuda: bool = True) -> torch.device:
    """Return CUDA device if available and requested, otherwise CPU."""
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _build_loss_fn(task_type: TaskType) -> nn.Module:
    if task_type == "classification":
        return nn.BCEWithLogitsLoss()
    return nn.MSELoss()


def _apply_dp_clip_and_noise(
    trainable_params: list[torch.nn.Parameter],
    max_grad_norm: float,
    noise_multiplier: float,
    batch_size: int,
) -> None:
    """Clip global trainable gradient norm and add Gaussian DP noise in-place."""
    if max_grad_norm > 0.0:
        torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=max_grad_norm)

    if noise_multiplier > 0.0:
        noise_std = (noise_multiplier * max_grad_norm) / float(max(1, batch_size))
        with torch.no_grad():
            for param in trainable_params:
                if param.grad is not None:
                    noise = torch.normal(
                        mean=0.0,
                        std=noise_std,
                        size=param.grad.shape,
                        device=param.grad.device,
                        dtype=param.grad.dtype,
                    )
                    param.grad.add_(noise)


def train_local_epochs(
    model: EsmLoraDevelopabilityModel,
    dataloader: DataLoader[dict[str, Any]],
    device: torch.device,
    epochs: int = 1,
    learning_rate: float = 5e-4,
    weight_decay: float = 0.01,
    use_amp_fp16: bool = True,
    fedprox_mu: float = 0.0,
    dp_noise_multiplier: float = 0.0,
    dp_max_grad_norm: float = 1.0,
    grad_accum_steps: int = 1,
) -> TrainOutput:
    """Train ONLY LoRA + head parameters for ``epochs`` passes over ``dataloader``.

    Supports:
    - FP16 mixed precision on CUDA (automatically disabled on CPU)
    - FedProx proximal penalty ``(mu / 2) * ||w - w_global||^2`` over trainable parameters
    - Optional gradient clipping + Gaussian noise for differential privacy ablation
    """
    model.to(device)
    model.train()

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    global_anchor: list[torch.Tensor] | None = None
    if fedprox_mu > 0.0:
        global_anchor = [p.detach().clone().to(device) for p in trainable_params]

    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    loss_fn = _build_loss_fn(model.task_type)
    amp_enabled = bool(use_amp_fp16 and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    total_loss = 0.0
    total_examples = 0
    total_steps = 0
    accum = max(1, grad_accum_steps)

    for _ in range(max(1, epochs)):
        optimizer.zero_grad(set_to_none=True)
        for step_idx, batch in enumerate(dataloader, start=1):
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            batch_sz = int(labels.size(0))

            with torch.amp.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=amp_enabled,
            ):
                logits = model(input_ids=input_ids, attention_mask=attention_mask)
                base_loss = loss_fn(logits, labels)

                if fedprox_mu > 0.0 and global_anchor is not None:
                    prox_term = torch.zeros((), device=device, dtype=base_loss.dtype)
                    for param, anchor in zip(trainable_params, global_anchor):
                        prox_term = prox_term + torch.sum((param - anchor) ** 2)
                    loss = base_loss + 0.5 * fedprox_mu * prox_term
                else:
                    loss = base_loss

                scaled_loss = loss / float(accum)

            scaler.scale(scaled_loss).backward()

            should_step = (step_idx % accum == 0) or (step_idx == len(dataloader))
            if should_step:
                scaler.unscale_(optimizer)
                if dp_noise_multiplier > 0.0 or dp_max_grad_norm > 0.0:
                    _apply_dp_clip_and_noise(
                        trainable_params=trainable_params,
                        max_grad_norm=dp_max_grad_norm,
                        noise_multiplier=dp_noise_multiplier,
                        batch_size=batch_sz,
                    )
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                total_steps += 1

            total_loss += float(base_loss.detach().item()) * batch_sz
            total_examples += batch_sz

    mean_loss = total_loss / float(max(1, total_examples))
    return TrainOutput(loss=mean_loss, num_examples=total_examples, steps=total_steps)


@torch.no_grad()
def evaluate_model(
    model: EsmLoraDevelopabilityModel,
    dataloader: DataLoader[dict[str, Any]],
    device: torch.device,
    use_amp_fp16: bool = True,
) -> EvalOutput:
    """Evaluate model on a dataloader, returning loss, targets, and probabilities/predictions."""
    model.to(device)
    model.eval()

    loss_fn = _build_loss_fn(model.task_type)
    amp_enabled = bool(use_amp_fp16 and device.type == "cuda")

    total_loss = 0.0
    total_examples = 0
    all_targets: list[np.ndarray] = []
    all_preds: list[np.ndarray] = []

    for batch in dataloader:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)
        batch_sz = int(labels.size(0))

        with torch.amp.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=amp_enabled,
        ):
            logits = model(input_ids=input_ids, attention_mask=attention_mask)
            loss = loss_fn(logits, labels)

        total_loss += float(loss.detach().item()) * batch_sz
        total_examples += batch_sz

        preds = torch.sigmoid(logits) if model.task_type == "classification" else logits
        all_targets.append(labels.detach().cpu().float().numpy())
        all_preds.append(preds.detach().cpu().float().numpy())

    y_true = np.concatenate(all_targets, axis=0) if all_targets else np.array([], dtype=np.float32)
    y_pred = np.concatenate(all_preds, axis=0) if all_preds else np.array([], dtype=np.float32)
    mean_loss = total_loss / float(max(1, total_examples))
    return EvalOutput(
        loss=mean_loss,
        num_examples=total_examples,
        y_true=y_true,
        y_pred=y_pred,
    )
