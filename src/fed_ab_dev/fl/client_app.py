"""Flower ClientApp for silo-local LoRA fine-tuning with FedAvg, FedProx, and DP."""

from __future__ import annotations

import json
import os
from typing import Any

import torch
from flwr.client import Client, ClientApp, NumPyClient
from flwr.common import Context, NDArrays, Scalar
from torch.utils.data import DataLoader

from fed_ab_dev.config import (
    ExperimentConfig,
    apply_run_config_overrides,
    load_config_or_default,
    seed_everything,
)
from fed_ab_dev.data.loader import AntibodyDataset, load_dataset
from fed_ab_dev.data.splitter import prepare_federated_splits
from fed_ab_dev.eval.metrics import compute_task_metrics
from fed_ab_dev.models.esm_lora import (
    AntibodyCollator,
    EsmLoraDevelopabilityModel,
    build_model_and_tokenizer,
    count_parameters,
    get_trainable_ndarrays,
    set_trainable_ndarrays,
)
from fed_ab_dev.models.trainer import evaluate_model, resolve_device, train_local_epochs


class AntibodyFlowerClient(NumPyClient):
    """Flower NumPyClient transmitting ONLY trainable LoRA + head weights."""

    def __init__(
        self,
        silo_id: int,
        model: EsmLoraDevelopabilityModel,
        train_loader: DataLoader[dict[str, Any]],
        eval_loader: DataLoader[dict[str, Any]],
        cfg: ExperimentConfig,
        device: torch.device,
    ) -> None:
        self.silo_id = silo_id
        self.model = model
        self.train_loader = train_loader
        self.eval_loader = eval_loader
        self.cfg = cfg
        self.device = device
        self.param_stats = count_parameters(model)

    def _release_cuda(self) -> None:
        if self.device.type == "cuda" and torch.cuda.is_available():
            self.model.to("cpu")
            torch.cuda.empty_cache()

    def get_parameters(self, config: dict[str, Scalar]) -> NDArrays:
        del config
        return get_trainable_ndarrays(self.model)

    def fit(
        self,
        parameters: NDArrays,
        config: dict[str, Scalar],
    ) -> tuple[NDArrays, int, dict[str, Scalar]]:
        set_trainable_ndarrays(self.model, parameters)

        local_epochs = int(config.get("local_epochs", self.cfg.training.local_epochs))
        learning_rate = float(config.get("learning_rate", self.cfg.training.learning_rate))
        fedprox_mu = float(config.get("fedprox_mu", self.cfg.federated.fedprox_mu))
        dp_sigma = float(
            config.get("dp_noise_multiplier", self.cfg.federated.dp_noise_multiplier)
        )
        dp_clip = float(config.get("dp_max_grad_norm", self.cfg.federated.dp_max_grad_norm))

        train_out = train_local_epochs(
            model=self.model,
            dataloader=self.train_loader,
            device=self.device,
            epochs=local_epochs,
            learning_rate=learning_rate,
            weight_decay=self.cfg.training.weight_decay,
            use_amp_fp16=self.cfg.training.use_amp_fp16,
            fedprox_mu=fedprox_mu,
            dp_noise_multiplier=dp_sigma,
            dp_max_grad_norm=dp_clip,
            grad_accum_steps=self.cfg.training.grad_accum_steps,
        )
        updated = get_trainable_ndarrays(self.model)
        self._release_cuda()

        metrics: dict[str, Scalar] = {
            "silo_id": int(self.silo_id),
            "train_loss": float(train_out.loss),
            "train_steps": int(train_out.steps),
            "trainable_params": int(self.param_stats["trainable_params"]),
        }
        return updated, int(train_out.num_examples), metrics

    def evaluate(
        self,
        parameters: NDArrays,
        config: dict[str, Scalar],
    ) -> tuple[float, int, dict[str, Scalar]]:
        del config
        set_trainable_ndarrays(self.model, parameters)

        eval_out = evaluate_model(
            model=self.model,
            dataloader=self.eval_loader,
            device=self.device,
            use_amp_fp16=self.cfg.training.use_amp_fp16,
        )
        task_metrics = compute_task_metrics(
            y_true=eval_out.y_true,
            y_pred=eval_out.y_pred,
            task_type=self.cfg.model.task_type,
        )
        self._release_cuda()

        scalar_metrics: dict[str, Scalar] = {k: float(v) for k, v in task_metrics.items()}
        scalar_metrics["silo_id"] = int(self.silo_id)
        return float(eval_out.loss), int(eval_out.num_examples), scalar_metrics


def _resolve_run_config(context: Context) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    env_raw = os.environ.get("FED_AB_RUN_CONFIG_JSON", "").strip()
    if env_raw:
        merged.update(json.loads(env_raw))
    merged.update(dict(context.run_config))
    return merged


def client_fn(context: Context) -> Client:
    """Flower ClientApp factory constructing a silo-specific AntibodyFlowerClient."""
    run_cfg = _resolve_run_config(context)
    config_path = str(run_cfg.get("config-path", "configs/experiment.yaml"))
    cfg = load_config_or_default(config_path)
    cfg = apply_run_config_overrides(cfg, run_cfg)

    partition_id = int(context.node_config.get("partition-id", 0))
    silo_id = partition_id % cfg.data.num_silos
    seed_everything(cfg.seed + silo_id)

    df = load_dataset(cfg.data, seed=cfg.seed, task_type=cfg.model.task_type)
    splits = prepare_federated_splits(
        df=df,
        cfg=cfg.data,
        seed=cfg.seed,
        task_type=cfg.model.task_type,
        use_cache=True,
    )
    silo_df = splits.silo_dfs[silo_id]

    model, tokenizer = build_model_and_tokenizer(cfg.model)
    collator = AntibodyCollator(tokenizer=tokenizer, max_length=cfg.data.max_length)

    train_dataset = AntibodyDataset(silo_df, task_type=cfg.model.task_type)
    train_loader: DataLoader[dict[str, Any]] = DataLoader(
        train_dataset,
        batch_size=cfg.training.batch_size,
        shuffle=True,
        collate_fn=collator,
        num_workers=cfg.training.num_workers,
    )
    eval_loader: DataLoader[dict[str, Any]] = DataLoader(
        train_dataset,
        batch_size=cfg.training.eval_batch_size,
        shuffle=False,
        collate_fn=collator,
        num_workers=cfg.training.num_workers,
    )

    device = resolve_device(prefer_cuda=True)
    return AntibodyFlowerClient(
        silo_id=silo_id,
        model=model,
        train_loader=train_loader,
        eval_loader=eval_loader,
        cfg=cfg,
        device=device,
    ).to_client()


app = ClientApp(client_fn=client_fn)
