"""Typed configuration dataclasses, YAML loader, and deterministic seeding."""

from __future__ import annotations

import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import yaml

TaskType = Literal["classification", "regression"]


@dataclass
class DataConfig:
    """Dataset, sequence clustering, and non-IID partitioning settings."""

    dataset_name: str = "SAbDab_Chen"
    tap_label_name: str = "PSH"
    cache_dir: str = "data_cache"
    seq_identity_threshold: float = 0.75
    test_fraction: float = 0.20
    num_silos: int = 4
    dirichlet_alpha: float = 0.5
    max_length: int = 320
    use_synthetic: bool = False
    synthetic_num_samples: int = 120


@dataclass
class ModelConfig:
    """ESM-2 backbone and PEFT LoRA adapter settings."""

    model_name: str = "facebook/esm2_t30_150M_UR50D"
    task_type: TaskType = "classification"
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.1
    target_modules: list[str] = field(default_factory=lambda: ["query", "key", "value"])
    head_dropout: float = 0.1
    use_tiny_dummy_backbone: bool = False


@dataclass
class TrainingConfig:
    """Local optimization and precision settings."""

    num_rounds: int = 15
    local_epochs: int = 2
    batch_size: int = 16
    eval_batch_size: int = 32
    learning_rate: float = 5e-4
    weight_decay: float = 0.01
    grad_accum_steps: int = 1
    use_amp_fp16: bool = True
    num_workers: int = 0


@dataclass
class FederatedConfig:
    """Flower aggregation, FedProx, and differential privacy settings."""

    fraction_fit: float = 1.0
    min_fit_clients: int = 4
    min_available_clients: int = 4
    fedprox_mu: float = 0.0
    dp_noise_multiplier: float = 0.0
    dp_max_grad_norm: float = 1.0


@dataclass
class OutputConfig:
    """Metrics logging and adapter checkpointing paths."""

    results_dir: str = "results"
    metrics_file: str = "results/metrics.json"
    checkpoint_dir: str = "checkpoints"
    save_every_round: bool = True


@dataclass
class ExperimentConfig:
    """Top-level configuration container for all benchmark runs."""

    seed: int = 42
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    federated: FederatedConfig = field(default_factory=FederatedConfig)
    output: OutputConfig = field(default_factory=OutputConfig)


def _merge_dataclass(cls: type[Any], raw: dict[str, Any] | None) -> Any:
    if not raw:
        return cls()
    valid_keys = set(cls.__dataclass_fields__.keys())
    unknown = set(raw.keys()) - valid_keys
    if unknown:
        raise ValueError(f"Unknown configuration keys for {cls.__name__}: {sorted(unknown)}")
    return cls(**raw)


def load_config(config_path: str | Path) -> ExperimentConfig:
    """Load an ExperimentConfig from a YAML file with validation."""
    path = Path(config_path)
    if not path.exists():
        # Also check relative to repository root (e.g., when Flower/Ray workers change CWD)
        repo_candidate = Path(__file__).resolve().parents[2] / config_path
        if repo_candidate.exists():
            path = repo_candidate
        else:
            raise FileNotFoundError(f"Configuration file not found: {path}")

    with path.open("r", encoding="utf-8") as handle:
        raw: dict[str, Any] = yaml.safe_load(handle) or {}

    return ExperimentConfig(
        seed=int(raw.get("seed", 42)),
        data=_merge_dataclass(DataConfig, raw.get("data")),
        model=_merge_dataclass(ModelConfig, raw.get("model")),
        training=_merge_dataclass(TrainingConfig, raw.get("training")),
        federated=_merge_dataclass(FederatedConfig, raw.get("federated")),
        output=_merge_dataclass(OutputConfig, raw.get("output")),
    )


def load_config_or_default(config_path: str | Path) -> ExperimentConfig:
    """Load YAML config if reachable from CWD or repo root, else return defaults."""
    try:
        return load_config(config_path)
    except FileNotFoundError:
        return ExperimentConfig()


def apply_run_config_overrides(
    cfg: ExperimentConfig,
    run_config: dict[str, Any],
) -> ExperimentConfig:
    """Apply Flower run_config overrides onto a loaded ExperimentConfig."""
    if "num-server-rounds" in run_config:
        cfg.training.num_rounds = int(run_config["num-server-rounds"])
    if "fraction-fit" in run_config:
        cfg.federated.fraction_fit = float(run_config["fraction-fit"])
    if "local-epochs" in run_config:
        cfg.training.local_epochs = int(run_config["local-epochs"])
    if "batch-size" in run_config:
        cfg.training.batch_size = int(run_config["batch-size"])
    if "learning-rate" in run_config:
        cfg.training.learning_rate = float(run_config["learning-rate"])
    if "fedprox-mu" in run_config:
        cfg.federated.fedprox_mu = float(run_config["fedprox-mu"])
    if "dp-noise-multiplier" in run_config:
        cfg.federated.dp_noise_multiplier = float(run_config["dp-noise-multiplier"])
    if "dp-max-grad-norm" in run_config:
        cfg.federated.dp_max_grad_norm = float(run_config["dp-max-grad-norm"])
    if "model-name" in run_config and str(run_config["model-name"]).strip():
        cfg.model.model_name = str(run_config["model-name"])
    if "checkpoint-dir" in run_config and str(run_config["checkpoint-dir"]).strip():
        cfg.output.checkpoint_dir = str(run_config["checkpoint-dir"])
    if "output-dir" in run_config and str(run_config["output-dir"]).strip():
        out_dir = str(run_config["output-dir"])
        cfg.output.results_dir = out_dir
        cfg.output.metrics_file = str(Path(out_dir) / "metrics.json")
    if "smoke-test" in run_config and bool(run_config["smoke-test"]):
        cfg.data.use_synthetic = True
        cfg.data.synthetic_num_samples = 64
        cfg.model.use_tiny_dummy_backbone = True
        cfg.training.num_rounds = min(cfg.training.num_rounds, 2)
        cfg.training.local_epochs = 1
        cfg.training.batch_size = 8
    return cfg


def seed_everything(seed: int) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
