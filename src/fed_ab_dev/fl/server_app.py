"""Flower ServerApp aggregating LoRA parameters, evaluating globally, and checkpointing."""

from __future__ import annotations

import json
import os
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
from flwr.common import (
    Context,
    FitRes,
    Metrics,
    Parameters,
    Scalar,
    ndarrays_to_parameters,
    parameters_to_ndarrays,
)
from flwr.server import ServerApp, ServerAppComponents, ServerConfig
from flwr.server.client_proxy import ClientProxy
from flwr.server.strategy import FedAvg
from torch.utils.data import DataLoader

from fed_ab_dev.config import (
    ExperimentConfig,
    apply_run_config_overrides,
    load_config_or_default,
    seed_everything,
)
from fed_ab_dev.data.loader import AntibodyDataset, load_dataset
from fed_ab_dev.data.splitter import prepare_federated_splits
from fed_ab_dev.eval.metrics import compute_task_metrics, upsert_experiment_metrics
from fed_ab_dev.governance.policy import (
    AuditLedger,
    GovernancePolicy,
    RDPAccountant,
    load_governance_policy,
    validate_silo_policy,
)
from fed_ab_dev.models.esm_lora import (
    AntibodyCollator,
    EsmLoraDevelopabilityModel,
    build_model_and_tokenizer,
    count_parameters,
    get_trainable_ndarrays,
    save_adapter_checkpoint,
    set_trainable_ndarrays,
)
from fed_ab_dev.models.trainer import evaluate_model, resolve_device


def weighted_average_metrics(metrics: list[tuple[int, Metrics]]) -> Metrics:
    """Compute sample-weighted average of numeric client metrics."""
    if not metrics:
        return {}
    total_examples = sum(num_examples for num_examples, _ in metrics)
    if total_examples <= 0:
        return {}

    keys = {
        k
        for _, m in metrics
        for k, v in m.items()
        if isinstance(v, (int, float)) and k != "silo_id"
    }
    aggregated: dict[str, Scalar] = {}
    for key in sorted(keys):
        weighted_sum = sum(
            num_examples * float(m[key])
            for num_examples, m in metrics
            if key in m and isinstance(m[key], (int, float))
        )
        aggregated[key] = float(weighted_sum / float(total_examples))
    return aggregated


class FedAbStrategy(FedAvg):
    """FedAvg/FedProx strategy aggregating LoRA adapters with global eval, RDP accounting, and audit ledger."""

    def __init__(
        self,
        cfg: ExperimentConfig,
        experiment_name: str,
        model: EsmLoraDevelopabilityModel,
        test_loader: DataLoader[dict[str, Any]],
        device: torch.device,
        split_metadata: dict[str, Any],
        initial_parameters: Parameters,
        governance_policy: GovernancePolicy | None = None,
        governance_report_dict: dict[str, Any] | None = None,
    ) -> None:
        self.cfg = cfg
        self.experiment_name = experiment_name
        self.model = model
        self.test_loader = test_loader
        self.device = device
        self.split_metadata = split_metadata
        self.param_stats = count_parameters(model)
        self.governance_policy = governance_policy or load_governance_policy()
        self.governance_report_dict = governance_report_dict or {}

        self.accountant = RDPAccountant(
            delta=self.governance_policy.target_delta,
            max_epsilon=self.governance_policy.max_epsilon,
        )
        ledger_path = Path(self.cfg.output.results_dir) / self.governance_policy.ledger_filename
        self.audit_ledger = AuditLedger(ledger_path)

        self.round_history: list[dict[str, Any]] = []
        self.last_active_silos: list[int] = []
        self.best_score: float = float("-inf")
        self.best_round: int = 0
        self.best_metrics: dict[str, float] = {}

        # Respect partial participation (silo dropout) when fraction_fit < 1.0
        target_fit = max(1, int(round(cfg.data.num_silos * cfg.federated.fraction_fit)))
        effective_min_fit = min(cfg.federated.min_fit_clients, cfg.data.num_silos, target_fit)

        super().__init__(
            fraction_fit=cfg.federated.fraction_fit,
            fraction_evaluate=0.0,  # Centralized evaluation on held-out cluster test set
            min_fit_clients=max(1, effective_min_fit),
            min_evaluate_clients=0,
            min_available_clients=min(cfg.federated.min_available_clients, cfg.data.num_silos),
            initial_parameters=initial_parameters,
            on_fit_config_fn=self._build_fit_config,
            fit_metrics_aggregation_fn=weighted_average_metrics,
            evaluate_metrics_aggregation_fn=weighted_average_metrics,
        )

    def _build_fit_config(self, server_round: int) -> dict[str, Scalar]:
        return {
            "server_round": int(server_round),
            "local_epochs": int(self.cfg.training.local_epochs),
            "learning_rate": float(self.cfg.training.learning_rate),
            "fedprox_mu": float(self.cfg.federated.fedprox_mu),
            "dp_noise_multiplier": float(self.cfg.federated.dp_noise_multiplier),
            "dp_max_grad_norm": float(self.cfg.federated.dp_max_grad_norm),
        }

    def aggregate_fit(
        self,
        server_round: int,
        results: list[tuple[ClientProxy, FitRes]],
        failures: list[tuple[ClientProxy, FitRes] | BaseException],
    ) -> tuple[Parameters | None, dict[str, Scalar]]:
        """Aggregate LoRA updates and advance the RDP privacy accountant for this round."""
        active_silos: list[int] = []
        max_steps = 0
        max_sample_rate = 0.0
        for _, fit_res in results:
            m = fit_res.metrics or {}
            if "silo_id" in m:
                active_silos.append(int(m["silo_id"]))
            steps = int(m.get("train_steps", 1))
            max_steps = max(max_steps, steps)
            n_ex = max(1, int(fit_res.num_examples))
            sample_rate = min(1.0, float(self.cfg.training.batch_size) / float(n_ex))
            max_sample_rate = max(max_sample_rate, sample_rate)

        self.last_active_silos = sorted(active_silos)
        if self.cfg.federated.dp_noise_multiplier > 0.0 and max_steps > 0:
            self.accountant.step(
                noise_multiplier=self.cfg.federated.dp_noise_multiplier,
                sample_rate=max_sample_rate,
                num_steps=max_steps,
            )
            if (
                self.governance_policy.halt_on_budget_exceeded
                and self.accountant.is_budget_exceeded()
            ):
                eps, _ = self.accountant.get_epsilon()
                raise RuntimeError(
                    f"Governance privacy budget exceeded at round {server_round}: "
                    f"epsilon={eps:.3f} > max_epsilon={self.governance_policy.max_epsilon:.3f}"
                )

        return super().aggregate_fit(server_round, results, failures)

    def _selection_score(self, loss: float, metrics: dict[str, float]) -> float:
        if self.cfg.model.task_type == "classification":
            return float(metrics.get("auroc", 0.0))
        return -float(loss)

    def evaluate(
        self,
        server_round: int,
        parameters: Parameters,
    ) -> tuple[float, dict[str, Scalar]] | None:
        """Evaluate aggregated global LoRA + head weights on the held-out cluster test set."""
        ndarrays = parameters_to_ndarrays(parameters)
        set_trainable_ndarrays(self.model, ndarrays)

        eval_out = evaluate_model(
            model=self.model,
            dataloader=self.test_loader,
            device=self.device,
            use_amp_fp16=self.cfg.training.use_amp_fp16,
        )
        metrics = compute_task_metrics(
            y_true=eval_out.y_true,
            y_pred=eval_out.y_pred,
            task_type=self.cfg.model.task_type,
        )

        privacy_summary = self.accountant.summary()
        audit_entry = self.audit_ledger.append_round(
            experiment_name=self.experiment_name,
            server_round=server_round,
            trainable_arrays=ndarrays,
            total_model_params=int(self.param_stats["total_params"]),
            active_silos=self.last_active_silos,
            dp_sigma=self.cfg.federated.dp_noise_multiplier,
            privacy_summary=privacy_summary,
            eval_metrics=metrics,
            raw_sequence_egress=False,
        )

        round_record: dict[str, Any] = {
            "round": int(server_round),
            "loss": float(eval_out.loss),
            "metrics": metrics,
            "active_silos": list(self.last_active_silos),
            "privacy": privacy_summary,
            "weights_sha256": audit_entry["weights_sha256"],
            "lora_payload_bytes": audit_entry["lora_payload_bytes"],
            "bandwidth_reduction_pct": audit_entry["bandwidth_reduction_pct"],
        }
        self.round_history.append(round_record)

        ckpt_root = Path(self.cfg.output.checkpoint_dir) / self.experiment_name
        if self.cfg.output.save_every_round and server_round > 0:
            save_adapter_checkpoint(self.model, ckpt_root / f"round_{server_round:02d}")

        score = self._selection_score(eval_out.loss, metrics)
        if score > self.best_score or server_round == 0:
            self.best_score = score
            self.best_round = int(server_round)
            self.best_metrics = dict(metrics)
            save_adapter_checkpoint(self.model, ckpt_root / "best")

        if self.device.type == "cuda" and torch.cuda.is_available():
            self.model.to("cpu")
            torch.cuda.empty_cache()

        payload: dict[str, Any] = {
            "experiment_name": self.experiment_name,
            "method": "fedprox" if self.cfg.federated.fedprox_mu > 0.0 else "fedavg",
            "config": {
                "model_name": self.cfg.model.model_name,
                "task_type": self.cfg.model.task_type,
                "lora_r": self.cfg.model.lora_r,
                "num_rounds": self.cfg.training.num_rounds,
                "local_epochs": self.cfg.training.local_epochs,
                "batch_size": self.cfg.training.batch_size,
                "learning_rate": self.cfg.training.learning_rate,
                "fraction_fit": self.cfg.federated.fraction_fit,
                "fedprox_mu": self.cfg.federated.fedprox_mu,
                "dp_noise_multiplier": self.cfg.federated.dp_noise_multiplier,
                "dp_max_grad_norm": self.cfg.federated.dp_max_grad_norm,
                "dirichlet_alpha": self.cfg.data.dirichlet_alpha,
                "seq_identity_threshold": self.cfg.data.seq_identity_threshold,
            },
            "parameter_stats": self.param_stats,
            "split_metadata": self.split_metadata,
            "governance": self.governance_report_dict,
            "privacy": privacy_summary,
            "audit_ledger_path": str(self.audit_ledger.ledger_path),
            "best_round": self.best_round,
            "best_metrics": self.best_metrics,
            "checkpoint_best_dir": str(ckpt_root / "best"),
            "rounds": self.round_history,
            "full_config": asdict(self.cfg),
        }
        upsert_experiment_metrics(self.cfg.output.metrics_file, self.experiment_name, payload)

        scalar_metrics: dict[str, Scalar] = {k: float(v) for k, v in metrics.items()}
        return float(eval_out.loss), scalar_metrics


def _resolve_run_config(context: Context) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    env_raw = os.environ.get("FED_AB_RUN_CONFIG_JSON", "").strip()
    if env_raw:
        merged.update(json.loads(env_raw))
    merged.update(dict(context.run_config))
    return merged


def server_fn(context: Context) -> ServerAppComponents:
    """Flower ServerApp factory setting up LoRA aggregation and held-out test evaluation."""
    run_cfg = _resolve_run_config(context)
    config_path = str(run_cfg.get("config-path", "configs/experiment.yaml"))
    cfg = load_config_or_default(config_path)
    cfg = apply_run_config_overrides(cfg, run_cfg)
    seed_everything(cfg.seed)

    experiment_name = str(
        run_cfg.get(
            "experiment-name",
            "fedprox" if cfg.federated.fedprox_mu > 0.0 else "fedavg",
        )
    )

    df = load_dataset(cfg.data, seed=cfg.seed, task_type=cfg.model.task_type)
    splits = prepare_federated_splits(
        df=df,
        cfg=cfg.data,
        seed=cfg.seed,
        task_type=cfg.model.task_type,
        use_cache=True,
    )

    model, tokenizer = build_model_and_tokenizer(cfg.model)
    collator = AntibodyCollator(tokenizer=tokenizer, max_length=cfg.data.max_length)
    test_dataset = AntibodyDataset(splits.test_df, task_type=cfg.model.task_type)
    test_loader: DataLoader[dict[str, Any]] = DataLoader(
        test_dataset,
        batch_size=cfg.training.eval_batch_size,
        shuffle=False,
        collate_fn=collator,
        num_workers=cfg.training.num_workers,
    )

    initial_arrays = get_trainable_ndarrays(model)
    initial_parameters = ndarrays_to_parameters(initial_arrays)
    device = resolve_device(prefer_cuda=True)

    policy = load_governance_policy()
    param_stats = count_parameters(model)
    gov_report = validate_silo_policy(
        silo_dfs=splits.silo_dfs,
        split_metadata=splits.metadata,
        trainable_arrays=initial_arrays,
        total_model_params=int(param_stats["total_params"]),
        policy=policy,
    )

    strategy = FedAbStrategy(
        cfg=cfg,
        experiment_name=experiment_name,
        model=model,
        test_loader=test_loader,
        device=device,
        split_metadata=splits.metadata,
        initial_parameters=initial_parameters,
        governance_policy=policy,
        governance_report_dict=asdict(gov_report),
    )
    server_config = ServerConfig(num_rounds=cfg.training.num_rounds)
    return ServerAppComponents(strategy=strategy, config=server_config)


def run_flower_simulation(
    config_path: str | Path = "configs/experiment.yaml",
    run_config: dict[str, Any] | None = None,
    num_supernodes: int = 4,
    num_cpus: int = 2,
    num_gpus: float = 0.0,
) -> None:
    """Programmatic entry point to execute Flower simulation (Colab T4 or CPU tests)."""
    from flwr.simulation import run_simulation

    from fed_ab_dev.fl.client_app import app as client_app_instance

    merged_run_cfg: dict[str, Any] = {"config-path": str(config_path)}
    if run_config:
        merged_run_cfg.update(run_config)

    prev_env = os.environ.get("FED_AB_RUN_CONFIG_JSON")
    os.environ["FED_AB_RUN_CONFIG_JSON"] = json.dumps(merged_run_cfg)
    try:
        run_simulation(
            server_app=app,
            client_app=client_app_instance,
            num_supernodes=num_supernodes,
            backend_config={
                "client_resources": {
                    "num_cpus": num_cpus,
                    "num_gpus": num_gpus,
                }
            },
        )
    finally:
        if prev_env is None:
            os.environ.pop("FED_AB_RUN_CONFIG_JSON", None)
        else:
            os.environ["FED_AB_RUN_CONFIG_JSON"] = prev_env


app = ServerApp(server_fn=server_fn)
