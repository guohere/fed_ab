"""Run Local-Only (per-silo) and Pooled-Centralized baselines plus optional TAP transfer eval."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from fed_ab_dev.config import ExperimentConfig, load_config, seed_everything
from fed_ab_dev.data.loader import AntibodyDataset, load_all_tap_tasks, load_dataset
from fed_ab_dev.data.splitter import prepare_federated_splits
from fed_ab_dev.eval.metrics import (
    compute_regression_metrics,
    compute_task_metrics,
    generate_all_plots,
    plot_reliability_diagram,
    upsert_experiment_metrics,
)
from fed_ab_dev.models.esm_lora import (
    AntibodyCollator,
    build_model_and_tokenizer,
    count_parameters,
    load_adapter_checkpoint,
    save_adapter_checkpoint,
)
from fed_ab_dev.models.trainer import evaluate_model, resolve_device, train_local_epochs


def _train_and_evaluate_split(
    cfg: ExperimentConfig,
    train_df: Any,
    test_df: Any,
    epochs: int,
    seed: int,
    checkpoint_dir: Path | None = None,
    reliability_plot_path: Path | None = None,
) -> dict[str, Any]:
    seed_everything(seed)
    device = resolve_device(prefer_cuda=True)

    model, tokenizer = build_model_and_tokenizer(cfg.model)
    collator = AntibodyCollator(tokenizer=tokenizer, max_length=cfg.data.max_length)

    train_loader: DataLoader[dict[str, Any]] = DataLoader(
        AntibodyDataset(train_df, task_type=cfg.model.task_type),
        batch_size=cfg.training.batch_size,
        shuffle=True,
        collate_fn=collator,
        num_workers=cfg.training.num_workers,
    )
    test_loader: DataLoader[dict[str, Any]] = DataLoader(
        AntibodyDataset(test_df, task_type=cfg.model.task_type),
        batch_size=cfg.training.eval_batch_size,
        shuffle=False,
        collate_fn=collator,
        num_workers=cfg.training.num_workers,
    )

    param_stats = count_parameters(model)
    epoch_history: list[dict[str, Any]] = []
    best_score = float("-inf")
    best_metrics: dict[str, float] = {}
    best_y_true: np.ndarray | None = None
    best_y_pred: np.ndarray | None = None

    for epoch in range(1, max(1, epochs) + 1):
        train_out = train_local_epochs(
            model=model,
            dataloader=train_loader,
            device=device,
            epochs=1,
            learning_rate=cfg.training.learning_rate,
            weight_decay=cfg.training.weight_decay,
            use_amp_fp16=cfg.training.use_amp_fp16,
            grad_accum_steps=cfg.training.grad_accum_steps,
        )
        eval_out = evaluate_model(
            model=model,
            dataloader=test_loader,
            device=device,
            use_amp_fp16=cfg.training.use_amp_fp16,
        )
        metrics = compute_task_metrics(eval_out.y_true, eval_out.y_pred, cfg.model.task_type)
        epoch_history.append(
            {
                "epoch": epoch,
                "train_loss": float(train_out.loss),
                "test_loss": float(eval_out.loss),
                "metrics": metrics,
            }
        )

        score = (
            float(metrics.get("auroc", 0.0))
            if cfg.model.task_type == "classification"
            else -float(eval_out.loss)
        )
        if score > best_score or epoch == 1:
            best_score = score
            best_metrics = dict(metrics)
            best_y_true = eval_out.y_true.copy()
            best_y_pred = eval_out.y_pred.copy()
            if checkpoint_dir is not None:
                save_adapter_checkpoint(model, checkpoint_dir)

    if (
        reliability_plot_path is not None
        and cfg.model.task_type == "classification"
        and best_y_true is not None
        and best_y_pred is not None
    ):
        plot_reliability_diagram(
            y_true=best_y_true,
            y_prob=best_y_pred,
            save_path=reliability_plot_path,
            title=f"Reliability Diagram ({reliability_plot_path.stem})",
        )

    if device.type == "cuda" and torch.cuda.is_available():
        model.to("cpu")
        torch.cuda.empty_cache()

    return {
        "num_train_samples": int(len(train_df)),
        "num_test_samples": int(len(test_df)),
        "parameter_stats": param_stats,
        "test_metrics": best_metrics,
        "epochs": epoch_history,
    }


def run_baselines(
    cfg: ExperimentConfig,
    epochs: int | None = None,
    run_local: bool = True,
    run_centralized: bool = True,
) -> dict[str, Any]:
    """Run Local-Only (K silos) and Pooled-Centralized baselines on identical cluster splits."""
    seed_everything(cfg.seed)
    total_epochs = (
        epochs
        if epochs is not None
        else max(1, cfg.training.num_rounds * cfg.training.local_epochs)
    )

    df = load_dataset(cfg.data, seed=cfg.seed, task_type=cfg.model.task_type)
    splits = prepare_federated_splits(
        df=df,
        cfg=cfg.data,
        seed=cfg.seed,
        task_type=cfg.model.task_type,
        use_cache=True,
    )

    results_summary: dict[str, Any] = {"split_metadata": splits.metadata}
    results_dir = Path(cfg.output.results_dir)
    ckpt_base = Path(cfg.output.checkpoint_dir)

    if run_local:
        per_silo: dict[str, Any] = {}
        for silo_id, silo_df in sorted(splits.silo_dfs.items()):
            print(f"[Local-Only] Training Silo {silo_id} ({len(silo_df)} samples, {total_epochs} epochs)...")
            silo_res = _train_and_evaluate_split(
                cfg=cfg,
                train_df=silo_df,
                test_df=splits.test_df,
                epochs=total_epochs,
                seed=cfg.seed + silo_id,
                checkpoint_dir=ckpt_base / f"local_silo_{silo_id}" / "best",
            )
            per_silo[str(silo_id)] = silo_res

        metric_keys = list(next(iter(per_silo.values()))["test_metrics"].keys())
        mean_metrics = {
            k: float(np.mean([per_silo[s]["test_metrics"][k] for s in per_silo]))
            for k in metric_keys
        }
        std_metrics = {
            k: float(np.std([per_silo[s]["test_metrics"][k] for s in per_silo]))
            for k in metric_keys
        }
        local_payload: dict[str, Any] = {
            "experiment_name": "local_only",
            "method": "local_only",
            "epochs": total_epochs,
            "split_metadata": splits.metadata,
            "per_silo": per_silo,
            "mean_test_metrics": mean_metrics,
            "std_test_metrics": std_metrics,
            "full_config": asdict(cfg),
        }
        upsert_experiment_metrics(cfg.output.metrics_file, "local_only", local_payload)
        results_summary["local_only"] = local_payload
        print(f"[Local-Only] Mean test metrics: {mean_metrics}")

    if run_centralized:
        print(
            f"[Centralized] Training Pooled model ({len(splits.train_df)} samples, {total_epochs} epochs)..."
        )
        cent_res = _train_and_evaluate_split(
            cfg=cfg,
            train_df=splits.train_df,
            test_df=splits.test_df,
            epochs=total_epochs,
            seed=cfg.seed,
            checkpoint_dir=ckpt_base / "centralized" / "best",
            reliability_plot_path=results_dir / "reliability_centralized.png",
        )
        cent_payload: dict[str, Any] = {
            "experiment_name": "centralized",
            "method": "centralized",
            "epochs": total_epochs,
            "split_metadata": splits.metadata,
            **cent_res,
            "checkpoint_best_dir": str(ckpt_base / "centralized" / "best"),
            "full_config": asdict(cfg),
        }
        upsert_experiment_metrics(cfg.output.metrics_file, "centralized", cent_payload)
        results_summary["centralized"] = cent_payload
        print(f"[Centralized] Best test metrics: {cent_res['test_metrics']}")

    generate_all_plots(cfg.output.metrics_file, results_dir)
    return results_summary


def evaluate_tap_transfer(
    cfg: ExperimentConfig,
    checkpoint_dir: str | Path,
    experiment_key: str = "tap_transfer",
) -> dict[str, Any]:
    """Evaluate a trained SAbDab_Chen adapter checkpoint zero-shot across all TAP metrics."""
    device = resolve_device(prefer_cuda=True)
    model, tokenizer = build_model_and_tokenizer(cfg.model)
    load_adapter_checkpoint(model, checkpoint_dir)
    collator = AntibodyCollator(tokenizer=tokenizer, max_length=cfg.data.max_length)

    tap_tasks = load_all_tap_tasks(cache_dir=cfg.data.cache_dir)
    task_results: dict[str, dict[str, float]] = {}

    for label_name, tap_df in tap_tasks.items():
        loader: DataLoader[dict[str, Any]] = DataLoader(
            AntibodyDataset(tap_df, task_type="regression"),
            batch_size=cfg.training.eval_batch_size,
            shuffle=False,
            collate_fn=collator,
            num_workers=cfg.training.num_workers,
        )
        # Use raw model logits (regression-style score) to compute rank transfer correlation
        orig_task = model.task_type
        model.task_type = "regression"
        eval_out = evaluate_model(
            model=model,
            dataloader=loader,
            device=device,
            use_amp_fp16=cfg.training.use_amp_fp16,
        )
        model.task_type = orig_task
        reg_metrics = compute_regression_metrics(eval_out.y_true, eval_out.y_pred)
        task_results[label_name] = {
            "spearman": float(reg_metrics["spearman"]),
            "abs_spearman": float(abs(reg_metrics["spearman"])),
            "pearson": float(reg_metrics["pearson"]),
            "num_samples": float(len(tap_df)),
        }

    payload: dict[str, Any] = {
        "experiment_name": experiment_key,
        "checkpoint_dir": str(checkpoint_dir),
        "tap_tasks": task_results,
    }
    upsert_experiment_metrics(cfg.output.metrics_file, experiment_key, payload)
    print(f"[TAP Transfer] {experiment_key}: {task_results}")
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Local-Only and Pooled-Centralized baselines on identical cluster splits."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/experiment.yaml",
        help="Path to experiment YAML configuration.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override total training epochs (defaults to num_rounds * local_epochs).",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default=None,
        help="Optional HuggingFace ESM-2 model name override.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Optional batch size override (e.g., 8 for ESM-2 650M).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Optional results output directory override (e.g., Google Drive path).",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default=None,
        help="Optional checkpoint directory override (e.g., Google Drive path).",
    )
    parser.add_argument(
        "--skip-local",
        action="store_true",
        help="Skip Local-Only per-silo baseline.",
    )
    parser.add_argument(
        "--skip-centralized",
        action="store_true",
        help="Skip Pooled-Centralized baseline.",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run fast synthetic CPU smoke baseline with tiny dummy ESM backbone.",
    )
    parser.add_argument(
        "--eval-tap-checkpoint",
        type=str,
        default=None,
        help="If set, evaluate this saved adapter checkpoint across all TAP tasks.",
    )
    parser.add_argument(
        "--tap-experiment-key",
        type=str,
        default="tap_transfer",
        help="Key under results/metrics.json for TAP transfer evaluation.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    if args.model_name:
        cfg.model.model_name = args.model_name
    if args.batch_size is not None:
        cfg.training.batch_size = args.batch_size
    if args.output_dir:
        cfg.output.results_dir = args.output_dir
        cfg.output.metrics_file = str(Path(args.output_dir) / "metrics.json")
    if args.checkpoint_dir:
        cfg.output.checkpoint_dir = args.checkpoint_dir
    if args.smoke_test:
        cfg.data.use_synthetic = True
        cfg.data.synthetic_num_samples = 64
        cfg.model.use_tiny_dummy_backbone = True
        cfg.training.batch_size = 8
        cfg.training.num_rounds = 2
        cfg.training.local_epochs = 1

    if args.eval_tap_checkpoint:
        evaluate_tap_transfer(
            cfg=cfg,
            checkpoint_dir=args.eval_tap_checkpoint,
            experiment_key=args.tap_experiment_key,
        )
        return

    run_baselines(
        cfg=cfg,
        epochs=args.epochs,
        run_local=not args.skip_local,
        run_centralized=not args.skip_centralized,
    )


if __name__ == "__main__":
    main()
