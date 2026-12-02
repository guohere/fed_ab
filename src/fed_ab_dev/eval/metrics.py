"""Metrics computation (AUROC, AUPRC, Spearman, ECE), JSON logging, and comparison plots."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import average_precision_score, mean_absolute_error, mean_squared_error, roc_auc_score

from fed_ab_dev.config import TaskType


def expected_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error (ECE) over uniformly spaced probability bins."""
    y_t = np.asarray(y_true, dtype=np.float64).ravel()
    y_p = np.clip(np.asarray(y_prob, dtype=np.float64).ravel(), 0.0, 1.0)
    if len(y_t) == 0:
        return 0.0

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(y_t))
    for i in range(n_bins):
        low, high = bin_edges[i], bin_edges[i + 1]
        if i == n_bins - 1:
            mask = (y_p >= low) & (y_p <= high)
        else:
            mask = (y_p >= low) & (y_p < high)
        count = int(np.sum(mask))
        if count == 0:
            continue
        avg_conf = float(np.mean(y_p[mask]))
        avg_acc = float(np.mean(y_t[mask]))
        ece += (float(count) / n) * abs(avg_acc - avg_conf)
    return float(ece)


def _safe_spearman(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) < 2:
        return 0.0
    if np.std(y_true) == 0.0 or np.std(y_pred) == 0.0:
        return 0.0
    res = spearmanr(y_true, y_pred)
    val = float(res.statistic)
    return 0.0 if np.isnan(val) else val


def _safe_pearson(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) < 2:
        return 0.0
    if np.std(y_true) == 0.0 or np.std(y_pred) == 0.0:
        return 0.0
    res = pearsonr(y_true, y_pred)
    val = float(res.statistic)
    return 0.0 if np.isnan(val) else val


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> dict[str, float]:
    """Compute AUROC, AUPRC, Spearman rank correlation, ECE, and accuracy."""
    y_t = np.asarray(y_true, dtype=np.float64).ravel()
    y_p = np.clip(np.asarray(y_prob, dtype=np.float64).ravel(), 0.0, 1.0)
    unique_classes = np.unique(y_t)

    if len(unique_classes) >= 2:
        auroc = float(roc_auc_score(y_t, y_p))
        auprc = float(average_precision_score(y_t, y_p))
    else:
        auroc = 0.5
        auprc = float(np.mean(y_t)) if len(y_t) > 0 else 0.0

    spearman = _safe_spearman(y_t, y_p)
    ece = expected_calibration_error(y_t, y_p, n_bins=n_bins)
    accuracy = float(np.mean((y_p >= 0.5).astype(np.float64) == y_t)) if len(y_t) > 0 else 0.0
    return {
        "auroc": auroc,
        "auprc": auprc,
        "spearman": spearman,
        "ece": ece,
        "accuracy": accuracy,
    }


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    """Compute MSE, RMSE, MAE, Spearman rank correlation, and Pearson r."""
    y_t = np.asarray(y_true, dtype=np.float64).ravel()
    y_p = np.asarray(y_pred, dtype=np.float64).ravel()
    if len(y_t) == 0:
        return {"mse": 0.0, "rmse": 0.0, "mae": 0.0, "spearman": 0.0, "pearson": 0.0}

    mse = float(mean_squared_error(y_t, y_p))
    return {
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "mae": float(mean_absolute_error(y_t, y_p)),
        "spearman": _safe_spearman(y_t, y_p),
        "pearson": _safe_pearson(y_t, y_p),
    }


def compute_task_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    task_type: TaskType = "classification",
) -> dict[str, float]:
    """Dispatch metric computation based on task_type."""
    if task_type == "classification":
        return compute_classification_metrics(y_true, y_pred)
    return compute_regression_metrics(y_true, y_pred)


def load_metrics_json(metrics_path: str | Path) -> dict[str, Any]:
    """Load existing results/metrics.json or return an empty template."""
    path = Path(metrics_path)
    if not path.exists():
        return {"updated_at": "", "experiments": {}}
    with path.open("r", encoding="utf-8") as handle:
        data: dict[str, Any] = json.load(handle)
    data.setdefault("experiments", {})
    return data


def upsert_experiment_metrics(
    metrics_path: str | Path,
    experiment_key: str,
    payload: dict[str, Any],
) -> Path:
    """Atomically upsert an experiment entry into results/metrics.json."""
    path = Path(metrics_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = load_metrics_json(path)
    data["updated_at"] = datetime.now(timezone.utc).isoformat()
    data["experiments"][experiment_key] = payload

    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)
    os.replace(tmp_path, path)
    return path


def _configure_pub_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.titlesize": 12,
            "axes.labelsize": 11,
            "legend.fontsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 150,
        }
    )


def plot_federated_convergence(
    metrics_data: dict[str, Any],
    save_path: str | Path,
    metric_name: str = "auroc",
) -> Path | None:
    """Plot per-round global test metric for federated runs with baseline reference lines."""
    experiments: dict[str, Any] = metrics_data.get("experiments", {})
    fed_runs = {
        name: entry
        for name, entry in experiments.items()
        if isinstance(entry, dict) and entry.get("rounds")
    }
    if not fed_runs:
        return None

    _configure_pub_style()
    fig, ax = plt.subplots(figsize=(7.5, 4.6))

    for name, entry in fed_runs.items():
        rounds = entry["rounds"]
        xs = [int(r["round"]) for r in rounds if metric_name in r.get("metrics", {})]
        ys = [float(r["metrics"][metric_name]) for r in rounds if metric_name in r.get("metrics", {})]
        if xs:
            ax.plot(xs, ys, marker="o", linewidth=2.0, markersize=5, label=name)

    cent = experiments.get("centralized", {})
    if isinstance(cent, dict) and metric_name in cent.get("test_metrics", {}):
        ax.axhline(
            float(cent["test_metrics"][metric_name]),
            linestyle="--",
            color="#2b2d42",
            linewidth=1.6,
            label="Centralized (Upper Bound)",
        )

    local = experiments.get("local_only", {})
    if isinstance(local, dict) and metric_name in local.get("mean_test_metrics", {}):
        ax.axhline(
            float(local["mean_test_metrics"][metric_name]),
            linestyle=":",
            color="#d90429",
            linewidth=1.8,
            label="Local-Only (Mean Silo)",
        )

    ax.set_xlabel("Federated Round")
    ax.set_ylabel(metric_name.upper())
    ax.set_title(f"Federated Convergence on Held-Out Cluster Test Set ({metric_name.upper()})")
    ax.grid(alpha=0.25, linestyle="--")
    ax.legend(frameon=False, loc="best")
    fig.tight_layout()

    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_method_comparison(
    metrics_data: dict[str, Any],
    save_path: str | Path,
) -> Path | None:
    """Generate a side-by-side comparison bar chart across Local-Only, FL, and Centralized."""
    experiments: dict[str, Any] = metrics_data.get("experiments", {})
    rows: list[tuple[str, dict[str, float]]] = []

    if "local_only" in experiments and "mean_test_metrics" in experiments["local_only"]:
        rows.append(("Local-Only\n(Mean)", experiments["local_only"]["mean_test_metrics"]))

    for name, entry in experiments.items():
        if name in ("local_only", "centralized") or not isinstance(entry, dict):
            continue
        best = entry.get("best_metrics") or entry.get("test_metrics")
        if isinstance(best, dict) and "auroc" in best:
            rows.append((name, best))

    if "centralized" in experiments and "test_metrics" in experiments["centralized"]:
        rows.append(("Centralized", experiments["centralized"]["test_metrics"]))

    if not rows:
        return None

    _configure_pub_style()
    labels = [r[0] for r in rows]
    aurocs = [float(r[1].get("auroc", 0.0)) for r in rows]
    auprcs = [float(r[1].get("auprc", 0.0)) for r in rows]
    eces = [float(r[1].get("ece", 0.0)) for r in rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.4))
    x = np.arange(len(labels))
    width = 0.36

    ax1.bar(x - width / 2, aurocs, width, label="AUROC", color="#1d3557")
    ax1.bar(x + width / 2, auprcs, width, label="AUPRC", color="#457b9d")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=18, ha="right")
    ax1.set_ylim(0.0, 1.05)
    ax1.set_ylabel("Score (Higher is Better)")
    ax1.set_title("Discrimination Performance")
    ax1.grid(axis="y", alpha=0.25, linestyle="--")
    ax1.legend(frameon=False)

    ax2.bar(x, eces, width=0.45, color="#e63946")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=18, ha="right")
    ax2.set_ylabel("ECE (Lower is Better)")
    ax2.set_title("Calibration Error (ECE)")
    ax2.grid(axis="y", alpha=0.25, linestyle="--")

    fig.tight_layout()
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_dp_tradeoff(
    metrics_data: dict[str, Any],
    save_path: str | Path,
) -> Path | None:
    """Plot AUROC and ECE as a function of DP Gaussian noise multiplier sigma."""
    experiments: dict[str, Any] = metrics_data.get("experiments", {})
    points: list[tuple[float, float, float]] = []
    for entry in experiments.values():
        if not isinstance(entry, dict):
            continue
        cfg = entry.get("config", {})
        best = entry.get("best_metrics") or entry.get("test_metrics")
        if "dp_noise_multiplier" in cfg and isinstance(best, dict) and "auroc" in best:
            points.append(
                (
                    float(cfg["dp_noise_multiplier"]),
                    float(best["auroc"]),
                    float(best.get("ece", 0.0)),
                )
            )

    if len(points) < 2:
        return None

    points.sort(key=lambda item: item[0])
    sigmas = [p[0] for p in points]
    aurocs = [p[1] for p in points]
    eces = [p[2] for p in points]

    _configure_pub_style()
    fig, ax1 = plt.subplots(figsize=(6.8, 4.3))
    ax1.plot(sigmas, aurocs, marker="o", color="#1d3557", linewidth=2.0, label="AUROC")
    ax1.set_xlabel("DP Noise Multiplier (sigma)")
    ax1.set_ylabel("AUROC", color="#1d3557")
    ax1.tick_params(axis="y", labelcolor="#1d3557")
    ax1.grid(alpha=0.25, linestyle="--")

    ax2 = ax1.twinx()
    ax2.plot(sigmas, eces, marker="s", linestyle="--", color="#e63946", linewidth=1.8, label="ECE")
    ax2.set_ylabel("ECE", color="#e63946")
    ax2.tick_params(axis="y", labelcolor="#e63946")

    ax1.set_title("Privacy-Utility Tradeoff Across DP Noise Multipliers")
    fig.tight_layout()
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_reliability_diagram(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    save_path: str | Path,
    title: str = "Calibration Reliability Diagram",
    n_bins: int = 10,
) -> Path:
    """Plot calibration reliability diagram annotated with ECE."""
    y_t = np.asarray(y_true, dtype=np.float64).ravel()
    y_p = np.clip(np.asarray(y_prob, dtype=np.float64).ravel(), 0.0, 1.0)
    ece = expected_calibration_error(y_t, y_p, n_bins=n_bins)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    confs: list[float] = []
    accs: list[float] = []
    for i in range(n_bins):
        mask = (y_p >= bin_edges[i]) & (y_p <= bin_edges[i + 1] if i == n_bins - 1 else y_p < bin_edges[i + 1])
        if np.any(mask):
            confs.append(float(np.mean(y_p[mask])))
            accs.append(float(np.mean(y_t[mask])))

    _configure_pub_style()
    fig, ax = plt.subplots(figsize=(5.2, 4.8))
    ax.plot([0.0, 1.0], [0.0, 1.0], linestyle="--", color="gray", label="Perfect calibration")
    if confs:
        ax.plot(confs, accs, marker="o", linewidth=2.0, color="#1d3557", label=f"Model (ECE={ece:.3f})")
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Empirical Positive Fraction")
    ax.set_title(title)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.grid(alpha=0.25, linestyle="--")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()

    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def generate_all_plots(
    metrics_path: str | Path,
    output_dir: str | Path | None = None,
) -> list[Path]:
    """Generate all available comparison plots from results/metrics.json."""
    m_path = Path(metrics_path)
    out_dir = Path(output_dir) if output_dir is not None else m_path.parent
    data = load_metrics_json(m_path)
    generated: list[Path] = []

    for fn, filename in (
        (plot_federated_convergence, "federated_convergence.png"),
        (plot_method_comparison, "method_comparison.png"),
        (plot_dp_tradeoff, "dp_privacy_utility.png"),
    ):
        result = fn(data, out_dir / filename)
        if result is not None:
            generated.append(result)
    return generated
