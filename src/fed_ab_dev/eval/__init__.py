"""Evaluation metrics (AUROC, AUPRC, Spearman, ECE) and publication-ready plotting."""

from fed_ab_dev.eval.metrics import (
    compute_classification_metrics,
    compute_regression_metrics,
    compute_task_metrics,
    expected_calibration_error,
    generate_all_plots,
    load_metrics_json,
    plot_dp_tradeoff,
    plot_federated_convergence,
    plot_method_comparison,
    plot_reliability_diagram,
    upsert_experiment_metrics,
)

__all__ = [
    "compute_classification_metrics",
    "compute_regression_metrics",
    "compute_task_metrics",
    "expected_calibration_error",
    "generate_all_plots",
    "load_metrics_json",
    "plot_dp_tradeoff",
    "plot_federated_convergence",
    "plot_method_comparison",
    "plot_reliability_diagram",
    "upsert_experiment_metrics",
]
