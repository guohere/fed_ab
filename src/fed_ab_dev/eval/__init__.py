"""Evaluation metrics (AUROC, AUPRC, Spearman, ECE), diagnostics, and plotting."""

from fed_ab_dev.eval.diagnostics import (
    MembershipInferenceReport,
    TemperatureScalingResult,
    apply_temperature_scaling,
    fit_temperature_scaling,
    run_membership_inference_audit,
)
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
    "MembershipInferenceReport",
    "TemperatureScalingResult",
    "apply_temperature_scaling",
    "compute_classification_metrics",
    "compute_regression_metrics",
    "compute_task_metrics",
    "expected_calibration_error",
    "fit_temperature_scaling",
    "generate_all_plots",
    "load_metrics_json",
    "plot_dp_tradeoff",
    "plot_federated_convergence",
    "plot_method_comparison",
    "plot_reliability_diagram",
    "run_membership_inference_audit",
    "upsert_experiment_metrics",
]
