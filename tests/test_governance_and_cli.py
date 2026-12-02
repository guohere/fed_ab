"""Unit tests for pharma governance, RDP accounting, audit ledger, diagnostics, and CLI."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader

from fed_ab_dev.cli import (
    classify_developability_tier,
    compute_nearest_reference_identity,
    parse_candidates_file,
)
from fed_ab_dev.data.loader import AntibodyDataset, generate_synthetic_antibodies
from fed_ab_dev.eval.diagnostics import (
    apply_temperature_scaling,
    fit_temperature_scaling,
    run_membership_inference_audit,
)
from fed_ab_dev.governance.policy import (
    AuditLedger,
    GovernancePolicy,
    RDPAccountant,
    compute_ndarrays_sha256,
    validate_silo_policy,
    verify_audit_ledger,
)


def test_rdp_accountant_monotonicity_and_budget_cap() -> None:
    """Verify higher noise reduces epsilon, more steps increase epsilon, and budget cap trips."""
    acc_low_noise = RDPAccountant(delta=1e-5, max_epsilon=5.0)
    acc_high_noise = RDPAccountant(delta=1e-5, max_epsilon=5.0)

    acc_low_noise.step(noise_multiplier=0.5, sample_rate=0.05, num_steps=20)
    acc_high_noise.step(noise_multiplier=1.5, sample_rate=0.05, num_steps=20)

    eps_low, _ = acc_low_noise.get_epsilon()
    eps_high, _ = acc_high_noise.get_epsilon()
    assert np.isfinite(eps_low) and np.isfinite(eps_high)
    assert eps_high < eps_low, f"Expected higher sigma to give lower epsilon: {eps_high} vs {eps_low}"

    # Additional steps must monotonically increase epsilon
    acc_high_noise.step(noise_multiplier=1.5, sample_rate=0.05, num_steps=40)
    eps_more_steps, _ = acc_high_noise.get_epsilon()
    assert eps_more_steps > eps_high

    # Tight budget ceiling triggers budget_exceeded
    strict_acc = RDPAccountant(delta=1e-5, max_epsilon=0.5)
    strict_acc.step(noise_multiplier=0.5, sample_rate=0.1, num_steps=50)
    assert strict_acc.is_budget_exceeded()


def test_pre_flight_governance_policy_gate() -> None:
    """Verify policy gate passes valid silos and rejects undersized silos or oversized payloads."""
    df = generate_synthetic_antibodies(num_samples=48, seed=42, num_families=8)
    silos_ok = {k: df.iloc[k * 12 : (k + 1) * 12].reset_index(drop=True) for k in range(4)}
    small_arrays = [np.zeros((16, 64), dtype=np.float32)]
    policy = GovernancePolicy(
        min_silo_samples=8,
        max_train_test_identity=0.75,
        max_payload_mb=50.0,
    )

    ok_report = validate_silo_policy(
        silo_dfs=silos_ok,
        split_metadata={"max_train_test_identity": 0.62},
        trainable_arrays=small_arrays,
        total_model_params=150_000_000,
        policy=policy,
    )
    assert ok_report.passed
    assert ok_report.bandwidth_reduction_pct > 99.0

    # Undersized silo + leakage violation must be rejected
    silos_bad = {0: df.iloc[:3].reset_index(drop=True), 1: df.iloc[3:20].reset_index(drop=True)}
    bad_report = validate_silo_policy(
        silo_dfs=silos_bad,
        split_metadata={"max_train_test_identity": 0.82},
        trainable_arrays=small_arrays,
        total_model_params=150_000_000,
        policy=policy,
    )
    assert not bad_report.passed
    assert len(bad_report.violations) == 2


def test_audit_ledger_hash_chain_and_tamper_detection(tmp_path: Path) -> None:
    """Verify SHA-256 hash-chained audit ledger passes intact and catches any tampering."""
    ledger_file = tmp_path / "audit_log.jsonl"
    ledger = AuditLedger(ledger_file)

    w0 = [np.ones((4, 4), dtype=np.float32)]
    w1 = [np.full((4, 4), 2.0, dtype=np.float32)]
    assert compute_ndarrays_sha256(w0) != compute_ndarrays_sha256(w1)

    ledger.append_round(
        experiment_name="fedprox_dp",
        server_round=0,
        trainable_arrays=w0,
        total_model_params=10_000,
        active_silos=[],
        dp_sigma=0.5,
        privacy_summary={"epsilon": 0.0, "delta": 1e-5},
        eval_metrics={"auroc": 0.55, "ece": 0.12},
    )
    ledger.append_round(
        experiment_name="fedprox_dp",
        server_round=1,
        trainable_arrays=w1,
        total_model_params=10_000,
        active_silos=[0, 1, 2],
        dp_sigma=0.5,
        privacy_summary={"epsilon": 1.25, "delta": 1e-5},
        eval_metrics={"auroc": 0.78, "ece": 0.06},
    )

    valid, errors, count = verify_audit_ledger(ledger_file)
    assert valid, f"Expected valid ledger, got errors: {errors}"
    assert count == 2

    # Tamper with round 0 AUROC and verify tamper detection catches it
    lines = ledger_file.read_text(encoding="utf-8").splitlines()
    tampered = json.loads(lines[0])
    tampered["eval_metrics"]["auroc"] = 0.99
    lines[0] = json.dumps(tampered, sort_keys=True)
    ledger_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    valid_after, errors_after, _ = verify_audit_ledger(ledger_file)
    assert not valid_after
    assert any("tampered" in err for err in errors_after)


def test_temperature_scaling_reduces_overconfident_ece() -> None:
    """Verify post-hoc temperature scaling calibrates overconfident logits and lowers ECE."""
    rng = np.random.default_rng(42)
    true_logits = rng.normal(0.0, 1.2, size=500)
    true_probs = 1.0 / (1.0 + np.exp(-true_logits))
    y_true = (rng.random(500) < true_probs).astype(np.float64)

    # Artificially overconfident logits (4x scaled)
    overconfident_logits = true_logits * 4.0
    res = fit_temperature_scaling(overconfident_logits, y_true)
    assert res.temperature > 1.5
    assert res.nll_after < res.nll_before
    assert res.ece_after < res.ece_before
    assert np.all((apply_temperature_scaling(overconfident_logits, res.temperature) >= 0.0))


def test_fasta_and_csv_candidate_parsing_and_ood(tmp_path: Path) -> None:
    """Verify FASTA (delimited & paired) and CSV parsing plus OOD nearest-neighbor scoring."""
    fasta_path = tmp_path / "candidates.fasta"
    fasta_path.write_text(
        ">AB_DELIM\nEVQLVESGGGLVQPGG|DIQMTQSPSSLSASVG\n"
        ">AB_PAIR_VH\nQVQLVQSGAEVKKPGA\n"
        ">AB_PAIR_VL\nEIVLTQSPGTLSLSPG\n",
        encoding="utf-8",
    )
    parsed = parse_candidates_file(fasta_path)
    assert len(parsed) == 2
    assert set(parsed["antibody_id"]) == {"AB_DELIM", "AB_PAIR"}

    csv_path = tmp_path / "candidates.csv"
    parsed.to_csv(csv_path, index=False)
    parsed_csv = parse_candidates_file(csv_path)
    assert len(parsed_csv) == 2

    nn_ids = compute_nearest_reference_identity(
        candidate_vhs=["EVQLVESGGGLVQPGG", "WWWWWWWWWWWWWWWW"],
        reference_vhs=["EVQLVESGGGLVQPGG"],
    )
    assert nn_ids[0] == pytest.approx(1.0)
    assert nn_ids[1] < 0.2
    assert classify_developability_tier(0.85) == "LOW_RISK"
    assert classify_developability_tier(0.55) == "MODERATE_RISK"
    assert classify_developability_tier(0.20) == "HIGH_RISK"


def test_mia_and_cli_predict_end_to_end(tmp_path: Path) -> None:
    """End-to-end CPU check of MIA audit and predict_candidates using a saved dummy LoRA adapter."""
    pytest.importorskip("peft")
    from fed_ab_dev.cli import predict_candidates
    from fed_ab_dev.config import ModelConfig, seed_everything
    from fed_ab_dev.models.esm_lora import (
        AntibodyCollator,
        build_model_and_tokenizer,
        save_adapter_checkpoint,
    )

    seed_everything(99)
    model_cfg = ModelConfig(use_tiny_dummy_backbone=True)
    model, tokenizer = build_model_and_tokenizer(model_cfg)
    ckpt_dir = tmp_path / "adapter_ckpt"
    save_adapter_checkpoint(model, ckpt_dir)

    df = generate_synthetic_antibodies(num_samples=32, seed=99, num_families=8)
    collator = AntibodyCollator(tokenizer, max_length=128)
    mem_loader: DataLoader[dict[str, object]] = DataLoader(
        AntibodyDataset(df.iloc[:16]), batch_size=8, collate_fn=collator
    )
    non_loader: DataLoader[dict[str, object]] = DataLoader(
        AntibodyDataset(df.iloc[16:]), batch_size=8, collate_fn=collator
    )

    mia = run_membership_inference_audit(
        model=model,
        member_loader=mem_loader,
        non_member_loader=non_loader,
        device=torch.device("cpu"),
        use_amp_fp16=False,
    )
    assert 0.0 <= mia.mia_auroc <= 1.0
    assert np.isfinite(mia.loss_gap)

    triage = predict_candidates(
        candidates_df=df.iloc[:4][["antibody_id", "vh_seq", "vl_seq"]],
        adapter_dir=ckpt_dir,
        reference_vhs=df.iloc[16:]["vh_seq"].tolist(),
        ood_threshold=0.50,
        use_tiny_dummy_backbone=True,
    )
    assert len(triage) == 4
    assert {"developability_prob", "triage_tier", "max_ref_vh_identity", "ood_flag"}.issubset(
        triage.columns
    )
