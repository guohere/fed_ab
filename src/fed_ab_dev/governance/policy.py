"""Data-custodian governance checks, RDP (epsilon, delta) accounting, and hash-chained audit ledger."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import yaml

_GENESIS_HASH = "0" * 64
_DEFAULT_RDP_ORDERS: tuple[float, ...] = (
    1.25,
    1.5,
    1.75,
    2.0,
    2.5,
    3.0,
    4.0,
    5.0,
    6.0,
    8.0,
    10.0,
    12.0,
    16.0,
    20.0,
    24.0,
    32.0,
    48.0,
    64.0,
    96.0,
    128.0,
)


@dataclass
class GovernancePolicy:
    """Declarative cross-pharma governance and privacy guardrails."""

    min_silo_samples: int = 8
    max_duplicate_fraction: float = 0.05
    max_train_test_identity: float = 0.75
    max_payload_mb: float = 50.0
    target_delta: float = 1e-5
    max_epsilon: float = 10.0
    halt_on_budget_exceeded: bool = False
    ledger_filename: str = "audit_log.jsonl"
    verify_zero_sequence_egress: bool = True


@dataclass
class GovernanceReport:
    """Structured outcome of pre-flight data-custodian policy validation."""

    passed: bool
    violations: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    silo_summaries: dict[str, dict[str, Any]] = field(default_factory=dict)
    payload_bytes: int = 0
    full_backbone_bytes: int = 0
    bandwidth_reduction_pct: float = 0.0


def load_governance_policy(policy_path: str | Path = "configs/governance_policy.yaml") -> GovernancePolicy:
    """Load GovernancePolicy from YAML if present, else return defaults."""
    path = Path(policy_path)
    if not path.exists():
        candidate = Path(__file__).resolve().parents[3] / policy_path
        if candidate.exists():
            path = candidate
        else:
            return GovernancePolicy()

    with path.open("r", encoding="utf-8") as handle:
        raw: dict[str, Any] = yaml.safe_load(handle) or {}

    privacy = raw.get("privacy", {}) or {}
    audit = raw.get("audit", {}) or {}
    return GovernancePolicy(
        min_silo_samples=int(raw.get("min_silo_samples", 8)),
        max_duplicate_fraction=float(raw.get("max_duplicate_fraction", 0.05)),
        max_train_test_identity=float(raw.get("max_train_test_identity", 0.75)),
        max_payload_mb=float(raw.get("max_payload_mb", 50.0)),
        target_delta=float(privacy.get("target_delta", 1e-5)),
        max_epsilon=float(privacy.get("max_epsilon", 10.0)),
        halt_on_budget_exceeded=bool(privacy.get("halt_on_budget_exceeded", False)),
        ledger_filename=str(audit.get("ledger_filename", "audit_log.jsonl")),
        verify_zero_sequence_egress=bool(audit.get("verify_zero_sequence_egress", True)),
    )


def _compute_log_a_int(q: float, sigma: float, alpha: int) -> float:
    """Exact log A_alpha for integer order alpha under Poisson-subsampled Gaussian mechanism."""
    log_terms: list[float] = []
    log_q = math.log(q)
    log_1mq = math.log1p(-q)
    for k in range(alpha + 1):
        log_binom = math.lgamma(alpha + 1) - math.lgamma(k + 1) - math.lgamma(alpha - k + 1)
        term = log_binom + (alpha - k) * log_1mq + k * log_q + (k * (k - 1)) / (2.0 * sigma * sigma)
        log_terms.append(term)
    max_term = max(log_terms)
    return max_term + math.log(sum(math.exp(t - max_term) for t in log_terms))


def _rdp_subsampled_gaussian(q: float, sigma: float, alpha: float) -> float:
    """Compute per-step Rényi DP of Poisson-subsampled Gaussian mechanism (Mironov 2019).

    Uses exact binomial expansion for integer orders and a conservative upper bound
    interpolated across adjacent integer orders for fractional orders.
    """
    if sigma <= 0.0 or q <= 0.0:
        return 0.0
    if q >= 1.0:
        return float(alpha / (2.0 * sigma * sigma))

    if float(int(alpha)) == alpha:
        log_a = _compute_log_a_int(q, sigma, int(alpha))
        return max(0.0, log_a / (alpha - 1.0))

    # Conservative upper bound for non-integer alpha via ceiling integer order
    alpha_ceil = math.ceil(alpha)
    log_a = _compute_log_a_int(q, sigma, alpha_ceil)
    return max(0.0, log_a / (alpha_ceil - 1.0))


class RDPAccountant:
    """Cumulative Rényi Differential Privacy accountant converting to (epsilon, delta)."""

    def __init__(
        self,
        delta: float = 1e-5,
        max_epsilon: float = 10.0,
        orders: Sequence[float] = _DEFAULT_RDP_ORDERS,
    ) -> None:
        if not 0.0 < delta < 1.0:
            raise ValueError(f"delta must be in (0, 1), got {delta}")
        self.delta = float(delta)
        self.max_epsilon = float(max_epsilon)
        self.orders: tuple[float, ...] = tuple(float(a) for a in orders)
        self.rdp_totals: np.ndarray = np.zeros(len(self.orders), dtype=np.float64)
        self.total_steps: int = 0
        self.dp_enabled: bool = False

    def step(self, noise_multiplier: float, sample_rate: float, num_steps: int = 1) -> None:
        """Accumulate RDP privacy spend for ``num_steps`` clipped-Gaussian SGD steps."""
        if noise_multiplier <= 0.0 or num_steps <= 0 or sample_rate <= 0.0:
            return
        self.dp_enabled = True
        q = min(1.0, max(1e-9, float(sample_rate)))
        per_step = np.array(
            [_rdp_subsampled_gaussian(q, float(noise_multiplier), a) for a in self.orders],
            dtype=np.float64,
        )
        self.rdp_totals += float(num_steps) * per_step
        self.total_steps += int(num_steps)

    def get_epsilon(self) -> tuple[float, float]:
        """Return (best_epsilon, optimal_order). Returns (inf, 0.0) when DP noise is disabled."""
        if not self.dp_enabled:
            return float("inf"), 0.0
        if self.total_steps == 0:
            return 0.0, float(self.orders[0])

        log_inv_delta = math.log(1.0 / self.delta)
        epsilons = self.rdp_totals + log_inv_delta / (np.asarray(self.orders) - 1.0)
        best_idx = int(np.argmin(epsilons))
        return float(max(0.0, epsilons[best_idx])), float(self.orders[best_idx])

    def is_budget_exceeded(self) -> bool:
        """Check whether cumulative epsilon exceeds the configured governance ceiling."""
        if not self.dp_enabled:
            return False
        eps, _ = self.get_epsilon()
        return eps > self.max_epsilon

    def summary(self) -> dict[str, Any]:
        eps, best_alpha = self.get_epsilon()
        return {
            "dp_enabled": self.dp_enabled,
            "total_steps": self.total_steps,
            "delta": self.delta,
            "epsilon": None if math.isinf(eps) else round(eps, 4),
            "optimal_rdp_order": best_alpha if self.dp_enabled else None,
            "max_epsilon": self.max_epsilon,
            "budget_exceeded": self.is_budget_exceeded(),
        }


def compute_ndarrays_sha256(arrays: Sequence[np.ndarray]) -> str:
    """Compute a deterministic SHA-256 checksum over an ordered list of parameter arrays."""
    hasher = hashlib.sha256()
    for arr in arrays:
        contiguous = np.ascontiguousarray(arr, dtype=np.float32)
        hasher.update(str(contiguous.shape).encode("utf-8"))
        hasher.update(contiguous.tobytes())
    return hasher.hexdigest()


def compute_payload_bytes(arrays: Sequence[np.ndarray]) -> int:
    """Return exact float32 wire payload size in bytes for transmitted adapter tensors."""
    return int(sum(np.asarray(arr, dtype=np.float32).nbytes for arr in arrays))


def validate_silo_policy(
    silo_dfs: dict[int, pd.DataFrame],
    split_metadata: dict[str, Any],
    trainable_arrays: Sequence[np.ndarray],
    total_model_params: int,
    policy: GovernancePolicy,
) -> GovernanceReport:
    """Run pre-flight data-custodian governance checks before federated execution."""
    violations: list[str] = []
    warnings: list[str] = []
    silo_summaries: dict[str, dict[str, Any]] = {}

    for silo_id, sdf in sorted(silo_dfs.items()):
        n_rows = int(len(sdf))
        if n_rows < policy.min_silo_samples:
            violations.append(
                f"Silo {silo_id} has {n_rows} samples < min_silo_samples ({policy.min_silo_samples})."
            )

        dup_frac = 0.0
        if n_rows > 0 and {"vh_seq", "vl_seq"}.issubset(sdf.columns):
            n_dups = int(sdf.duplicated(subset=["vh_seq", "vl_seq"]).sum())
            dup_frac = float(n_dups) / float(n_rows)
            if dup_frac > policy.max_duplicate_fraction:
                warnings.append(
                    f"Silo {silo_id} duplicate VH/VL fraction {dup_frac:.3f} exceeds "
                    f"policy threshold {policy.max_duplicate_fraction:.3f}."
                )

        silo_summaries[str(silo_id)] = {
            "num_samples": n_rows,
            "duplicate_fraction": round(dup_frac, 4),
            "meets_min_cohort": n_rows >= policy.min_silo_samples,
        }

    max_id = float(split_metadata.get("max_train_test_identity", 0.0))
    if max_id >= policy.max_train_test_identity:
        violations.append(
            f"Train-test homology leakage {max_id:.4f} >= policy ceiling {policy.max_train_test_identity:.4f}."
        )

    payload_bytes = compute_payload_bytes(trainable_arrays)
    full_backbone_bytes = int(total_model_params) * 4  # FP32 bytes
    reduction_pct = (
        (1.0 - float(payload_bytes) / float(full_backbone_bytes)) * 100.0
        if full_backbone_bytes > 0
        else 0.0
    )
    payload_mb = float(payload_bytes) / (1024.0 * 1024.0)
    if payload_mb > policy.max_payload_mb:
        violations.append(
            f"Transmitted payload {payload_mb:.2f} MB exceeds policy cap {policy.max_payload_mb:.2f} MB."
        )

    return GovernanceReport(
        passed=len(violations) == 0,
        violations=violations,
        warnings=warnings,
        silo_summaries=silo_summaries,
        payload_bytes=payload_bytes,
        full_backbone_bytes=full_backbone_bytes,
        bandwidth_reduction_pct=round(reduction_pct, 3),
    )


def _canonical_entry_hash(entry_without_hash: dict[str, Any]) -> str:
    canonical = json.dumps(entry_without_hash, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


class AuditLedger:
    """Append-only, SHA-256 hash-chained JSONL audit ledger for federated rounds."""

    def __init__(self, ledger_path: str | Path) -> None:
        self.ledger_path = Path(ledger_path)
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        self._last_hash = self._recover_last_hash()

    def _recover_last_hash(self) -> str:
        if not self.ledger_path.exists():
            return _GENESIS_HASH
        lines = [
            ln.strip()
            for ln in self.ledger_path.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        if not lines:
            return _GENESIS_HASH
        last_record: dict[str, Any] = json.loads(lines[-1])
        return str(last_record.get("entry_sha256", _GENESIS_HASH))

    def append_round(
        self,
        experiment_name: str,
        server_round: int,
        trainable_arrays: Sequence[np.ndarray],
        total_model_params: int,
        active_silos: Sequence[int],
        dp_sigma: float,
        privacy_summary: dict[str, Any],
        eval_metrics: dict[str, float],
        raw_sequence_egress: bool = False,
    ) -> dict[str, Any]:
        """Append a cryptographically chained audit entry for one federated round."""
        payload_bytes = compute_payload_bytes(trainable_arrays)
        full_bytes = int(total_model_params) * 4
        reduction_pct = (
            (1.0 - float(payload_bytes) / float(full_bytes)) * 100.0 if full_bytes > 0 else 0.0
        )

        body: dict[str, Any] = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "experiment_name": experiment_name,
            "round": int(server_round),
            "active_silos": [int(s) for s in active_silos],
            "weights_sha256": compute_ndarrays_sha256(trainable_arrays),
            "lora_payload_bytes": payload_bytes,
            "full_backbone_bytes": full_bytes,
            "bandwidth_reduction_pct": round(reduction_pct, 3),
            "dp_sigma": float(dp_sigma),
            "privacy": privacy_summary,
            "eval_metrics": {k: round(float(v), 6) for k, v in eval_metrics.items()},
            "raw_sequence_egress": bool(raw_sequence_egress),
            "prev_entry_sha256": self._last_hash,
        }
        entry_hash = _canonical_entry_hash(body)
        record = {**body, "entry_sha256": entry_hash}

        with self.ledger_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")

        self._last_hash = entry_hash
        return record


def verify_audit_ledger(ledger_path: str | Path) -> tuple[bool, list[str], int]:
    """Verify hash-chain integrity and zero raw-sequence egress across every ledger entry."""
    path = Path(ledger_path)
    if not path.exists():
        return False, [f"Audit ledger not found: {path}"], 0

    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    errors: list[str] = []
    expected_prev = _GENESIS_HASH

    for idx, line in enumerate(lines, start=1):
        try:
            record: dict[str, Any] = json.loads(line)
        except json.JSONDecodeError as exc:
            errors.append(f"Line {idx}: invalid JSON ({exc})")
            continue

        recorded_prev = str(record.get("prev_entry_sha256", ""))
        if recorded_prev != expected_prev:
            errors.append(
                f"Line {idx}: broken hash chain (expected prev={expected_prev[:12]}..., "
                f"got {recorded_prev[:12]}...)"
            )

        recorded_hash = str(record.get("entry_sha256", ""))
        body = {k: v for k, v in record.items() if k != "entry_sha256"}
        recomputed = _canonical_entry_hash(body)
        if recorded_hash != recomputed:
            errors.append(
                f"Line {idx}: entry tampered (recorded={recorded_hash[:12]}..., "
                f"recomputed={recomputed[:12]}...)"
            )

        if bool(record.get("raw_sequence_egress", True)):
            errors.append(f"Line {idx}: policy violation — raw_sequence_egress is True")

        expected_prev = recorded_hash

    return len(errors) == 0, errors, len(lines)
