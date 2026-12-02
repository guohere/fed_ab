"""Production CLI for antibody developability triage, audit verification, and MIA checks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from fed_ab_dev.config import load_config_or_default, seed_everything
from fed_ab_dev.data.loader import AntibodyDataset, load_dataset, parse_vh_vl
from fed_ab_dev.data.splitter import pairwise_sequence_identity, prepare_federated_splits
from fed_ab_dev.eval.diagnostics import (
    apply_temperature_scaling,
    run_membership_inference_audit,
)
from fed_ab_dev.eval.metrics import upsert_experiment_metrics
from fed_ab_dev.governance.policy import verify_audit_ledger
from fed_ab_dev.models.esm_lora import (
    AntibodyCollator,
    build_model_and_tokenizer,
    load_adapter_checkpoint,
)
from fed_ab_dev.models.trainer import resolve_device


def parse_candidates_file(input_path: str | Path) -> pd.DataFrame:
    """Parse candidate antibodies from CSV or FASTA into [antibody_id, vh_seq, vl_seq].

    FASTA formats supported:
    1. Single record with delimited VH and VL: ``>AB_01`` followed by ``VH_SEQ|VL_SEQ`` or ``VH_SEQ</s>VL_SEQ``
    2. Paired records: ``>AB_01_VH`` and ``>AB_01_VL`` (or ``_H`` / ``_L``)
    """
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".csv":
        df = pd.read_csv(path)
        if not {"vh_seq", "vl_seq"}.issubset(df.columns):
            raise KeyError("CSV input must contain 'vh_seq' and 'vl_seq' columns.")
        if "antibody_id" not in df.columns:
            df["antibody_id"] = [f"CAND_{i:04d}" for i in range(len(df))]
        return df[["antibody_id", "vh_seq", "vl_seq"]].copy()

    # FASTA parser
    raw_entries: list[tuple[str, str]] = []
    current_id: str | None = None
    seq_chunks: list[str] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if current_id is not None:
                raw_entries.append((current_id, "".join(seq_chunks)))
            current_id = line[1:].strip().split()[0]
            seq_chunks = []
        else:
            seq_chunks.append(line)
    if current_id is not None:
        raw_entries.append((current_id, "".join(seq_chunks)))

    paired_vh: dict[str, str] = {}
    paired_vl: dict[str, str] = {}
    records: list[dict[str, str]] = []

    for header, seq in raw_entries:
        if any(sep in seq for sep in ("|", "</s>", "<eos>", ";", ",")):
            vh, vl = parse_vh_vl(seq)
            records.append({"antibody_id": header, "vh_seq": vh, "vl_seq": vl})
        elif header.upper().endswith("_VH"):
            paired_vh[header[:-3]] = parse_vh_vl(seq)[0]
        elif header.upper().endswith("_VL"):
            paired_vl[header[:-3]] = parse_vh_vl(seq)[0]
        elif header.upper().endswith("_H"):
            paired_vh[header[:-2]] = parse_vh_vl(seq)[0]
        elif header.upper().endswith("_L"):
            paired_vl[header[:-2]] = parse_vh_vl(seq)[0]
        else:
            vh, vl = parse_vh_vl(seq)
            records.append({"antibody_id": header, "vh_seq": vh, "vl_seq": vl})

    for base_id in sorted(set(paired_vh.keys()) | set(paired_vl.keys())):
        records.append(
            {
                "antibody_id": base_id,
                "vh_seq": paired_vh.get(base_id, ""),
                "vl_seq": paired_vl.get(base_id, ""),
            }
        )

    if not records:
        raise ValueError(f"No antibody entries parsed from {path}")
    return pd.DataFrame(records)


def classify_developability_tier(prob: float) -> str:
    """Map calibrated developability probability to a wet-lab triage risk tier."""
    if prob >= 0.70:
        return "LOW_RISK"
    if prob >= 0.40:
        return "MODERATE_RISK"
    return "HIGH_RISK"


def compute_nearest_reference_identity(
    candidate_vhs: Sequence[str],
    reference_vhs: Sequence[str],
) -> list[float]:
    """Compute max heavy-chain sequence identity of each candidate against reference antibodies."""
    ref_list = [str(s) for s in reference_vhs if str(s).strip()]
    if not ref_list:
        return [float("nan")] * len(candidate_vhs)

    max_ids: list[float] = []
    for cand in candidate_vhs:
        best = max(pairwise_sequence_identity(str(cand), ref) for ref in ref_list)
        max_ids.append(float(best))
    return max_ids


@torch.no_grad()
def predict_candidates(
    candidates_df: pd.DataFrame,
    adapter_dir: str | Path,
    config_path: str | Path = "configs/experiment.yaml",
    reference_vhs: Sequence[str] | None = None,
    ood_threshold: float = 0.50,
    temperature: float = 1.0,
    use_tiny_dummy_backbone: bool = False,
) -> pd.DataFrame:
    """Score candidate VH/VL pairs using a saved LoRA adapter checkpoint + OOD novelty check."""
    cfg = load_config_or_default(config_path)
    if use_tiny_dummy_backbone:
        cfg.model.use_tiny_dummy_backbone = True

    device = resolve_device(prefer_cuda=True)
    model, tokenizer = build_model_and_tokenizer(cfg.model)
    load_adapter_checkpoint(model, adapter_dir)
    model.to(device)
    model.eval()

    work_df = candidates_df.copy().reset_index(drop=True)
    work_df["label"] = 0.0
    collator = AntibodyCollator(tokenizer=tokenizer, max_length=cfg.data.max_length)
    loader: DataLoader[dict[str, Any]] = DataLoader(
        AntibodyDataset(work_df, task_type="classification"),
        batch_size=cfg.training.eval_batch_size,
        shuffle=False,
        collate_fn=collator,
    )

    amp_enabled = bool(cfg.training.use_amp_fp16 and device.type == "cuda")
    raw_logits: list[np.ndarray] = []
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        with torch.amp.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=amp_enabled,
        ):
            logits = model(input_ids=input_ids, attention_mask=attention_mask)
        raw_logits.append(logits.detach().cpu().float().numpy())

    logits_all = np.concatenate(raw_logits, axis=0) if raw_logits else np.array([], dtype=np.float32)
    probs = apply_temperature_scaling(logits_all, temperature=temperature)

    out_df = candidates_df[["antibody_id", "vh_seq", "vl_seq"]].copy().reset_index(drop=True)
    out_df["developability_prob"] = np.round(probs, 4)
    out_df["triage_tier"] = [classify_developability_tier(float(p)) for p in probs]

    if reference_vhs:
        nn_ids = compute_nearest_reference_identity(out_df["vh_seq"].tolist(), reference_vhs)
        out_df["max_ref_vh_identity"] = [round(v, 4) for v in nn_ids]
        out_df["ood_flag"] = [
            "OOD_NOVEL" if v < ood_threshold else "IN_DOMAIN" for v in nn_ids
        ]
    else:
        out_df["max_ref_vh_identity"] = np.nan
        out_df["ood_flag"] = "UNCHECKED"

    return out_df.sort_values(by="developability_prob", ascending=False).reset_index(drop=True)


def _cmd_predict(args: argparse.Namespace) -> None:
    cand_df = parse_candidates_file(args.input)
    ref_vhs: list[str] | None = None
    if args.reference_csv:
        ref_df = pd.read_csv(args.reference_csv)
        if "vh_seq" in ref_df.columns:
            ref_vhs = ref_df["vh_seq"].astype(str).tolist()

    triage_df = predict_candidates(
        candidates_df=cand_df,
        adapter_dir=args.adapter,
        config_path=args.config,
        reference_vhs=ref_vhs,
        ood_threshold=args.ood_threshold,
        temperature=args.temperature,
        use_tiny_dummy_backbone=args.smoke_backbone,
    )
    print(triage_df.to_string(index=False))
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        triage_df.to_csv(out_path, index=False)
        print(f"\nSaved ranked triage table to {out_path}")


def _cmd_audit(args: argparse.Namespace) -> None:
    ok, errors, n_entries = verify_audit_ledger(args.ledger)
    status = "PASSED" if ok else "FAILED"
    print(f"Audit Ledger Verification: {status} ({n_entries} entries checked)")
    if errors:
        for err in errors:
            print(f"  - ERROR: {err}")
        raise SystemExit(1)

    lines = [
        json.loads(ln)
        for ln in Path(args.ledger).read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    if lines:
        last = lines[-1]
        lora_mb = float(last["lora_payload_bytes"]) / (1024.0 * 1024.0)
        full_mb = float(last["full_backbone_bytes"]) / (1024.0 * 1024.0)
        print(f"  Latest experiment : {last['experiment_name']} (round {last['round']})")
        print(
            f"  Wire payload      : {lora_mb:.2f} MB vs {full_mb:.2f} MB full backbone "
            f"({last['bandwidth_reduction_pct']:.2f}% reduction)"
        )
        print(f"  Privacy summary   : {last['privacy']}")
        print(f"  Zero raw seq leak : {not last['raw_sequence_egress']}")


def _cmd_mia(args: argparse.Namespace) -> None:
    cfg = load_config_or_default(args.config)
    if args.smoke_backbone:
        cfg.data.use_synthetic = True
        cfg.data.synthetic_num_samples = 64
        cfg.model.use_tiny_dummy_backbone = True
    seed_everything(cfg.seed)

    df = load_dataset(cfg.data, seed=cfg.seed, task_type="classification")
    splits = prepare_federated_splits(df, cfg.data, seed=cfg.seed, task_type="classification")

    device = resolve_device(prefer_cuda=True)
    model, tokenizer = build_model_and_tokenizer(cfg.model)
    load_adapter_checkpoint(model, args.adapter)
    collator = AntibodyCollator(tokenizer=tokenizer, max_length=cfg.data.max_length)

    member_loader: DataLoader[dict[str, Any]] = DataLoader(
        AntibodyDataset(splits.train_df, task_type="classification"),
        batch_size=cfg.training.eval_batch_size,
        shuffle=False,
        collate_fn=collator,
    )
    non_member_loader: DataLoader[dict[str, Any]] = DataLoader(
        AntibodyDataset(splits.test_df, task_type="classification"),
        batch_size=cfg.training.eval_batch_size,
        shuffle=False,
        collate_fn=collator,
    )
    report = run_membership_inference_audit(
        model=model,
        member_loader=member_loader,
        non_member_loader=non_member_loader,
        device=device,
        use_amp_fp16=cfg.training.use_amp_fp16,
    )
    payload = {
        "adapter_dir": str(args.adapter),
        "mia_auroc": round(report.mia_auroc, 4),
        "member_mean_loss": round(report.member_mean_loss, 4),
        "non_member_mean_loss": round(report.non_member_mean_loss, 4),
        "loss_gap": round(report.loss_gap, 4),
        "num_members": report.num_members,
        "num_non_members": report.num_non_members,
    }
    print(json.dumps(payload, indent=2))
    if args.metrics_file:
        upsert_experiment_metrics(args.metrics_file, args.experiment_key, payload)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fedab",
        description="FedAb CLI: Antibody developability screening, audit verification, and MIA diagnostics.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_pred = sub.add_parser("predict", help="Score candidate VH/VL antibodies from FASTA or CSV.")
    p_pred.add_argument("--input", required=True, help="Path to candidate .fasta or .csv file.")
    p_pred.add_argument("--adapter", required=True, help="Directory with adapter_model.safetensors.")
    p_pred.add_argument("--config", default="configs/experiment.yaml", help="Experiment YAML path.")
    p_pred.add_argument("--reference-csv", default=None, help="Optional training CSV for OOD check.")
    p_pred.add_argument("--ood-threshold", type=float, default=0.50, help="OOD VH identity threshold.")
    p_pred.add_argument("--temperature", type=float, default=1.0, help="Calibration temperature T.")
    p_pred.add_argument("--output", default=None, help="Optional CSV path to write ranked results.")
    p_pred.add_argument("--smoke-backbone", action="store_true", help="Use tiny dummy ESM backbone.")
    p_pred.set_defaults(func=_cmd_predict)

    p_audit = sub.add_parser("audit", help="Verify SHA-256 hash chain of results/audit_log.jsonl.")
    p_audit.add_argument("--ledger", default="results/audit_log.jsonl", help="Path to audit JSONL.")
    p_audit.set_defaults(func=_cmd_audit)

    p_mia = sub.add_parser("mia", help="Run loss-based Membership Inference Audit on an adapter.")
    p_mia.add_argument("--adapter", required=True, help="Directory with adapter_model.safetensors.")
    p_mia.add_argument("--config", default="configs/experiment.yaml", help="Experiment YAML path.")
    p_mia.add_argument("--metrics-file", default=None, help="Optional metrics.json path to upsert.")
    p_mia.add_argument("--experiment-key", default="mia_audit", help="Key in metrics.json.")
    p_mia.add_argument("--smoke-backbone", action="store_true", help="Use tiny dummy ESM backbone.")
    p_mia.set_defaults(func=_cmd_mia)

    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
