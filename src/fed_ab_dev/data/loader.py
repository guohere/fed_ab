"""Dataset loaders for PyTDC antibody developability benchmarks and synthetic smoke tests."""

from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from fed_ab_dev.config import DataConfig, TaskType

STANDARD_AA = "ACDEFGHIKLMNPQRSTVWY"
TAP_DEFAULT_LABELS: tuple[str, ...] = ("CDR_Length", "PSH", "PPC", "PNC", "SFvCSP")
_AA_CLEAN_RE = re.compile(r"[^A-Z]")


def _clean_sequence(seq: str) -> str:
    return _AA_CLEAN_RE.sub("", seq.strip().upper())


def parse_vh_vl(raw_entry: Any) -> tuple[str, str]:
    """Parse a PyTDC Antibody/Drug field into a cleaned (VH, VL) tuple."""
    parts: list[str] = []

    if isinstance(raw_entry, (list, tuple, np.ndarray)):
        parts = [str(item) for item in raw_entry]
    elif isinstance(raw_entry, str):
        text = raw_entry.strip()
        if text.startswith("[") or text.startswith("("):
            try:
                evaluated = ast.literal_eval(text)
                if isinstance(evaluated, (list, tuple)):
                    parts = [str(item) for item in evaluated]
            except (SyntaxError, ValueError):
                # Handles numpy-formatted array strings without commas, e.g. "['EVQL...' 'DIQM...']"
                quoted = re.findall(r"['\"]([A-Za-z\-\s]+)['\"]", text)
                if len(quoted) >= 2:
                    parts = quoted
        if not parts:
            for sep in ("</s>", "<eos>", "|", "\n", ";", ","):
                if sep in text:
                    parts = [chunk for chunk in text.split(sep) if chunk.strip()]
                    break
        if not parts and " " in text:
            ws_tokens = [tok for tok in text.replace("[", " ").replace("]", " ").split() if tok.strip()]
            if len(ws_tokens) >= 2:
                parts = ws_tokens
        if not parts and text:
            parts = [text]
    else:
        raise ValueError(f"Unsupported antibody entry type: {type(raw_entry)!r}")

    cleaned = [_clean_sequence(p) for p in parts if _clean_sequence(p)]
    if len(cleaned) >= 2:
        return cleaned[0], cleaned[1]
    if len(cleaned) == 1:
        return cleaned[0], ""
    raise ValueError(f"Could not extract valid VH/VL sequences from entry: {raw_entry!r}")


def format_antibody_pair(vh_seq: str, vl_seq: str, sep_token: str = "</s>") -> str:
    """Format heavy and light chain sequences as '<VH_SEQ></s><VL_SEQ>'."""
    vh = _clean_sequence(vh_seq)
    vl = _clean_sequence(vl_seq)
    if vl:
        return f"{vh}{sep_token}{vl}"
    return vh


def _normalize_tdc_dataframe(df: pd.DataFrame, task_type: TaskType) -> pd.DataFrame:
    id_col = "Antibody_ID" if "Antibody_ID" in df.columns else "Drug_ID"
    seq_col = "Antibody" if "Antibody" in df.columns else "Drug"
    if seq_col not in df.columns or "Y" not in df.columns:
        raise KeyError(
            f"Expected sequence column ('Antibody'/'Drug') and 'Y' in TDC DataFrame; "
            f"found columns: {list(df.columns)}"
        )

    records: list[dict[str, Any]] = []
    for idx, row in df.iterrows():
        raw_seq = row[seq_col]
        raw_y = row["Y"]
        if pd.isna(raw_y):
            continue
        try:
            vh_seq, vl_seq = parse_vh_vl(raw_seq)
        except ValueError:
            continue
        if not vh_seq or not vl_seq:
            continue

        ab_id = str(row[id_col]) if id_col in df.columns else f"ab_{idx}"
        label: int | float = int(round(float(raw_y))) if task_type == "classification" else float(raw_y)
        records.append(
            {
                "antibody_id": ab_id,
                "vh_seq": vh_seq,
                "vl_seq": vl_seq,
                "label": label,
            }
        )

    normalized = pd.DataFrame(records)
    if normalized.empty:
        sample_val = repr(df[seq_col].iloc[0])[:120] if len(df) > 0 else "EMPTY_DF"
        raise RuntimeError(
            "No valid VH/VL antibody records remained after normalization. "
            f"Columns={list(df.columns)}, sample[{seq_col}]={sample_val}"
        )
    return normalized.reset_index(drop=True)


def load_sabdab_chen(cache_dir: str | Path = "data_cache") -> pd.DataFrame:
    """Download and normalize SAbDab_Chen (2,409 antibodies, binary developability)."""
    from tdc.single_pred import Develop  # Lazy import so offline/unit environments work cleanly.

    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    dataset = Develop(name="SAbDab_Chen", path=str(cache_path))
    raw_df: pd.DataFrame = dataset.get_data()
    return _normalize_tdc_dataframe(raw_df, task_type="classification")


def load_tap(
    label_name: str = "PSH",
    cache_dir: str | Path = "data_cache",
) -> pd.DataFrame:
    """Download and normalize TAP (242 antibodies, regression developability metrics)."""
    from tdc.single_pred import Develop

    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    dataset = Develop(name="TAP", label_name=label_name, path=str(cache_path))
    raw_df: pd.DataFrame = dataset.get_data()
    return _normalize_tdc_dataframe(raw_df, task_type="regression")


def load_all_tap_tasks(cache_dir: str | Path = "data_cache") -> dict[str, pd.DataFrame]:
    """Load all five TAP regression developability benchmarks."""
    try:
        from tdc.utils import retrieve_label_name_list

        label_names: Sequence[str] = retrieve_label_name_list("TAP")
    except Exception:
        label_names = TAP_DEFAULT_LABELS

    return {label: load_tap(label_name=label, cache_dir=cache_dir) for label in label_names}


def generate_synthetic_antibodies(
    num_samples: int = 120,
    seed: int = 42,
    task_type: TaskType = "classification",
    num_families: int = 16,
    vh_length: int = 40,
    vl_length: int = 35,
) -> pd.DataFrame:
    """Generate deterministic synthetic antibody families for fast unit/smoke tests.

    Families are mutually distant (< 40% pairwise heavy-chain identity) while members
    within a family share 80-95% identity, mirroring real homologous antibody lineages
    with family-specific developability propensities.
    """
    rng = np.random.default_rng(seed)
    aa_arr = np.array(list(STANDARD_AA))

    family_vh_templates: list[np.ndarray] = [
        rng.choice(aa_arr, size=vh_length) for _ in range(num_families)
    ]
    family_vl_templates: list[np.ndarray] = [
        rng.choice(aa_arr, size=vl_length) for _ in range(num_families)
    ]
    # Strongly separated developability propensities across germline families
    family_pos_prob = np.linspace(0.10, 0.90, num_families)
    family_reg_mean = np.linspace(-2.0, 2.0, num_families)

    records: list[dict[str, Any]] = []
    for i in range(num_samples):
        fam_idx = i % num_families
        vh = family_vh_templates[fam_idx].copy()
        vl = family_vl_templates[fam_idx].copy()

        # Mutate 5-15% of positions inside a family -> intra-family identity ~0.85-0.95
        n_mut_vh = max(1, int(rng.integers(2, max(3, int(0.15 * vh_length)))))
        mut_pos_vh = rng.choice(vh_length, size=n_mut_vh, replace=False)
        vh[mut_pos_vh] = rng.choice(aa_arr, size=n_mut_vh)

        n_mut_vl = max(1, int(rng.integers(2, max(3, int(0.15 * vl_length)))))
        mut_pos_vl = rng.choice(vl_length, size=n_mut_vl, replace=False)
        vl[mut_pos_vl] = rng.choice(aa_arr, size=n_mut_vl)

        if task_type == "classification":
            label: int | float = int(rng.random() < family_pos_prob[fam_idx])
        else:
            label = float(family_reg_mean[fam_idx] + rng.normal(0.0, 0.35))

        records.append(
            {
                "antibody_id": f"SYN_AB_{i:04d}",
                "vh_seq": "".join(vh.tolist()),
                "vl_seq": "".join(vl.tolist()),
                "label": label,
                "synthetic_family": fam_idx,
            }
        )

    return pd.DataFrame(records)


def load_dataset(
    cfg: DataConfig,
    seed: int = 42,
    task_type: TaskType = "classification",
) -> pd.DataFrame:
    """Load either the configured PyTDC dataset or deterministic synthetic antibodies."""
    if cfg.use_synthetic:
        return generate_synthetic_antibodies(
            num_samples=cfg.synthetic_num_samples,
            seed=seed,
            task_type=task_type,
        )

    name = cfg.dataset_name.strip().lower()
    if name == "sabdab_chen":
        return load_sabdab_chen(cache_dir=cfg.cache_dir)
    if name == "tap":
        return load_tap(label_name=cfg.tap_label_name, cache_dir=cfg.cache_dir)
    raise ValueError(f"Unsupported dataset_name: {cfg.dataset_name!r}. Use 'SAbDab_Chen' or 'TAP'.")


class AntibodyDataset(Dataset[dict[str, Any]]):
    """PyTorch Dataset returning formatted '<VH_SEQ></s><VL_SEQ>' inputs and targets."""

    def __init__(self, df: pd.DataFrame, task_type: TaskType = "classification") -> None:
        self.antibody_ids: list[str] = df["antibody_id"].astype(str).tolist()
        self.vh_seqs: list[str] = df["vh_seq"].astype(str).tolist()
        self.vl_seqs: list[str] = df["vl_seq"].astype(str).tolist()
        self.labels: list[float] = [float(y) for y in df["label"].tolist()]
        self.task_type: TaskType = task_type

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return {
            "antibody_id": self.antibody_ids[index],
            "sequence": format_antibody_pair(self.vh_seqs[index], self.vl_seqs[index]),
            "label": torch.tensor(self.labels[index], dtype=torch.float32),
        }
