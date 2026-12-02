"""Zero-leakage heavy-chain sequence clustering and non-IID Dirichlet silo partitioning."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from fed_ab_dev.config import DataConfig, TaskType

try:
    from rapidfuzz import process as rf_process
    from rapidfuzz.distance import Levenshtein as rf_levenshtein

    _HAS_RAPIDFUZZ = True
except ImportError:
    _HAS_RAPIDFUZZ = False


@dataclass
class FederatedSplits:
    """Container for leakage-free global train/test split and non-IID pharma silos."""

    train_df: pd.DataFrame
    test_df: pd.DataFrame
    silo_dfs: dict[int, pd.DataFrame]
    metadata: dict[str, Any]


def _levenshtein_distance_py(seq_a: str, seq_b: str) -> int:
    """Exact pure-Python Levenshtein distance fallback when rapidfuzz is unavailable."""
    if seq_a == seq_b:
        return 0
    if len(seq_a) < len(seq_b):
        seq_a, seq_b = seq_b, seq_a
    previous = list(range(len(seq_b) + 1))
    for i, ch_a in enumerate(seq_a, start=1):
        current = [i]
        for j, ch_b in enumerate(seq_b, start=1):
            insert_cost = current[j - 1] + 1
            delete_cost = previous[j] + 1
            sub_cost = previous[j - 1] + (0 if ch_a == ch_b else 1)
            current.append(min(insert_cost, delete_cost, sub_cost))
        previous = current
    return previous[-1]


def pairwise_sequence_identity(seq_a: str, seq_b: str) -> float:
    """Compute normalized Levenshtein sequence identity in [0.0, 1.0]."""
    if _HAS_RAPIDFUZZ:
        return float(rf_levenshtein.normalized_similarity(seq_a, seq_b))
    max_len = max(len(seq_a), len(seq_b))
    if max_len == 0:
        return 1.0
    return 1.0 - (_levenshtein_distance_py(seq_a, seq_b) / float(max_len))


def compute_pairwise_identity_matrix(sequences: Sequence[str]) -> np.ndarray:
    """Compute N x N pairwise normalized sequence identity matrix in [0.0, 1.0].

    Uses rapidfuzz's multithreaded C++ cdist when installed (clusters 2,409 sequences
    in under 10 seconds inside Google Colab with zero binary compilation).
    """
    seq_list = [str(s) for s in sequences]
    n = len(seq_list)
    if n == 0:
        return np.empty((0, 0), dtype=np.float32)
    if n == 1:
        return np.ones((1, 1), dtype=np.float32)

    if _HAS_RAPIDFUZZ:
        mat = rf_process.cdist(
            seq_list,
            seq_list,
            scorer=rf_levenshtein.normalized_similarity,
            workers=-1,
            dtype=np.float32,
        )
        mat = np.asarray(mat, dtype=np.float32)
    else:
        mat = np.eye(n, dtype=np.float32)
        for i in range(n):
            for j in range(i + 1, n):
                sim = pairwise_sequence_identity(seq_list[i], seq_list[j])
                mat[i, j] = sim
                mat[j, i] = sim

    # Enforce exact symmetry and unit diagonal for scipy squareform stability
    mat = 0.5 * (mat + mat.T)
    np.fill_diagonal(mat, 1.0)
    return np.asarray(np.clip(mat, 0.0, 1.0), dtype=np.float32)


def max_cross_split_identity(train_vh: Sequence[str], test_vh: Sequence[str]) -> float:
    """Compute the exact maximum pairwise identity between train and test heavy chains."""
    train_list = [str(s) for s in train_vh]
    test_list = [str(s) for s in test_vh]
    if not train_list or not test_list:
        return 0.0

    if _HAS_RAPIDFUZZ:
        sim_mat = rf_process.cdist(
            train_list,
            test_list,
            scorer=rf_levenshtein.normalized_similarity,
            workers=-1,
            dtype=np.float32,
        )
        return float(np.max(sim_mat))

    max_sim = 0.0
    for s_tr in train_list:
        for s_te in test_list:
            sim = pairwise_sequence_identity(s_tr, s_te)
            if sim > max_sim:
                max_sim = sim
    return max_sim


def cluster_heavy_chains(
    vh_sequences: Sequence[str],
    identity_threshold: float = 0.75,
) -> tuple[np.ndarray, np.ndarray]:
    """Cluster heavy-chain sequences using single-linkage agglomerative clustering.

    Single linkage cut at distance ``t = 1.0 - identity_threshold`` mathematically
    guarantees that every pair of sequences with identity >= ``identity_threshold``
    is grouped into the same cluster, preventing homologous leakage across splits.
    """
    if not 0.0 < identity_threshold < 1.0:
        raise ValueError(f"identity_threshold must be in (0, 1), got {identity_threshold}")

    sim_matrix = compute_pairwise_identity_matrix(vh_sequences)
    n = sim_matrix.shape[0]
    if n == 0:
        return np.array([], dtype=np.int64), sim_matrix
    if n == 1:
        return np.array([1], dtype=np.int64), sim_matrix

    dist_matrix = np.clip(1.0 - sim_matrix.astype(np.float64), 0.0, 1.0)
    np.fill_diagonal(dist_matrix, 0.0)
    condensed = squareform(dist_matrix, checks=False)

    # Slight epsilon safeguard ensures boundary pairs at exact threshold stay merged.
    cutoff = (1.0 - identity_threshold) + 1e-7
    linkage_matrix = linkage(condensed, method="single")
    cluster_ids = fcluster(linkage_matrix, t=cutoff, criterion="distance").astype(np.int64)
    return cluster_ids, sim_matrix


def split_by_sequence_clusters(
    df: pd.DataFrame,
    identity_threshold: float = 0.75,
    test_fraction: float = 0.20,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Create a strict cluster-grouped train/test split with verified zero leakage."""
    if not 0.0 < test_fraction < 1.0:
        raise ValueError(f"test_fraction must be in (0, 1), got {test_fraction}")

    cluster_ids, _ = cluster_heavy_chains(
        df["vh_seq"].tolist(),
        identity_threshold=identity_threshold,
    )
    work_df = df.copy().reset_index(drop=True)
    work_df["cluster_id"] = cluster_ids

    unique_clusters = np.unique(cluster_ids)
    if len(unique_clusters) < 2:
        raise ValueError(
            "Dataset collapsed into < 2 sequence clusters at "
            f"identity_threshold={identity_threshold}. Cannot form leak-free train/test split."
        )

    rng = np.random.default_rng(seed)
    shuffled_clusters = unique_clusters.copy()
    rng.shuffle(shuffled_clusters)

    cluster_sizes: dict[int, int] = {
        int(cid): int(np.sum(cluster_ids == cid)) for cid in shuffled_clusters
    }
    target_test_size = max(1, int(round(len(work_df) * test_fraction)))

    test_clusters: list[int] = []
    running_test = 0
    for cid in shuffled_clusters:
        cid_int = int(cid)
        c_size = cluster_sizes[cid_int]
        # Ensure train set is never emptied
        if running_test == 0 and c_size < len(work_df):
            test_clusters.append(cid_int)
            running_test += c_size
            continue
        if running_test >= target_test_size:
            break
        if running_test + c_size <= int(round(target_test_size * 1.15)) and (
            running_test + c_size < len(work_df)
        ):
            test_clusters.append(cid_int)
            running_test += c_size

    test_cluster_set = set(test_clusters)
    is_test = work_df["cluster_id"].isin(test_cluster_set)
    train_df = work_df.loc[~is_test].reset_index(drop=True)
    test_df = work_df.loc[is_test].reset_index(drop=True)

    observed_max_id = max_cross_split_identity(
        train_df["vh_seq"].tolist(),
        test_df["vh_seq"].tolist(),
    )
    if observed_max_id >= identity_threshold:
        raise RuntimeError(
            f"Sequence leakage detected: max train-test heavy-chain identity "
            f"{observed_max_id:.4f} >= threshold {identity_threshold:.4f}"
        )

    meta: dict[str, Any] = {
        "num_total": int(len(work_df)),
        "num_train": int(len(train_df)),
        "num_test": int(len(test_df)),
        "num_clusters_total": int(len(unique_clusters)),
        "num_clusters_train": int(train_df["cluster_id"].nunique()),
        "num_clusters_test": int(test_df["cluster_id"].nunique()),
        "identity_threshold": float(identity_threshold),
        "max_train_test_identity": float(observed_max_id),
    }
    return train_df, test_df, meta


def _decompose_oversized_clusters(
    train_df: pd.DataFrame,
    num_silos: int,
) -> np.ndarray:
    """Break single-linkage chained mega-clusters into coherent UPGMA germline sub-clusters.

    Single-linkage clustering guarantees zero train/test homology leakage (<0.75), but on
    real human antibody datasets (e.g., SAbDab_Chen) conserved framework regions can chain
    most training antibodies into one mega-cluster. Decomposing ONLY oversized training
    components via average-linkage (UPGMA) preserves sequence-motif coherence inside each
    silo while preventing degenerate 1- or 2-sample silos.
    """
    n_train = len(train_df)
    max_atomic_size = max(16, int(n_train / float(2 * num_silos)))
    orig_clusters = train_df["cluster_id"].to_numpy(dtype=np.int64)
    sub_ids = np.zeros(n_train, dtype=np.int64)
    next_id = 1

    for cid in np.unique(orig_clusters):
        idxs = np.where(orig_clusters == cid)[0]
        if len(idxs) <= max_atomic_size or len(idxs) < 4:
            sub_ids[idxs] = next_id
            next_id += 1
            continue

        # Average-linkage (UPGMA) avoids single-linkage chaining inside the training component
        sub_seqs = [str(train_df["vh_seq"].iloc[i]) for i in idxs]
        sim_mat = compute_pairwise_identity_matrix(sub_seqs)
        dist_mat = np.clip(1.0 - sim_mat.astype(np.float64), 0.0, 1.0)
        np.fill_diagonal(dist_mat, 0.0)
        condensed = squareform(dist_mat, checks=False)
        z_avg = linkage(condensed, method="average")

        target_k = max(2 * num_silos, int(np.ceil(len(idxs) / 40.0)))
        target_k = min(target_k, len(idxs))
        local_labels = fcluster(z_avg, t=target_k, criterion="maxclust").astype(np.int64)
        for local_cid in np.unique(local_labels):
            member_idxs = idxs[local_labels == local_cid]
            sub_ids[member_idxs] = next_id
            next_id += 1

    return sub_ids


def partition_clusters_non_iid(
    train_df: pd.DataFrame,
    num_silos: int = 4,
    dirichlet_alpha: float = 0.5,
    seed: int = 42,
    task_type: TaskType = "classification",
    min_silo_fraction: float = 0.10,
) -> dict[int, pd.DataFrame]:
    """Partition training sequence clusters into K non-IID pharma silos via Dirichlet sampling.

    Oversized single-linkage mega-clusters (common in human antibody frameworks) are first
    decomposed into coherent UPGMA germline sub-clusters, then allocated via label-stratified
    Dirichlet sampling subject to a minimum cohort floor so no silo collapses to 1-2 samples.
    """
    if "cluster_id" not in train_df.columns:
        raise KeyError("train_df must contain a 'cluster_id' column before silo partitioning.")
    if num_silos < 2:
        raise ValueError(f"num_silos must be >= 2, got {num_silos}")
    if dirichlet_alpha <= 0.0:
        raise ValueError(f"dirichlet_alpha must be > 0, got {dirichlet_alpha}")

    rng = np.random.default_rng(seed)
    work_df = train_df.copy().reset_index(drop=True)
    work_df["_silo_cluster"] = _decompose_oversized_clusters(work_df, num_silos=num_silos)

    cluster_stats = (
        work_df.groupby("_silo_cluster", sort=True)["label"]
        .agg(["count", "mean"])
        .reset_index()
    )
    if len(cluster_stats) < num_silos:
        raise ValueError(
            f"Only {len(cluster_stats)} training clusters available for {num_silos} silos."
        )

    if task_type == "classification":
        # Stratify around global positive rate so imbalanced datasets (e.g., SAbDab_Chen) split cleanly
        global_mean = float(work_df["label"].mean())
        cluster_stats["stratum"] = (cluster_stats["mean"] >= global_mean).astype(int)
    else:
        n_bins = min(3, len(cluster_stats))
        cluster_stats["stratum"] = pd.qcut(
            cluster_stats["mean"].rank(method="first"),
            q=n_bins,
            labels=False,
        ).astype(int)

    cluster_size_map: dict[int, int] = {
        int(row["_silo_cluster"]): int(row["count"]) for _, row in cluster_stats.iterrows()
    }
    min_silo_samples = max(1, int(round(len(work_df) * min(min_silo_fraction, 0.5 / num_silos))))

    best_assignment: dict[int, list[int]] | None = None
    best_min_size = -1

    # Retry Dirichlet draws to avoid degenerate near-empty silos while preserving strong non-IID skew
    for _ in range(50):
        candidate: dict[int, list[int]] = {k: [] for k in range(num_silos)}
        for _, stratum_df in cluster_stats.groupby("stratum", sort=True):
            cids = stratum_df["_silo_cluster"].to_numpy(dtype=np.int64)
            rng.shuffle(cids)
            probs = rng.dirichlet(np.full(num_silos, dirichlet_alpha, dtype=np.float64))
            assignments = rng.choice(num_silos, size=len(cids), p=probs)
            for cid, silo_id in zip(cids, assignments):
                candidate[int(silo_id)].append(int(cid))

        silo_counts = [
            sum(cluster_size_map[c] for c in candidate[k]) for k in range(num_silos)
        ]
        min_count = min(silo_counts)
        if min_count > best_min_size:
            best_min_size = min_count
            best_assignment = candidate
        if min_count >= min_silo_samples:
            break

    assert best_assignment is not None
    silo_cluster_ids = best_assignment

    # Rebalance any remaining undersized silo by transferring smallest clusters from the largest silo
    for _ in range(len(cluster_stats)):
        sizes = {k: sum(cluster_size_map[c] for c in silo_cluster_ids[k]) for k in range(num_silos)}
        smallest = min(sizes, key=lambda k: sizes[k])
        if sizes[smallest] >= min_silo_samples:
            break
        donor = max(sizes, key=lambda k: sizes[k])
        if len(silo_cluster_ids[donor]) <= 1:
            break
        silo_cluster_ids[donor].sort(key=lambda c: cluster_size_map[c])
        silo_cluster_ids[smallest].append(silo_cluster_ids[donor].pop(0))

    silo_dfs: dict[int, pd.DataFrame] = {}
    for silo_id in range(num_silos):
        cset = set(silo_cluster_ids[silo_id])
        silo_dfs[silo_id] = (
            work_df.loc[work_df["_silo_cluster"].isin(cset)]
            .drop(columns=["_silo_cluster"])
            .reset_index(drop=True)
        )

    return silo_dfs


def _split_cache_key(df: pd.DataFrame, cfg: DataConfig, seed: int, task_type: TaskType) -> str:
    payload = {
        "splitter_v": 2,
        "dataset": cfg.dataset_name,
        "tap_label": cfg.tap_label_name,
        "use_synthetic": cfg.use_synthetic,
        "n_rows": int(len(df)),
        "first_id": str(df["antibody_id"].iloc[0]),
        "last_id": str(df["antibody_id"].iloc[-1]),
        "threshold": float(cfg.seq_identity_threshold),
        "test_fraction": float(cfg.test_fraction),
        "num_silos": int(cfg.num_silos),
        "dirichlet_alpha": float(cfg.dirichlet_alpha),
        "seed": int(seed),
        "task_type": task_type,
    }
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    return f"splits_{digest}.json"


def _summarize_silos(silo_dfs: dict[int, pd.DataFrame]) -> dict[str, Any]:
    per_silo: dict[str, dict[str, Any]] = {}
    label_means: list[float] = []
    for silo_id, sdf in silo_dfs.items():
        mean_lbl = float(sdf["label"].mean()) if len(sdf) > 0 else 0.0
        label_means.append(mean_lbl)
        per_silo[str(silo_id)] = {
            "num_samples": int(len(sdf)),
            "num_clusters": int(sdf["cluster_id"].nunique()) if "cluster_id" in sdf.columns else 0,
            "label_mean": mean_lbl,
        }
    return {
        "per_silo": per_silo,
        "label_mean_std": float(np.std(label_means)),
        "label_mean_range": float(max(label_means) - min(label_means)) if label_means else 0.0,
    }


def prepare_federated_splits(
    df: pd.DataFrame,
    cfg: DataConfig,
    seed: int = 42,
    task_type: TaskType = "classification",
    use_cache: bool = True,
) -> FederatedSplits:
    """Compute (or load cached) zero-leakage cluster splits and non-IID pharma silos."""
    cache_dir = Path(cfg.cache_dir)
    cache_file = cache_dir / _split_cache_key(df, cfg, seed, task_type)

    if use_cache and cache_file.exists():
        with cache_file.open("r", encoding="utf-8") as handle:
            cached = json.load(handle)

        work_df = df.copy().reset_index(drop=True)
        work_df["cluster_id"] = cached["cluster_ids"]
        train_df = work_df.iloc[cached["train_indices"]].reset_index(drop=True)
        test_df = work_df.iloc[cached["test_indices"]].reset_index(drop=True)
        silo_dfs = {
            int(k): work_df.iloc[idxs].reset_index(drop=True)
            for k, idxs in cached["silo_indices"].items()
        }
        return FederatedSplits(
            train_df=train_df,
            test_df=test_df,
            silo_dfs=silo_dfs,
            metadata=cached["metadata"],
        )

    indexed_df = df.copy().reset_index(drop=True)
    indexed_df["_orig_idx"] = np.arange(len(indexed_df), dtype=np.int64)

    train_df_raw, test_df_raw, split_meta = split_by_sequence_clusters(
        df=indexed_df,
        identity_threshold=cfg.seq_identity_threshold,
        test_fraction=cfg.test_fraction,
        seed=seed,
    )
    silo_dfs_raw = partition_clusters_non_iid(
        train_df=train_df_raw,
        num_silos=cfg.num_silos,
        dirichlet_alpha=cfg.dirichlet_alpha,
        seed=seed,
        task_type=task_type,
    )
    metadata = {**split_meta, **_summarize_silos(silo_dfs_raw)}

    if use_cache:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cluster_ids_full = [0] * len(indexed_df)
        for frame in (train_df_raw, test_df_raw):
            for orig_i, cid in zip(
                frame["_orig_idx"].tolist(), frame["cluster_id"].tolist()
            ):
                cluster_ids_full[int(orig_i)] = int(cid)

        cache_payload = {
            "cluster_ids": cluster_ids_full,
            "train_indices": [int(i) for i in train_df_raw["_orig_idx"].tolist()],
            "test_indices": [int(i) for i in test_df_raw["_orig_idx"].tolist()],
            "silo_indices": {
                str(k): [int(i) for i in sdf["_orig_idx"].tolist()]
                for k, sdf in silo_dfs_raw.items()
            },
            "metadata": metadata,
        }
        with cache_file.open("w", encoding="utf-8") as handle:
            json.dump(cache_payload, handle, indent=2)

    train_df = train_df_raw.drop(columns=["_orig_idx"]).reset_index(drop=True)
    test_df = test_df_raw.drop(columns=["_orig_idx"]).reset_index(drop=True)
    silo_dfs = {
        k: sdf.drop(columns=["_orig_idx"]).reset_index(drop=True)
        for k, sdf in silo_dfs_raw.items()
    }

    return FederatedSplits(
        train_df=train_df,
        test_df=test_df,
        silo_dfs=silo_dfs,
        metadata=metadata,
    )
