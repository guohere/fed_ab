"""Data loading, sequence-identity clustering, and non-IID silo partitioning."""

from fed_ab_dev.data.loader import (
    AntibodyDataset,
    format_antibody_pair,
    generate_synthetic_antibodies,
    load_all_tap_tasks,
    load_dataset,
    load_sabdab_chen,
    load_tap,
    parse_vh_vl,
)
from fed_ab_dev.data.splitter import (
    FederatedSplits,
    cluster_heavy_chains,
    compute_pairwise_identity_matrix,
    max_cross_split_identity,
    pairwise_sequence_identity,
    partition_clusters_non_iid,
    prepare_federated_splits,
    split_by_sequence_clusters,
)

__all__ = [
    "AntibodyDataset",
    "FederatedSplits",
    "cluster_heavy_chains",
    "compute_pairwise_identity_matrix",
    "format_antibody_pair",
    "generate_synthetic_antibodies",
    "load_all_tap_tasks",
    "load_dataset",
    "load_sabdab_chen",
    "load_tap",
    "max_cross_split_identity",
    "pairwise_sequence_identity",
    "parse_vh_vl",
    "partition_clusters_non_iid",
    "prepare_federated_splits",
    "split_by_sequence_clusters",
]
