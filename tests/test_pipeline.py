"""Unit and end-to-end smoke tests for FedAb-Developability."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from fed_ab_dev.config import DataConfig, ExperimentConfig, ModelConfig, seed_everything
from fed_ab_dev.data.loader import (
    AntibodyDataset,
    format_antibody_pair,
    generate_synthetic_antibodies,
    parse_vh_vl,
)
from fed_ab_dev.data.splitter import (
    max_cross_split_identity,
    partition_clusters_non_iid,
    prepare_federated_splits,
    split_by_sequence_clusters,
)
from fed_ab_dev.eval.metrics import (
    compute_classification_metrics,
    compute_regression_metrics,
    expected_calibration_error,
    generate_all_plots,
    load_metrics_json,
)


def test_parse_and_format_vh_vl() -> None:
    """Verify VH/VL parsing handles PyTDC list, stringified list, and delimiter inputs."""
    vh, vl = parse_vh_vl(["EVQLVESGGGLVQPGGSLRL", "DIQMTQSPSSLSASVGDRVT"])
    assert vh == "EVQLVESGGGLVQPGGSLRL"
    assert vl == "DIQMTQSPSSLSASVGDRVT"

    vh2, vl2 = parse_vh_vl("['evqlvesggglvqpggslrl', 'diqmtqspsslsasvgdrvt']")
    assert (vh2, vl2) == (vh, vl)

    # PyTDC TAP numpy-array string format (space-separated without comma) & ndarray
    vh3, vl3 = parse_vh_vl("['EVQLVESGGGLVQPGGSLRL' 'DIQMTQSPSSLSASVGDRVT']")
    assert (vh3, vl3) == (vh, vl)
    vh4, vl4 = parse_vh_vl(np.array([vh, vl]))
    assert (vh4, vl4) == (vh, vl)

    formatted = format_antibody_pair(vh, vl)
    assert formatted == f"{vh}</s>{vl}"


def test_no_sequence_leakage() -> None:
    """[1] Strictly enforce max train-test heavy-chain identity < 0.75."""
    df = generate_synthetic_antibodies(
        num_samples=160,
        seed=42,
        task_type="classification",
        num_families=16,
    )
    train_df, test_df, meta = split_by_sequence_clusters(
        df=df,
        identity_threshold=0.75,
        test_fraction=0.20,
        seed=42,
    )

    assert len(train_df) > 0
    assert len(test_df) > 0
    assert set(train_df["cluster_id"]).isdisjoint(set(test_df["cluster_id"]))

    max_id = max_cross_split_identity(
        train_df["vh_seq"].tolist(),
        test_df["vh_seq"].tolist(),
    )
    assert max_id < 0.75, f"Homologous leakage detected: max identity {max_id:.4f} >= 0.75"
    assert abs(max_id - float(meta["max_train_test_identity"])) < 1e-6


def test_non_iid_silo_distributions() -> None:
    """[2] Verify Dirichlet cluster partitioning induces meaningful non-IID silo skew."""
    df = generate_synthetic_antibodies(
        num_samples=200,
        seed=7,
        task_type="classification",
        num_families=20,
    )
    train_df, _, _ = split_by_sequence_clusters(
        df=df,
        identity_threshold=0.75,
        test_fraction=0.20,
        seed=7,
    )
    silo_dfs = partition_clusters_non_iid(
        train_df=train_df,
        num_silos=4,
        dirichlet_alpha=0.3,
        seed=7,
        task_type="classification",
    )

    assert len(silo_dfs) == 4
    total_silo_rows = 0
    seen_clusters: set[int] = set()
    silo_pos_rates: list[float] = []
    silo_sizes: list[int] = []

    for silo_id, sdf in silo_dfs.items():
        assert len(sdf) > 0, f"Silo {silo_id} must not be empty"
        total_silo_rows += len(sdf)
        silo_sizes.append(len(sdf))
        silo_pos_rates.append(float(sdf["label"].mean()))

        # Clusters must never be split across silos
        cset = set(int(c) for c in sdf["cluster_id"].unique())
        assert seen_clusters.isdisjoint(cset), f"Cluster overlap detected in silo {silo_id}"
        seen_clusters.update(cset)

    assert total_silo_rows == len(train_df)
    # Non-IID skew: either label positive rates or silo sizes vary substantially across silos
    rate_spread = max(silo_pos_rates) - min(silo_pos_rates)
    size_spread = max(silo_sizes) - min(silo_sizes)
    assert rate_spread > 0.15 or size_spread > 15, (
        f"Silos appear overly IID: rates={silo_pos_rates}, sizes={silo_sizes}"
    )


def test_oversized_mega_cluster_silo_decomposition() -> None:
    """Verify single-linkage mega-clusters (like human SAbDab_Chen frameworks) never yield 1-sample silos."""
    df = generate_synthetic_antibodies(num_samples=160, seed=11, num_families=16)
    # Simulate single-linkage chaining merging 157 sequences into cluster 1 plus 3 singletons
    df = df.copy()
    df["cluster_id"] = 1
    df.loc[df.index[-3:], "cluster_id"] = [2, 3, 4]

    silos = partition_clusters_non_iid(
        train_df=df,
        num_silos=4,
        dirichlet_alpha=0.5,
        seed=42,
        task_type="classification",
    )
    sizes = [len(s) for s in silos.values()]
    assert sum(sizes) == len(df)
    assert min(sizes) >= 16, f"Degenerate tiny silo detected despite UPGMA decomposition: {sizes}"


def test_lora_trainable_parameters() -> None:
    """[3] Verify ONLY LoRA + head params have requires_grad=True (< 5% of total params)."""
    pytest.importorskip("peft")
    from fed_ab_dev.models.esm_lora import (
        build_model_and_tokenizer,
        count_parameters,
        get_trainable_ndarrays,
        get_trainable_param_names,
        load_adapter_checkpoint,
        save_adapter_checkpoint,
        set_trainable_ndarrays,
    )

    seed_everything(42)
    model_cfg = ModelConfig(
        task_type="classification",
        lora_r=16,
        lora_alpha=32,
        lora_dropout=0.1,
        target_modules=["query", "key", "value"],
        use_tiny_dummy_backbone=True,
    )
    model, _ = build_model_and_tokenizer(model_cfg)

    stats = count_parameters(model)
    assert stats["trainable_params"] > 0
    assert stats["trainable_fraction"] < 0.05, (
        f"Expected < 5% trainable parameters, got {stats['trainable_percent']:.2f}%"
    )

    trainable_names = get_trainable_param_names(model)
    assert len(trainable_names) > 0
    for name in trainable_names:
        assert ("lora_" in name) or name.startswith("head."), (
            f"Unexpected non-LoRA/non-head trainable parameter: {name}"
        )

    # Verify parameter round-trip touches ONLY trainable params and preserves exact shapes
    frozen_before = {
        name: param.detach().clone()
        for name, param in model.named_parameters()
        if not param.requires_grad
    }
    original = get_trainable_ndarrays(model)
    perturbed = [arr + 0.05 for arr in original]
    set_trainable_ndarrays(model, perturbed)
    reloaded = get_trainable_ndarrays(model)

    for expected, actual in zip(perturbed, reloaded):
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)

    for name, before_tensor in frozen_before.items():
        after_tensor = dict(model.named_parameters())[name]
        assert torch.equal(before_tensor, after_tensor), f"Frozen param mutated: {name}"

    # Verify adapter_model.safetensors + head.safetensors checkpoint save/load
    tmp_ckpt = Path(".pytest_tmp_ckpt")
    try:
        save_adapter_checkpoint(model, tmp_ckpt)
        assert (tmp_ckpt / "adapter_model.safetensors").exists()
        assert (tmp_ckpt / "head.safetensors").exists()

        set_trainable_ndarrays(model, original)
        load_adapter_checkpoint(model, tmp_ckpt)
        restored = get_trainable_ndarrays(model)
        for expected, actual in zip(perturbed, restored):
            np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)
    finally:
        if tmp_ckpt.exists():
            for f in tmp_ckpt.glob("*"):
                f.unlink()
            tmp_ckpt.rmdir()


def test_metrics_and_ece() -> None:
    """Verify AUROC, AUPRC, Spearman, ECE, and regression metrics behave accurately."""
    y_true = np.array([0, 0, 1, 1, 0, 1, 1, 0], dtype=np.float32)
    y_prob = np.array([0.1, 0.2, 0.85, 0.9, 0.15, 0.75, 0.95, 0.25], dtype=np.float32)
    cls_m = compute_classification_metrics(y_true, y_prob)
    assert cls_m["auroc"] == pytest.approx(1.0)
    assert cls_m["auprc"] == pytest.approx(1.0)
    assert cls_m["spearman"] > 0.7
    assert 0.0 <= cls_m["ece"] <= 0.3

    # Perfect calibration yields ECE == 0.0
    ece_zero = expected_calibration_error(
        np.array([0.0, 0.0, 1.0, 1.0]),
        np.array([0.0, 0.0, 1.0, 1.0]),
    )
    assert ece_zero == pytest.approx(0.0)

    reg_m = compute_regression_metrics(
        np.array([1.0, 2.0, 3.0, 4.0]),
        np.array([1.1, 2.0, 2.9, 4.2]),
    )
    assert reg_m["spearman"] == pytest.approx(1.0)
    assert reg_m["rmse"] < 0.2


def test_federated_cpu_smoke(tmp_path: Path) -> None:
    """[4] Run a 2-round CPU federated smoke test end-to-end on synthetic antibodies."""
    pytest.importorskip("peft")
    pytest.importorskip("flwr")

    from flwr.common import ndarrays_to_parameters, parameters_to_ndarrays

    from fed_ab_dev.fl.client_app import AntibodyFlowerClient
    from fed_ab_dev.fl.server_app import FedAbStrategy
    from fed_ab_dev.models.esm_lora import (
        AntibodyCollator,
        build_model_and_tokenizer,
        get_trainable_ndarrays,
    )

    seed_everything(123)
    cfg = ExperimentConfig(seed=123)
    cfg.data = DataConfig(
        use_synthetic=True,
        synthetic_num_samples=64,
        cache_dir=str(tmp_path / "cache"),
        seq_identity_threshold=0.75,
        test_fraction=0.25,
        num_silos=4,
        dirichlet_alpha=0.5,
        max_length=128,
    )
    cfg.model = ModelConfig(
        task_type="classification",
        lora_r=16,
        lora_alpha=32,
        use_tiny_dummy_backbone=True,
    )
    cfg.training.num_rounds = 2
    cfg.training.local_epochs = 1
    cfg.training.batch_size = 8
    cfg.training.use_amp_fp16 = False
    cfg.federated.fedprox_mu = 0.05
    cfg.federated.dp_noise_multiplier = 0.1
    cfg.output.results_dir = str(tmp_path / "results")
    cfg.output.metrics_file = str(tmp_path / "results" / "metrics.json")
    cfg.output.checkpoint_dir = str(tmp_path / "checkpoints")

    df = generate_synthetic_antibodies(
        num_samples=cfg.data.synthetic_num_samples,
        seed=cfg.seed,
        task_type="classification",
        num_families=12,
    )
    splits = prepare_federated_splits(df, cfg.data, seed=cfg.seed, task_type="classification")
    assert splits.metadata["max_train_test_identity"] < 0.75

    server_model, tokenizer = build_model_and_tokenizer(cfg.model)
    collator = AntibodyCollator(tokenizer=tokenizer, max_length=cfg.data.max_length)
    test_loader: DataLoader[dict[str, object]] = DataLoader(
        AntibodyDataset(splits.test_df, task_type="classification"),
        batch_size=16,
        shuffle=False,
        collate_fn=collator,
    )

    global_ndarrays = get_trainable_ndarrays(server_model)
    strategy = FedAbStrategy(
        cfg=cfg,
        experiment_name="smoke_fedprox_dp",
        model=server_model,
        test_loader=test_loader,
        device=torch.device("cpu"),
        split_metadata=splits.metadata,
        initial_parameters=ndarrays_to_parameters(global_ndarrays),
    )

    # Round 0 global eval
    eval0 = strategy.evaluate(0, ndarrays_to_parameters(global_ndarrays))
    assert eval0 is not None

    # Execute 2 full federated rounds across all 4 simulated pharma silos
    for round_idx in range(1, 3):
        fit_cfg = strategy._build_fit_config(round_idx)
        client_updates: list[tuple[list[np.ndarray], int]] = []
        for silo_id, silo_df in sorted(splits.silo_dfs.items()):
            client_model, _ = build_model_and_tokenizer(cfg.model)
            silo_loader: DataLoader[dict[str, object]] = DataLoader(
                AntibodyDataset(silo_df, task_type="classification"),
                batch_size=cfg.training.batch_size,
                shuffle=True,
                collate_fn=collator,
            )
            client = AntibodyFlowerClient(
                silo_id=silo_id,
                model=client_model,
                train_loader=silo_loader,
                eval_loader=silo_loader,
                cfg=cfg,
                device=torch.device("cpu"),
            )
            updated_params, num_examples, fit_metrics = client.fit(global_ndarrays, fit_cfg)
            assert num_examples == len(silo_df)
            assert np.isfinite(float(fit_metrics["train_loss"]))
            client_updates.append((updated_params, num_examples))

        # Sample-weighted FedAvg aggregation over trainable LoRA + head weights only
        total_n = float(sum(n for _, n in client_updates))
        aggregated = [
            sum((float(n) / total_n) * params[idx] for params, n in client_updates)
            for idx in range(len(global_ndarrays))
        ]
        global_ndarrays = [np.asarray(arr, dtype=np.float32) for arr in aggregated]
        round_eval = strategy.evaluate(round_idx, ndarrays_to_parameters(global_ndarrays))
        assert round_eval is not None
        loss_val, metrics_dict = round_eval
        assert np.isfinite(loss_val)
        assert "auroc" in metrics_dict
        assert "ece" in metrics_dict

    # Verify metrics JSON, adapter checkpoints, and plots were produced cleanly
    metrics_path = Path(cfg.output.metrics_file)
    assert metrics_path.exists()
    logged = load_metrics_json(metrics_path)
    exp = logged["experiments"]["smoke_fedprox_dp"]
    assert len(exp["rounds"]) == 3  # Round 0 + 2 FL rounds
    assert (Path(cfg.output.checkpoint_dir) / "smoke_fedprox_dp" / "best" / "adapter_model.safetensors").exists()

    plots = generate_all_plots(metrics_path, Path(cfg.output.results_dir))
    assert len(plots) >= 1
    assert all(p.exists() for p in plots)
    # Confirm round-trip serialization validity
    assert len(parameters_to_ndarrays(ndarrays_to_parameters(global_ndarrays))) == len(global_ndarrays)
    assert json.loads(metrics_path.read_text(encoding="utf-8"))["experiments"]["smoke_fedprox_dp"]["best_round"] >= 0
