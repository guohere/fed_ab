# FedAb-Developability

Reproducible benchmark evaluating **Federated LoRA fine-tuning of ESM-2** for antibody developability prediction across simulated pharmaceutical data silos, engineered for single-GPU **Google Colab T4** (16 GB VRAM) execution.

## Key Engineering Highlights

1. **Strict Bio-ML Leakage Prevention:** Heavy-chain (`VH`) sequences are clustered via `rapidfuzz` normalized Levenshtein identity + `scipy` single-linkage agglomerative clustering at threshold `0.75` (pure Python/C++, <10 s for 2,409 sequences, zero binary compilation). Single-linkage mathematically guarantees that **no** train/test pair shares `>= 75%` heavy-chain identity.
2. **Realistic Non-IID Pharma Silos:** Training sequence clusters are partitioned across `K=4` simulated pharmaceutical silos via Dirichlet sampling (`dirichlet_alpha`), keeping homologous antibody lineages intact inside silos while skewing label and germline distributions.
3. **Parameter-Efficient Federated Communication:** Freezes the ESM-2 backbone (`facebook/esm2_t30_150M_UR50D` or `facebook/esm2_t33_650M_UR50D`) and fine-tunes rank-16 PEFT LoRA adapters on `query`, `key`, `value` projections plus a masked mean-pooled head (`< 2.5%` trainable parameters). Only LoRA + head tensors are transmitted across Flower rounds.
4. **Modern Flower Architecture (`flwr>=1.13`):** Built with `ClientApp` / `ServerApp` configured in `pyproject.toml`, supporting `FedAvg`, `FedProx` (`fedprox_mu`), and Gaussian gradient-clipping DP noise ablation (`dp_noise_multiplier`).
5. **Colab T4 Guardrails:** FP16 mixed precision (`torch.amp`), sequential Ray simulation (`num_gpus = 1.0` in `[tool.flwr.federations.colab-t4]`), and per-round `adapter_model.safetensors` + `results/metrics.json` checkpointing to Google Drive.

## Repository Layout

```text
fed-ab-developability/
├── GEMINI.md
├── pyproject.toml
├── configs/
│   └── experiment.yaml
├── src/fed_ab_dev/
│   ├── config.py
│   ├── data/
│   │   ├── loader.py          # PyTDC SAbDab_Chen & TAP loaders + synthetic generator
│   │   └── splitter.py        # RapidFuzz + single-linkage clustering & Dirichlet silos
│   ├── models/
│   │   ├── esm_lora.py        # ESM-2 + PEFT LoRA + trainable-only parameter helpers
│   │   └── trainer.py         # FP16 AMP, FedProx proximal loss, Gaussian DP clipping/noise
│   ├── fl/
│   │   ├── client_app.py      # Flower ClientApp (NumPyClient)
│   │   └── server_app.py      # Flower ServerApp (FedAbStrategy + Drive checkpointing)
│   └── eval/
│       └── metrics.py         # AUROC, AUPRC, Spearman, ECE + publication plots
├── scripts/
│   └── run_baselines.py       # Local-Only, Pooled-Centralized, and TAP transfer eval
├── notebooks/
│   └── colab_runner.ipynb     # End-to-end Google Colab T4 experiment runner
└── tests/
    └── test_pipeline.py       # Leakage, non-IID, LoRA params, and 2-round smoke tests
```

## Quickstart (Google Colab T4)

Open [`notebooks/colab_runner.ipynb`](notebooks/colab_runner.ipynb) in Google Colab with a **T4 GPU** runtime. The notebook handles:

1. Mounting Google Drive (`/content/drive/MyDrive/fed-ab-developability`) for persistent checkpoints and metrics.
2. Installing dependencies (`pip install -e ".[dev]"`).
3. Running the full `pytest` verification suite (`test_no_sequence_leakage`, `test_non_iid_silo_distributions`, `test_lora_trainable_parameters`, `test_federated_cpu_smoke`) and a 2-round `flwr run . --stream` smoke test.
4. Running **Local-Only** (4 isolated silos) and **Pooled-Centralized** upper-bound baselines on `SAbDab_Chen`.
5. Running **FedAvg** vs. **FedProx** across 15–20 rounds with `flwr run . colab-t4 --stream`.
6. Running **Differential Privacy** ($\sigma \in \{0.0, 0.1, 0.5, 1.0\}$) and cross-dataset **TAP** transfer ablations, then rendering comparison tables and figures.

## CLI Reference

```bash
# Run unit tests
pytest

# 2-round offline smoke test via Flower CLI
flwr run . --stream --run-config "smoke-test=true num-server-rounds=2 experiment-name='smoke_fl'"

# Baselines (Local-Only + Pooled-Centralized)
python scripts/run_baselines.py --config configs/experiment.yaml

# FedAvg on Colab T4 (sequential single-GPU simulation)
flwr run . colab-t4 --stream --run-config "num-server-rounds=15 local-epochs=2 fedprox-mu=0.0 experiment-name='fedavg_150m'"

# FedProx on Colab T4
flwr run . colab-t4 --stream --run-config "num-server-rounds=15 local-epochs=2 fedprox-mu=0.05 experiment-name='fedprox_150m'"

# Cross-dataset zero-shot transfer on TAP
python scripts/run_baselines.py --config configs/experiment.yaml --eval-tap-checkpoint checkpoints/fedprox_150m/best --tap-experiment-key tap_fedprox_150m
```
