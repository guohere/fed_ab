# Project Rules: FedAb-Developability
- **Goal:** Reproducible benchmark evaluating Federated LoRA fine-tuning of ESM-2 for antibody developability prediction across simulated pharmaceutical data silos.
- **Environment Compatibility:** Must run cleanly both locally (CPU/GPU) and inside a single-GPU Google Colab T4 notebook (`16 GB VRAM`, `12 GB RAM`).
- **Engineering Standards:** Python 3.10+, strict type hints (`mypy`-clean), YAML/TOML configs (no hardcoded hyperparameters), deterministic random seeds, and `pytest` unit tests for every data and model module.
- **Bio-ML Rigor:** Never use random train/test splits. Enforce sequence-identity clustering (>=75% heavy-chain identity grouped together) so homologous antibodies never leak across train and test sets.
- **Flower Architecture:** Use modern Flower `ClientApp` and `ServerApp` APIs (`flwr>=1.13`) configured via `pyproject.toml` and runnable via `flwr run . --stream`.
