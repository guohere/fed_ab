# FedAb: Cross-Pharma Federated LoRA Adaptation of ESM-2 for Antibody Developability

[![CI](https://github.com/guohere/fed_ab/actions/workflows/ci.yml/badge.svg)](https://github.com/guohere/fed_ab/actions/workflows/ci.yml)

Reproducible, governance-aware benchmark and screening toolkit evaluating **Federated LoRA fine-tuning of ESM-2** for antibody developability prediction across non-IID pharmaceutical data silos—engineered to train on a single free **Google Colab T4 (16 GB VRAM)** and deploy as an interactive CPU triage tool.

---

## System Architecture

```mermaid
flowchart LR
    subgraph Custodians["Pharmaceutical Data Custodians (Raw Sequences Never Leave Silo)"]
        S0["Silo 0 (Pharma A)\nGermline Clusters + Local LoRA"]
        S1["Silo 1 (Pharma B)\nGermline Clusters + Local LoRA"]
        S2["Silo 2 (Biotech C)\nGermline Clusters + Local LoRA"]
        S3["Silo 3 (Biotech D)\nGermline Clusters + Local LoRA"]
    end

    subgraph Governance["Governance, Privacy & Audit Gate"]
        POL["Pre-Flight Policy Gate\n(N_min, <0.75 Homology, <50 MB Payload)"]
        DP["DP Clip + Gaussian Noise\n+ Rényi DP (ε, δ) Accountant"]
        LEDGER["SHA-256 Hash-Chained\nAudit Ledger (audit_log.jsonl)"]
    end

    subgraph Server["Flower ServerApp Aggregator"]
        AGG["FedAvg / FedProx LoRA Aggregation\n(~98% Bandwidth Reduction)"]
        EVAL["Held-Out Cluster Eval\n(AUROC, AUPRC, Spearman, ECE)"]
    end

    subgraph Triage["Wet-Lab Screening Artifacts"]
        CLI["fedab predict CLI\n(FASTA/CSV + OOD Guard)"]
        APP["Gradio Space App\n(Isolated vs Federated)"]
    end

    S0 & S1 & S2 & S3 --> DP --> AGG
    POL -. validates .-> Custodians
    AGG --> EVAL --> LEDGER
    AGG --> CLI & APP
```

---

## Engineering Decisions & Tradeoffs

| Decision | Choice Implemented | Why It Matters in Real Pharma FL |
| --- | --- | --- |
| **Leakage-Free Splitting** | `rapidfuzz` Levenshtein identity + `scipy` **single-linkage** clustering at `0.75` | Single-linkage mathematically guarantees **zero** train/test heavy-chain pairs share `>= 75%` identity; runs in `<10 s` on 2,409 sequences with no C++ binary compilation. |
| **Non-IID Silo Partitioning** | Dirichlet sampling (`alpha = 0.5`) over **whole** germline clusters | Keeps homologous discovery campaigns inside one pharma silo while inducing realistic cross-company label & size skew. |
| **Communication Efficiency** | Rank-16 PEFT LoRA on `query/key/value` + masked mean-pool head (`~1.2–2.4%` trainable) | Cuts wire payload by **~98%** (~7 MB LoRA adapter vs. ~600 MB full `ESM-2 150M` FP32 weights) and fits comfortably on a single 16 GB Colab T4. |
| **Governance & Privacy** | Pre-flight policy gate + Rényi DP $(\varepsilon, \delta)$ accountant + SHA-256 hash-chained `audit_log.jsonl` + MIA audit | Replaces informal noise knobs with auditable privacy spend, tamper-evident weight hashes, and empirical memorization checks. |
| **Wet-Lab Calibration & OOD** | Reports **ECE** + post-hoc **temperature scaling** + nearest-neighbor VH identity OOD guard | Wet-lab hit triage requires calibrated failure probabilities and explicit novelty warnings (`< 50%` VH identity) rather than raw AUROC alone. |

---

## Repository Layout

```text
fed-ab-developability/
├── .github/workflows/ci.yml      # Automated pytest + mypy CI on every push
├── Dockerfile                    # Enclave-ready Flower SuperNode / fedab container
├── GEMINI.md                     # Project engineering & bio-ML rules
├── pyproject.toml                # Dependencies, [project.scripts] fedab CLI, Flower app config
├── configs/
│   ├── experiment.yaml           # Model, LoRA, clustering, FL, FedProx, and DP settings
│   └── governance_policy.yaml    # Data-custodian policy (N_min, payload cap, max epsilon)
├── src/fed_ab_dev/
│   ├── config.py                 # Typed YAML config & deterministic seeding
│   ├── cli.py                    # `fedab predict`, `fedab audit`, and `fedab mia` CLI
│   ├── data/
│   │   ├── loader.py             # PyTDC SAbDab_Chen & TAP loaders + synthetic generator
│   │   └── splitter.py           # RapidFuzz + single-linkage clustering & Dirichlet silos
│   ├── governance/
│   │   └── policy.py             # Pre-flight gate, RDP (ε, δ) accountant, SHA-256 audit ledger
│   ├── models/
│   │   ├── esm_lora.py           # ESM-2 + PEFT LoRA + trainable-only serialization
│   │   └── trainer.py            # FP16 AMP, FedProx proximal term, DP clipping/noise
│   ├── fl/
│   │   ├── client_app.py         # Modern Flower ClientApp (NumPyClient)
│   │   └── server_app.py         # Modern Flower ServerApp (FedAbStrategy + audit + checkpoints)
│   └── eval/
│       ├── metrics.py            # AUROC, AUPRC, Spearman, ECE + publication plots
│       └── diagnostics.py        # Loss-based Membership Inference Audit & Temperature Scaling
├── scripts/run_baselines.py      # Local-Only, Pooled-Centralized, and TAP transfer runner
├── app/
│   ├── gradio_app.py             # Hugging Face Spaces interactive triage UI
│   └── requirements_space.txt
├── notebooks/colab_runner.ipynb  # End-to-end Google Colab T4 notebook
└── tests/
    ├── test_pipeline.py          # Leakage, non-IID, LoRA params, 2-round FL smoke test
    └── test_governance_and_cli.py # RDP accountant, policy gate, audit tamper, MIA, CLI tests
```

---

## Quickstart (Google Colab T4)

Open [`notebooks/colab_runner.ipynb`](notebooks/colab_runner.ipynb) in Google Colab with a **T4 GPU** runtime:
1. Installs all dependencies cleanly on Colab Python 3.13 (`pip install -e ".[dev]"` + `pip install --no-deps PyTDC`).
2. Runs the full `pytest` + `mypy` verification gate and 2-round `flwr run` smoke test.
3. Audits zero sequence leakage on `SAbDab_Chen` (`max_train_test_identity < 0.75`).
4. Runs **Local-Only** (4 silos), **Pooled-Centralized**, **FedAvg**, **FedProx**, **Silo Dropout (`fraction-fit=0.75`)**, **DP ablation ($\sigma \in \{0.1, 0.5, 1.0\}$)**, **TAP transfer**, and **MIA + Audit verification**.

---

## CLI & Deployment Reference

```bash
# 1. Verify tests & static types
pytest -v && mypy src

# 2. Run Baselines (Local-Only + Pooled-Centralized)
python scripts/run_baselines.py --config configs/experiment.yaml --epochs 15

# 3. Run Federated LoRA (FedProx) on Colab T4 (sequential GPU execution)
flwr run . colab-t4 --stream --run-config "num-server-rounds=15 local-epochs=2 fedprox-mu=0.05 experiment-name='fedprox_150m'"

# 4. Run Silo Dropout stress test (25% pharma site dropout per round)
flwr run . colab-t4 --stream --run-config "num-server-rounds=15 fraction-fit=0.75 fedprox-mu=0.05 experiment-name='fedprox_dropout_75'"

# 5. Verify SHA-256 tamper-evident audit ledger & bandwidth savings
fedab audit --ledger results/audit_log.jsonl

# 6. Run Membership Inference privacy sanity check (compare sigma=0 vs sigma=0.5)
fedab mia --adapter checkpoints/fedprox_150m/best --config configs/experiment.yaml

# 7. Screen new wet-lab candidate antibodies from FASTA or CSV (with OOD novelty flag)
fedab predict --input candidates.fasta --adapter checkpoints/fedprox_150m/best --output triage.csv

# 8. Launch local Gradio screening app (or deploy app/gradio_app.py to Hugging Face Spaces)
python app/gradio_app.py

# 9. Build enclave-ready container image
docker build -t fedab-client:latest .
```
