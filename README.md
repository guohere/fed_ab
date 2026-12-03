# FedAb: Cross-Pharma Federated LoRA Adaptation of ESM-2 for Antibody Developability

[![CI](https://github.com/guohere/fed_ab/actions/workflows/ci.yml/badge.svg)](https://github.com/guohere/fed_ab/actions/workflows/ci.yml)

Reproducible, governance-aware benchmark and wet-lab triage toolkit evaluating **Federated LoRA fine-tuning of ESM-2** for antibody developability prediction across non-IID pharmaceutical data silos—engineered to train on a single free **Google Colab T4 (16 GB VRAM)** and run candidate screening on CPU.

---

## Experimental Results (`SAbDab_Chen`, Zero-Leakage `< 0.75` VH Cluster Split)

Evaluated on **2,409 heavy+light chain antibodies** (`1,900` train partitioned across `K = 4` non-IID pharma silos `[616, 455, 622, 207]` vs. `509` cluster-held-out test antibodies with strictly `< 0.75` maximum heavy-chain identity). Backbone: `facebook/esm2_t30_150M_UR50D` + rank-16 PEFT LoRA (`1,845,121` trainable params = **1.23%** of backbone) in FP16 mixed precision on a single T4 GPU.

### 1. Core Benchmark & Differential Privacy Ablation

| Method | AUROC ↑ | AUPRC ↑ | Spearman ↑ | ECE ↓ | Accuracy ↑ |
| --- | :---: | :---: | :---: | :---: | :---: |
| **Pooled-Centralized** *(Upper Bound, 8 ep)* | **0.8266** | **0.4733** | **0.4335** | 0.0773 | **83.10%** |
| **FedProx (`mu = 0.05`, 8r × 1ep)** | **0.7084** | **0.3301** | **0.2767** | **0.0505** | **81.53%** |
| **FedAvg (`mu = 0.0`, 8r × 1ep)** | 0.7059 | 0.3002 | 0.2733 | 0.0854 | 78.00% |
| **Local-Only** *(Mean of 4 Isolated Silos, 8 ep)* | 0.6825 | 0.3208 | 0.2423 | 0.1066 | 80.70% |
| **FedProx + DP (`sigma = 0.1`, 6r × 1ep)** | 0.6690 | 0.2761 | 0.2243 | 0.0440 | 82.12% |
| **FedProx + DP (`sigma = 0.5`, 6r × 1ep)** | 0.6171 | 0.2677 | 0.1554 | 0.0142 | 82.12% |
| **FedProx + DP (`sigma = 1.0`, 6r × 1ep)** | 0.5759 | 0.2752 | 0.1007 | 0.0291 | 82.12% |

### 2. Visual Comparison

| Method Comparison (Discrimination & Calibration) | Federated Convergence Across Rounds |
| :---: | :---: |
| ![Method Comparison](results/method_comparison.png) | ![Federated Convergence](results/federated_convergence.png) |

| Privacy–Utility Tradeoff (DP Noise Sweep) | Centralized Calibration Reliability |
| :---: | :---: |
| ![DP Privacy-Utility Tradeoff](results/dp_privacy_utility.png) | ![Centralized Reliability Diagram](results/reliability_centralized.png) |

### 3. Governance, Communication & Privacy Audit Results

| Verification Check | Observed Result |
| --- | --- |
| **SHA-256 Hash-Chained Audit Ledger (`fedab audit`)** | **PASSED** (`47` federated round entries verified, zero tampering) |
| **Wire Communication Efficiency** | **`7.04 MB`** LoRA+head vs. **`570.58 MB`** full FP32 backbone (**98.77% bandwidth reduction**) |
| **Zero Raw Sequence Egress** | **`True`** across all 47 audited rounds |
| **Rényi DP Budget Cap Enforcement** | Tracked `ε = 11.46` (`δ = 1e-5`, 312 steps, `α = 3.0`) and flagged `budget_exceeded: True` vs. policy cap `ε_max = 10.0` |
| **Membership Inference Audit (`FedProx`, `σ = 0.0`)** | `MIA AUROC = 0.4575` (member loss `0.3776` vs. non-member `0.4409`, gap `+0.0633`) |
| **Membership Inference Audit (`FedProx + DP`, `σ = 0.5`)** | `MIA AUROC = 0.4157` (member loss `0.4997` vs. non-member `0.4636`, gap `-0.0361` — zero memorization advantage) |
| **Clinical Triage CLI (`fedab predict`)** | Scored clinical antibodies in `< 2 s`: `Trastuzumab_Herceptin` (`0.5494`), `Adalimumab_Humira` (`0.4278`) |

### Key Scientific & Engineering Takeaways

1. **FedProx Beats Local-Only & FedAvg Across Every Metric:** On novel held-out heavy-chain clusters (`< 75%` identity), `FedProx (mu=0.05)` improved AUROC (`0.7084` vs. `0.6825`), AUPRC (`0.3301` vs. `0.3208`), Spearman (`0.2767` vs. `0.2423`), and **cut Expected Calibration Error in half** (`0.0505` vs. `0.1066` Local-Only — even better calibrated than Centralized `0.0773`). Crucially, `FedAvg`'s test loss degraded after Round 3 (`0.451 → 0.527`) due to non-IID client drift, whereas `FedProx` decreased test loss monotonically through Round 8 (`0.801 → 0.441`).
2. **Real Bio-ML Pitfall Solved — Single-Linkage Mega-Cluster Chaining:** On human antibody repertoires (`SAbDab_Chen`), conserved framework regions (`FR1–FR4`) chain ~1,531 sequences into one connected component under `0.75` single-linkage clustering. Keeping single-linkage strictly for Train/Test guarantees zero homology leakage, while decomposing oversized training components via **UPGMA (average linkage)** prevents degenerate 1–2 sample silos and creates realistic non-IID pharma cohorts (`[616, 455, 622, 207]`).
3. **Why Accuracy & ECE Alone Mislead Under High DP Noise:** At $\sigma \ge 0.5$, noisy updates pull predictions toward the majority-class base rate (`82.12%`), making accuracy and ECE look superficially strong while discrimination drops monotonically (`AUROC 0.7084 → 0.5759`, `Spearman 0.2767 → 0.1007`). Reporting AUROC, AUPRC, Spearman, and ECE together is mandatory for imbalanced developability screening.

---

## System Architecture

```mermaid
flowchart LR
    subgraph Custodians["Pharmaceutical Data Custodians (Raw Sequences Never Leave Silo)"]
        S0["Silo 0 (616 Abs)\nGermline Sub-Clusters + LoRA"]
        S1["Silo 1 (455 Abs)\nGermline Sub-Clusters + LoRA"]
        S2["Silo 2 (622 Abs)\nGermline Sub-Clusters + LoRA"]
        S3["Silo 3 (207 Abs)\nGermline Sub-Clusters + LoRA"]
    end

    subgraph Governance["Governance, Privacy & Audit Gate"]
        POL["Pre-Flight Policy Gate\n(N_min, <0.75 Homology, <50 MB Payload)"]
        DP["DP Clip + Gaussian Noise\n+ Rényi DP (ε, δ) Accountant"]
        LEDGER["SHA-256 Hash-Chained\nAudit Ledger (audit_log.jsonl)"]
    end

    subgraph Server["Flower ServerApp Aggregator"]
        AGG["FedAvg / FedProx LoRA Aggregation\n(7.04 MB vs 570.58 MB — 98.77% Saved)"]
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
| **Leakage-Free Splitting** | `rapidfuzz` Levenshtein identity + `scipy` **single-linkage** at `0.75` | Mathematically guarantees **zero** train/test heavy-chain pairs share `>= 75%` identity; runs in `< 10 s` on 2,409 sequences with zero C++ binary compilation. |
| **Non-IID Silo Partitioning** | UPGMA sub-clustering of chained components + global-mean-stratified Dirichlet (`alpha = 0.5`) | Prevents single-linkage chaining from producing 1-sample silos while keeping germline sub-lineages intact inside pharma silos. |
| **Communication Efficiency** | Rank-16 PEFT LoRA on `query/key/value` + masked mean-pool head (`1.84M` params) | Cuts wire payload by **98.77%** (`7.04 MB` vs `570.58 MB`) and trains cleanly in FP16 on a single 16 GB Colab T4. |
| **Governance & Privacy** | Pre-flight policy gate + Rényi DP $(\varepsilon, \delta)$ accountant + SHA-256 `audit_log.jsonl` + MIA audit | Replaces informal noise knobs with auditable privacy spend, tamper-evident weight hashes, and empirical memorization checks. |
| **Wet-Lab Triage Readiness** | `fedab predict` CLI + Gradio app + post-hoc temperature scaling + `< 50%` VH OOD novelty guard | Wet-lab hit triage requires calibrated failure probabilities and explicit out-of-distribution warnings, not raw AUROC alone. |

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
├── results/
│   ├── metrics.json              # Full logged benchmark metrics across all runs
│   ├── audit_log.jsonl           # SHA-256 hash-chained per-round audit ledger (47 entries)
│   ├── triage_demo.csv           # Sample clinical antibody screening output
│   ├── method_comparison.png     # Local-Only vs FedAvg vs FedProx vs Centralized figure
│   ├── federated_convergence.png # Per-round AUROC convergence curves
│   ├── dp_privacy_utility.png    # Privacy-utility tradeoff across DP sigma
│   └── reliability_centralized.png
├── src/fed_ab_dev/
│   ├── config.py                 # Typed YAML config & deterministic seeding
│   ├── cli.py                    # `fedab predict`, `fedab audit`, and `fedab mia` CLI
│   ├── data/
│   │   ├── loader.py             # PyTDC SAbDab_Chen & TAP loaders + synthetic generator
│   │   └── splitter.py           # RapidFuzz + single-linkage clustering & UPGMA Dirichlet silos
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
    ├── test_pipeline.py          # Leakage, non-IID, mega-cluster, LoRA, 2-round FL smoke
    └── test_governance_and_cli.py # RDP accountant, policy gate, audit tamper, MIA, CLI tests
```

---

## Reproducing & Running

### Google Colab T4 (Recommended — Zero Local Installs)
Open [`notebooks/colab_runner.ipynb`](notebooks/colab_runner.ipynb) on a free **T4 GPU** runtime. The notebook installs dependencies cleanly on Python 3.13, runs the `pytest` + `mypy` gate, executes all baselines and federated runs sequentially (`num_gpus = 1.0`), verifies `audit_log.jsonl`, and exports all figures and LoRA adapters.

### CLI & Container Reference
```bash
# 1. Verify tests & static types
pytest -v && mypy src

# 2. Run Baselines (Local-Only + Pooled-Centralized)
python scripts/run_baselines.py --config configs/experiment.yaml --epochs 8

# 3. Run Federated LoRA (FedProx) on Colab T4 (sequential single-GPU simulation)
flwr run . colab-t4 --stream --run-config "num-server-rounds=8 local-epochs=1 fedprox-mu=0.05 experiment-name='fedprox_150m'"

# 4. Run Silo Dropout stress test (25% pharma site dropout per round)
flwr run . colab-t4 --stream --run-config "num-server-rounds=8 local-epochs=1 fraction-fit=0.75 fedprox-mu=0.05 experiment-name='fedprox_dropout_75'"

# 5. Verify SHA-256 tamper-evident audit ledger & 98.77% bandwidth savings
fedab audit --ledger results/audit_log.jsonl

# 6. Run Membership Inference privacy audit
fedab mia --adapter checkpoints/fedprox_150m/best --config configs/experiment.yaml

# 7. Screen new wet-lab candidate antibodies from FASTA or CSV (with OOD novelty flag)
fedab predict --input candidates.fasta --adapter checkpoints/fedprox_150m/best --output triage.csv

# 8. Launch interactive Gradio screening UI (or deploy app/gradio_app.py to Hugging Face Spaces)
python app/gradio_app.py

# 9. Build enclave-ready container image
docker build -t fedab-client:latest .
```
