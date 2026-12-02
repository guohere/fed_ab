"""Interactive Gradio screening app for Hugging Face Spaces (CPU tier) or Colab.

Compares an Isolated Pharma Silo adapter against the Federated Consortium adapter
on any user-supplied antibody VH/VL pair, with calibrated risk tiering and OOD check.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pandas as pd

from fed_ab_dev.cli import (
    classify_developability_tier,
    compute_nearest_reference_identity,
    predict_candidates,
)

# Public clinical reference antibody examples (Trastuzumab & Adalimumab Fv chains)
EXAMPLES: list[list[str]] = [
    [
        "Trastuzumab_Herceptin",
        "EVQLVESGGGLVQPGGSLRLSCAASGFNIKDTYIHWVRQAPGKGLEWVARIYPTNGYTRYADSVKGRFTISADTSKNTAYLQMNSLRAEDTAVYYCSRWGGDGFYAMDYWGQGTLVTVSS",
        "DIQMTQSPSSLSASVGDRVTITCRASQDVNTAVAWYQQKPGKAPKLLIYSASFLYSGVPSRFSGSRSGTDFTLTISSLQPEDFATYYCQQHYTTPPTFGQGTKVEIK",
    ],
    [
        "Adalimumab_Humira",
        "EVQLVESGGGLVQPGRSLRLSCAASGFTFDDYAMHWVRQAPGKGLEWVSAITWNSGHIDYADSVEGRFTISRDNAKNSLYLQMNSLRAEDTAVYYCAKVSYLSTASSLDYWGQGTLVTVSS",
        "DIQMTQSPSSLSASVGDRVTITCRASQGIRNYLAWYQQKPGKAPKLLIYAASTLQSGVPSRFSGSGSGTDFTLTISSLQPEDVATYYCQRYNRAPYTFGQGTKVEIK",
    ],
]

FED_ADAPTER_DIR = Path(os.environ.get("FEDAB_FED_ADAPTER", "checkpoints/fedprox_150m/best"))
LOCAL_ADAPTER_DIR = Path(os.environ.get("FEDAB_LOCAL_ADAPTER", "checkpoints/local_silo_0/best"))
REFERENCE_CSV = os.environ.get("FEDAB_REFERENCE_CSV", "")
CONFIG_PATH = os.environ.get("FEDAB_CONFIG", "configs/experiment.yaml")


def _load_reference_vhs() -> list[str] | None:
    if REFERENCE_CSV and Path(REFERENCE_CSV).exists():
        df = pd.read_csv(REFERENCE_CSV)
        if "vh_seq" in df.columns:
            return df["vh_seq"].astype(str).tolist()
    return None


def screen_antibody(antibody_id: str, vh_seq: str, vl_seq: str) -> tuple[str, pd.DataFrame]:
    """Run developability triage comparing Federated vs. Isolated Silo LoRA adapters."""
    vh = vh_seq.strip().upper()
    vl = vl_seq.strip().upper()
    if not vh or not vl:
        return "Please enter both VH (heavy chain) and VL (light chain) amino acid sequences.", pd.DataFrame()

    cand_df = pd.DataFrame(
        [{"antibody_id": antibody_id.strip() or "Candidate_01", "vh_seq": vh, "vl_seq": vl}]
    )
    ref_vhs = _load_reference_vhs()
    rows: list[dict[str, Any]] = []

    for label, adapter_path in (
        ("Federated Consortium (FedProx LoRA)", FED_ADAPTER_DIR),
        ("Isolated Pharma Silo (Local-Only)", LOCAL_ADAPTER_DIR),
    ):
        if (adapter_path / "adapter_model.safetensors").exists():
            pred = predict_candidates(
                candidates_df=cand_df,
                adapter_dir=adapter_path,
                config_path=CONFIG_PATH,
                reference_vhs=ref_vhs,
            ).iloc[0]
            rows.append(
                {
                    "Model": label,
                    "Developability Prob": float(pred["developability_prob"]),
                    "Triage Tier": str(pred["triage_tier"]),
                    "Max Ref VH Identity": pred["max_ref_vh_identity"],
                    "Domain Check": str(pred["ood_flag"]),
                }
            )

    if not rows:
        nn_id = compute_nearest_reference_identity([vh], ref_vhs or [])[0]
        return (
            f"No adapter checkpoint found at `{FED_ADAPTER_DIR}`. "
            "Train a checkpoint in Colab and place `adapter_model.safetensors` + `head.safetensors` "
            "in `checkpoints/fedprox_150m/best/` (or set `FEDAB_FED_ADAPTER`).",
            pd.DataFrame(
                [
                    {
                        "Model": "Checkpoint Missing",
                        "Developability Prob": None,
                        "Triage Tier": classify_developability_tier(0.5),
                        "Max Ref VH Identity": nn_id,
                        "Domain Check": "UNCHECKED",
                    }
                ]
            ),
        )

    res_df = pd.DataFrame(rows)
    fed_prob = float(rows[0]["Developability Prob"])
    tier = str(rows[0]["Triage Tier"])
    summary = (
        f"### Triage Summary for `{cand_df.iloc[0]['antibody_id']}`\n"
        f"- **Federated Consortium Score:** `{fed_prob:.3f}` (**{tier}**)\n"
        f"- **VH Length:** `{len(vh)} aa` | **VL Length:** `{len(vl)} aa`"
    )
    return summary, res_df


def launch_app() -> None:
    import gradio as gr

    with gr.Blocks(title="FedAb — Federated Antibody Developability Triage") as demo:
        gr.Markdown(
            "# FedAb: Cross-Pharma Federated Antibody Developability Triage\n"
            "Paste candidate heavy (`VH`) and light (`VL`) chain sequences to compare "
            "**Isolated Pharma Silo** vs. **Federated Consortium (`ESM-2` + LoRA)** predictions."
        )
        with gr.Row():
            ab_id = gr.Textbox(label="Candidate ID", value="Trastuzumab_Herceptin")
        vh_in = gr.Textbox(label="Heavy Chain (VH) Sequence", lines=3)
        vl_in = gr.Textbox(label="Light Chain (VL) Sequence", lines=3)
        run_btn = gr.Button("Screen Candidate", variant="primary")

        summary_md = gr.Markdown()
        results_tbl = gr.Dataframe(label="Model Comparison & OOD Domain Check")

        gr.Examples(examples=EXAMPLES, inputs=[ab_id, vh_in, vl_in])
        run_btn.click(
            fn=screen_antibody,
            inputs=[ab_id, vh_in, vl_in],
            outputs=[summary_md, results_tbl],
        )

    demo.launch()


if __name__ == "__main__":
    launch_app()
