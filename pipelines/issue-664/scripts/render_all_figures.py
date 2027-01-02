"""Render all deterministic Issue #664 CDS eval ladder SVG figures and PNG previews."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download

from cds_eval_ladder.report_figures import (
    render_calibration_and_slices_figure,
    render_diagnostics_figure,
    render_overview_figure,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-repo", type=str, default="marin-dna/evals-cds-ladder-v1")
    parser.add_argument("--step4a-receipt", type=Path, required=True)
    parser.add_argument("--flops-json", type=Path, required=True)
    parser.add_argument("--assets-dir", type=Path, required=True)
    parser.add_argument("--preview-dir", type=Path, required=True)
    args = parser.parse_args()

    step4a: dict[str, Any] = json.loads(args.step4a_receipt.read_text(encoding="utf-8"))
    flops_doc: dict[str, Any] = json.loads(args.flops_json.read_text(encoding="utf-8"))

    summaries: dict[str, dict[str, Any]] = {}
    for hf_key, plot_key in [
        ("carbon_a_1.2b", "carbon_a_1.2b"),
        ("generanno_prok_0.5b", "generanno_prok_0.5b"),
        ("evo2_7b", "evo2_7b"),
        ("evo2_7b_8kb_ctrl", "evo2_7b_8kb"),
        ("evo2_1b", "evo2_1b"),
    ]:
        p = Path(
            hf_hub_download(
                repo_id=args.dataset_repo,
                repo_type="dataset",
                filename=f"baselines/{hf_key}/summary.json",
            )
        )
        summaries[plot_key] = json.loads(p.read_text(encoding="utf-8"))

    # Locked primary probe family: L2 logistic regression
    summaries["mdna2"] = step4a["ablation"]["mdna2_exp659"]["logreg"]

    display_labels = {
        "carbon_a_1.2b": "Carbon-A-1.2B (98 kb, 6-mer, sup.)",
        "generanno_prok_0.5b": "GENERanno-prok-0.5b (8 kb, 1-bp, sup.)",
        "evo2_7b": "Evo 2 7B-base (16 kb, ~8.8e22)",
        "evo2_7b_8kb": "Evo 2 7B-base (8 kb ctrl)",
        "mdna2": "mdna2 #659 (8 kb, 8.6e19)",
        "evo2_1b": "Evo 2 1B-base (16 kb, ~6.0e21)",
    }

    flops_by_key = {
        "mdna2": float(flops_doc["models"]["mdna2_exp659"]["train_flops"]),
        "evo2_1b": float(flops_doc["models"]["evo2_1b"]["train_flops"]),
        "evo2_7b": float(flops_doc["models"]["evo2_7b"]["train_flops"]),
        "carbon_a_1.2b": float(flops_doc["models"]["carbon_a_1.2b"]["pretrain_flops_6nd"])
        + float(flops_doc["models"]["carbon_a_1.2b"]["sft_flops_6nd_per_epoch"]),
    }

    render_overview_figure(
        summaries,
        display_labels=display_labels,
        out_svg=args.assets_dir / "cds_ladder_overview.svg",
        out_png=args.preview_dir / "cds_ladder_overview.png",
    )
    render_diagnostics_figure(
        summaries,
        display_labels=display_labels,
        flops_by_key=flops_by_key,
        out_svg=args.assets_dir / "cds_ladder_diagnostics.svg",
        out_png=args.preview_dir / "cds_ladder_diagnostics.png",
    )
    render_calibration_and_slices_figure(
        step4a,
        summaries,
        out_svg=args.assets_dir / "cds_ladder_calibration_and_slices.svg",
        out_png=args.preview_dir / "cds_ladder_calibration_and_slices.png",
    )
    print("Rendered 3 SVG figures and 3 PNG previews cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
