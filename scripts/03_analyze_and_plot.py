#!/usr/bin/env python3
"""Step 3: Statistical evaluation, RL split export, 300 DPI plots, and summary_report.md."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data_loader import load_config, load_manifest, resolve_repo_path
from src.metrics import (
    compute_all_metrics,
    export_rl_shortcut_hardened_splits,
    load_condition_predictions,
    save_metrics,
)
from src.model_runner import sanitize_model_name
from src.perturbations import CONDITIONS
from src.visualize import generate_all_figures, generate_summary_report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze MedFrame-Audit predictions and generate figures.")
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "pilot_config.yaml",
        help="Path to YAML configuration file.",
    )
    parser.add_argument("--model", type=str, default=None, help="Model ID used during evaluation.")
    parser.add_argument("--mock", action="store_true", help="Analyze --mock predictions.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    repo_root = Path(cfg["_repo_root"])

    ds_cfg = cfg["dataset"]
    pert_cfg = cfg["perturbations"]
    model_cfg = cfg["model"]
    eval_cfg = cfg["evaluation"]
    vis_cfg = cfg["visualization"]

    base_model = args.model or str(model_cfg["model_id"])
    effective_model = f"mock-{sanitize_model_name(base_model)}" if args.mock else base_model

    processed_dir = resolve_repo_path(repo_root, ds_cfg["processed_dir"])
    manifest_path = processed_dir / ds_cfg["manifest_filename"]
    checksum_path = processed_dir / ds_cfg["checksum_filename"]
    manifest_items = load_manifest(manifest_path, checksum_path)

    meta_path = processed_dir / "manifest_meta.json"
    manifest_meta = (
        json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    )

    results_dir = resolve_repo_path(repo_root, eval_cfg["results_dir"])
    raw_dir = results_dir / "raw"
    metrics_path = results_dir / "metrics" / "summary_metrics.json"
    figures_dir = results_dir / "figures"
    report_path = results_dir / "summary_report.md"
    rl_split_path = processed_dir / "rl_shortcut_hardened_splits.json"

    conditions = list(pert_cfg.get("conditions", CONDITIONS))
    preds = load_condition_predictions(raw_dir, model_name=effective_model, conditions=conditions)

    metrics = compute_all_metrics(
        preds_by_condition=preds,
        meta={"manifest_sha256": manifest_meta.get("manifest_sha256", "")},
        n_resamples=int(eval_cfg.get("bootstrap_resamples", 1000)),
        confidence=float(eval_cfg.get("confidence_level", 0.95)),
        seed=int(eval_cfg.get("seed", 42)),
        num_qualitative_examples=int(eval_cfg.get("num_qualitative_examples", 5)),
    )

    common_ids = sorted(set.intersection(*(set(preds[c].keys()) for c in conditions)))
    rl_payload = export_rl_shortcut_hardened_splits(
        common_ids=common_ids,
        preds_by_condition=preds,
        manifest_items=manifest_items,
        split_ratios=list(eval_cfg.get("rl_split_ratios", [0.70, 0.15, 0.15])),
        seed=int(eval_cfg.get("seed", 42)),
        output_path=rl_split_path,
    )
    metrics["rl_split_summary"] = rl_payload["summary"]

    save_metrics(metrics, metrics_path)
    print(f"Saved metrics -> {metrics_path}")
    print(f"Exported RL shortcut-hardened splits -> {rl_split_path}")

    fig_paths = generate_all_figures(
        metrics=metrics,
        manifest_items=manifest_items,
        figures_dir=figures_dir,
        dpi=int(vis_cfg.get("dpi", 300)),
        formats=list(vis_cfg.get("formats", ["png", "pdf"])),
    )
    for fp in fig_paths:
        print(f"Generated figure: {fp}")

    generate_summary_report(
        metrics=metrics,
        manifest_meta=manifest_meta,
        rl_split_summary=rl_payload["summary"],
        report_path=report_path,
        figures_rel_dir="figures",
    )
    print(f"Generated report -> {report_path}")

    print("\n=== MedFrame-Audit Summary ===")
    for cond, cm in metrics["condition_metrics"].items():
        print(
            f"  {cond:18s}: {cm['accuracy']*100:5.1f}% "
            f"[{cm['ci_low']*100:5.1f}%, {cm['ci_high']*100:5.1f}%] "
            f"(parse_fail={cm['parse_failed_count']}/{cm['n']})"
        )
    diag = metrics["diagnostics"]
    print(f"  Text Shortcut Rate        : {diag['text_shortcut_rate']['value']*100:5.1f}%")
    print(f"  Single-Frame Shortcut Rate: {diag['single_frame_shortcut_rate']['value']*100:5.1f}%")
    print(f"  True Multi-Frame Synthesis: {diag['true_multiframe_synthesis_rate']['value']*100:5.1f}%")
    print(f"  Order Blindness (Explicit): {diag['order_blindness_explicit']['value']*100:5.1f}%")
    print(f"  Last-Frame Blindness      : {diag['partial_contradiction_blindness_rate']['value']*100:5.1f}%")


if __name__ == "__main__":
    main()
