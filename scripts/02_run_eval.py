#!/usr/bin/env python3
"""Step 2: Build 6 spatiotemporal perturbations (including diff maps) and run checkpointed inference."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data_loader import load_config, load_manifest, resolve_repo_path, verify_manifest_checksum
from src.model_runner import (
    HuggingFaceMLLMRunner,
    MockMLLMRunner,
    count_completed_ids,
    run_condition_with_checkpointing,
)
from src.perturbations import CONDITIONS, build_all_perturbations, write_perturbation_audit


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run MedFrame-Audit spatiotemporal evaluation.")
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "pilot_config.yaml",
        help="Path to YAML configuration file.",
    )
    parser.add_argument("--model", type=str, default=None, help="Override model_id in config.")
    parser.add_argument(
        "--conditions",
        nargs="+",
        choices=list(CONDITIONS),
        default=None,
        help="Subset of conditions to evaluate.",
    )
    parser.add_argument(
        "--mask-mode",
        choices=["omit", "gray_placeholder"],
        default=None,
        help="Override text_only mask_mode.",
    )
    parser.add_argument(
        "--single-frame-policy",
        choices=["first", "middle", "last"],
        default=None,
        help="Override single_frame selection policy.",
    )
    parser.add_argument("--load-in-4bit", action="store_true", help="Use 4-bit bitsandbytes quantization.")
    parser.add_argument(
        "--dtype",
        choices=["bfloat16", "float16", "float32"],
        default=None,
        help="Override torch_dtype for HuggingFace inference.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=None,
        help="Override max_new_tokens for HuggingFace inference.",
    )
    parser.add_argument("--mock", action="store_true", help="Run deterministic CPU mock inference.")
    parser.add_argument("--limit", type=int, default=None, help="Optional cap per condition.")
    parser.add_argument(
        "--backup-dir",
        type=Path,
        default=None,
        help="Optional persistent backup directory (e.g. Google Drive) to mirror JSONL checkpoints.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    repo_root = Path(cfg["_repo_root"])

    ds_cfg = cfg["dataset"]
    pert_cfg = cfg["perturbations"]
    model_cfg = cfg["model"]
    eval_cfg = cfg["evaluation"]

    processed_dir = resolve_repo_path(repo_root, ds_cfg["processed_dir"])
    manifest_path = processed_dir / ds_cfg["manifest_filename"]
    checksum_path = processed_dir / ds_cfg["checksum_filename"]

    manifest_sha256 = verify_manifest_checksum(manifest_path, checksum_path)
    items = load_manifest(manifest_path)
    print(f"Verified manifest ({len(items)} items, SHA-256: {manifest_sha256[:16]}...).")

    conditions = args.conditions or list(pert_cfg.get("conditions", CONDITIONS))
    mask_mode = args.mask_mode or str(pert_cfg.get("mask_mode", "omit"))
    sf_policy = args.single_frame_policy or str(pert_cfg.get("single_frame_policy", "middle"))

    perturbed = build_all_perturbations(
        items=items,
        repo_root=repo_root,
        conditions=conditions,
        mask_mode=mask_mode,
        single_frame_policy=sf_policy,
        gray_dir=processed_dir / "gray_placeholders",
        diff_dir=processed_dir / "diff_maps",
        gray_value=int(pert_cfg.get("gray_value", 128)),
        mismatch_key=str(pert_cfg.get("mismatch_key", "system")),
        mismatch_seed=int(pert_cfg.get("mismatch_seed", 42)),
        shuffle_seed=int(pert_cfg.get("shuffle_seed", 42)),
    )

    audit_path = processed_dir / "perturbation_audit.jsonl"
    write_perturbation_audit(perturbed, audit_path)
    print(f"Wrote perturbation audit trail -> {audit_path}")

    model_id = args.model or str(model_cfg["model_id"])
    if args.mock:
        runner = MockMLLMRunner(base_model_name=model_id, seed=int(model_cfg.get("mock_seed", 42)))
    else:
        runner = HuggingFaceMLLMRunner(
            model_id=model_id,
            torch_dtype=args.dtype or str(model_cfg.get("torch_dtype", "bfloat16")),
            load_in_4bit=bool(args.load_in_4bit or model_cfg.get("load_in_4bit", False)),
            device_map=str(model_cfg.get("device_map", "auto")),
            max_new_tokens=(
                int(args.max_new_tokens)
                if args.max_new_tokens is not None
                else int(model_cfg.get("max_new_tokens", 512))
            ),
            do_sample=bool(model_cfg.get("do_sample", False)),
            temperature=float(model_cfg.get("temperature", 0.0)),
        )

    raw_results_dir = resolve_repo_path(repo_root, eval_cfg["results_dir"]) / "raw"

    total_items = 0
    done_items = 0
    for cond in conditions:
        subset = perturbed[cond][: args.limit] if args.limit is not None else perturbed[cond]
        total_items += len(subset)
        done_items += count_completed_ids(
            raw_results_dir, runner.model_name, cond, [p.item_id for p in subset]
        )

    pending_items = total_items - done_items
    print(
        f"Evaluation queue: {done_items}/{total_items} already completed "
        f"({done_items / max(1, total_items) * 100:.1f}%), {pending_items} pending across {len(conditions)} conditions.",
        flush=True,
    )
    if args.backup_dir:
        print(f"Persistent checkpoint mirror enabled -> {args.backup_dir}", flush=True)

    global_progress = {
        "total": total_items,
        "done": done_items,
        "run_done": 0,
        "start_time": time.perf_counter(),
    }

    for cond in conditions:
        out_path = run_condition_with_checkpointing(
            runner=runner,
            perturbed_items=perturbed[cond],
            condition=cond,
            raw_results_dir=raw_results_dir,
            manifest_sha256=manifest_sha256,
            limit=args.limit,
            global_progress=global_progress,
            backup_dir=args.backup_dir,
        )
        print(f"Completed '{cond}' -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
