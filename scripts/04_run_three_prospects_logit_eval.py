#!/usr/bin/env python3
"""Step 4: Single-forward-pass exact choice-logit evaluation across 8 conditions (3 prospects)."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data_loader import load_config, load_manifest, resolve_repo_path, verify_manifest_checksum
from src.logit_evaluator import (
    ALL_8_CONDITIONS,
    HuggingFaceLogitRunner,
    MockLogitRunner,
    build_logit_perturbation,
    run_logit_condition_with_checkpointing,
)
from src.model_runner import count_completed_ids


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run 3-prospect zero-truncation logit evaluation.")
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "pilot_config.yaml",
        help="Path to YAML config.",
    )
    parser.add_argument("--model", type=str, default=None, help="HuggingFace model ID.")
    parser.add_argument(
        "--conditions",
        nargs="+",
        choices=list(ALL_8_CONDITIONS),
        default=None,
        help="Subset of conditions (defaults to all 8).",
    )
    parser.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    parser.add_argument("--load-in-4bit", action="store_true", help="Enable 4-bit NF4 quantization.")
    parser.add_argument("--redundancy-threshold", type=float, default=0.65, help="DRAMA pruning NCC threshold.")
    parser.add_argument("--limit", type=int, default=None, help="Optional item cap per condition.")
    parser.add_argument("--mock", action="store_true", help="Run deterministic CPU mock logit runner.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    repo_root = Path(cfg["_repo_root"])
    ds_cfg = cfg["dataset"]
    model_cfg = cfg["model"]
    eval_cfg = cfg["evaluation"]

    processed_dir = resolve_repo_path(repo_root, ds_cfg["processed_dir"])
    manifest_path = processed_dir / ds_cfg["manifest_filename"]
    checksum_path = processed_dir / ds_cfg["checksum_filename"]

    manifest_sha256 = verify_manifest_checksum(manifest_path, checksum_path)
    items = load_manifest(manifest_path)
    print(f"Verified manifest ({len(items)} items, SHA-256: {manifest_sha256[:16]}...).")

    conditions = args.conditions or list(ALL_8_CONDITIONS)
    perturbed = {
        cond: [
            build_logit_perturbation(
                item=it,
                condition=cond,
                all_items=items,
                repo_root=repo_root,
                redundancy_threshold=args.redundancy_threshold,
            )
            for it in items
        ]
        for cond in conditions
    }

    model_id = args.model or str(model_cfg["model_id"])
    if args.mock:
        runner = MockLogitRunner(base_model_name=model_id, seed=int(model_cfg.get("mock_seed", 42)))
    else:
        runner = HuggingFaceLogitRunner(
            model_id=model_id,
            torch_dtype=args.dtype,
            load_in_4bit=bool(args.load_in_4bit),
            device_map=str(model_cfg.get("device_map", "auto")),
        )

    logits_dir = resolve_repo_path(repo_root, eval_cfg["results_dir"]) / "logits"
    total_items = 0
    done_items = 0
    for cond in conditions:
        sub = perturbed[cond][: args.limit] if args.limit is not None else perturbed[cond]
        total_items += len(sub)
        done_items += count_completed_ids(logits_dir, runner.model_name, cond, [p.item_id for p in sub])

    print(f"Logit queue: {done_items}/{total_items} done, {total_items - done_items} pending.", flush=True)
    gp = {"total": total_items, "done": done_items, "run_done": 0, "start_time": time.perf_counter()}

    for cond in conditions:
        out_p = run_logit_condition_with_checkpointing(
            runner=runner,
            perturbed_items=perturbed[cond],
            condition=cond,
            logits_dir=logits_dir,
            manifest_sha256=manifest_sha256,
            limit=args.limit,
            global_progress=gp,
        )
        print(f"Completed logit condition '{cond}' -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
