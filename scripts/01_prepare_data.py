#!/usr/bin/env python3
"""Step 1: Cache MedFrameQA metadata, deduplicate by video_id, sample, download frames, and compute visual dynamics."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data_loader import (
    download_sampled_images,
    fetch_medframeqa_api_metadata,
    load_config,
    load_medframeqa_parquet,
    resolve_repo_path,
    save_manifest,
    stratified_sample_medframeqa,
)
from src.visual_dynamics import compute_sequence_dynamics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare MedFrameQA multi-frame manifest.")
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "pilot_config.yaml",
        help="Path to YAML configuration file.",
    )
    parser.add_argument("--sample-size", type=int, default=None, help="Override config sample_size.")
    parser.add_argument("--seed", type=int, default=None, help="Override config seed.")
    parser.add_argument(
        "--source",
        choices=["api_stratified", "parquet"],
        default=None,
        help="Override dataset source_mode.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    repo_root = Path(cfg["_repo_root"])
    ds_cfg = cfg["dataset"]

    raw_dir = resolve_repo_path(repo_root, ds_cfg["raw_dir"])
    processed_dir = resolve_repo_path(repo_root, ds_cfg["processed_dir"])
    manifest_path = processed_dir / ds_cfg["manifest_filename"]
    checksum_path = processed_dir / ds_cfg["checksum_filename"]
    meta_path = processed_dir / "manifest_meta.json"

    sample_size = args.sample_size if args.sample_size is not None else int(ds_cfg["sample_size"])
    seed = args.seed if args.seed is not None else int(ds_cfg["seed"])
    source_mode = args.source or str(ds_cfg.get("source_mode", "api_stratified"))
    dedup = bool(ds_cfg.get("deduplicate_by_video_id", True))
    stratify_by = list(ds_cfg.get("stratify_by", ["system", "modality"]))

    print(f"Fetching {ds_cfg['repo_id']} ({ds_cfg['split']}) via source_mode='{source_mode}'...")
    if source_mode == "parquet":
        rows = load_medframeqa_parquet(repo_id=ds_cfg["repo_id"], split=ds_cfg["split"], raw_dir=raw_dir)
    else:
        rows = fetch_medframeqa_api_metadata(
            repo_id=ds_cfg["repo_id"], split=ds_cfg["split"], raw_dir=raw_dir
        )

    print(f"Loaded {len(rows)} total rows. Deduplicating by video_id={dedup} & stratifying N={sample_size}...")
    images_dir = raw_dir / "images"
    images_rel_prefix = images_dir.relative_to(repo_root).as_posix()

    chosen_raw, manifest_items = stratified_sample_medframeqa(
        rows=rows,
        sample_size=sample_size,
        seed=seed,
        stratify_by=stratify_by,
        deduplicate_videos=dedup,
        images_rel_prefix=images_rel_prefix,
    )

    print(f"Downloading genuine frame JPEGs for {len(chosen_raw)} sampled items into {images_dir}...")
    rel_paths_by_id = download_sampled_images(
        sampled_rows=chosen_raw,
        images_dir=images_dir,
        images_rel_prefix=images_rel_prefix,
        max_workers=6,
    )

    print("Computing real cross-frame visual redundancy (R_seq) and change energy (E_delta)...")
    for item in manifest_items:
        iid = item["item_id"]
        item["image_paths"] = rel_paths_by_id[iid]
        item["num_frames"] = len(item["image_paths"])
        abs_imgs = [resolve_repo_path(repo_root, p) for p in item["image_paths"]]
        dyn = compute_sequence_dynamics(abs_imgs)
        item["mean_redundancy"] = dyn["mean_redundancy"]
        item["min_redundancy"] = dyn["min_redundancy"]
        item["mean_change_energy"] = dyn["mean_change_energy"]
        item["peak_change_energy"] = dyn["peak_change_energy"]

    unique_videos = len({it["video_id"] for it in manifest_items})
    digest = save_manifest(
        items=manifest_items,
        manifest_path=manifest_path,
        checksum_path=checksum_path,
        meta_path=meta_path,
        meta={
            "repo_id": ds_cfg["repo_id"],
            "split": ds_cfg["split"],
            "source_mode": source_mode,
            "total_source_rows": len(rows),
            "sample_size": len(manifest_items),
            "unique_video_ids": unique_videos,
            "deduplicate_by_video_id": dedup,
            "seed": seed,
            "stratify_by": stratify_by,
        },
    )

    print(f"Saved {len(manifest_items)} items ({unique_videos} unique video_ids) -> {manifest_path}")
    print(f"Manifest SHA-256: {digest}")
    print(f"System distribution:   {dict(sorted(Counter(x['system'] for x in manifest_items).items()))}")
    print(f"Modality distribution: {dict(sorted(Counter(x['modality'] for x in manifest_items).items()))}")
    print(f"Order-explicit count:  {sum(1 for x in manifest_items if x['order_explicit'])} / {len(manifest_items)}")


if __name__ == "__main__":
    main()
