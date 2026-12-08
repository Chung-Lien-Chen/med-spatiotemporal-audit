"""Dataset loading, video_id deduplication, stratified sampling, and SHA-256 manifest management."""

from __future__ import annotations

import hashlib
import json
import random
import re
import time
import urllib.error
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import yaml

ORDER_EXPLICIT_RE = re.compile(
    r"\b("
    r"first|second|third|fourth|fifth|initial|later[- ]stage|subsequent|"
    r"follow[- ]up|prior|progression|progressing|progressive|before|after|"
    r"sequence|earlier|over\s+time|image\s*[1-5]|frame\s*[1-5]"
    r")\b",
    re.IGNORECASE,
)


def load_config(config_path: Path) -> Dict[str, Any]:
    """Load YAML configuration and resolve repository root."""
    cfg_path = Path(config_path).resolve()
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    repo_root = cfg_path.parent.parent if cfg_path.parent.name == "configs" else cfg_path.parent
    cfg["_repo_root"] = str(repo_root)
    return cfg


def resolve_repo_path(repo_root: Path, rel_or_abs: str | Path) -> Path:
    """Resolve a path relative to repo_root unless already absolute."""
    p = Path(rel_or_abs)
    return p if p.is_absolute() else (Path(repo_root) / p)


def _safe_filename(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text.strip())


def normalize_options_and_label(raw_options: Any, raw_answer: Any) -> Tuple[Dict[str, str], str]:
    """Normalize MedFrameQA options (list or dict) and answer key into {LETTER: text} and LETTER."""
    letters = "ABCDEFGHIJ"
    if isinstance(raw_options, str):
        raw_options = json.loads(raw_options)

    if isinstance(raw_options, dict):
        opts = dict(sorted((str(k).strip().upper(), str(v).strip()) for k, v in raw_options.items()))
    elif isinstance(raw_options, list):
        opts = {letters[i]: str(v).strip() for i, v in enumerate(raw_options) if i < len(letters)}
    else:
        raise TypeError(f"Unsupported options type: {type(raw_options)}")

    ans = str(raw_answer).strip().upper()
    if ans in opts:
        label = ans
    elif ans.isdigit() and int(ans) < len(letters) and letters[int(ans)] in opts:
        label = letters[int(ans)]
    else:
        # Match answer text if answer was stored as option text
        matched = [k for k, v in opts.items() if v.strip().lower() == ans.lower()]
        label = matched[0] if matched else ans[:1]
    return opts, label


def detect_order_explicit(question: str, reasoning_chain: str = "") -> bool:
    """Detect whether the question explicitly references temporal or frame-indexed ordering."""
    # Primarily inspect the clinical question itself so annotation reflects prompt-visible cues
    return bool(ORDER_EXPLICIT_RE.search(question or ""))


def _http_get_bytes(url: str, timeout: int = 30, retries: int = 4) -> bytes:
    """Fetch URL bytes with exponential backoff on transient HTTP/network errors."""
    last_err: Optional[Exception] = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "med-spatiotemporal-audit/0.1"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError) as exc:
            last_err = exc
            wait_s = min(8.0, 0.8 * (2**attempt))
            time.sleep(wait_s)
    raise RuntimeError(f"Failed to fetch {url} after {retries} attempts: {last_err}")


def fetch_medframeqa_api_metadata(
    repo_id: str = "SuhaoYu1020/MedFrameQA",
    split: str = "test",
    raw_dir: Path = Path("data/raw"),
    page_size: int = 100,
) -> List[Dict[str, Any]]:
    """Fetch and locally cache all MedFrameQA rows + transient image URLs via HF datasets-server."""
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    cache_path = raw_dir / f"medframeqa_{split}_api_cache.jsonl"

    if cache_path.exists():
        cached: List[Dict[str, Any]] = []
        with cache_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    cached.append(json.loads(line))
        if cached:
            return cached

    size_url = f"https://datasets-server.huggingface.co/size?dataset={repo_id}"
    size_info = json.loads(_http_get_bytes(size_url).decode("utf-8"))
    total_rows = 2851
    for sp in size_info.get("size", {}).get("splits", []):
        if sp.get("split") == split:
            total_rows = int(sp.get("num_rows", total_rows))
            break

    rows: List[Dict[str, Any]] = []
    for offset in range(0, total_rows, page_size):
        page_url = (
            f"https://datasets-server.huggingface.co/rows?dataset={repo_id}"
            f"&config=default&split={split}&offset={offset}&length={page_size}"
        )
        payload = json.loads(_http_get_bytes(page_url, timeout=30).decode("utf-8"))
        for entry in payload.get("rows", []):
            row = entry["row"]
            img_srcs = []
            for k in ("image_1", "image_2", "image_3", "image_4", "image_5"):
                img_obj = row.get(k)
                if isinstance(img_obj, dict) and img_obj.get("src"):
                    img_srcs.append(img_obj["src"])
            rows.append(
                {
                    "question_id": str(row["question_id"]),
                    "video_id": str(row.get("video_id", "")),
                    "system": str(row.get("system", "Unknown")),
                    "organ": str(row.get("organ", "Unknown")),
                    "modality": str(row.get("modality", "Unknown")),
                    "keyword": str(row.get("keyword", "")),
                    "question": str(row["question"]),
                    "options": row["options"],
                    "correct_answer": str(row["correct_answer"]),
                    "reasoning_chain": str(row.get("reasoning_chain", "")),
                    "image_srcs": img_srcs,
                }
            )
        time.sleep(0.05)

    tmp_path = cache_path.with_suffix(".jsonl.part")
    with tmp_path.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp_path.replace(cache_path)
    return rows


def load_medframeqa_parquet(
    repo_id: str = "SuhaoYu1020/MedFrameQA",
    split: str = "test",
    raw_dir: Path = Path("data/raw"),
) -> List[Dict[str, Any]]:
    """Load full MedFrameQA via HuggingFace datasets/parquet and extract frame JPEGs locally."""
    from datasets import load_dataset  # type: ignore

    raw_dir = Path(raw_dir)
    images_dir = raw_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    ds = load_dataset(repo_id, split=split, cache_dir=str(raw_dir / "hf_cache"))
    rows: List[Dict[str, Any]] = []
    for row in ds:
        qid = str(row["question_id"])
        safe_id = _safe_filename(qid)
        local_paths: List[str] = []
        for idx, k in enumerate(("image_1", "image_2", "image_3", "image_4", "image_5"), start=1):
            img = row.get(k)
            if img is not None:
                out_p = images_dir / f"{safe_id}_f{idx}.jpg"
                if not out_p.exists():
                    img.convert("RGB").save(out_p, format="JPEG", quality=95)
                local_paths.append(out_p.as_posix())
        rows.append(
            {
                "question_id": qid,
                "video_id": str(row.get("video_id", "")),
                "system": str(row.get("system", "Unknown")),
                "organ": str(row.get("organ", "Unknown")),
                "modality": str(row.get("modality", "Unknown")),
                "keyword": str(row.get("keyword", "")),
                "question": str(row["question"]),
                "options": row["options"],
                "correct_answer": str(row["correct_answer"]),
                "reasoning_chain": str(row.get("reasoning_chain", "")),
                "local_image_paths": local_paths,
                "num_frames": len(local_paths),
            }
        )
    return rows


def deduplicate_by_video_id(rows: Sequence[Dict[str, Any]], seed: int = 42) -> List[Dict[str, Any]]:
    """Select strictly 1 multi-frame question per unique video_id to prevent cluster leakage."""
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        vid = str(r.get("video_id") or r["question_id"])
        grouped[vid].append(r)

    rng = random.Random(seed)
    selected: List[Dict[str, Any]] = []
    for vid in sorted(grouped.keys()):
        bucket = sorted(grouped[vid], key=lambda x: str(x["question_id"]))
        # Filter to multi-frame items if available
        multi = [
            x
            for x in bucket
            if len(x.get("image_srcs") or x.get("local_image_paths") or []) >= 2
            or int(x.get("num_frames", 0)) >= 2
        ]
        pool = multi if multi else bucket
        rng.shuffle(pool)
        # Deterministic pick, favoring order-explicit prompts in alternating fashion for balance
        selected.append(pool[0])

    selected.sort(key=lambda x: str(x["question_id"]))
    return selected


def _largest_remainder_allocation(
    strata_counts: Dict[Tuple[str, ...], int],
    target_total: int,
) -> Dict[Tuple[str, ...], int]:
    """Allocate target_total across strata using Hamilton Largest Remainder method."""
    total_available = sum(strata_counts.values())
    if target_total >= total_available:
        return dict(strata_counts)

    keys = sorted(strata_counts.keys())
    alloc: Dict[Tuple[str, ...], int] = {k: 0 for k in keys}

    if target_total >= len(keys):
        for k in keys:
            alloc[k] = 1
        remaining = target_total - len(keys)
    else:
        by_size = sorted(keys, key=lambda k: (-strata_counts[k], k))
        for k in by_size[:target_total]:
            alloc[k] = 1
        return alloc

    capacities = {k: strata_counts[k] - alloc[k] for k in keys}
    total_cap = sum(capacities.values())
    if total_cap == 0 or remaining <= 0:
        return alloc

    exact_shares = {k: (capacities[k] / total_cap) * remaining for k in keys}
    floors = {k: min(capacities[k], int(exact_shares[k])) for k in keys}
    for k in keys:
        alloc[k] += floors[k]

    leftover = target_total - sum(alloc.values())
    remainders = sorted(keys, key=lambda k: (-(exact_shares[k] - floors[k]), -capacities[k], k))
    for k in remainders:
        if leftover <= 0:
            break
        if alloc[k] < strata_counts[k]:
            alloc[k] += 1
            leftover -= 1

    if leftover > 0:
        for k in keys:
            while leftover > 0 and alloc[k] < strata_counts[k]:
                alloc[k] += 1
                leftover -= 1

    return alloc


def download_sampled_images(
    sampled_rows: Sequence[Dict[str, Any]],
    images_dir: Path,
    images_rel_prefix: str = "data/raw/images",
    max_workers: int = 6,
) -> Dict[str, List[str]]:
    """Download genuine frame JPEGs for sampled rows once into images_dir."""
    images_dir = Path(images_dir)
    images_dir.mkdir(parents=True, exist_ok=True)
    prefix_posix = Path(images_rel_prefix).as_posix().rstrip("/")

    rel_paths_by_id: Dict[str, List[str]] = {}
    tasks: List[Tuple[str, str, Path]] = []

    for row in sampled_rows:
        qid = str(row["question_id"])
        safe_id = _safe_filename(qid)
        if row.get("local_image_paths"):
            rel_paths_by_id[qid] = [
                f"{prefix_posix}/{Path(p).name}" for p in row["local_image_paths"]
            ]
            continue

        srcs = list(row.get("image_srcs", []))
        rel_list: List[str] = []
        for idx, url in enumerate(srcs, start=1):
            fname = f"{safe_id}_f{idx}.jpg"
            dest = images_dir / fname
            rel_list.append(f"{prefix_posix}/{fname}")
            if not dest.exists() or dest.stat().st_size == 0:
                tasks.append((qid, url, dest))
        rel_paths_by_id[qid] = rel_list

    if tasks:
        def _fetch_one(item: Tuple[str, str, Path]) -> str:
            _, url, dest = item
            data = _http_get_bytes(url, timeout=30, retries=4)
            tmp = dest.with_suffix(".jpg.part")
            tmp.write_bytes(data)
            tmp.replace(dest)
            return dest.name

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [pool.submit(_fetch_one, t) for t in tasks]
            for fut in as_completed(futs):
                fut.result()

    return rel_paths_by_id


def stratified_sample_medframeqa(
    rows: Sequence[Dict[str, Any]],
    sample_size: int = 200,
    seed: int = 42,
    stratify_by: Sequence[str] = ("system", "modality"),
    deduplicate_videos: bool = True,
    images_rel_prefix: str = "data/raw/images",
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Deduplicate by video_id and stratify multi-frame MedFrameQA items.

    Returns:
        (selected_raw_rows, normalized_manifest_items_without_image_download)
    """
    if not rows:
        return [], []

    # Require >= 2 frames so all spatiotemporal perturbations (shuffle, single-frame, diff) are valid
    multi_rows = [
        r
        for r in rows
        if len(r.get("image_srcs") or r.get("local_image_paths") or []) >= 2
        or int(r.get("num_frames", 0)) >= 2
    ]
    pool_rows = multi_rows if multi_rows else list(rows)
    if deduplicate_videos:
        pool_rows = deduplicate_by_video_id(pool_rows, seed=seed)

    pool_rows = sorted(pool_rows, key=lambda r: str(r["question_id"]))
    active_cols = [c for c in stratify_by if c in pool_rows[0]]

    grouped: Dict[Tuple[str, ...], List[Dict[str, Any]]] = defaultdict(list)
    for row in pool_rows:
        key = tuple(str(row.get(c, "Unknown")) for c in active_cols) if active_cols else ("all",)
        grouped[key].append(row)

    strata_counts = {k: len(v) for k, v in grouped.items()}
    target_n = min(sample_size, len(pool_rows)) if sample_size > 0 else len(pool_rows)
    alloc = _largest_remainder_allocation(strata_counts, target_n)

    rng = random.Random(seed)
    chosen_raw: List[Tuple[Tuple[str, ...], Dict[str, Any]]] = []
    for stratum_key in sorted(grouped.keys()):
        bucket = list(grouped[stratum_key])
        rng.shuffle(bucket)
        for item in bucket[: alloc.get(stratum_key, 0)]:
            chosen_raw.append((stratum_key, item))

    chosen_raw.sort(key=lambda pair: str(pair[1]["question_id"]))

    prefix_posix = Path(images_rel_prefix).as_posix().rstrip("/")
    manifest: List[Dict[str, Any]] = []
    raw_selected: List[Dict[str, Any]] = []
    for stratum_key, row in chosen_raw:
        raw_selected.append(row)
        qid = str(row["question_id"])
        safe_id = _safe_filename(qid)
        n_frames = len(row.get("image_srcs") or row.get("local_image_paths") or [])
        if n_frames == 0:
            n_frames = int(row.get("num_frames", 0))

        if row.get("local_image_paths"):
            image_paths = [f"{prefix_posix}/{Path(p).name}" for p in row["local_image_paths"]]
        else:
            image_paths = [f"{prefix_posix}/{safe_id}_f{i}.jpg" for i in range(1, n_frames + 1)]

        options, label = normalize_options_and_label(row["options"], row["correct_answer"])
        q_text = str(row["question"]).strip()
        r_chain = str(row.get("reasoning_chain", "")).strip()

        manifest.append(
            {
                "item_id": qid,
                "video_id": str(row.get("video_id", "")),
                "system": str(row.get("system", "Unknown")),
                "organ": str(row.get("organ", "Unknown")),
                "modality": str(row.get("modality", "Unknown")),
                "keyword": str(row.get("keyword", "")),
                "question": q_text,
                "options": options,
                "label": label,
                "reasoning_chain": r_chain,
                "num_frames": len(image_paths),
                "order_explicit": detect_order_explicit(q_text, r_chain),
                "image_paths": image_paths,
                "stratum": "|".join(stratum_key),
            }
        )

    return raw_selected, manifest


def compute_file_sha256(file_path: Path) -> str:
    """Compute hex SHA-256 checksum of a file."""
    h = hashlib.sha256()
    with Path(file_path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def save_manifest(
    items: Sequence[Dict[str, Any]],
    manifest_path: Path,
    checksum_path: Path,
    meta_path: Optional[Path] = None,
    meta: Optional[Dict[str, Any]] = None,
) -> str:
    """Write deterministic JSONL manifest and SHA-256 checksum file."""
    manifest_path = Path(manifest_path)
    checksum_path = Path(checksum_path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    checksum_path.parent.mkdir(parents=True, exist_ok=True)

    with manifest_path.open("w", encoding="utf-8", newline="\n") as f:
        for item in items:
            f.write(json.dumps(item, sort_keys=True, ensure_ascii=False) + "\n")

    digest = compute_file_sha256(manifest_path)
    checksum_path.write_text(f"{digest}  {manifest_path.name}\n", encoding="utf-8", newline="\n")

    if meta_path is not None:
        meta_obj = dict(meta or {})
        meta_obj["manifest_sha256"] = digest
        meta_obj["num_items"] = len(items)
        meta_obj["manifest_file"] = manifest_path.name
        Path(meta_path).write_text(
            json.dumps(meta_obj, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )

    return digest


def verify_manifest_checksum(manifest_path: Path, checksum_path: Path) -> str:
    """Verify manifest SHA-256 matches checksum_path; raise ValueError on mismatch."""
    manifest_path = Path(manifest_path)
    checksum_path = Path(checksum_path)
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest file not found: {manifest_path}")
    if not checksum_path.exists():
        raise FileNotFoundError(f"Checksum file not found: {checksum_path}")

    expected = checksum_path.read_text(encoding="utf-8").strip().split()[0].lower()
    actual = compute_file_sha256(manifest_path).lower()
    if actual != expected:
        raise ValueError(
            f"Manifest SHA-256 mismatch for {manifest_path.name}: expected {expected}, got {actual}"
        )
    return actual


def load_manifest(
    manifest_path: Path, checksum_path: Optional[Path] = None
) -> List[Dict[str, Any]]:
    """Load manifest items, optionally verifying SHA-256 checksum first."""
    manifest_path = Path(manifest_path)
    if checksum_path is not None:
        verify_manifest_checksum(manifest_path, checksum_path)

    items: List[Dict[str, Any]] = []
    with manifest_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items
