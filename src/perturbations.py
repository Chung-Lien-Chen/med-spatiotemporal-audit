"""Progressive Spatiotemporal Cue Removal & Difference-Map perturbations for MedFrameQA."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from PIL import Image

from src.visual_dynamics import create_diff_salience_map

CONDITIONS: Tuple[str, ...] = (
    "full_ordered",
    "text_only",
    "single_frame",
    "shuffled_order",
    "frame_mismatched",
    "diff_augmented",
)


@dataclass(frozen=True)
class PerturbedItem:
    """Single multi-frame clinical item under one of the 6 diagnostic conditions."""

    item_id: str
    video_id: str
    condition: str
    question_text: str
    options_text: str
    prompt_body: str
    image_paths: Tuple[str, ...]
    original_num_frames: int
    active_num_frames: int
    frame_order_indices: Tuple[int, ...]
    order_was_changed: bool
    order_explicit: bool
    single_frame_idx: Optional[int]
    mismatched_source_id: Optional[str]
    mismatched_source_system: Optional[str]
    diff_map_path: Optional[str]
    mean_redundancy: float
    mean_change_energy: float
    mask_mode: str
    label: str
    options: Dict[str, str]
    system: str
    organ: str
    modality: str

    def to_audit_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["image_paths"] = list(self.image_paths)
        d["frame_order_indices"] = list(self.frame_order_indices)
        return d


def format_options(options: Dict[str, str]) -> str:
    """Format answer choices deterministically across all conditions."""
    return "\n".join(f"({k}) {v}" for k, v in sorted(options.items()))


def _deterministic_int(key: str) -> int:
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def deterministic_derangement(n: int, seed_key: str) -> List[int]:
    """Return a guaranteed non-identity derangement pi(i) != i for all i when n >= 2."""
    if n <= 1:
        return list(range(n))
    if n == 2:
        return [1, 0]

    # Build Sattolo-style cyclic permutation -> guaranteed derangement (pi(i) != i for all i)
    perm = list(range(n))
    for i in range(n - 1, 0, -1):
        j = _deterministic_int(f"{seed_key}:sattolo:{i}") % i
        perm[i], perm[j] = perm[j], perm[i]
    return perm


def select_single_frame_index(n: int, policy: str = "middle") -> int:
    """Select representative single frame index under the configured policy."""
    if n <= 1:
        return 0
    if policy == "first":
        return 0
    if policy == "last":
        return n - 1
    if policy == "middle":
        return n // 2
    raise ValueError(f"Unknown single_frame_policy '{policy}'. Expected first|middle|last.")


def get_or_create_gray_placeholder(
    src_image_path: Path,
    out_dir: Path,
    item_id: str,
    idx: int,
    gray_value: int = 128,
) -> Path:
    """Create and cache a solid gray RGB PNG matching src_image_path resolution."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_id = "".join(c if c.isalnum() or c in "._-" else "_" for c in item_id)
    out_path = out_dir / f"{safe_id}_f{idx}_gray.png"
    if out_path.exists():
        return out_path

    width, height = 512, 512
    src_path = Path(src_image_path)
    if src_path.exists():
        with Image.open(src_path) as im:
            width, height = im.size

    Image.new("RGB", (width, height), color=(gray_value, gray_value, gray_value)).save(
        out_path, format="PNG"
    )
    return out_path


def select_mismatched_donor_frame(
    item: Dict[str, Any],
    all_items: Sequence[Dict[str, Any]],
    mismatch_key: str = "system",
    seed: int = 42,
) -> Tuple[str, str, str]:
    """Deterministically select a single donor frame from a different clinical system and video."""
    item_group = str(item.get(mismatch_key, "Unknown"))
    item_vid = str(item.get("video_id", ""))
    candidates = [
        other
        for other in all_items
        if str(other["item_id"]) != str(item["item_id"])
        and str(other.get("video_id", "")) != item_vid
        and str(other.get(mismatch_key, "Unknown")) != item_group
        and len(other.get("image_paths", [])) > 0
    ]
    active_key = mismatch_key
    if not candidates and mismatch_key != "modality":
        active_key = "modality"
        item_group = str(item.get(active_key, "Unknown"))
        candidates = [
            other
            for other in all_items
            if str(other["item_id"]) != str(item["item_id"])
            and str(other.get(active_key, "Unknown")) != item_group
            and len(other.get("image_paths", [])) > 0
        ]

    if not candidates:
        raise ValueError(
            f"No mismatched donor item found for {item['item_id']} ({mismatch_key}={item_group})."
        )

    candidates = sorted(candidates, key=lambda r: str(r["item_id"]))
    donor = candidates[_deterministic_int(f"{seed}:{item['item_id']}") % len(candidates)]
    donor_frame = str(donor["image_paths"][-1])
    return donor_frame, str(donor["item_id"]), str(donor.get(active_key, "Unknown"))


def build_perturbation(
    item: Dict[str, Any],
    condition: str,
    all_items: Sequence[Dict[str, Any]],
    repo_root: Path,
    mask_mode: str = "omit",
    single_frame_policy: str = "middle",
    gray_dir: Optional[Path] = None,
    diff_dir: Optional[Path] = None,
    gray_value: int = 128,
    mismatch_key: str = "system",
    mismatch_seed: int = 42,
    shuffle_seed: int = 42,
) -> PerturbedItem:
    """Construct one PerturbedItem for any of the 6 diagnostic conditions."""
    if condition not in CONDITIONS:
        raise ValueError(f"Unknown condition '{condition}'. Expected one of {CONDITIONS}.")
    if mask_mode not in ("omit", "gray_placeholder"):
        raise ValueError(f"Unknown mask_mode '{mask_mode}'. Expected 'omit' or 'gray_placeholder'.")

    repo_root = Path(repo_root)
    q_text = str(item["question"]).strip()
    options = dict(item["options"])
    options_text = format_options(options)

    orig_rel = list(item.get("image_paths", []))
    orig_abs = [(Path(p) if Path(p).is_absolute() else repo_root / p).as_posix() for p in orig_rel]
    n_orig = len(orig_abs)

    order_indices = tuple(range(n_orig))
    order_was_changed = False
    single_frame_idx: Optional[int] = None
    mismatched_source_id: Optional[str] = None
    mismatched_source_system: Optional[str] = None
    diff_map_path: Optional[str] = None

    if condition == "full_ordered":
        active_imgs = tuple(orig_abs)

    elif condition == "text_only":
        if mask_mode == "omit":
            active_imgs = tuple()
            order_indices = tuple()
        else:
            target_gray_dir = (
                Path(gray_dir) if gray_dir is not None else (repo_root / "data/processed/gray_placeholders")
            )
            gray_paths = [
                get_or_create_gray_placeholder(
                    Path(p), target_gray_dir, str(item["item_id"]), i, gray_value=gray_value
                ).as_posix()
                for i, p in enumerate(orig_abs)
            ]
            active_imgs = tuple(gray_paths)

    elif condition == "single_frame":
        sf_idx = select_single_frame_index(n_orig, policy=single_frame_policy)
        single_frame_idx = sf_idx
        active_imgs = (orig_abs[sf_idx],) if n_orig > 0 else tuple()
        order_indices = (sf_idx,) if n_orig > 0 else tuple()

    elif condition == "shuffled_order":
        perm = deterministic_derangement(n_orig, f"{shuffle_seed}:{item['item_id']}")
        order_indices = tuple(perm)
        order_was_changed = perm != list(range(n_orig))
        active_imgs = tuple(orig_abs[i] for i in perm)

    elif condition == "frame_mismatched":
        donor_rel, donor_id, donor_sys = select_mismatched_donor_frame(
            item, all_items, mismatch_key=mismatch_key, seed=mismatch_seed
        )
        donor_abs = (Path(donor_rel) if Path(donor_rel).is_absolute() else repo_root / donor_rel).as_posix()
        # Preserve frames 1..K-1 intact and replace ONLY final frame K to test subtle late-frame blindness
        if n_orig >= 2:
            active_imgs = tuple(orig_abs[:-1] + [donor_abs])
        else:
            active_imgs = (donor_abs,)
        mismatched_source_id = donor_id
        mismatched_source_system = donor_sys

    else:  # diff_augmented
        target_diff_dir = (
            Path(diff_dir) if diff_dir is not None else (repo_root / "data/processed/diff_maps")
        )
        safe_id = "".join(c if c.isalnum() or c in "._-" else "_" for c in str(item["item_id"]))
        out_diff = target_diff_dir / f"{safe_id}_diff.png"
        diff_p = create_diff_salience_map([Path(p) for p in orig_abs], out_diff)
        diff_map_path = diff_p.as_posix()
        active_imgs = tuple(orig_abs + [diff_map_path])

    prompt_body = f"{q_text}\n\nAnswer Choices:\n{options_text}"
    return PerturbedItem(
        item_id=str(item["item_id"]),
        video_id=str(item.get("video_id", "")),
        condition=condition,
        question_text=q_text,
        options_text=options_text,
        prompt_body=prompt_body,
        image_paths=active_imgs,
        original_num_frames=n_orig,
        active_num_frames=len(active_imgs),
        frame_order_indices=order_indices,
        order_was_changed=order_was_changed,
        order_explicit=bool(item.get("order_explicit", False)),
        single_frame_idx=single_frame_idx,
        mismatched_source_id=mismatched_source_id,
        mismatched_source_system=mismatched_source_system,
        diff_map_path=diff_map_path,
        mean_redundancy=float(item.get("mean_redundancy", 1.0)),
        mean_change_energy=float(item.get("mean_change_energy", 0.0)),
        mask_mode=mask_mode if condition == "text_only" else "n/a",
        label=str(item["label"]).strip().upper(),
        options=options,
        system=str(item.get("system", "Unknown")),
        organ=str(item.get("organ", "Unknown")),
        modality=str(item.get("modality", "Unknown")),
    )


def build_all_perturbations(
    items: Sequence[Dict[str, Any]],
    repo_root: Path,
    conditions: Sequence[str] = CONDITIONS,
    mask_mode: str = "omit",
    single_frame_policy: str = "middle",
    gray_dir: Optional[Path] = None,
    diff_dir: Optional[Path] = None,
    gray_value: int = 128,
    mismatch_key: str = "system",
    mismatch_seed: int = 42,
    shuffle_seed: int = 42,
) -> Dict[str, List[PerturbedItem]]:
    """Construct PerturbedItem lists keyed by condition."""
    out: Dict[str, List[PerturbedItem]] = {}
    for cond in conditions:
        out[cond] = [
            build_perturbation(
                item=item,
                condition=cond,
                all_items=items,
                repo_root=repo_root,
                mask_mode=mask_mode,
                single_frame_policy=single_frame_policy,
                gray_dir=gray_dir,
                diff_dir=diff_dir,
                gray_value=gray_value,
                mismatch_key=mismatch_key,
                mismatch_seed=mismatch_seed,
                shuffle_seed=shuffle_seed,
            )
            for item in items
        ]
    return out


def write_perturbation_audit(
    perturbed_by_condition: Dict[str, List[PerturbedItem]],
    audit_path: Path,
) -> None:
    """Write JSONL audit trail covering single_frame, shuffled_order, frame_mismatched, and diff_augmented."""
    audit_path = Path(audit_path)
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_conds = ("single_frame", "shuffled_order", "frame_mismatched", "diff_augmented")
    with audit_path.open("w", encoding="utf-8", newline="\n") as f:
        for cond in audit_conds:
            for p in perturbed_by_condition.get(cond, []):
                f.write(json.dumps(p.to_audit_dict(), sort_keys=True, ensure_ascii=False) + "\n")
