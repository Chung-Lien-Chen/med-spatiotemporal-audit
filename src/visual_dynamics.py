"""Training-free cross-frame visual redundancy and difference-salience map generator.

Inspired by Prof. Shao-Yuan Lo's DRAMA (NeurIPS 2026) attention/frame redundancy dissection
and MUSTARD (WACV 2027) augmented dynamic modality reasoning.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence

import matplotlib

matplotlib.use("Agg")
import numpy as np
from PIL import Image


def _load_gray_array(img_path: Path, resize_dim: int) -> np.ndarray:
    """Load image as normalized float32 grayscale array in [0, 1]."""
    with Image.open(img_path) as im:
        gray = im.convert("L").resize((resize_dim, resize_dim), Image.Resampling.BILINEAR)
        arr = np.asarray(gray, dtype=np.float32) / 255.0
    return arr


def _normalized_cross_correlation(a: np.ndarray, b: np.ndarray) -> float:
    """Compute clamped normalized cross-correlation in [0, 1] as a structural redundancy proxy."""
    a_c = a - float(np.mean(a))
    b_c = b - float(np.mean(b))
    std_a = float(np.std(a_c))
    std_b = float(np.std(b_c))
    if std_a < 1e-7 and std_b < 1e-7:
        # Both frames are flat; redundancy is 1.0 if identical intensity, else 0.0
        return 1.0 if np.allclose(a, b, atol=1e-5) else 0.0
    if std_a < 1e-7 or std_b < 1e-7:
        return 0.0
    ncc = float(np.mean(a_c * b_c) / (std_a * std_b))
    return float(np.clip(ncc, 0.0, 1.0))


def compute_sequence_dynamics(
    image_paths: Sequence[Path],
    resize_dim: int = 256,
) -> Dict[str, float]:
    """Compute real inter-frame redundancy (R_seq) and change energy (E_delta) on a frame sequence."""
    valid_paths = [Path(p) for p in image_paths if Path(p).exists()]
    if len(valid_paths) < 2:
        return {
            "num_frames": float(len(valid_paths)),
            "mean_redundancy": 1.0,
            "min_redundancy": 1.0,
            "mean_change_energy": 0.0,
            "peak_change_energy": 0.0,
            "max_change_pair_idx": 0.0,
        }

    frames = [_load_gray_array(p, resize_dim=resize_dim) for p in valid_paths]
    redundancies: List[float] = []
    l1_means: List[float] = []
    l1_p95s: List[float] = []

    for idx in range(len(frames) - 1):
        f0, f1 = frames[idx], frames[idx + 1]
        redundancies.append(_normalized_cross_correlation(f0, f1))
        diff = np.abs(f1 - f0)
        l1_means.append(float(np.mean(diff)))
        l1_p95s.append(float(np.quantile(diff, 0.95)))

    max_pair_idx = int(np.argmax(l1_means))
    return {
        "num_frames": float(len(frames)),
        "mean_redundancy": round(float(np.mean(redundancies)), 6),
        "min_redundancy": round(float(np.min(redundancies)), 6),
        "mean_change_energy": round(float(np.mean(l1_means)), 6),
        "peak_change_energy": round(float(np.max(l1_p95s)), 6),
        "max_change_pair_idx": float(max_pair_idx),
    }


def create_diff_salience_map(
    image_paths: Sequence[Path],
    out_path: Path,
    resize_dim: int = 384,
) -> Path:
    """Create and cache a MUSTARD-inspired Frame-Difference Salience Map PNG.

    Left panel: final clinical frame (grayscale).
    Right panel: cross-frame L1 difference heatmap blended onto the final frame.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        return out_path

    valid_paths = [Path(p) for p in image_paths if Path(p).exists()]
    if not valid_paths:
        blank = Image.new("RGB", (resize_dim * 2, resize_dim), color=(128, 128, 128))
        blank.save(out_path, format="PNG")
        return out_path

    frames = [_load_gray_array(p, resize_dim=resize_dim) for p in valid_paths]
    if len(frames) >= 2:
        pair_diffs = [np.abs(frames[i + 1] - frames[i]) for i in range(len(frames) - 1)]
        mean_diff = np.mean(pair_diffs, axis=0)
    else:
        mean_diff = np.zeros_like(frames[0])

    # Robust contrast normalization using 99th percentile to avoid single-pixel spikes
    scale = float(np.quantile(mean_diff, 0.99)) if np.any(mean_diff > 0) else 1.0
    norm_diff = np.clip(mean_diff / max(scale, 1e-6), 0.0, 1.0)

    base_gray = frames[-1]
    base_rgb = np.stack([base_gray, base_gray, base_gray], axis=-1)

    heat_rgba = matplotlib.colormaps["inferno"](norm_diff)
    heat_rgb = heat_rgba[..., :3].astype(np.float32)

    # Alpha mask proportional to difference intensity so static anatomy stays visible
    alpha = (0.65 * norm_diff)[..., None]
    blended = np.clip((1.0 - alpha) * base_rgb + alpha * heat_rgb, 0.0, 1.0)

    combined = np.concatenate([base_rgb, blended], axis=1)
    uint8_img = (combined * 255.0).astype(np.uint8)
    Image.fromarray(uint8_img, mode="RGB").save(out_path, format="PNG")
    return out_path
