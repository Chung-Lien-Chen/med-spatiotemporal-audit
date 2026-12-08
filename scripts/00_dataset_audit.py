#!/usr/bin/env python3
"""Step 0: Zero-mock dataset forensics on real MedFrameQA metadata & cached clinical frames."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data_loader import load_config, load_manifest, resolve_repo_path
from src.forensics import (
    analyze_option_length_shortcut,
    analyze_real_visual_dynamics,
    analyze_video_clustering,
    save_forensics_json,
)
from src.visual_dynamics import create_diff_salience_map

OKABE_ITO = {
    "blue": "#0072B2",
    "sky": "#56B4E9",
    "orange": "#E69F00",
    "vermilion": "#D55E00",
    "green": "#009E73",
    "gray": "#7F7F7F",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run zero-mock dataset forensics on MedFrameQA.")
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "pilot_config.yaml",
        help="Path to YAML configuration file.",
    )
    return parser.parse_args()


def _pick_clinical_showcase_item(manifest_items: list[dict], repo_root: Path) -> dict:
    """Pick a real CNS or ultrasound item with clear cross-frame change for visual inspection."""
    preferred = [
        it
        for it in manifest_items
        if (it.get("system") == "central_nervous_system" or it.get("modality") == "ultrasound")
        and int(it.get("num_frames", 0)) >= 2
        and 0.08 <= float(it.get("mean_change_energy", 0.0)) <= 0.35
    ]
    pool = preferred if preferred else manifest_items
    pool = sorted(pool, key=lambda x: (-float(x.get("mean_change_energy", 0.0)), str(x["item_id"])))
    for it in pool:
        abs_imgs = [resolve_repo_path(repo_root, p) for p in it.get("image_paths", [])]
        if len(abs_imgs) >= 2 and all(p.exists() for p in abs_imgs):
            return it
    return manifest_items[0]


def plot_real_forensics_figure(
    clustering: dict,
    length_bias: dict,
    dynamics: dict,
    manifest_items: list[dict],
    repo_root: Path,
    figures_dir: Path,
    dpi: int = 300,
    formats: tuple[str, ...] = ("png", "pdf"),
) -> list[Path]:
    """Generate 4-panel 300 DPI zero-mock empirical dataset audit figure."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#333333",
        }
    )

    fig = plt.figure(figsize=(12.2, 8.6))
    gs = fig.add_gridspec(2, 2, hspace=0.38, wspace=0.28)

    # Panel A: Video-ID clustering histogram
    ax_a = fig.add_subplot(gs[0, 0])
    counts = np.asarray(clustering["raw_counts_per_video"], dtype=int)
    bins = np.logspace(0, np.log10(max(2, counts.max()) + 1), 18)
    ax_a.hist(counts, bins=bins, color=OKABE_ITO["blue"], edgecolor="#222222", alpha=0.85)
    ax_a.set_xscale("log")
    ax_a.axvline(1.0, linestyle="--", color=OKABE_ITO["green"], lw=1.4, label="Our 1-Q / video_id cap")
    ax_a.set_xlabel("Questions Sharing Same video_id (Log Scale)")
    ax_a.set_ylabel("Number of Unique Videos")
    ax_a.set_title("A. Hidden Within-Video Clustering in MedFrameQA")
    ax_a.text(
        0.97,
        0.74,
        f"Total Qs: {clustering['total_questions']:,}\n"
        f"Unique videos: {clustering['unique_video_ids']:,}\n"
        f"Max Qs/video: {clustering['max_questions_per_video']}\n"
        f">1 Q/video: {clustering['videos_with_multiple_questions']} videos",
        transform=ax_a.transAxes,
        ha="right",
        va="top",
        fontsize=8.3,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#F7F7F7", "edgecolor": "#CCCCCC"},
    )
    ax_a.legend(loc="upper right", frameon=False, fontsize=8.3)

    # Panel B: Blind longest-option heuristic accuracy across all 2,851 rows
    ax_b = fig.add_subplot(gs[0, 1])
    mod_items = sorted(
        length_bias["by_modality"].items(),
        key=lambda kv: kv[1]["longest_option_accuracy"],
        reverse=True,
    )
    labels_b = [m for m, _ in mod_items] + ["Overall"]
    accs_b = [v["longest_option_accuracy"] * 100.0 for _, v in mod_items] + [
        length_bias["longest_option_accuracy"] * 100.0
    ]
    ns_b = [v["n"] for _, v in mod_items] + [length_bias["n_evaluated"]]
    cols_b = [OKABE_ITO["sky"]] * len(mod_items) + [OKABE_ITO["orange"]]

    xb = np.arange(len(labels_b))
    bars_b = ax_b.bar(xb, accs_b, width=0.58, color=cols_b, edgecolor="#222222", lw=0.75, zorder=3)
    ax_b.axhline(16.67, linestyle="--", color=OKABE_ITO["gray"], lw=1.1, label="6-way Random Chance (16.7%)", zorder=2)
    for bar, acc in zip(bars_b, accs_b):
        ax_b.text(
            bar.get_x() + bar.get_width() / 2.0,
            acc + 1.2,
            f"{acc:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([f"{l}\n(n={n})" for l, n in zip(labels_b, ns_b)], fontsize=8.3)
    ax_b.set_ylabel("Zero-Vision Heuristic Accuracy (%)")
    ax_b.set_ylim(0, max(58.0, max(accs_b) + 12.0))
    ax_b.yaxis.grid(True, linestyle=":", alpha=0.45, color="#999999", zorder=0)
    ax_b.set_title(
        f"B. Blind 'Longest-Option' Shortcut (p = {length_bias['binom_p_value_vs_chance']:.1e})"
    )
    ax_b.legend(loc="upper right", frameon=False, fontsize=8.2)

    # Panel C: Real empirical inter-frame redundancy across modalities (N=200 deduplicated)
    ax_c = fig.add_subplot(gs[1, 0])
    by_mod_r: dict[str, list[float]] = {}
    for it in manifest_items:
        by_mod_r.setdefault(str(it["modality"]), []).append(float(it["mean_redundancy"]))
    mods_c = sorted(by_mod_r.keys(), key=lambda m: np.median(by_mod_r[m]))
    data_c = [by_mod_r[m] for m in mods_c]
    bp = ax_c.boxplot(
        data_c,
        patch_artist=True,
        widths=0.48,
        medianprops={"color": "#111111", "linewidth": 1.5},
        showfliers=False,
    )
    for patch in bp["boxes"]:
        patch.set_facecolor(OKABE_ITO["green"])
        patch.set_alpha(0.45)
        patch.set_edgecolor("#222222")
    rng = np.random.default_rng(42)
    for i, vals in enumerate(data_c, start=1):
        ax_c.scatter(np.full(len(vals), i) + rng.uniform(-0.14, 0.14, len(vals)), vals, s=15, alpha=0.55, color=OKABE_ITO["blue"], zorder=4)
    kw = dynamics["kruskal_wallis_redundancy_across_modalities"]
    ax_c.set_xticks(range(1, len(mods_c) + 1))
    ax_c.set_xticklabels([f"{m}\n(n={len(by_mod_r[m])})" for m in mods_c], fontsize=8.3)
    ax_c.set_ylabel("Mean Inter-Frame Redundancy ($R_{\\mathrm{seq}}$)")
    ax_c.set_ylim(-0.04, 1.06)
    ax_c.yaxis.grid(True, linestyle=":", alpha=0.45, color="#999999")
    ax_c.set_title(
        f"C. Real Cross-Frame Redundancy (Kruskal H={kw['H_statistic']:.2f}, p={kw['p_value']:.3f})"
    )

    # Panel D: Real clinical showcase (Frame 1 vs Frame K vs MUSTARD Diff Salience Overlay)
    ax_d = fig.add_subplot(gs[1, 1])
    showcase = _pick_clinical_showcase_item(manifest_items, repo_root)
    abs_imgs = [resolve_repo_path(repo_root, p) for p in showcase["image_paths"]]
    diff_tmp = resolve_repo_path(repo_root, "data/processed/diff_maps") / f"{showcase['item_id']}_forensics_showcase.png"
    diff_path = create_diff_salience_map(abs_imgs, diff_tmp, resize_dim=256)

    with Image.open(abs_imgs[0]) as im1:
        f1 = np.asarray(im1.convert("RGB").resize((256, 256)))
    with Image.open(diff_path) as imd:
        # diff_path contains [final_gray (256x256) | diff_overlay (256x256)]
        d_arr = np.asarray(imd.convert("RGB").resize((512, 256)))
    gap = np.full((256, 8, 3), 255, dtype=np.uint8)
    strip = np.concatenate([f1, gap, d_arr[:, :256], gap, d_arr[:, 256:]], axis=1)

    ax_d.imshow(strip)
    ax_d.set_xticks([128, 256 + 8 + 128, 512 + 16 + 128])
    ax_d.set_xticklabels(["Frame 1", f"Frame {len(abs_imgs)}", "MUSTARD Diff-Map"], fontsize=8.8)
    ax_d.set_yticks([])
    for sp in ("left", "bottom"):
        ax_d.spines[sp].set_visible(False)
    ax_d.set_title(
        f"D. Real Case ({showcase['system']} | {showcase['modality']})\n"
        f"$R_{{seq}}={showcase['mean_redundancy']:.2f}$, $E_\\Delta={showcase['mean_change_energy']:.2f}$",
        fontsize=10.2,
    )

    fig.suptitle(
        "MedFrameQA Zero-Mock Empirical Audit: Clustering, Text-Length Bias & Sequence Dynamics",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for fmt in formats:
        p = figures_dir / f"fig0_real_dataset_forensics.{fmt}"
        fig.savefig(p, dpi=dpi, bbox_inches="tight")
        saved.append(p)
    plt.close(fig)
    return saved


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    repo_root = Path(cfg["_repo_root"])
    ds_cfg = cfg["dataset"]
    eval_cfg = cfg["evaluation"]
    vis_cfg = cfg["visualization"]

    raw_dir = resolve_repo_path(repo_root, ds_cfg["raw_dir"])
    processed_dir = resolve_repo_path(repo_root, ds_cfg["processed_dir"])
    results_dir = resolve_repo_path(repo_root, eval_cfg["results_dir"])

    cache_path = raw_dir / f"medframeqa_{ds_cfg['split']}_api_cache.jsonl"
    if not cache_path.exists():
        raise FileNotFoundError(
            f"Cached metadata not found at {cache_path}. Run scripts/01_prepare_data.py first."
        )
    all_rows = [json.loads(ln) for ln in cache_path.read_text(encoding="utf-8").splitlines() if ln.strip()]

    manifest_path = processed_dir / ds_cfg["manifest_filename"]
    checksum_path = processed_dir / ds_cfg["checksum_filename"]
    manifest_items = load_manifest(manifest_path, checksum_path)

    clustering = analyze_video_clustering(all_rows)
    length_bias = analyze_option_length_shortcut(all_rows)
    dynamics = analyze_real_visual_dynamics(manifest_items)

    payload = {
        "dataset": f"{ds_cfg['repo_id']} ({ds_cfg['split']})",
        "video_clustering": clustering,
        "option_length_shortcut": length_bias,
        "real_visual_dynamics_n200": dynamics,
    }
    out_json = results_dir / "metrics" / "dataset_forensics_real.json"
    save_forensics_json(payload, out_json)
    print(f"Saved zero-mock dataset forensics -> {out_json}")

    fig_paths = plot_real_forensics_figure(
        clustering=clustering,
        length_bias=length_bias,
        dynamics=dynamics,
        manifest_items=manifest_items,
        repo_root=repo_root,
        figures_dir=results_dir / "figures",
        dpi=int(vis_cfg.get("dpi", 300)),
        formats=tuple(vis_cfg.get("formats", ["png", "pdf"])),
    )
    for fp in fig_paths:
        print(f"Generated zero-mock forensics figure -> {fp}")

    print("\n=== Zero-Mock Empirical Findings (MedFrameQA) ===")
    print(
        f"  Video Clustering : {clustering['total_questions']} Qs from only "
        f"{clustering['unique_video_ids']} unique video_ids (max={clustering['max_questions_per_video']} Qs/video; "
        f"{clustering['fraction_questions_in_clustered_videos']*100:.1f}% in multi-Q videos)"
    )
    print(
        f"  Blind Length Bias: longest_option={length_bias['longest_option_accuracy']*100:.1f}% "
        f"vs 16.7% chance (p={length_bias['binom_p_value_vs_chance']:.2e}); "
        f"mean gold={length_bias['mean_gold_char_len']} vs distractor={length_bias['mean_distractor_char_len']} chars "
        f"(Wilcoxon p={length_bias['wilcoxon_p_value_gold_gt_distractor']:.2e})"
    )
    kw = dynamics["kruskal_wallis_redundancy_across_modalities"]
    print(
        f"  Visual Dynamics  : Kruskal-Wallis R_seq across modalities H={kw['H_statistic']:.3f}, p={kw['p_value']:.4g}"
    )


if __name__ == "__main__":
    main()
