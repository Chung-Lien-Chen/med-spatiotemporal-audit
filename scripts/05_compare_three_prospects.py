#!/usr/bin/env python3
"""Step 5: Compare all 3 research prospects across evaluated models & plot fig5."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data_loader import load_config, resolve_repo_path
from src.logit_evaluator import (
    ALL_8_CONDITIONS,
    analyze_single_model_three_prospects,
    load_logit_predictions,
)
from src.model_runner import sanitize_model_name

OKABE_ITO = {
    "blue": "#0072B2",
    "sky": "#56B4E9",
    "orange": "#E69F00",
    "vermilion": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "gray": "#7F7F7F",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare 3 research prospects from logit JSONLs.")
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "pilot_config.yaml",
        help="Path to YAML config.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        required=True,
        help="Model IDs to compare (e.g., Qwen/Qwen2.5-VL-3B-Instruct Qwen/Qwen2.5-VL-7B-Instruct).",
    )
    parser.add_argument("--mock", action="store_true", help="Prefix mock- around model names.")
    return parser.parse_args()


def plot_three_prospects(
    analyses: list[dict],
    figures_dir: Path,
    dpi: int = 300,
    formats: tuple[str, ...] = ("png", "pdf"),
) -> list[Path]:
    """Generate 3-panel 300 DPI comparison figure across all 3 empirical prospects."""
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

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.2, 4.9), gridspec_kw={"wspace": 0.30})
    model_cols = [OKABE_ITO["blue"], OKABE_ITO["vermilion"], OKABE_ITO["green"]]

    # --- Panel A: Prospect 1 Cue-Removal Ladder across Models ---
    p1_conds = ["full_ordered", "text_only", "single_frame", "shuffled_order", "frame_mismatched", "diff_augmented"]
    p1_lbls = ["Full", "Text", "1-Frame", "Shuffled", "Mismatch", "Diff-Aug"]
    x = np.arange(len(p1_conds))
    n_m = len(analyses)
    bar_w = 0.72 / max(1, n_m)

    for m_idx, an in enumerate(analyses):
        cm = an["prospect_1_cue_ladder"]["conditions"]
        accs = [(cm[c]["accuracy"] * 100.0 if c in cm else 0.0) for c in p1_conds]
        short_name = an["model_name"].split("/")[-1].replace("-Instruct", "")
        offset = (m_idx - (n_m - 1) / 2.0) * bar_w
        bars = ax1.bar(
            x + offset, accs, width=bar_w, color=model_cols[m_idx % len(model_cols)],
            edgecolor="#222222", lw=0.7, label=short_name, zorder=3
        )
        for b, v in zip(bars, accs):
            ax1.text(b.get_x() + b.get_width() / 2.0, v + 1.0, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    ax1.axhline(16.67, linestyle="--", color=OKABE_ITO["gray"], lw=1.0, label="Chance (16.7%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(p1_lbls, rotation=18)
    ax1.set_ylabel("Exact Choice-Logit Accuracy (%)")
    ax1.set_ylim(0, 78)
    ax1.yaxis.grid(True, linestyle=":", alpha=0.45, color="#999999", zorder=0)
    ax1.set_title("Prospect 1: Zero-Truncation Cue Ladder")
    ax1.legend(loc="upper right", frameon=False, fontsize=8.0)

    # --- Panel B: Prospect 2 DRAMA-Med Accuracy vs Visual Token Reduction ---
    p2_order = ["full_ordered", "drama_pruned", "mustard_keyframe_diff", "single_frame"]
    p2_short = {"full_ordered": "Full", "drama_pruned": "DRAMA-Pruned", "mustard_keyframe_diff": "MUSTARD-KF", "single_frame": "1-Frame"}
    markers = {"full_ordered": "o", "drama_pruned": "s", "mustard_keyframe_diff": "^", "single_frame": "D"}
    offsets_3b = {"full_ordered": (12, 12), "mustard_keyframe_diff": (-18, 22), "drama_pruned": (8, 12), "single_frame": (-4, 12)}
    offsets_7b = {"full_ordered": (14, -22), "mustard_keyframe_diff": (-16, -26), "drama_pruned": (6, -20), "single_frame": (-4, -22)}

    for m_idx, an in enumerate(analyses):
        p2 = an["prospect_2_drama_med_pareto"]
        col = model_cols[m_idx % len(model_cols)]
        short_name = an["model_name"].split("/")[-1].replace("-Instruct", "")
        offs = offsets_3b if m_idx == 0 else offsets_7b
        xs, ys = [], []
        for c in p2_order:
            if c not in p2:
                continue
            red_pct = p2[c]["visual_token_reduction_pct"]
            acc_pct = p2[c]["accuracy"] * 100.0
            xs.append(red_pct)
            ys.append(acc_pct)
            ax2.scatter([red_pct], [acc_pct], s=75, color=col, marker=markers[c], edgecolor="#111111", zorder=5)
            ax2.annotate(
                f"{p2_short[c]}\n({acc_pct:.1f}%)",
                (red_pct, acc_pct),
                textcoords="offset points",
                xytext=offs[c],
                ha="center",
                fontsize=7.2,
                color=col,
                fontweight="bold",
                arrowprops={"arrowstyle": "-", "color": col, "lw": 0.6, "alpha": 0.6} if c in ("full_ordered", "mustard_keyframe_diff") else None,
            )
        if len(xs) >= 2:
            ax2.plot(xs, ys, linestyle="-", lw=1.4, color=col, alpha=0.75, label=short_name)

    ax2.set_xlabel("Visual Token Reduction vs. Full (%)")
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_xlim(-18, 82)
    ax2.set_ylim(28, 56)
    ax2.yaxis.grid(True, linestyle=":", alpha=0.45, color="#999999")
    ax2.set_title("Prospect 2: DRAMA-Med Pruning Pareto")
    ax2.legend(loc="lower left", frameon=False, fontsize=8.0)

    # --- Panel C: Prospect 3 Visual-Lift Contrastive Debiasing (alpha sweep) ---
    for m_idx, an in enumerate(analyses):
        sweep = an["prospect_3_visual_lift_debiasing"]["alpha_sweep"]
        if not sweep:
            continue
        col = model_cols[m_idx % len(model_cols)]
        short_name = an["model_name"].split("/")[-1].replace("-Instruct", "")
        als = [r["alpha"] for r in sweep]
        accs = [r["accuracy_all"] * 100.0 for r in sweep]
        long_picks = [r["longest_option_pick_rate"] * 100.0 for r in sweep]
        ax3.plot(als, accs, marker="o", lw=2.0, color=col, label=f"{short_name} Acc (%)")
        ax3.plot(als, long_picks, marker="x", lw=1.5, linestyle="--", color=col, alpha=0.7, label=f"{short_name} Longest-Opt (%)")

    ax3.axhline(16.67, linestyle=":", color=OKABE_ITO["gray"], lw=1.0)
    ax3.set_xlabel("Visual-Lift Penalty $\\alpha$ ($\\log P_{vis} - \\alpha \\log P_{text}$)")
    ax3.set_ylabel("Rate (%)")
    ax3.set_ylim(10, 75)
    ax3.yaxis.grid(True, linestyle=":", alpha=0.45, color="#999999")
    ax3.set_title("Prospect 3: Visual-Lift Debiasing")
    ax3.legend(loc="best", frameon=False, fontsize=7.4)

    fig.suptitle("Empirical Comparison of 3 Research Prospects on MedFrameQA (Logit-Exact, 0% Parse Failures)", fontsize=12.5, fontweight="bold", y=1.02)

    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for fmt in formats:
        p = figures_dir / f"fig5_three_prospects_comparison.{fmt}"
        fig.savefig(p, dpi=dpi, bbox_inches="tight")
        saved.append(p)
    plt.close(fig)
    return saved


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    repo_root = Path(cfg["_repo_root"])
    eval_cfg = cfg["evaluation"]
    vis_cfg = cfg["visualization"]

    results_dir = resolve_repo_path(repo_root, eval_cfg["results_dir"])
    logits_dir = results_dir / "logits"
    metrics_out = results_dir / "metrics" / "three_prospects_summary.json"
    figures_dir = results_dir / "figures"

    analyses = []
    for raw_m in args.models:
        eff_m = f"mock-{sanitize_model_name(raw_m)}" if args.mock else raw_m
        preds = load_logit_predictions(logits_dir, eff_m, conditions=ALL_8_CONDITIONS)
        an = analyze_single_model_three_prospects(
            preds,
            model_name=eff_m,
            n_resamples=int(eval_cfg.get("bootstrap_resamples", 1000)),
            seed=int(eval_cfg.get("seed", 42)),
        )
        analyses.append(an)

    payload = {"models": analyses}
    metrics_out.parent.mkdir(parents=True, exist_ok=True)
    metrics_out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"Saved 3-prospect summary -> {metrics_out}")

    figs = plot_three_prospects(
        analyses,
        figures_dir=figures_dir,
        dpi=int(vis_cfg.get("dpi", 300)),
        formats=tuple(vis_cfg.get("formats", ["png", "pdf"])),
    )
    for fp in figs:
        print(f"Generated figure -> {fp}")

    print("\n=== 3-PROSPECT EMPIRICAL SUMMARY ===")
    for an in analyses:
        print(f"\nModel: {an['model_name']} (n={an['n_items']})")
        print("  [Prospect 1 - Cue Ladder Accuracies]")
        for c, cm in an["prospect_1_cue_ladder"]["conditions"].items():
            print(f"    {c:22s}: {cm['accuracy']*100:5.1f}% [{cm['ci_low']*100:5.1f}%, {cm['ci_high']*100:5.1f}%] | vis_toks={cm['mean_visual_tokens']:.0f} | long_pick={cm['longest_option_pick_rate']*100:4.1f}%")
        print("  [Prospect 1 - Diagnostics]", an["prospect_1_cue_ladder"]["diagnostics"])
        print("  [Prospect 2 - DRAMA-Med Pareto]")
        for c, pv in an["prospect_2_drama_med_pareto"].items():
            print(f"    {c:22s}: acc={pv['accuracy']*100:5.1f}% (d={pv['delta_accuracy_vs_full']*100:+4.1f}%) | vis_tok_saved={pv['visual_token_reduction_pct']:5.1f}% | speedup={pv['latency_speedup_x']:.2f}x | p={pv['mcnemar_p_vs_full']:.3g}")
        print("  [Prospect 3 - Visual-Lift Alpha Sweep]")
        for r in an["prospect_3_visual_lift_debiasing"]["alpha_sweep"]:
            print(f"    alpha={r['alpha']:4.2f}: acc={r['accuracy_all']*100:5.1f}% (d={r['delta_accuracy_vs_alpha0']*100:+4.1f}%) | non_long={r['accuracy_non_longest_subset']*100:5.1f}% | long_pick={r['longest_option_pick_rate']*100:4.1f}% | p={r['mcnemar_p_vs_alpha0']:.3g}")


if __name__ == "__main__":
    main()
