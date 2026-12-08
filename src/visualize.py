"""Publication-ready 300 DPI figures (PNG + PDF) and automated summary_report.md."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

CONDITION_LABELS = {
    "full_ordered": "Full\nOrdered",
    "text_only": "Text-Only\n(No Frames)",
    "single_frame": "Single\nFrame",
    "shuffled_order": "Shuffled\nDerangement",
    "frame_mismatched": "Last-Frame\nMismatched",
    "diff_augmented": "Diff-Map\nAugmented",
}

OKABE_ITO = {
    "blue": "#0072B2",
    "sky": "#56B4E9",
    "orange": "#E69F00",
    "vermilion": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "gray": "#7F7F7F",
}


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.9,
            "xtick.labelsize": 9.2,
            "ytick.labelsize": 9.5,
            "legend.frameon": False,
        }
    )


def _save_fig(
    fig: plt.Figure, out_dir: Path, stem: str, dpi: int = 300, formats: Sequence[str] = ("png", "pdf")
) -> List[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: List[Path] = []
    for fmt in formats:
        p = out_dir / f"{stem}.{fmt}"
        fig.savefig(p, dpi=dpi, bbox_inches="tight")
        saved.append(p)
    plt.close(fig)
    return saved


def _p_stars(p: float) -> str:
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


def plot_spatiotemporal_cue_ladder(
    metrics: Dict[str, Any],
    figures_dir: Path,
    dpi: int = 300,
    formats: Sequence[str] = ("png", "pdf"),
) -> List[Path]:
    """Figure 1: Accuracy across the 6 spatiotemporal conditions with 95% bootstrap CIs."""
    _configure_style()
    cm = metrics["condition_metrics"]
    conds = list(cm.keys())
    accs = [cm[c]["accuracy"] * 100.0 for c in conds]
    err_low = [
        max(0.0, (cm[c]["accuracy"] - (cm[c]["ci_low"] or cm[c]["accuracy"])) * 100.0)
        for c in conds
    ]
    err_high = [
        max(0.0, ((cm[c]["ci_high"] or cm[c]["accuracy"]) - cm[c]["accuracy"]) * 100.0)
        for c in conds
    ]

    colors = [
        OKABE_ITO["blue"],
        OKABE_ITO["orange"],
        OKABE_ITO["sky"],
        OKABE_ITO["purple"],
        OKABE_ITO["vermilion"],
        OKABE_ITO["green"],
    ]

    fig, ax = plt.subplots(figsize=(9.6, 5.0))
    x = np.arange(len(conds))
    bars = ax.bar(
        x,
        accs,
        width=0.58,
        color=colors[: len(conds)],
        edgecolor="#222222",
        linewidth=0.8,
        yerr=[err_low, err_high],
        capsize=4.5,
        error_kw={"ecolor": "#222222", "elinewidth": 1.15, "capthick": 1.15},
        zorder=3,
    )

    ax.axhline(16.67, linestyle="--", color=OKABE_ITO["gray"], lw=1.0, zorder=2, label="Random Chance (6-way: 16.7%)")
    ax.yaxis.grid(True, linestyle=":", alpha=0.45, color="#999999", zorder=0)

    mcn = metrics.get("mcnemar_tests", {})
    for idx, (bar, cond, val, eh) in enumerate(zip(bars, conds, accs, err_high)):
        star = ""
        key = f"full_ordered_vs_{cond}"
        if cond != "full_ordered" and key in mcn:
            star = f" ({_p_stars(mcn[key]['p_value'])})"
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + eh + 2.0,
            f"{val:.1f}%{star}",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
        )

    ax.set_xticks(x)
    ax.set_xticklabels([CONDITION_LABELS.get(c, c) for c in conds])
    ax.set_ylabel("Accuracy (%)")
    max_y = max(a + eh for a, eh in zip(accs, err_high))
    ax.set_ylim(0, min(108.0, max(90.0, max_y + 16.0)))
    ax.set_title(
        f"Progressive Spatiotemporal Cue-Removal Ladder (n = {metrics['metadata']['n_items']})\n"
        f"Model: {metrics['metadata']['model_name']} | Stars vs. Full Ordered (McNemar)"
    )
    ax.legend(loc="upper right", fontsize=8.8)
    return _save_fig(fig, figures_dir, "fig1_spatiotemporal_cue_ladder", dpi=dpi, formats=formats)


def plot_multiframe_shortcut_decomposition(
    metrics: Dict[str, Any],
    figures_dir: Path,
    dpi: int = 300,
    formats: Sequence[str] = ("png", "pdf"),
) -> List[Path]:
    """Figure 2: 3-way decomposition of Full-Ordered accuracy + Order & Mismatch Blindness."""
    _configure_style()
    diag = metrics.get("diagnostics", {})
    n_full = max(1, diag.get("text_shortcut_rate", {}).get("denominator", 1))
    counts = diag.get("decomposition_counts", {})
    txt_pct = (counts.get("text_shortcut", 0) / n_full) * 100.0
    sf_pct = (counts.get("single_frame_shortcut", 0) / n_full) * 100.0
    mf_pct = (counts.get("true_multiframe_synthesis", 0) / n_full) * 100.0

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(10.6, 5.2), gridspec_kw={"width_ratios": [1.0, 1.45], "wspace": 0.36}
    )

    # Panel A: Conditional decomposition among Full-Ordered correct items
    segs = [
        ("Text-Prior Shortcut (Full ✓ & Text ✓)", txt_pct, OKABE_ITO["orange"]),
        ("Single-Frame Shortcut (Full ✓, Text ✗, Single ✓)", sf_pct, OKABE_ITO["sky"]),
        ("True Multi-Frame Synthesis (Full ✓, Text ✗, Single ✗)", mf_pct, OKABE_ITO["blue"]),
    ]
    bottom = 0.0
    for lbl, pct, col in segs:
        ax1.bar([0], [pct], bottom=bottom, width=0.42, color=col, edgecolor="#222222", lw=0.75, label=lbl)
        if pct >= 6.0:
            txt_col = "white" if col == OKABE_ITO["blue"] else "#111111"
            ax1.text(0, bottom + pct / 2.0, f"{pct:.1f}%", ha="center", va="center", fontsize=9.5, fontweight="bold", color=txt_col)
        bottom += pct

    ax1.set_xticks([0])
    ax1.set_xticklabels([f"Full-Ordered Correct\n(n = {n_full})"])
    ax1.set_ylabel("Share of Full-Ordered Correct (%)")
    ax1.set_ylim(0, 108)
    ax1.set_xlim(-0.55, 0.55)
    ax1.set_title("A. Shortcut vs. Multi-Frame Synthesis")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), fontsize=8.3, ncol=1)

    # Panel B: Order Blindness (Explicit vs Implicit) & Partial Contradiction Blindness
    blind_keys = [
        ("order_blindness_explicit", "Order Blindness\n(Order-Explicit Qs)", OKABE_ITO["purple"]),
        ("order_blindness_implicit", "Order Blindness\n(Order-Implicit Qs)", "#A888B5"),
        ("partial_contradiction_blindness_rate", "Last-Frame\nMismatch Blindness", OKABE_ITO["vermilion"]),
    ]
    vals, elow, ehigh, labels_b, cols_b = [], [], [], [], []
    for k, lbl, col in blind_keys:
        entry = diag.get(k, {})
        v = (entry.get("value") or 0.0) * 100.0
        cl = (entry.get("ci_low") if entry.get("ci_low") is not None else (v / 100.0)) * 100.0
        ch = (entry.get("ci_high") if entry.get("ci_high") is not None else (v / 100.0)) * 100.0
        vals.append(v)
        elow.append(max(0.0, v - cl))
        ehigh.append(max(0.0, ch - v))
        labels_b.append(lbl)
        cols_b.append(col)

    xb = np.arange(len(vals))
    bars_b = ax2.bar(
        xb, vals, width=0.52, color=cols_b, edgecolor="#222222", lw=0.75,
        yerr=[elow, ehigh], capsize=4.5, error_kw={"ecolor": "#222222", "lw": 1.1}
    )
    for bar, v, eh in zip(bars_b, vals, ehigh):
        ax2.text(bar.get_x() + bar.get_width() / 2.0, v + eh + 2.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=9.2, fontweight="bold")

    ax2.set_xticks(xb)
    ax2.set_xticklabels(labels_b)
    ax2.set_ylabel("Unchanged Prediction Rate (%)")
    ax2.set_ylim(0, 108)
    ax2.yaxis.grid(True, linestyle=":", alpha=0.45, color="#999999", zorder=0)
    ax2.set_title("B. Spatiotemporal Invariance / Blindness")

    fig.suptitle(
        f"Multi-Frame Shortcut Decomposition & Blindness ({metrics['metadata']['model_name']})",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    return _save_fig(fig, figures_dir, "fig2_multiframe_shortcut_decomposition", dpi=dpi, formats=formats)


def plot_modality_system_heatmap(
    metrics: Dict[str, Any],
    figures_dir: Path,
    dpi: int = 300,
    formats: Sequence[str] = ("png", "pdf"),
) -> List[Path]:
    """Figure 3: Cividis heatmap across clinical systems and imaging modalities."""
    _configure_style()
    by_sys = metrics["breakdowns"]["by_system"]
    by_mod = metrics["breakdowns"]["by_modality"]

    cols = [
        "Full",
        "Text-Only",
        "Single-Frm",
        "Shuffled",
        "Mismatched",
        "Diff-Aug",
        "Order Blind.",
        "MF Synth.",
    ]

    def _mat(gdict: Dict[str, Any]):
        items = sorted(gdict.items(), key=lambda kv: (kv[1]["accuracy"].get("full_ordered") or 0.0), reverse=True)
        r_labels = [f"{k.replace('_', ' ')} (n={v['n']})" for k, v in items]
        mat = np.full((len(items), len(cols)), np.nan, dtype=float)
        for i, (_, v) in enumerate(items):
            acc = v["accuracy"]
            row_vals = [
                acc.get("full_ordered"),
                acc.get("text_only"),
                acc.get("single_frame"),
                acc.get("shuffled_order"),
                acc.get("frame_mismatched"),
                acc.get("diff_augmented"),
                v.get("order_blindness_rate"),
                v.get("true_multiframe_synthesis_rate"),
            ]
            for j, val in enumerate(row_vals):
                if val is not None:
                    mat[i, j] = val * 100.0
        return r_labels, mat

    sys_lbls, sys_mat = _mat(by_sys)
    mod_lbls, mod_mat = _mat(by_mod)

    fig_h = max(5.6, 0.44 * (len(sys_lbls) + len(mod_lbls)) + 2.0)
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(10.5, fig_h), gridspec_kw={"height_ratios": [max(1, len(sys_lbls)), max(1, len(mod_lbls))]}
    )

    def _draw(ax, mat, r_lbls, title, show_x):
        ann = np.empty_like(mat, dtype=object)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                ann[i, j] = "N/A" if np.isnan(mat[i, j]) else f"{mat[i, j]:.0f}%"
        sns.heatmap(
            mat, ax=ax, annot=ann, fmt="", cmap="cividis", vmin=0.0, vmax=100.0,
            linewidths=0.6, linecolor="white",
            cbar_kws={"label": "Rate (%)", "shrink": 0.85},
            xticklabels=cols if show_x else False,
            yticklabels=r_lbls,
        )
        ax.set_title(title, pad=8)
        ax.tick_params(axis="y", rotation=0)
        if show_x:
            ax.tick_params(axis="x", rotation=20)

    _draw(ax1, sys_mat, sys_lbls, "Clinical Body System Diagnostic Profiles", False)
    _draw(ax2, mod_mat, mod_lbls, "Imaging Modality Diagnostic Profiles", True)
    fig.suptitle(f"System & Modality Spatiotemporal Profiles ({metrics['metadata']['model_name']})", fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    return _save_fig(fig, figures_dir, "fig3_modality_system_heatmap", dpi=dpi, formats=formats)


def plot_redundancy_dynamics_audit(
    metrics: Dict[str, Any],
    manifest_items: Sequence[Dict[str, Any]],
    figures_dir: Path,
    dpi: int = 300,
    formats: Sequence[str] = ("png", "pdf"),
) -> List[Path]:
    """Figure 4: DRAMA/MUSTARD cross-frame redundancy distribution & shortcut scaling by tertile."""
    _configure_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.6), gridspec_kw={"wspace": 0.34})

    # Panel A: Real inter-frame redundancy by modality from manifest_items
    by_mod: Dict[str, List[float]] = {}
    for it in manifest_items:
        mod = str(it.get("modality", "Unknown"))
        by_mod.setdefault(mod, []).append(float(it.get("mean_redundancy", 1.0)))

    mods = sorted(by_mod.keys(), key=lambda m: np.median(by_mod[m]))
    data = [by_mod[m] for m in mods]
    bp = ax1.boxplot(
        data,
        patch_artist=True,
        widths=0.48,
        medianprops={"color": "#111111", "linewidth": 1.6},
        whiskerprops={"color": "#444444"},
        capprops={"color": "#444444"},
        showfliers=False,
    )
    for patch in bp["boxes"]:
        patch.set_facecolor(OKABE_ITO["sky"])
        patch.set_alpha(0.55)
        patch.set_edgecolor("#222222")

    rng = np.random.default_rng(42)
    for idx, vals in enumerate(data, start=1):
        jitter = rng.uniform(-0.14, 0.14, size=len(vals))
        ax1.scatter(np.full(len(vals), idx) + jitter, vals, s=16, alpha=0.55, color=OKABE_ITO["blue"], zorder=4)

    ax1.set_xticks(range(1, len(mods) + 1))
    ax1.set_xticklabels([f"{m}\n(n={len(by_mod[m])})" for m in mods])
    ax1.set_ylabel("Mean Inter-Frame Redundancy ($R_{\\mathrm{seq}}$)")
    ax1.set_ylim(-0.03, 1.05)
    ax1.yaxis.grid(True, linestyle=":", alpha=0.45, color="#999999")
    ax1.set_title("A. Real Cross-Frame Redundancy by Modality")

    # Panel B: Single-Frame Shortcut vs Multi-Frame Synthesis across R_seq tertiles
    red_info = metrics.get("redundancy_analysis", {})
    tertiles = red_info.get("tertiles", {})
    t_names = ["Low Redundancy", "Medium Redundancy", "High Redundancy"]
    sf_rates = [(tertiles.get(t, {}).get("single_frame_shortcut_rate") or 0.0) * 100.0 for t in t_names]
    mf_rates = [(tertiles.get(t, {}).get("true_multiframe_synthesis_rate") or 0.0) * 100.0 for t in t_names]

    xt = np.arange(len(t_names))
    w = 0.34
    b1 = ax2.bar(xt - w / 2, sf_rates, width=w, color=OKABE_ITO["sky"], edgecolor="#222222", lw=0.75, label="Single-Frame Shortcut Rate")
    b2 = ax2.bar(xt + w / 2, mf_rates, width=w, color=OKABE_ITO["blue"], edgecolor="#222222", lw=0.75, label="True Multi-Frame Synthesis")
    for b, v in list(zip(b1, sf_rates)) + list(zip(b2, mf_rates)):
        ax2.text(b.get_x() + b.get_width() / 2.0, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    sp = red_info.get("spearman_r_vs_single_frame_shortcut", {})
    rho, pval = sp.get("rho", 0.0), sp.get("p_value", 1.0)
    ax2.text(
        0.03, 0.94,
        f"Spearman $\\rho = {rho:.3f}$ ($p = {pval:.2e}$)",
        transform=ax2.transAxes, fontsize=8.6, va="top",
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#F7F7F7", "edgecolor": "#CCCCCC"},
    )
    ax2.set_xticks(xt)
    ax2.set_xticklabels(["Low $R_{\\mathrm{seq}}$", "Medium $R_{\\mathrm{seq}}$", "High $R_{\\mathrm{seq}}$"])
    ax2.set_ylabel("Rate (%)")
    ax2.set_ylim(0, max(65.0, max(sf_rates + mf_rates) + 24.0))
    ax2.yaxis.grid(True, linestyle=":", alpha=0.45, color="#999999")
    ax2.legend(loc="upper left", bbox_to_anchor=(0.01, 0.82), fontsize=8.3)
    ax2.set_title("B. Redundancy vs. Shortcut Reliance")

    fig.suptitle(f"DRAMA/MUSTARD Redundancy & Dynamics Audit ({metrics['metadata']['model_name']})", fontsize=12.5, fontweight="bold", y=1.02)
    return _save_fig(fig, figures_dir, "fig4_redundancy_dynamics_audit", dpi=dpi, formats=formats)


def generate_all_figures(
    metrics: Dict[str, Any],
    manifest_items: Sequence[Dict[str, Any]],
    figures_dir: Path,
    dpi: int = 300,
    formats: Sequence[str] = ("png", "pdf"),
) -> List[Path]:
    """Generate all 4 publication figures in PNG + PDF."""
    paths: List[Path] = []
    paths.extend(plot_spatiotemporal_cue_ladder(metrics, figures_dir, dpi=dpi, formats=formats))
    paths.extend(plot_multiframe_shortcut_decomposition(metrics, figures_dir, dpi=dpi, formats=formats))
    paths.extend(plot_modality_system_heatmap(metrics, figures_dir, dpi=dpi, formats=formats))
    paths.extend(plot_redundancy_dynamics_audit(metrics, manifest_items, figures_dir, dpi=dpi, formats=formats))
    return paths


def _fmt(val: Optional[float]) -> str:
    return f"{val * 100.0:.1f}%" if val is not None else "N/A"


def generate_summary_report(
    metrics: Dict[str, Any],
    manifest_meta: Optional[Dict[str, Any]],
    rl_split_summary: Optional[Dict[str, Any]],
    report_path: Path,
    figures_rel_dir: str = "figures",
) -> Path:
    """Write results/summary_report.md with tables, McNemar p-values, redundancy audit, and failure cases."""
    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    meta = metrics["metadata"]
    m_meta = manifest_meta or {}

    lines = [
        "# MedFrame-Audit: Spatiotemporal Shortcut & Redundancy Diagnosis Report",
        "",
        "## 1. Metadata & Reproducibility Checksums",
        "",
        f"- **Dataset:** `{m_meta.get('repo_id', 'SuhaoYu1020/MedFrameQA')}` (`{m_meta.get('split', 'test')}`)",
        f"- **Sample Size (`n`):** {meta.get('n_items')} (strictly 1 item per unique `video_id`: `{m_meta.get('deduplicate_by_video_id', True)}`)",
        f"- **Manifest SHA-256:** `{meta.get('manifest_sha256') or m_meta.get('manifest_sha256', 'N/A')}`",
        f"- **Model:** `{meta.get('model_name')}` (`is_mock={meta.get('is_mock')}`)",
        f"- **Bootstrap:** {meta.get('bootstrap_resamples')} resamples (95% CI, seed={meta.get('seed')})",
        "",
        "## 2. Progressive Spatiotemporal Cue-Removal Ladder",
        "",
        "| Condition | N | Correct | Accuracy | 95% Bootstrap CI | Parse Failures | Parse-Failure Rate |",
        "| --- | ---: | ---: | ---: | --- | ---: | ---: |",
    ]
    for cond, cm in metrics["condition_metrics"].items():
        lines.append(
            f"| `{cond}` | {cm['n']} | {cm['correct']} | {_fmt(cm['accuracy'])} | "
            f"[{_fmt(cm['ci_low'])}, {_fmt(cm['ci_high'])}] | {cm['parse_failed_count']} | {_fmt(cm['parse_failure_rate'])} |"
        )

    diag = metrics.get("diagnostics", {})
    lines.extend([
        "",
        "## 3. Shortcut Decomposition, Order Blindness & Training-Free Diff Gain",
        "",
        "| Diagnostic Metric | Estimate | 95% Bootstrap CI | Counts (Num / Den) |",
        "| --- | ---: | --- | ---: |",
    ])
    for key, label in [
        ("text_shortcut_rate", "Text-Prior Shortcut Rate $P(\\text{text\\_only}\\checkmark \\mid \\text{full}\\checkmark)$"),
        ("single_frame_shortcut_rate", "Single-Frame Static Shortcut Rate $P(\\text{single}\\checkmark \\land \\text{text}\\times \\mid \\text{full}\\checkmark)$"),
        ("true_multiframe_synthesis_rate", "True Multi-Frame Synthesis Rate $P(\\text{full}\\checkmark \\land \\text{single}\\times \\land \\text{text}\\times)$"),
        ("order_blindness_overall", "Order Blindness (Overall)"),
        ("order_blindness_explicit", "Order Blindness (Order-Explicit Questions)"),
        ("order_blindness_implicit", "Order Blindness (Order-Implicit Questions)"),
        ("partial_contradiction_blindness_rate", "Partial-Sequence Contradiction Blindness (Last Frame Swapped)"),
        ("diff_augmentation_gain", "Training-Free Diff-Map Gain ($\\text{Acc}_{\\text{diff}} - \\text{Acc}_{\\text{full}}$)"),
    ]:
        if key in diag:
            d = diag[key]
            ci_s = f"[{_fmt(d.get('ci_low'))}, {_fmt(d.get('ci_high'))}]" if d.get("ci_low") is not None else "—"
            cnt_s = f"{d['numerator']} / {d['denominator']}" if "numerator" in d else "—"
            lines.append(f"| {label} | {_fmt(d.get('value'))} | {ci_s} | {cnt_s} |")

    mcn = metrics.get("mcnemar_tests", {})
    if mcn:
        lines.extend([
            "",
            "### McNemar's Paired Significance Tests (vs. `full_ordered`)",
            "",
            "| Comparison | Discordant ($n_{10} / n_{01}$) | $\\chi^2_{\\text{cc}}$ | Exact $p$-value | Significant ($\\alpha=0.05$) |",
            "| --- | ---: | ---: | ---: | --- |",
        ])
        for comp, res in mcn.items():
            lines.append(
                f"| `{comp}` | {res['a_only_n10']} / {res['b_only_n01']} | "
                f"{res['chi2_continuity_corrected']:.3f} | {res['p_value']:.4g} | "
                f"{'Yes' if res['significant_at_0_05'] else 'No'} |"
            )

    red = metrics.get("redundancy_analysis", {})
    if red:
        sp = red.get("spearman_r_vs_single_frame_shortcut", {})
        lines.extend([
            "",
            "## 4. DRAMA / MUSTARD Cross-Frame Visual Redundancy Audit",
            "",
            f"- **Spearman Correlation ($R_{{\\text{{seq}}}}$ vs. Single-Frame Shortcut):** $\\rho = {sp.get('rho', 0.0):.3f}$ ($p = {sp.get('p_value', 1.0):.4g}$)",
            "",
            "| Redundancy Tertile | N | Mean $R_{\\text{seq}}$ | Full Acc | Single-Frame Shortcut Rate | True Multi-Frame Synthesis |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ])
        for t_name, tv in red.get("tertiles", {}).items():
            mr = f"{tv['mean_redundancy']:.3f}" if tv.get("mean_redundancy") is not None else "N/A"
            lines.append(
                f"| {t_name} | {tv.get('n', 0)} | {mr} | {_fmt(tv.get('full_ordered_accuracy'))} | "
                f"{_fmt(tv.get('single_frame_shortcut_rate'))} | {_fmt(tv.get('true_multiframe_synthesis_rate'))} |"
            )

    if rl_split_summary:
        cnts = rl_split_summary.get("counts", {})
        lines.extend([
            "",
            "## 5. Thinking-RFT Shortcut-Hardened Split Export",
            "",
            f"- **Shortcut-Hardened Multi-Frame Items (`text_only`✗ & `single_frame`✗):** {rl_split_summary.get('shortcut_hardened_count')} / {rl_split_summary.get('total_evaluated')}",
            f"- **`video_id`-Grouped Splits (Zero Overlap Verified: `{rl_split_summary.get('zero_video_overlap_verified')}`):** `train={cnts.get('train', 0)}`, `val={cnts.get('val', 0)}`, `test={cnts.get('test', 0)}`",
        ])

    lines.extend([
        "",
        "## 6. Breakdowns by Body System & Imaging Modality",
        "",
        "| System | N | Full | Text-Only | Single-Frame | Shuffled | Mismatched | Diff-Aug | Order Blind. | MF Synth. |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for s_name, vals in metrics["breakdowns"]["by_system"].items():
        a = vals["accuracy"]
        lines.append(
            f"| {s_name} | {vals['n']} | {_fmt(a.get('full_ordered'))} | {_fmt(a.get('text_only'))} | "
            f"{_fmt(a.get('single_frame'))} | {_fmt(a.get('shuffled_order'))} | {_fmt(a.get('frame_mismatched'))} | "
            f"{_fmt(a.get('diff_augmented'))} | {_fmt(vals.get('order_blindness_rate'))} | {_fmt(vals.get('true_multiframe_synthesis_rate'))} |"
        )

    lines.extend([
        "",
        "| Modality | N | Full | Text-Only | Single-Frame | Shuffled | Mismatched | Diff-Aug | Order Blind. | MF Synth. |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for m_name, vals in metrics["breakdowns"]["by_modality"].items():
        a = vals["accuracy"]
        lines.append(
            f"| {m_name} | {vals['n']} | {_fmt(a.get('full_ordered'))} | {_fmt(a.get('text_only'))} | "
            f"{_fmt(a.get('single_frame'))} | {_fmt(a.get('shuffled_order'))} | {_fmt(a.get('frame_mismatched'))} | "
            f"{_fmt(a.get('diff_augmented'))} | {_fmt(vals.get('order_blindness_rate'))} | {_fmt(vals.get('true_multiframe_synthesis_rate'))} |"
        )

    lines.extend([
        "",
        "## 7. Diagnostic Figures",
        "",
        f"- ![Cue Ladder]({figures_rel_dir}/fig1_spatiotemporal_cue_ladder.png)",
        f"- ![Shortcut Decomposition]({figures_rel_dir}/fig2_multiframe_shortcut_decomposition.png)",
        f"- ![System & Modality Heatmap]({figures_rel_dir}/fig3_modality_system_heatmap.png)",
        f"- ![Redundancy Dynamics Audit]({figures_rel_dir}/fig4_redundancy_dynamics_audit.png)",
        "",
        "## 8. Qualitative Clinical Failure Examples",
        "",
    ])
    for idx, ex in enumerate(metrics.get("qualitative_examples", []), start=1):
        p = ex["predictions"]
        lines.extend([
            f"### Example {idx}: `{ex['item_id']}` — {ex['failure_mode']}",
            f"- **Clinical Metadata:** `{ex['system']}` / `{ex['organ']}` / `{ex['modality']}` | Frames: `{ex['num_frames']}` | Order-Explicit: `{ex['order_explicit']}` | $R_{{\\text{{seq}}}}$: `{ex['mean_redundancy']}` | **Gold:** `{ex['gold_label']}`",
            f"- **Predictions:** `full={p['full_ordered']}`, `text_only={p['text_only']}`, `single_frame={p['single_frame']}`, `shuffled={p['shuffled_order']}` (order={ex['shuffled_order_indices']}), `mismatched={p['frame_mismatched']}` (donor=`{ex['mismatched_source_id']}` [{ex['mismatched_source_system']}]), `diff_aug={p['diff_augmented']}`",
            f"- **`shuffled_order` Reasoning:** {ex['shuffled_reasoning_snippet']}",
            f"- **`frame_mismatched` Reasoning:** {ex['mismatched_reasoning_snippet']}",
            "",
        ])

    report_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8", newline="\n")
    return report_path
