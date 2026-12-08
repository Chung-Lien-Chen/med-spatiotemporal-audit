"""Real zero-mock dataset forensics: video_id clustering, option-length shortcuts, and visual dynamics."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
from scipy.stats import binomtest, kruskal, wilcoxon

from src.data_loader import normalize_options_and_label


def analyze_video_clustering(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Quantify within-video question clustering across the full MedFrameQA dataset."""
    if not rows:
        raise ValueError("Cannot analyze clustering on empty rows.")

    counts = Counter(str(r.get("video_id") or r.get("question_id")) for r in rows)
    vals = np.array(list(counts.values()), dtype=int)
    multi_video_count = int(np.sum(vals > 1))
    rows_in_multi_videos = int(np.sum(vals[vals > 1]))

    top_clusters = [
        {"video_id": vid, "num_questions": int(cnt)}
        for vid, cnt in counts.most_common(5)
    ]
    return {
        "total_questions": int(len(rows)),
        "unique_video_ids": int(len(counts)),
        "videos_with_multiple_questions": multi_video_count,
        "fraction_questions_in_clustered_videos": round(rows_in_multi_videos / len(rows), 6),
        "max_questions_per_video": int(np.max(vals)),
        "mean_questions_per_video": round(float(np.mean(vals)), 3),
        "median_questions_per_video": float(np.median(vals)),
        "p90_questions_per_video": float(np.quantile(vals, 0.90)),
        "top_clustered_videos": top_clusters,
        "raw_counts_per_video": [int(v) for v in vals],
    }


def analyze_option_length_shortcut(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Measure the zero-vision 'longest_option' blind shortcut across MedFrameQA."""
    if not rows:
        raise ValueError("Cannot analyze option lengths on empty rows.")

    gold_lens: List[float] = []
    mean_dist_lens: List[float] = []
    hits: List[bool] = []
    by_mod: Dict[str, List[bool]] = defaultdict(list)

    for r in rows:
        raw_opts = r.get("options", [])
        raw_ans = r.get("correct_answer") or r.get("label")
        opts, label = normalize_options_and_label(raw_opts, raw_ans)
        if not opts or label not in opts:
            continue

        ordered_keys = sorted(opts.keys())
        lengths = {k: len(opts[k]) for k in ordered_keys}
        # Deterministic tie-break: first key achieving max length
        longest_key = max(ordered_keys, key=lambda k: lengths[k])
        is_hit = longest_key == label
        hits.append(is_hit)
        by_mod[str(r.get("modality", "Unknown"))].append(is_hit)

        g_len = float(lengths[label])
        other_lens = [float(lengths[k]) for k in ordered_keys if k != label]
        if other_lens:
            gold_lens.append(g_len)
            mean_dist_lens.append(float(np.mean(other_lens)))

    n_valid = len(hits)
    n_correct = int(sum(hits))
    chance = 1.0 / 6.0
    p_binom = float(binomtest(n_correct, n_valid, p=chance, alternative="greater").pvalue) if n_valid > 0 else 1.0

    if len(gold_lens) >= 2 and not np.allclose(gold_lens, mean_dist_lens):
        w_res = wilcoxon(gold_lens, mean_dist_lens, alternative="greater")
        p_wilcoxon = float(w_res.pvalue)
    else:
        p_wilcoxon = 1.0

    mod_breakdown = {}
    for mod, mod_hits in sorted(by_mod.items()):
        m_n = len(mod_hits)
        m_c = int(sum(mod_hits))
        mod_breakdown[mod] = {
            "n": m_n,
            "correct": m_c,
            "longest_option_accuracy": round(m_c / m_n, 6) if m_n > 0 else 0.0,
            "p_value_vs_chance": float(binomtest(m_c, m_n, p=chance, alternative="greater").pvalue)
            if m_n > 0
            else 1.0,
        }

    return {
        "n_evaluated": n_valid,
        "chance_baseline_6way": round(chance, 6),
        "longest_option_correct": n_correct,
        "longest_option_accuracy": round(n_correct / n_valid, 6) if n_valid > 0 else 0.0,
        "binom_p_value_vs_chance": p_binom,
        "mean_gold_char_len": round(float(np.mean(gold_lens)), 2) if gold_lens else 0.0,
        "mean_distractor_char_len": round(float(np.mean(mean_dist_lens)), 2) if mean_dist_lens else 0.0,
        "wilcoxon_p_value_gold_gt_distractor": p_wilcoxon,
        "by_modality": mod_breakdown,
    }


def analyze_real_visual_dynamics(manifest_items: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Summarize empirical inter-frame redundancy (R_seq) and change energy (E_delta) by modality."""
    by_mod_r: Dict[str, List[float]] = defaultdict(list)
    by_mod_e: Dict[str, List[float]] = defaultdict(list)

    for item in manifest_items:
        mod = str(item.get("modality", "Unknown"))
        by_mod_r[mod].append(float(item.get("mean_redundancy", 1.0)))
        by_mod_e[mod].append(float(item.get("mean_change_energy", 0.0)))

    groups_r = [vals for _, vals in sorted(by_mod_r.items()) if len(vals) > 0]
    if len(groups_r) >= 2:
        all_r = [v for g in groups_r for v in g]
        if len(set(all_r)) > 1:
            kw_res = kruskal(*groups_r)
            kw_stat = float(kw_res.statistic)
            kw_p = float(kw_res.pvalue)
        else:
            kw_stat, kw_p = 0.0, 1.0
    else:
        kw_stat, kw_p = 0.0, 1.0

    summary_by_mod = {}
    for mod in sorted(by_mod_r.keys()):
        r_arr = np.asarray(by_mod_r[mod], dtype=float)
        e_arr = np.asarray(by_mod_e[mod], dtype=float)
        summary_by_mod[mod] = {
            "n": int(len(r_arr)),
            "redundancy_mean": round(float(np.mean(r_arr)), 4),
            "redundancy_median": round(float(np.median(r_arr)), 4),
            "redundancy_iqr": round(float(np.quantile(r_arr, 0.75) - np.quantile(r_arr, 0.25)), 4),
            "change_energy_mean": round(float(np.mean(e_arr)), 4),
            "change_energy_median": round(float(np.median(e_arr)), 4),
        }

    return {
        "n_items": int(len(manifest_items)),
        "kruskal_wallis_redundancy_across_modalities": {
            "H_statistic": round(kw_stat, 4),
            "p_value": kw_p,
        },
        "by_modality": summary_by_mod,
    }


def save_forensics_json(payload: Dict[str, Any], out_path: Path) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Strip raw count vector before writing concise JSON report
    clean = dict(payload)
    if "video_clustering" in clean and "raw_counts_per_video" in clean["video_clustering"]:
        vc = dict(clean["video_clustering"])
        vc.pop("raw_counts_per_video", None)
        clean["video_clustering"] = vc
    out_path.write_text(
        json.dumps(clean, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
