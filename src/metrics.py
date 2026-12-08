"""Statistical evaluation: 3-way decomposition, Order Blindness, McNemar's test, Spearman R_seq, RL export."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import binomtest, spearmanr

from src.model_runner import sanitize_model_name
from src.perturbations import CONDITIONS


def load_condition_predictions(
    raw_dir: Path,
    model_name: str,
    conditions: Sequence[str] = CONDITIONS,
) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """Load JSONL predictions per condition keyed by item_id."""
    raw_dir = Path(raw_dir)
    sanitized = sanitize_model_name(model_name)
    preds: Dict[str, Dict[str, Dict[str, Any]]] = {}

    for cond in conditions:
        path = raw_dir / f"{sanitized}_{cond}.jsonl"
        if not path.exists():
            raise FileNotFoundError(f"Missing prediction file for condition '{cond}': {path}")
        by_id: Dict[str, Dict[str, Any]] = {}
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                by_id[str(rec["item_id"])] = rec
        preds[cond] = by_id

    return preds


def bootstrap_ci(
    statistic_fn: Callable[[np.ndarray], Optional[float]],
    n_items: int,
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> Tuple[Optional[float], Optional[float]]:
    """Compute paired percentile bootstrap confidence intervals."""
    if n_items <= 0:
        return None, None
    rng = np.random.default_rng(seed)
    vals: List[float] = []
    for _ in range(n_resamples):
        idx = rng.integers(0, n_items, size=n_items)
        v = statistic_fn(idx)
        if v is not None and np.isfinite(v):
            vals.append(float(v))
    if not vals:
        return None, None
    alpha = (1.0 - confidence) / 2.0
    low, high = np.quantile(vals, [alpha, 1.0 - alpha])
    return float(low), float(high)


def mcnemar_test(a_correct: np.ndarray, b_correct: np.ndarray) -> Dict[str, Any]:
    """Run exact two-sided McNemar's test + continuity-corrected chi2."""
    a = np.asarray(a_correct, dtype=bool)
    b = np.asarray(b_correct, dtype=bool)
    if len(a) != len(b):
        raise ValueError("Paired arrays for McNemar's test must have equal length.")

    n11 = int(np.sum(a & b))
    n10 = int(np.sum(a & ~b))
    n01 = int(np.sum(~a & b))
    n00 = int(np.sum(~a & ~b))
    discordant = n10 + n01

    if discordant == 0:
        p_val = 1.0
        chi2_cc = 0.0
    else:
        p_val = float(binomtest(min(n10, n01), discordant, p=0.5, alternative="two-sided").pvalue)
        chi2_cc = float(((abs(n10 - n01) - 1.0) ** 2) / discordant) if abs(n10 - n01) >= 1 else 0.0

    return {
        "n": int(len(a)),
        "both_correct_n11": n11,
        "a_only_n10": n10,
        "b_only_n01": n01,
        "both_wrong_n00": n00,
        "discordant_pairs": discordant,
        "chi2_continuity_corrected": chi2_cc,
        "p_value": p_val,
        "significant_at_0_05": bool(p_val < 0.05),
    }


def _safe_rate(num: int, den: int) -> Optional[float]:
    return (float(num) / float(den)) if den > 0 else None


def _compute_group_breakdown(
    group_ids: Sequence[str],
    preds_by_condition: Dict[str, Dict[str, Dict[str, Any]]],
    conditions: Sequence[str],
) -> Dict[str, Any]:
    """Compute subgroup accuracies and spatiotemporal diagnostic rates."""
    n = len(group_ids)
    out: Dict[str, Any] = {"n": n, "accuracy": {}, "parse_failure_rate": {}}
    for cond in conditions:
        recs = [preds_by_condition[cond][iid] for iid in group_ids]
        correct = sum(1 for r in recs if bool(r["is_correct"]))
        failed = sum(1 for r in recs if bool(r["parse_failed"]))
        out["accuracy"][cond] = _safe_rate(correct, n)
        out["parse_failure_rate"][cond] = _safe_rate(failed, n)

    if {"full_ordered", "text_only", "single_frame"}.issubset(preds_by_condition.keys()):
        full_c = np.array([bool(preds_by_condition["full_ordered"][i]["is_correct"]) for i in group_ids])
        txt_c = np.array([bool(preds_by_condition["text_only"][i]["is_correct"]) for i in group_ids])
        sf_c = np.array([bool(preds_by_condition["single_frame"][i]["is_correct"]) for i in group_ids])

        n_full = int(np.sum(full_c))
        n_txt_sc = int(np.sum(full_c & txt_c))
        n_sf_sc = int(np.sum(full_c & ~txt_c & sf_c))
        n_mf = int(np.sum(full_c & ~txt_c & ~sf_c))
        out["text_shortcut_rate"] = _safe_rate(n_txt_sc, n_full)
        out["single_frame_shortcut_rate"] = _safe_rate(n_sf_sc, n_full)
        out["true_multiframe_synthesis_rate"] = _safe_rate(n_mf, n)

    if {"full_ordered", "shuffled_order"}.issubset(preds_by_condition.keys()):
        valid_full = [
            i for i in group_ids if preds_by_condition["full_ordered"][i].get("predicted_answer") is not None
        ]
        blind = sum(
            1
            for i in valid_full
            if preds_by_condition["shuffled_order"][i].get("predicted_answer")
            == preds_by_condition["full_ordered"][i].get("predicted_answer")
        )
        out["order_blindness_rate"] = _safe_rate(blind, len(valid_full))

    if {"full_ordered", "frame_mismatched"}.issubset(preds_by_condition.keys()):
        valid_full = [
            i for i in group_ids if preds_by_condition["full_ordered"][i].get("predicted_answer") is not None
        ]
        blind_m = sum(
            1
            for i in valid_full
            if preds_by_condition["frame_mismatched"][i].get("predicted_answer")
            == preds_by_condition["full_ordered"][i].get("predicted_answer")
        )
        out["partial_contradiction_blindness_rate"] = _safe_rate(blind_m, len(valid_full))

    return out


def _select_qualitative_examples(
    common_ids: Sequence[str],
    preds_by_condition: Dict[str, Dict[str, Dict[str, Any]]],
    num_examples: int = 5,
) -> List[Dict[str, Any]]:
    """Select diverse clinical failure examples prioritizing order blindness, single-frame shortcut, and mismatch blindness."""
    order_blind_explicit: List[str] = []
    sf_shortcut_blind: List[str] = []
    mismatch_blind: List[str] = []
    fallback: List[str] = []

    for iid in common_ids:
        rf = preds_by_condition["full_ordered"][iid]
        rt = preds_by_condition["text_only"][iid]
        rsf = preds_by_condition["single_frame"][iid]
        rsh = preds_by_condition["shuffled_order"][iid]
        rmis = preds_by_condition["frame_mismatched"][iid]

        f_ok = bool(rf["is_correct"])
        t_ok = bool(rt["is_correct"])
        sf_ok = bool(rsf["is_correct"])
        f_pred = rf.get("predicted_answer")
        same_shuf = f_pred is not None and rsh.get("predicted_answer") == f_pred
        same_mis = f_pred is not None and rmis.get("predicted_answer") == f_pred
        order_exp = bool(rf.get("order_explicit", False))

        if f_ok and not t_ok and not sf_ok and order_exp and same_shuf:
            order_blind_explicit.append(iid)
        elif f_ok and not t_ok and sf_ok and same_mis:
            sf_shortcut_blind.append(iid)
        elif f_ok and not t_ok and same_mis:
            mismatch_blind.append(iid)
        elif f_ok and (same_shuf or same_mis):
            fallback.append(iid)

    # Prefer CNS, musculoskeletal, and ultrasound items when available
    def _cv_priority(iid: str) -> Tuple[int, str]:
        rec = preds_by_condition["full_ordered"][iid]
        is_pref = (
            rec.get("system") in ("central_nervous_system", "musculoskeletal_system")
            or rec.get("modality") == "ultrasound"
        )
        return (0 if is_pref else 1, iid)

    order_blind_explicit.sort(key=_cv_priority)
    sf_shortcut_blind.sort(key=_cv_priority)
    mismatch_blind.sort(key=_cv_priority)
    fallback.sort(key=_cv_priority)

    picked: List[Tuple[str, str]] = []
    seen = set()
    for bucket, tag, cap in [
        (order_blind_explicit, "Order Blindness on Chronological Prompt", 2),
        (sf_shortcut_blind, "Single-Frame Static Shortcut + Last-Frame Mismatch Blindness", 2),
        (mismatch_blind, "Partial-Sequence Contradiction Blindness", 2),
        (fallback, "Shortcut / Invariance Failure", num_examples),
    ]:
        added = 0
        for iid in bucket:
            if len(picked) >= num_examples or added >= cap:
                break
            if iid not in seen:
                picked.append((iid, tag))
                seen.add(iid)
                added += 1

    examples: List[Dict[str, Any]] = []
    for iid, mode in picked[:num_examples]:
        rf = preds_by_condition["full_ordered"][iid]
        rt = preds_by_condition["text_only"][iid]
        rsf = preds_by_condition["single_frame"][iid]
        rsh = preds_by_condition["shuffled_order"][iid]
        rmis = preds_by_condition["frame_mismatched"][iid]
        rdiff = preds_by_condition.get("diff_augmented", {}).get(iid, {})
        examples.append(
            {
                "item_id": iid,
                "failure_mode": mode,
                "system": rf.get("system", "Unknown"),
                "organ": rf.get("organ", "Unknown"),
                "modality": rf.get("modality", "Unknown"),
                "num_frames": rf.get("original_num_frames"),
                "order_explicit": bool(rf.get("order_explicit", False)),
                "mean_redundancy": rf.get("mean_redundancy"),
                "gold_label": rf.get("label"),
                "predictions": {
                    "full_ordered": rf.get("predicted_answer"),
                    "text_only": rt.get("predicted_answer"),
                    "single_frame": rsf.get("predicted_answer"),
                    "shuffled_order": rsh.get("predicted_answer"),
                    "frame_mismatched": rmis.get("predicted_answer"),
                    "diff_augmented": rdiff.get("predicted_answer"),
                },
                "shuffled_order_indices": rsh.get("frame_order_indices"),
                "mismatched_source_id": rmis.get("mismatched_source_id"),
                "mismatched_source_system": rmis.get("mismatched_source_system"),
                "shuffled_reasoning_snippet": str(rsh.get("raw_response", "")).strip()[:280],
                "mismatched_reasoning_snippet": str(rmis.get("raw_response", "")).strip()[:280],
            }
        )
    return examples


def export_rl_shortcut_hardened_splits(
    common_ids: Sequence[str],
    preds_by_condition: Dict[str, Dict[str, Dict[str, Any]]],
    manifest_items: Optional[Sequence[Dict[str, Any]]] = None,
    split_ratios: Sequence[float] = (0.70, 0.15, 0.15),
    seed: int = 42,
    output_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Export video_id-grouped train/val/test splits of shortcut-hardened multi-frame items for Thinking-RFT."""
    if len(split_ratios) != 3 or abs(sum(split_ratios) - 1.0) > 1e-6:
        raise ValueError(f"split_ratios must sum to 1.0, got {split_ratios}")

    manifest_by_id = {str(m["item_id"]): m for m in (manifest_items or [])}
    hardened_items: List[Dict[str, Any]] = []

    for iid in common_ids:
        rf = preds_by_condition["full_ordered"][iid]
        rt = preds_by_condition.get("text_only", {}).get(iid, {})
        rsf = preds_by_condition.get("single_frame", {}).get(iid, {})

        # Items that cannot be solved by text_only OR single_frame shortcuts -> true multi-frame targets
        is_hardened = (not bool(rt.get("is_correct", False))) and (not bool(rsf.get("is_correct", False)))
        if is_hardened:
            m_row = manifest_by_id.get(iid, {})
            hardened_items.append(
                {
                    "item_id": iid,
                    "video_id": str(rf.get("video_id") or m_row.get("video_id") or iid),
                    "system": rf.get("system"),
                    "modality": rf.get("modality"),
                    "label": rf.get("label"),
                    "order_explicit": bool(rf.get("order_explicit", False)),
                    "mean_redundancy": rf.get("mean_redundancy"),
                }
            )

    # Group strictly by video_id so zero video overlap is possible across splits
    by_vid: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for it in hardened_items:
        by_vid[it["video_id"]].append(it)

    vids = sorted(by_vid.keys())
    rng = random.Random(seed)
    rng.shuffle(vids)

    n_vids = len(vids)
    n_train = int(round(n_vids * split_ratios[0]))
    n_val = int(round(n_vids * split_ratios[1]))
    if n_vids >= 3:
        n_train = max(1, min(n_train, n_vids - 2))
        n_val = max(1, min(n_val, n_vids - n_train - 1))

    train_vids = set(vids[:n_train])
    val_vids = set(vids[n_train : n_train + n_val])
    test_vids = set(vids[n_train + n_val :])

    assert train_vids.isdisjoint(val_vids)
    assert train_vids.isdisjoint(test_vids)
    assert val_vids.isdisjoint(test_vids)

    splits = {
        "train": [it for v in sorted(train_vids) for it in by_vid[v]],
        "val": [it for v in sorted(val_vids) for it in by_vid[v]],
        "test": [it for v in sorted(test_vids) for it in by_vid[v]],
    }
    payload = {
        "summary": {
            "total_evaluated": len(common_ids),
            "shortcut_hardened_count": len(hardened_items),
            "unique_video_ids": n_vids,
            "zero_video_overlap_verified": True,
            "counts": {k: len(v) for k, v in splits.items()},
            "seed": seed,
        },
        "splits": splits,
    }

    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
    return payload


def compute_all_metrics(
    preds_by_condition: Dict[str, Dict[str, Dict[str, Any]]],
    meta: Optional[Dict[str, Any]] = None,
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
    num_qualitative_examples: int = 5,
) -> Dict[str, Any]:
    """Compute condition accuracies, 3-way decomposition, Order/Mismatch Blindness, McNemar tests, and R_seq analysis."""
    conditions = [c for c in CONDITIONS if c in preds_by_condition]
    if not conditions:
        raise ValueError("No condition predictions provided.")

    common_ids = sorted(set.intersection(*(set(preds_by_condition[c].keys()) for c in conditions)))
    if not common_ids:
        raise ValueError("No overlapping item_ids found across conditions.")

    n_items = len(common_ids)

    # 1. Per-condition accuracy + parse-failure rates + bootstrap CIs
    condition_metrics: Dict[str, Any] = {}
    correct_arrays: Dict[str, np.ndarray] = {}
    for c_idx, cond in enumerate(conditions):
        recs = [preds_by_condition[cond][i] for i in common_ids]
        arr_c = np.array([bool(r["is_correct"]) for r in recs], dtype=bool)
        arr_f = np.array([bool(r["parse_failed"]) for r in recs], dtype=bool)
        correct_arrays[cond] = arr_c
        ci_low, ci_high = bootstrap_ci(
            lambda idx, a=arr_c: float(np.mean(a[idx])),
            n_items=n_items,
            n_resamples=n_resamples,
            confidence=confidence,
            seed=seed + c_idx,
        )
        condition_metrics[cond] = {
            "n": n_items,
            "correct": int(np.sum(arr_c)),
            "accuracy": float(np.mean(arr_c)),
            "ci_low": ci_low,
            "ci_high": ci_high,
            "parse_failed_count": int(np.sum(arr_f)),
            "parse_failure_rate": float(np.mean(arr_f)),
        }

    # 2. Spatiotemporal diagnostic metrics
    diagnostics: Dict[str, Any] = {}
    if {"full_ordered", "text_only", "single_frame"}.issubset(correct_arrays.keys()):
        fc = correct_arrays["full_ordered"]
        tc = correct_arrays["text_only"]
        sfc = correct_arrays["single_frame"]

        n_full = int(np.sum(fc))
        n_txt_sc = int(np.sum(fc & tc))
        n_sf_sc = int(np.sum(fc & ~tc & sfc))
        n_mf = int(np.sum(fc & ~tc & ~sfc))
        n_other_wrong = n_items - (n_txt_sc + n_sf_sc + n_mf)

        txt_rate = _safe_rate(n_txt_sc, n_full)
        txt_ci = bootstrap_ci(
            lambda idx: (
                float(np.sum(fc[idx] & tc[idx])) / float(np.sum(fc[idx]))
                if np.sum(fc[idx]) > 0
                else None
            ),
            n_items=n_items,
            n_resamples=n_resamples,
            confidence=confidence,
            seed=seed + 20,
        )

        sf_rate = _safe_rate(n_sf_sc, n_full)
        sf_ci = bootstrap_ci(
            lambda idx: (
                float(np.sum(fc[idx] & ~tc[idx] & sfc[idx])) / float(np.sum(fc[idx]))
                if np.sum(fc[idx]) > 0
                else None
            ),
            n_items=n_items,
            n_resamples=n_resamples,
            confidence=confidence,
            seed=seed + 21,
        )

        mf_cond_rate = _safe_rate(n_mf, n_full)
        mf_cond_ci = bootstrap_ci(
            lambda idx: (
                float(np.sum(fc[idx] & ~tc[idx] & ~sfc[idx])) / float(np.sum(fc[idx]))
                if np.sum(fc[idx]) > 0
                else None
            ),
            n_items=n_items,
            n_resamples=n_resamples,
            confidence=confidence,
            seed=seed + 22,
        )

        mf_joint_rate = float(np.mean(fc & ~tc & ~sfc))
        mf_joint_ci = bootstrap_ci(
            lambda idx: float(np.mean(fc[idx] & ~tc[idx] & ~sfc[idx])),
            n_items=n_items,
            n_resamples=n_resamples,
            confidence=confidence,
            seed=seed + 23,
        )

        diagnostics["text_shortcut_rate"] = {
            "value": txt_rate,
            "ci_low": txt_ci[0],
            "ci_high": txt_ci[1],
            "numerator": n_txt_sc,
            "denominator": n_full,
        }
        diagnostics["single_frame_shortcut_rate"] = {
            "value": sf_rate,
            "ci_low": sf_ci[0],
            "ci_high": sf_ci[1],
            "numerator": n_sf_sc,
            "denominator": n_full,
        }
        diagnostics["conditional_multiframe_synthesis_rate"] = {
            "value": mf_cond_rate,
            "ci_low": mf_cond_ci[0],
            "ci_high": mf_cond_ci[1],
            "numerator": n_mf,
            "denominator": n_full,
        }
        diagnostics["true_multiframe_synthesis_rate"] = {
            "value": mf_joint_rate,
            "ci_low": mf_joint_ci[0],
            "ci_high": mf_joint_ci[1],
            "numerator": n_mf,
            "denominator": n_items,
        }
        diagnostics["decomposition_counts"] = {
            "text_shortcut": n_txt_sc,
            "single_frame_shortcut": n_sf_sc,
            "true_multiframe_synthesis": n_mf,
            "full_incorrect": n_other_wrong,
        }

    # Order Blindness (overall + stratified by order_explicit)
    if {"full_ordered", "shuffled_order"}.issubset(preds_by_condition.keys()):
        full_pred = np.array(
            [preds_by_condition["full_ordered"][i].get("predicted_answer") for i in common_ids],
            dtype=object,
        )
        shuf_pred = np.array(
            [preds_by_condition["shuffled_order"][i].get("predicted_answer") for i in common_ids],
            dtype=object,
        )
        order_exp_arr = np.array(
            [bool(preds_by_condition["full_ordered"][i].get("order_explicit", False)) for i in common_ids],
            dtype=bool,
        )
        valid_full = full_pred != None  # noqa: E711
        same_shuf = valid_full & (shuf_pred == full_pred)

        def _blind_stats(mask: np.ndarray, s_offset: int) -> Dict[str, Any]:
            sub_idx = np.where(mask)[0]
            if len(sub_idx) == 0:
                return {"value": None, "ci_low": None, "ci_high": None, "numerator": 0, "denominator": 0}
            sub_valid = valid_full[sub_idx]
            sub_same = same_shuf[sub_idx]
            val = _safe_rate(int(np.sum(sub_same)), int(np.sum(sub_valid)))
            ci = bootstrap_ci(
                lambda ridx: (
                    float(np.sum(sub_same[ridx])) / float(np.sum(sub_valid[ridx]))
                    if np.sum(sub_valid[ridx]) > 0
                    else None
                ),
                n_items=len(sub_idx),
                n_resamples=n_resamples,
                confidence=confidence,
                seed=seed + s_offset,
            )
            return {
                "value": val,
                "ci_low": ci[0],
                "ci_high": ci[1],
                "numerator": int(np.sum(sub_same)),
                "denominator": int(np.sum(sub_valid)),
            }

        diagnostics["order_blindness_overall"] = _blind_stats(np.ones(n_items, dtype=bool), 30)
        diagnostics["order_blindness_explicit"] = _blind_stats(order_exp_arr, 31)
        diagnostics["order_blindness_implicit"] = _blind_stats(~order_exp_arr, 32)

        if np.any(order_exp_arr):
            fc_exp = correct_arrays["full_ordered"][order_exp_arr]
            sc_exp = correct_arrays["shuffled_order"][order_exp_arr]
            drop_ci = bootstrap_ci(
                lambda ridx: float(np.mean(fc_exp[ridx]) - np.mean(sc_exp[ridx])),
                n_items=int(np.sum(order_exp_arr)),
                n_resamples=n_resamples,
                confidence=confidence,
                seed=seed + 33,
            )
            diagnostics["order_drop_explicit"] = {
                "value": float(np.mean(fc_exp) - np.mean(sc_exp)),
                "ci_low": drop_ci[0],
                "ci_high": drop_ci[1],
                "n_explicit": int(np.sum(order_exp_arr)),
            }

    # Partial-Sequence Contradiction Blindness
    if {"full_ordered", "frame_mismatched"}.issubset(preds_by_condition.keys()):
        full_pred = np.array(
            [preds_by_condition["full_ordered"][i].get("predicted_answer") for i in common_ids],
            dtype=object,
        )
        mis_pred = np.array(
            [preds_by_condition["frame_mismatched"][i].get("predicted_answer") for i in common_ids],
            dtype=object,
        )
        valid_full = full_pred != None  # noqa: E711
        same_mis = valid_full & (mis_pred == full_pred)
        ci_mis = bootstrap_ci(
            lambda idx: (
                float(np.sum(same_mis[idx])) / float(np.sum(valid_full[idx]))
                if np.sum(valid_full[idx]) > 0
                else None
            ),
            n_items=n_items,
            n_resamples=n_resamples,
            confidence=confidence,
            seed=seed + 34,
        )
        diagnostics["partial_contradiction_blindness_rate"] = {
            "value": _safe_rate(int(np.sum(same_mis)), int(np.sum(valid_full))),
            "ci_low": ci_mis[0],
            "ci_high": ci_mis[1],
            "numerator": int(np.sum(same_mis)),
            "denominator": int(np.sum(valid_full)),
        }

    # Training-Free Difference Augmentation Gain
    if {"full_ordered", "diff_augmented"}.issubset(correct_arrays.keys()):
        fc = correct_arrays["full_ordered"]
        dc = correct_arrays["diff_augmented"]
        gain = float(np.mean(dc) - np.mean(fc))
        gain_ci = bootstrap_ci(
            lambda idx: float(np.mean(dc[idx]) - np.mean(fc[idx])),
            n_items=n_items,
            n_resamples=n_resamples,
            confidence=confidence,
            seed=seed + 35,
        )
        diagnostics["diff_augmentation_gain"] = {
            "value": gain,
            "ci_low": gain_ci[0],
            "ci_high": gain_ci[1],
        }

    # 3. McNemar paired tests
    mcnemar_results: Dict[str, Any] = {}
    if "full_ordered" in correct_arrays:
        for other in ("text_only", "single_frame", "shuffled_order", "frame_mismatched", "diff_augmented"):
            if other in correct_arrays:
                mcnemar_results[f"full_ordered_vs_{other}"] = mcnemar_test(
                    correct_arrays["full_ordered"], correct_arrays[other]
                )

    # 4. DRAMA/MUSTARD Inter-Frame Redundancy Analysis
    redundancy_analysis: Dict[str, Any] = {}
    ref_cond = conditions[0]
    r_vals = np.array(
        [float(preds_by_condition[ref_cond][i].get("mean_redundancy", 1.0)) for i in common_ids],
        dtype=float,
    )
    if {"full_ordered", "text_only", "single_frame"}.issubset(correct_arrays.keys()) and n_items >= 3:
        fc = correct_arrays["full_ordered"]
        tc = correct_arrays["text_only"]
        sfc = correct_arrays["single_frame"]
        sf_indicator = (fc & ~tc & sfc).astype(float)

        if np.std(r_vals) > 1e-9 and np.std(sf_indicator) > 1e-9:
            sp_res = spearmanr(r_vals, sf_indicator)
            rho = float(sp_res.statistic) if np.isfinite(sp_res.statistic) else 0.0
            pval = float(sp_res.pvalue) if np.isfinite(sp_res.pvalue) else 1.0
        else:
            rho, pval = 0.0, 1.0

        # Tertiles of R_seq
        q33, q66 = np.quantile(r_vals, [1.0 / 3.0, 2.0 / 3.0])
        tertiles = {}
        bins = [
            ("Low Redundancy", r_vals <= q33),
            ("Medium Redundancy", (r_vals > q33) & (r_vals <= q66)),
            ("High Redundancy", r_vals > q66),
        ]
        for label_t, mask in bins:
            sub_ids = [common_ids[k] for k in range(n_items) if mask[k]]
            sub_n = len(sub_ids)
            if sub_n == 0:
                tertiles[label_t] = {"n": 0, "mean_redundancy": None}
                continue
            sub_fc = fc[mask]
            sub_tc = tc[mask]
            sub_sfc = sfc[mask]
            n_f = int(np.sum(sub_fc))
            tertiles[label_t] = {
                "n": sub_n,
                "mean_redundancy": float(np.mean(r_vals[mask])),
                "single_frame_shortcut_rate": _safe_rate(int(np.sum(sub_fc & ~sub_tc & sub_sfc)), n_f),
                "true_multiframe_synthesis_rate": _safe_rate(int(np.sum(sub_fc & ~sub_tc & ~sub_sfc)), sub_n),
                "full_ordered_accuracy": float(np.mean(sub_fc)),
            }

        redundancy_analysis = {
            "spearman_r_vs_single_frame_shortcut": {"rho": rho, "p_value": pval},
            "tertile_cutoffs": [float(q33), float(q66)],
            "tertiles": tertiles,
        }

    # 5. Breakdowns by system and modality
    by_sys_ids: Dict[str, List[str]] = defaultdict(list)
    by_mod_ids: Dict[str, List[str]] = defaultdict(list)
    for iid in common_ids:
        rec = preds_by_condition[ref_cond][iid]
        by_sys_ids[str(rec.get("system", "Unknown"))].append(iid)
        by_mod_ids[str(rec.get("modality", "Unknown"))].append(iid)

    by_system = {
        k: _compute_group_breakdown(v, preds_by_condition, conditions)
        for k, v in sorted(by_sys_ids.items())
    }
    by_modality = {
        k: _compute_group_breakdown(v, preds_by_condition, conditions)
        for k, v in sorted(by_mod_ids.items())
    }

    qualitative = []
    if {"full_ordered", "text_only", "single_frame", "shuffled_order", "frame_mismatched"}.issubset(
        preds_by_condition.keys()
    ):
        qualitative = _select_qualitative_examples(
            common_ids, preds_by_condition, num_examples=num_qualitative_examples
        )

    sample_rec = preds_by_condition[ref_cond][common_ids[0]]
    return {
        "metadata": {
            **(meta or {}),
            "model_name": sample_rec.get("model_name", "unknown"),
            "is_mock": bool(sample_rec.get("is_mock", False)),
            "n_items": n_items,
            "conditions": conditions,
            "bootstrap_resamples": n_resamples,
            "confidence_level": confidence,
            "seed": seed,
        },
        "condition_metrics": condition_metrics,
        "diagnostics": diagnostics,
        "mcnemar_tests": mcnemar_results,
        "redundancy_analysis": redundancy_analysis,
        "breakdowns": {
            "by_system": by_system,
            "by_modality": by_modality,
        },
        "qualitative_examples": qualitative,
    }


def save_metrics(metrics: Dict[str, Any], output_path: Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
