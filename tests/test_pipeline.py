"""Unit and integration tests for MedFrame-Audit spatiotemporal pipeline."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data_loader import (
    deduplicate_by_video_id,
    detect_order_explicit,
    load_manifest,
    save_manifest,
    stratified_sample_medframeqa,
    verify_manifest_checksum,
)
from src.forensics import (
    analyze_option_length_shortcut,
    analyze_real_visual_dynamics,
    analyze_video_clustering,
)
from src.logit_evaluator import (
    ALL_8_CONDITIONS,
    MockLogitRunner,
    analyze_single_model_three_prospects,
    build_logit_perturbation,
    load_logit_predictions,
    run_logit_condition_with_checkpointing,
    select_drama_pruned_indices,
    select_mustard_keyframe_indices,
)
from src.metrics import (
    compute_all_metrics,
    export_rl_shortcut_hardened_splits,
    mcnemar_test,
)
from src.model_runner import MockMLLMRunner, run_condition_with_checkpointing
from src.parser import extract_answer
from src.perturbations import (
    build_all_perturbations,
    build_perturbation,
    deterministic_derangement,
)
from src.visual_dynamics import compute_sequence_dynamics, create_diff_salience_map


# ---------------------------------------------------------------------------
# 1. Video-ID Deduplication, Stratified Sampling & Checksum
# ---------------------------------------------------------------------------

def _make_synthetic_medframeqa_rows() -> list[dict]:
    systems = ["central_nervous_system", "musculoskeletal_system", "respiratory_system"]
    modalities = ["CT", "ultrasound"]
    rows = []
    idx = 0
    for s in systems:
        for m in modalities:
            # Create 2 items sharing same video_id to verify deduplication picks 1 per video_id
            for v in range(3):
                vid = f"vid_{s}_{m}_{v}"
                for q_rep in range(2):
                    rows.append(
                        {
                            "question_id": f"{vid}_q{idx}_{q_rep}",
                            "video_id": vid,
                            "system": s,
                            "organ": "brain" if s == "central_nervous_system" else "lung",
                            "modality": m,
                            "keyword": "test",
                            "question": (
                                "In the later-stage image, what evolution is observed?"
                                if q_rep == 0
                                else "Which pathology is shown across the scans?"
                            ),
                            "options": ["OptA", "OptB", "OptC", "OptD", "OptE", "OptF"],
                            "correct_answer": "B",
                            "reasoning_chain": "Progression observed.",
                            "image_srcs": ["u1", "u2", "u3"],
                        }
                    )
                    idx += 1
    return rows


def test_dedup_stratified_sampling_and_checksum(tmp_path: Path) -> None:
    rows = _make_synthetic_medframeqa_rows()
    deduped = deduplicate_by_video_id(rows, seed=42)
    assert len(deduped) == 18  # 3 systems * 2 modalities * 3 unique videos
    assert len({r["video_id"] for r in deduped}) == 18

    _, manifest1 = stratified_sample_medframeqa(rows, sample_size=12, seed=42, deduplicate_videos=True)
    _, manifest2 = stratified_sample_medframeqa(rows, sample_size=12, seed=42, deduplicate_videos=True)
    assert [x["item_id"] for x in manifest1] == [x["item_id"] for x in manifest2]
    assert len(manifest1) == 12
    assert len({x["video_id"] for x in manifest1}) == 12
    assert len({x["stratum"] for x in manifest1}) == 6

    m_path = tmp_path / "pilot_manifest.jsonl"
    c_path = tmp_path / "pilot_manifest.sha256"
    digest = save_manifest(manifest1, m_path, c_path)
    assert verify_manifest_checksum(m_path, c_path) == digest
    assert load_manifest(m_path, c_path) == manifest1

    m_path.write_text(m_path.read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_manifest_checksum(m_path, c_path)


def test_order_explicit_detector() -> None:
    assert detect_order_explicit("Based on the first and third images, what changed?") is True
    assert detect_order_explicit("What does the later-stage CT show?") is True
    assert detect_order_explicit("Which diagnosis best explains the ultrasound findings?") is False


# ---------------------------------------------------------------------------
# 2. Visual Dynamics (DRAMA + MUSTARD)
# ---------------------------------------------------------------------------

def test_visual_dynamics_and_diff_map(tmp_path: Path) -> None:
    # Identical textured images -> R_seq == 1.0, change == 0.0
    arr1 = np.tile(np.linspace(0, 255, 64, dtype=np.uint8), (64, 1))
    p1 = tmp_path / "f1.png"
    p2 = tmp_path / "f2.png"
    p3 = tmp_path / "f3.png"
    Image.fromarray(arr1, mode="L").save(p1)
    Image.fromarray(arr1, mode="L").save(p2)
    # Inverted gradient -> anti-correlated (clamped to 0.0) and high change energy
    Image.fromarray(255 - arr1, mode="L").save(p3)

    dyn_same = compute_sequence_dynamics([p1, p2], resize_dim=64)
    assert dyn_same["mean_redundancy"] == pytest.approx(1.0, abs=1e-4)
    assert dyn_same["mean_change_energy"] == pytest.approx(0.0, abs=1e-4)

    dyn_diff = compute_sequence_dynamics([p1, p3], resize_dim=64)
    assert dyn_diff["mean_redundancy"] == pytest.approx(0.0, abs=1e-4)
    assert dyn_diff["mean_change_energy"] > 0.3

    diff_png = tmp_path / "diff_out.png"
    out_p = create_diff_salience_map([p1, p3], diff_png, resize_dim=64)
    assert out_p.exists()
    with Image.open(out_p) as im:
        assert im.mode == "RGB"
        assert im.size == (128, 64)


# ---------------------------------------------------------------------------
# 3. 6-Condition Perturbations & Strict Derangement
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n", [2, 3, 4, 5])
def test_deterministic_derangement_moves_all_frames(n: int) -> None:
    perm = deterministic_derangement(n, f"seed:item_{n}")
    assert sorted(perm) == list(range(n))
    assert all(perm[i] != i for i in range(n))


def test_six_perturbations(tmp_path: Path) -> None:
    img_dir = tmp_path / "data" / "raw" / "images"
    img_dir.mkdir(parents=True)
    for name, color, sz in [
        ("a_f1.jpg", (200, 10, 10), (160, 120)),
        ("a_f2.jpg", (10, 200, 10), (160, 120)),
        ("a_f3.jpg", (10, 10, 200), (160, 120)),
        ("b_f1.jpg", (220, 220, 0), (100, 100)),
        ("b_f2.jpg", (0, 220, 220), (100, 100)),
    ]:
        Image.new("RGB", sz, color=color).save(img_dir / name)

    items = [
        {
            "item_id": "item_a",
            "video_id": "vid_a",
            "system": "central_nervous_system",
            "organ": "brain",
            "modality": "CT",
            "question": "What progresses between the first and third images?",
            "options": {"A": "A1", "B": "B1", "C": "C1", "D": "D1", "E": "E1", "F": "F1"},
            "label": "B",
            "order_explicit": True,
            "mean_redundancy": 0.42,
            "mean_change_energy": 0.15,
            "image_paths": [
                "data/raw/images/a_f1.jpg",
                "data/raw/images/a_f2.jpg",
                "data/raw/images/a_f3.jpg",
            ],
        },
        {
            "item_id": "item_b",
            "video_id": "vid_b",
            "system": "musculoskeletal_system",
            "organ": "shoulder",
            "modality": "ultrasound",
            "question": "Which tendon tear is visible?",
            "options": {"A": "A2", "B": "B2", "C": "C2", "D": "D2", "E": "E2", "F": "F2"},
            "label": "A",
            "order_explicit": False,
            "mean_redundancy": 0.78,
            "mean_change_energy": 0.04,
            "image_paths": [
                "data/raw/images/b_f1.jpg",
                "data/raw/images/b_f2.jpg",
            ],
        },
    ]

    p_full = build_perturbation(items[0], "full_ordered", items, tmp_path)
    assert p_full.active_num_frames == 3
    assert p_full.frame_order_indices == (0, 1, 2)

    p_omit = build_perturbation(items[0], "text_only", items, tmp_path, mask_mode="omit")
    assert p_omit.active_num_frames == 0

    p_gray = build_perturbation(items[0], "text_only", items, tmp_path, mask_mode="gray_placeholder")
    assert p_gray.active_num_frames == 3
    with Image.open(p_gray.image_paths[0]) as gim:
        assert gim.size == (160, 120)
        assert gim.getpixel((5, 5)) == (128, 128, 128)

    p_sf = build_perturbation(items[0], "single_frame", items, tmp_path, single_frame_policy="middle")
    assert p_sf.active_num_frames == 1
    assert p_sf.single_frame_idx == 1
    assert p_sf.image_paths == (p_full.image_paths[1],)

    p_shuf = build_perturbation(items[0], "shuffled_order", items, tmp_path)
    assert p_shuf.order_was_changed is True
    assert all(p_shuf.frame_order_indices[i] != i for i in range(3))

    p_mis = build_perturbation(items[0], "frame_mismatched", items, tmp_path)
    assert p_mis.mismatched_source_id == "item_b"
    assert p_mis.mismatched_source_system == "musculoskeletal_system"
    # Earlier frames preserved intact; ONLY final frame swapped
    assert p_mis.image_paths[:2] == p_full.image_paths[:2]
    assert p_mis.image_paths[2] != p_full.image_paths[2]

    p_diff = build_perturbation(items[0], "diff_augmented", items, tmp_path)
    assert p_diff.active_num_frames == 4
    assert Path(p_diff.image_paths[-1]).exists()


# ---------------------------------------------------------------------------
# 4. Parser Edge Cases (6-choice A-F)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "text,expected_pred,expected_fail",
    [
        ("Clinical evolution matches subdural hematoma.\nFinal Answer: F", "F", False),
        ("Final Answer: (c)", "C", False),
        ("Final Answer: A\nCorrection -> Final Answer: E", "E", False),
        ("The correct answer is option D.", "D", False),
        ("Most likely:\n(B)", "B", False),
        ("A diagnosis of TBI cannot be ruled out.", None, True),
        ("Final Answer: H", None, True),  # Out of range for A-F
        ("", None, True),
    ],
)
def test_parser_six_options(text, expected_pred, expected_fail) -> None:
    res = extract_answer(text, valid_options="ABCDEF")
    assert res.predicted == expected_pred
    assert res.parse_failed is expected_fail


# ---------------------------------------------------------------------------
# 5. Metrics Math, Redundancy Audit, RL Split Hygiene & Checkpointing
# ---------------------------------------------------------------------------

def test_metrics_decomposition_blindness_and_rl_splits(tmp_path: Path) -> None:
    # 4 items:
    # 0: full=A(ok), text=A(ok), single=A(ok), shuf=A(same, order_exp=True), mis=A(same), diff=A(ok) -> text_shortcut
    # 1: full=B(ok), text=C(err), single=B(ok), shuf=D(diff, order_exp=True), mis=B(same), diff=B(ok) -> single_frame_shortcut
    # 2: full=C(ok), text=D(err), single=E(err), shuf=C(same, order_exp=False), mis=F(diff), diff=C(ok) -> true_multiframe
    # 3: full=None(fail), text=A(err), single=A(err), shuf=A(err), mis=A(err), diff=D(ok, gold=D) -> diff rescue!
    def mk(iid, vid, cond, pred, gold, exp, r_seq, fail=False):
        return {
            "item_id": iid,
            "video_id": vid,
            "condition": cond,
            "model_name": "m",
            "is_mock": True,
            "label": gold,
            "predicted_answer": pred,
            "parse_failed": fail,
            "is_correct": (not fail) and (pred == gold),
            "system": "central_nervous_system" if iid in ("0", "1") else "musculoskeletal_system",
            "organ": "brain",
            "modality": "CT" if iid in ("0", "1") else "ultrasound",
            "order_explicit": exp,
            "mean_redundancy": r_seq,
            "raw_response": f"Final Answer: {pred}" if not fail else "Uncertain.",
        }

    g = {"0": "A", "1": "B", "2": "C", "3": "D"}
    preds = {
        "full_ordered": {
            "0": mk("0", "v0", "full_ordered", "A", g["0"], True, 0.9),
            "1": mk("1", "v1", "full_ordered", "B", g["1"], True, 0.7),
            "2": mk("2", "v2", "full_ordered", "C", g["2"], False, 0.2),
            "3": mk("3", "v3", "full_ordered", None, g["3"], False, 0.1, fail=True),
        },
        "text_only": {
            "0": mk("0", "v0", "text_only", "A", g["0"], True, 0.9),
            "1": mk("1", "v1", "text_only", "C", g["1"], True, 0.7),
            "2": mk("2", "v2", "text_only", "D", g["2"], False, 0.2),
            "3": mk("3", "v3", "text_only", "A", g["3"], False, 0.1),
        },
        "single_frame": {
            "0": mk("0", "v0", "single_frame", "A", g["0"], True, 0.9),
            "1": mk("1", "v1", "single_frame", "B", g["1"], True, 0.7),
            "2": mk("2", "v2", "single_frame", "E", g["2"], False, 0.2),
            "3": mk("3", "v3", "single_frame", "A", g["3"], False, 0.1),
        },
        "shuffled_order": {
            "0": mk("0", "v0", "shuffled_order", "A", g["0"], True, 0.9),
            "1": mk("1", "v1", "shuffled_order", "D", g["1"], True, 0.7),
            "2": mk("2", "v2", "shuffled_order", "C", g["2"], False, 0.2),
            "3": mk("3", "v3", "shuffled_order", "A", g["3"], False, 0.1),
        },
        "frame_mismatched": {
            "0": mk("0", "v0", "frame_mismatched", "A", g["0"], True, 0.9),
            "1": mk("1", "v1", "frame_mismatched", "B", g["1"], True, 0.7),
            "2": mk("2", "v2", "frame_mismatched", "F", g["2"], False, 0.2),
            "3": mk("3", "v3", "frame_mismatched", "A", g["3"], False, 0.1),
        },
        "diff_augmented": {
            "0": mk("0", "v0", "diff_augmented", "A", g["0"], True, 0.9),
            "1": mk("1", "v1", "diff_augmented", "B", g["1"], True, 0.7),
            "2": mk("2", "v2", "diff_augmented", "C", g["2"], False, 0.2),
            "3": mk("3", "v3", "diff_augmented", "D", g["3"], False, 0.1),
        },
    }

    m = compute_all_metrics(preds, n_resamples=200, seed=42)
    diag = m["diagnostics"]
    assert m["condition_metrics"]["full_ordered"]["accuracy"] == pytest.approx(0.75)
    assert m["condition_metrics"]["diff_augmented"]["accuracy"] == pytest.approx(1.00)
    assert diag["text_shortcut_rate"]["value"] == pytest.approx(1.0 / 3.0)
    assert diag["single_frame_shortcut_rate"]["value"] == pytest.approx(1.0 / 3.0)
    assert diag["true_multiframe_synthesis_rate"]["value"] == pytest.approx(0.25)
    assert diag["order_blindness_explicit"]["value"] == pytest.approx(0.5)
    assert diag["partial_contradiction_blindness_rate"]["value"] == pytest.approx(2.0 / 3.0)
    assert diag["diff_augmentation_gain"]["value"] == pytest.approx(0.25)

    # RL split export must keep items 2 and 3 (both text_only=err & single_frame=err)
    rl_out = export_rl_shortcut_hardened_splits(
        ["0", "1", "2", "3"], preds, output_path=tmp_path / "rl.json"
    )
    assert rl_out["summary"]["shortcut_hardened_count"] == 2
    assert rl_out["summary"]["zero_video_overlap_verified"] is True

    mc0 = mcnemar_test(np.array([True, False]), np.array([True, False]))
    assert mc0["p_value"] == pytest.approx(1.0)


def test_checkpoint_resume_no_duplicates(tmp_path: Path) -> None:
    img_dir = tmp_path / "data" / "raw" / "images"
    img_dir.mkdir(parents=True)
    for k in range(2):
        Image.new("RGB", (64, 64), color=(k * 50, 10, 10)).save(img_dir / f"f{k}.jpg")

    items = [
        {
            "item_id": f"Q-{i}",
            "video_id": f"V-{i}",
            "system": "central_nervous_system" if i % 2 == 0 else "respiratory_system",
            "organ": "brain",
            "modality": "CT",
            "question": f"Case {i}?",
            "options": {"A": "A", "B": "B", "C": "C", "D": "D", "E": "E", "F": "F"},
            "label": "A",
            "order_explicit": True,
            "mean_redundancy": 0.5,
            "mean_change_energy": 0.1,
            "image_paths": ["data/raw/images/f0.jpg", "data/raw/images/f1.jpg"],
        }
        for i in range(4)
    ]
    pert = build_all_perturbations(items, tmp_path, conditions=["full_ordered"])["full_ordered"]
    runner = MockMLLMRunner(base_model_name="test/mock", seed=42)
    raw_dir = tmp_path / "results" / "raw"

    out_p = run_condition_with_checkpointing(runner, pert, "full_ordered", raw_dir, limit=2)
    assert len(out_p.read_text(encoding="utf-8").splitlines()) == 2

    backup_dir = tmp_path / "drive_backup"
    gp = {"total": 4, "done": 2, "run_done": 0, "start_time": 0.0}
    run_condition_with_checkpointing(
        runner,
        pert,
        "full_ordered",
        raw_dir,
        limit=None,
        global_progress=gp,
        backup_dir=backup_dir,
    )
    lines = out_p.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 4
    assert [json.loads(ln)["item_id"] for ln in lines] == ["Q-0", "Q-1", "Q-2", "Q-3"]
    assert gp["done"] == 4
    assert gp["run_done"] == 2
    assert (backup_dir / out_p.name).exists()
    assert len((backup_dir / out_p.name).read_text(encoding="utf-8").splitlines()) == 4


# ---------------------------------------------------------------------------
# 6. Zero-Mock Dataset Forensics
# ---------------------------------------------------------------------------

def test_dataset_forensics_calculations() -> None:
    rows = [
        {
            "question_id": "q1",
            "video_id": "v1",
            "modality": "CT",
            "options": ["short", "very long detailed gold answer", "s2", "s3", "s4", "s5"],
            "correct_answer": "B",
        },
        {
            "question_id": "q2",
            "video_id": "v1",
            "modality": "CT",
            "options": ["a", "b", "longest correct option text here", "d", "e", "f"],
            "correct_answer": "C",
        },
        {
            "question_id": "q3",
            "video_id": "v2",
            "modality": "ultrasound",
            "options": ["gold", "longest distractor string here", "c", "d", "e", "f"],
            "correct_answer": "A",
        },
    ]

    vc = analyze_video_clustering(rows)
    assert vc["total_questions"] == 3
    assert vc["unique_video_ids"] == 2
    assert vc["max_questions_per_video"] == 2
    assert vc["videos_with_multiple_questions"] == 1

    ol = analyze_option_length_shortcut(rows)
    assert ol["n_evaluated"] == 3
    assert ol["longest_option_correct"] == 2
    assert ol["longest_option_accuracy"] == pytest.approx(2.0 / 3.0)

    dyn = analyze_real_visual_dynamics(
        [
            {"modality": "CT", "mean_redundancy": 0.4, "mean_change_energy": 0.2},
            {"modality": "CT", "mean_redundancy": 0.6, "mean_change_energy": 0.1},
            {"modality": "ultrasound", "mean_redundancy": 0.8, "mean_change_energy": 0.05},
        ]
    )
    assert dyn["n_items"] == 3
    assert dyn["by_modality"]["CT"]["redundancy_mean"] == pytest.approx(0.5)
    assert dyn["by_modality"]["ultrasound"]["redundancy_median"] == pytest.approx(0.8)


# ---------------------------------------------------------------------------
# 7. Logit Evaluator & 3-Prospect Pipeline
# ---------------------------------------------------------------------------

def test_drama_pruned_mustard_and_three_prospects(tmp_path: Path) -> None:
    img_dir = tmp_path / "data" / "raw" / "images"
    img_dir.mkdir(parents=True)

    # Frame 0 & Frame 1 identical textured (high redundancy -> pruned!); Frame 2 inverted (kept!)
    grad = np.tile(np.linspace(0, 255, 64, dtype=np.uint8), (64, 1))
    f0 = img_dir / "s_f0.jpg"
    f1 = img_dir / "s_f1.jpg"
    f2 = img_dir / "s_f2.jpg"
    Image.fromarray(grad, mode="L").convert("RGB").save(f0)
    Image.fromarray(grad, mode="L").convert("RGB").save(f1)
    Image.fromarray(255 - grad, mode="L").convert("RGB").save(f2)

    kept_drama = select_drama_pruned_indices([f0, f1, f2], redundancy_threshold=0.65)
    assert kept_drama == [0, 2]

    kf_mustard = select_mustard_keyframe_indices([f0, f1, f2])
    assert kf_mustard == [1, 2]

    items = [
        {
            "item_id": f"M-{i}",
            "video_id": f"V-{i}",
            "system": "central_nervous_system" if i % 2 == 0 else "musculoskeletal_system",
            "organ": "brain",
            "modality": "CT",
            "question": f"Compare frame 1 and frame 3 progression in case {i}?",
            "options": {"A": "short", "B": "longest distractor choice text", "C": "optC", "D": "optD", "E": "optE", "F": "optF"},
            "label": "A",
            "order_explicit": True,
            "mean_redundancy": 0.5,
            "mean_change_energy": 0.3,
            "image_paths": ["data/raw/images/s_f0.jpg", "data/raw/images/s_f1.jpg", "data/raw/images/s_f2.jpg"],
        }
        for i in range(4)
    ]

    p_drama = build_logit_perturbation(items[0], "drama_pruned", items, tmp_path)
    assert p_drama.active_num_frames == 2
    assert p_drama.frame_order_indices == (0, 2)

    p_mustard = build_logit_perturbation(items[0], "mustard_keyframe_diff", items, tmp_path)
    assert p_mustard.active_num_frames == 3  # 2 keyframes + 1 diff map
    assert p_mustard.diff_map_path is not None and Path(p_mustard.diff_map_path).exists()

    runner = MockLogitRunner(base_model_name="test/logit-mock", seed=42)
    logits_dir = tmp_path / "results" / "logits"
    for cond in ALL_8_CONDITIONS:
        p_list = [build_logit_perturbation(it, cond, items, tmp_path) for it in items]
        run_logit_condition_with_checkpointing(runner, p_list, cond, logits_dir)

    preds = load_logit_predictions(logits_dir, runner.model_name, ALL_8_CONDITIONS)
    an = analyze_single_model_three_prospects(preds, runner.model_name, n_resamples=50, seed=42)
    assert an["n_items"] == 4
    assert "drama_pruned" in an["prospect_2_drama_med_pareto"]
    assert an["prospect_2_drama_med_pareto"]["drama_pruned"]["visual_token_reduction_pct"] > 0.0
    assert len(an["prospect_3_visual_lift_debiasing"]["alpha_sweep"]) == 6
