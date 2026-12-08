"""Single-forward-pass exact choice-logit evaluation & DRAMA/MUSTARD pruning conditions.

Supports 3 empirical research prospects on MedFrameQA:
  1. MedFrame-Audit v2: Zero-truncation spatiotemporal cue-removal ladder (3B vs. 7B).
  2. DRAMA-Med: Training-free inter-frame redundancy pruning & MUSTARD keyframe+diff Pareto audit.
  3. Visual-Lift Contrastive Debiasing: Subtracting text-only log-priors to suppress 40.2% length shortcuts.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from abc import ABC, abstractmethod
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import binomtest, wilcoxon
from tqdm import tqdm

from src.metrics import bootstrap_ci, mcnemar_test
from src.model_runner import _format_duration, _read_completed_ids, sanitize_model_name
from src.perturbations import (
    CONDITIONS as BASE_CONDITIONS,
    PerturbedItem,
    build_perturbation,
    format_options,
)
from src.visual_dynamics import (
    _load_gray_array,
    _normalized_cross_correlation,
    create_diff_salience_map,
)

ALL_8_CONDITIONS: Tuple[str, ...] = BASE_CONDITIONS + (
    "drama_pruned",
    "mustard_keyframe_diff",
)


def compute_pairwise_frame_stats(
    image_paths: Sequence[Path],
    resize_dim: int = 256,
) -> List[Dict[str, float]]:
    """Compute per-transition redundancy (NCC) and L1 change energy for consecutive frames."""
    valid = [Path(p) for p in image_paths if Path(p).exists()]
    if len(valid) < 2:
        return []
    frames = [_load_gray_array(p, resize_dim=resize_dim) for p in valid]
    stats: List[Dict[str, float]] = []
    for idx in range(len(frames) - 1):
        f0, f1 = frames[idx], frames[idx + 1]
        r = _normalized_cross_correlation(f0, f1)
        e = float(np.mean(np.abs(f1 - f0)))
        stats.append({"pair_idx": float(idx), "redundancy": r, "change_energy": e})
    return stats


def select_drama_pruned_indices(
    image_paths: Sequence[Path],
    redundancy_threshold: float = 0.65,
) -> List[int]:
    """DRAMA-inspired training-free pruning: keep frames at non-redundant transitions.

    Always keeps frame 0, then keeps frame t+1 iff R(t, t+1) <= redundancy_threshold
    (or if all transitions are redundant, keeps only the single highest-change transition
    or frame 0 when K==1).
    """
    n = len(image_paths)
    if n <= 1:
        return list(range(n))

    pair_stats = compute_pairwise_frame_stats(image_paths)
    if not pair_stats:
        return [0]

    kept = [0]
    for st in pair_stats:
        t = int(st["pair_idx"])
        if st["redundancy"] <= redundancy_threshold:
            kept.append(t + 1)

    # If every transition exceeded threshold, retain at least the highest-change frame if E > 0.03
    if len(kept) == 1:
        best_pair = max(pair_stats, key=lambda s: s["change_energy"])
        if best_pair["change_energy"] > 0.03:
            best_idx = int(best_pair["pair_idx"]) + 1
            if best_idx not in kept:
                kept.append(best_idx)
    return sorted(set(kept))


def select_mustard_keyframe_indices(image_paths: Sequence[Path]) -> List[int]:
    """MUSTARD-inspired dynamic keyframe pair: keep the single highest-change consecutive pair."""
    n = len(image_paths)
    if n <= 2:
        return list(range(n))
    pair_stats = compute_pairwise_frame_stats(image_paths)
    if not pair_stats:
        return [0, n - 1]
    best = max(pair_stats, key=lambda s: s["change_energy"])
    idx = int(best["pair_idx"])
    return [idx, idx + 1]


def build_logit_perturbation(
    item: Dict[str, Any],
    condition: str,
    all_items: Sequence[Dict[str, Any]],
    repo_root: Path,
    redundancy_threshold: float = 0.65,
) -> PerturbedItem:
    """Construct PerturbedItem for any of the 8 conditions (base 6 + drama_pruned + mustard_keyframe_diff)."""
    if condition in BASE_CONDITIONS:
        return build_perturbation(
            item=item,
            condition=condition,
            all_items=all_items,
            repo_root=repo_root,
            mask_mode="omit",
            single_frame_policy="middle",
            gray_dir=Path(repo_root) / "data/processed/gray_placeholders",
            diff_dir=Path(repo_root) / "data/processed/diff_maps",
        )

    repo_root = Path(repo_root)
    q_text = str(item["question"]).strip()
    options = dict(item["options"])
    options_text = format_options(options)
    orig_rel = list(item.get("image_paths", []))
    orig_abs = [(Path(p) if Path(p).is_absolute() else repo_root / p).as_posix() for p in orig_rel]
    n_orig = len(orig_abs)
    safe_id = "".join(c if c.isalnum() or c in "._-" else "_" for c in str(item["item_id"]))

    if condition == "drama_pruned":
        kept_idx = select_drama_pruned_indices([Path(p) for p in orig_abs], redundancy_threshold)
        active_imgs = tuple(orig_abs[i] for i in kept_idx)
        order_indices = tuple(kept_idx)
        diff_map_path = None

    elif condition == "mustard_keyframe_diff":
        kf_idx = select_mustard_keyframe_indices([Path(p) for p in orig_abs])
        kf_paths = [orig_abs[i] for i in kf_idx]
        diff_dir = repo_root / "data/processed/diff_maps"
        diff_p = create_diff_salience_map([Path(p) for p in orig_abs], diff_dir / f"{safe_id}_diff.png")
        diff_map_path = diff_p.as_posix()
        active_imgs = tuple(kf_paths + [diff_map_path])
        order_indices = tuple(kf_idx)

    else:
        raise ValueError(f"Unknown condition '{condition}'. Expected one of {ALL_8_CONDITIONS}.")

    return PerturbedItem(
        item_id=str(item["item_id"]),
        video_id=str(item.get("video_id", "")),
        condition=condition,
        question_text=q_text,
        options_text=options_text,
        prompt_body=f"{q_text}\n\nAnswer Choices:\n{options_text}",
        image_paths=active_imgs,
        original_num_frames=n_orig,
        active_num_frames=len(active_imgs),
        frame_order_indices=order_indices,
        order_was_changed=False,
        order_explicit=bool(item.get("order_explicit", False)),
        single_frame_idx=None,
        mismatched_source_id=None,
        mismatched_source_system=None,
        diff_map_path=diff_map_path,
        mean_redundancy=float(item.get("mean_redundancy", 1.0)),
        mean_change_energy=float(item.get("mean_change_energy", 0.0)),
        mask_mode="n/a",
        label=str(item["label"]).strip().upper(),
        options=options,
        system=str(item.get("system", "Unknown")),
        organ=str(item.get("organ", "Unknown")),
        modality=str(item.get("modality", "Unknown")),
    )


def build_prompt_for_logits(perturbed: PerturbedItem) -> str:
    """Build crisp prompt ending cleanly at 'Final Answer:' for single-pass choice logits."""
    letters = sorted(perturbed.options.keys())
    allowed_str = (
        ", ".join(letters[:-1]) + f", or {letters[-1]}" if len(letters) > 1 else (letters[0] if letters else "A-F")
    )
    extra = ""
    if perturbed.condition in ("diff_augmented", "mustard_keyframe_diff"):
        extra = (
            "Note: The final image is a Frame-Difference Salience Map highlighting inter-frame pixel changes.\n"
        )
    elif perturbed.active_num_frames >= 2:
        extra = f"Note: Evaluate all {perturbed.active_num_frames} attached medical images in sequence.\n"

    return (
        "You are an expert clinical diagnostician interpreting a medical imaging case.\n"
        f"{extra}"
        f"Respond with ONLY the single correct option letter ({allowed_str}) and no explanation.\n\n"
        f"{perturbed.prompt_body}\n\n"
        "Final Answer:"
    )


def _softmax_dict(logits_by_letter: Dict[str, float]) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Numerically stable softmax & log-softmax over option letters."""
    keys = sorted(logits_by_letter.keys())
    vals = np.array([float(logits_by_letter[k]) for k in keys], dtype=np.float64)
    max_v = float(np.max(vals))
    shifted = vals - max_v
    exp_v = np.exp(shifted)
    sum_exp = float(np.sum(exp_v))
    probs = exp_v / sum_exp
    log_probs = shifted - math.log(sum_exp)
    return (
        {k: round(float(p), 8) for k, p in zip(keys, probs)},
        {k: round(float(lp), 8) for k, lp in zip(keys, log_probs)},
    )


class BaseLogitRunner(ABC):
    """Abstract single-forward-pass exact choice-logit evaluator."""

    model_name: str
    is_mock: bool = False

    @abstractmethod
    def score_choices(self, perturbed: PerturbedItem, prompt: str) -> Dict[str, Any]:
        """Return raw_logits, probs, log_probs, total_input_tokens, visual_tokens."""


class HuggingFaceLogitRunner(BaseLogitRunner):
    """Zero-truncation single-forward-pass MLLM logit scorer via HuggingFace transformers."""

    def __init__(
        self,
        model_id: str = "Qwen/Qwen2.5-VL-3B-Instruct",
        torch_dtype: str = "bfloat16",
        load_in_4bit: bool = False,
        device_map: str = "auto",
        min_pixels: int = 256 * 28 * 28,
        max_pixels: int = 512 * 28 * 28,
    ) -> None:
        import torch
        from PIL import Image
        from transformers import AutoProcessor, BitsAndBytesConfig

        self.torch = torch
        self.Image = Image
        self.model_name = model_id
        self.is_mock = False
        self._step_count = 0

        eff_dtype = torch_dtype.lower()
        if eff_dtype == "bfloat16" and torch.cuda.is_available() and not torch.cuda.is_bf16_supported():
            eff_dtype = "float16"
            print("[HuggingFaceLogitRunner] Falling back bfloat16 -> float16 on this GPU.")

        dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
        resolved_dtype = dtype_map.get(eff_dtype, torch.float16)

        model_kwargs: Dict[str, Any] = {"device_map": device_map, "torch_dtype": resolved_dtype}
        if load_in_4bit:
            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=resolved_dtype,
            )

        try:
            self.processor = AutoProcessor.from_pretrained(
                model_id, min_pixels=min_pixels, max_pixels=max_pixels
            )
        except TypeError:
            self.processor = AutoProcessor.from_pretrained(model_id)

        def _load(kwargs_dict: Dict[str, Any]):
            try:
                from transformers import AutoModelForImageTextToText

                try:
                    return AutoModelForImageTextToText.from_pretrained(model_id, **kwargs_dict)
                except Exception:
                    from transformers import Qwen2_5_VLForConditionalGeneration

                    return Qwen2_5_VLForConditionalGeneration.from_pretrained(
                        model_id, **kwargs_dict
                    )
            except ImportError:
                from transformers import AutoModelForVision2Seq

                return AutoModelForVision2Seq.from_pretrained(model_id, **kwargs_dict)

        try:
            self.model = _load({**model_kwargs, "attn_implementation": "sdpa"})
            print(f"[HuggingFaceLogitRunner] Loaded {model_id} ({eff_dtype}, 4bit={load_in_4bit}, sdpa).")
        except Exception:
            self.model = _load(model_kwargs)
            print(f"[HuggingFaceLogitRunner] Loaded {model_id} ({eff_dtype}, 4bit={load_in_4bit}, default attn).")

        self.model.eval()
        self.tokenizer = getattr(self.processor, "tokenizer", self.processor)

        # Precompute candidate single-token IDs for bare ("A") and space-prefixed (" A") letters
        self._letter_token_ids: Dict[str, List[int]] = {}
        for ch in "ABCDEFGHIJ":
            ids = []
            for variant in (ch, f" {ch}"):
                toks = self.tokenizer.encode(variant, add_special_tokens=False)
                if toks:
                    tid = int(toks[-1])
                    if tid not in ids:
                        ids.append(tid)
            self._letter_token_ids[ch] = ids

        # Identify visual placeholder token IDs if present in config/vocab (for exact visual token counts)
        self._image_token_ids = set()
        for tok_name in ("<|image_pad|>", "<image>", "<|vision_pad|>"):
            tid = self.tokenizer.convert_tokens_to_ids(tok_name)
            if isinstance(tid, int) and tid >= 0:
                self._image_token_ids.add(tid)
        img_cfg_id = getattr(getattr(self.model, "config", None), "image_token_id", None)
        if isinstance(img_cfg_id, int) and img_cfg_id >= 0:
            self._image_token_ids.add(img_cfg_id)

    def score_choices(self, perturbed: PerturbedItem, prompt: str) -> Dict[str, Any]:
        pil_images = []
        content: List[Dict[str, Any]] = []
        for img_path in perturbed.image_paths:
            p = Path(img_path)
            if p.exists():
                with self.Image.open(p) as im:
                    pil_images.append(im.convert("RGB"))
                content.append({"type": "image"})

        content.append({"type": "text", "text": prompt})
        messages = [{"role": "user", "content": content}]
        chat_text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        # Prime assistant prefix right before the option letter ("Final Answer: ")
        # Note: chat_text ends at assistant start; appending space ensures consistent next-token distribution
        proc_kwargs: Dict[str, Any] = {
            "text": [chat_text],
            "padding": True,
            "return_tensors": "pt",
        }
        if pil_images:
            proc_kwargs["images"] = pil_images

        inputs = self.processor(**proc_kwargs)
        input_ids_cpu = inputs["input_ids"][0].tolist()
        total_input_tokens = int(len(input_ids_cpu))
        visual_tokens = int(sum(1 for tid in input_ids_cpu if tid in self._image_token_ids))

        inputs = {k: v.to(self.model.device) if hasattr(v, "to") else v for k, v in inputs.items()}
        with self.torch.no_grad():
            outputs = self.model(**inputs, use_cache=False)
            next_logits = outputs.logits[0, -1, :].float().cpu()

        raw_logits: Dict[str, float] = {}
        for letter in sorted(perturbed.options.keys()):
            cand_ids = self._letter_token_ids.get(letter, [])
            if cand_ids:
                raw_logits[letter] = round(max(float(next_logits[tid].item()) for tid in cand_ids), 6)
            else:
                raw_logits[letter] = -1e4

        probs, log_probs = _softmax_dict(raw_logits)

        del inputs, outputs, next_logits
        self._step_count += 1
        if self.torch.cuda.is_available() and (self._step_count % 50 == 0):
            self.torch.cuda.empty_cache()

        return {
            "raw_logits": raw_logits,
            "probs": probs,
            "log_probs": log_probs,
            "total_input_tokens": total_input_tokens,
            "visual_tokens": visual_tokens,
        }


class MockLogitRunner(BaseLogitRunner):
    """Deterministic CPU mock logit runner for testing the 3-prospect pipeline end-to-end."""

    def __init__(self, base_model_name: str = "Qwen/Qwen2.5-VL-3B-Instruct", seed: int = 42) -> None:
        self.model_name = f"mock-{sanitize_model_name(base_model_name)}"
        self.seed = int(seed)
        self.is_mock = True

    @staticmethod
    def _u01(key: str) -> float:
        return int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:8], "big") / float(1 << 64)

    def score_choices(self, perturbed: PerturbedItem, prompt: str) -> Dict[str, Any]:
        letters = sorted(perturbed.options.keys())
        longest_k = max(letters, key=lambda k: len(perturbed.options[k]))
        label = perturbed.label

        # Text prior favors longest option slightly + gold slightly
        logits: Dict[str, float] = {}
        for k in letters:
            noise = (self._u01(f"{self.seed}:{perturbed.item_id}:base:{k}") - 0.5) * 1.4
            val = noise
            if k == longest_k:
                val += 1.15
            if k == label:
                val += 0.55 if perturbed.condition == "text_only" else 1.35
            if perturbed.condition == "single_frame" and k == label:
                val += 0.4 * perturbed.mean_redundancy
            if perturbed.condition in ("drama_pruned", "mustard_keyframe_diff", "diff_augmented") and k == label:
                val += 0.25
            if perturbed.condition in ("shuffled_order", "frame_mismatched"):
                # Partially preserves full prediction unless strongly order-sensitive
                if k == label and self._u01(f"{self.seed}:{perturbed.item_id}:{perturbed.condition}") < 0.45:
                    val -= 0.9
            logits[k] = round(val, 6)

        probs, log_probs = _softmax_dict(logits)
        vis_toks = perturbed.active_num_frames * 420
        txt_toks = 160 + vis_toks
        return {
            "raw_logits": logits,
            "probs": probs,
            "log_probs": log_probs,
            "total_input_tokens": txt_toks,
            "visual_tokens": vis_toks,
        }


def run_logit_condition_with_checkpointing(
    runner: BaseLogitRunner,
    perturbed_items: Sequence[PerturbedItem],
    condition: str,
    logits_dir: Path,
    manifest_sha256: str = "",
    limit: Optional[int] = None,
    global_progress: Optional[Dict[str, Any]] = None,
) -> Path:
    """Run single-pass choice-logit scoring for one condition with JSONL checkpointing."""
    logits_dir = Path(logits_dir)
    logits_dir.mkdir(parents=True, exist_ok=True)
    out_path = logits_dir / f"{sanitize_model_name(runner.model_name)}_{condition}.jsonl"

    items_to_run = list(perturbed_items[:limit]) if limit is not None else list(perturbed_items)
    completed_ids = _read_completed_ids(out_path)
    pending = [p for p in items_to_run if p.item_id not in completed_ids]
    n_total = len(items_to_run)
    n_done = n_total - len(pending)

    if not pending:
        print(f"[logits:{condition}] {n_total}/{n_total} (100.0%) already checkpointed -> {out_path.name}", flush=True)
        return out_path

    print(
        f"[logits:{condition}] Running {len(pending)}/{n_total} pending ({n_done} done) -> {out_path.name}",
        flush=True,
    )
    cond_start = time.perf_counter()
    pbar = tqdm(pending, desc=f"logits | {runner.model_name} | {condition}", initial=n_done, total=n_total)
    with out_path.open("a", encoding="utf-8", newline="\n") as out_f:
        for step_idx, p_item in enumerate(pbar, start=1):
            prompt = build_prompt_for_logits(p_item)
            t0 = time.perf_counter()
            scored = runner.score_choices(p_item, prompt)
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            probs = scored["probs"]
            predicted = max(sorted(probs.keys()), key=lambda k: probs[k])
            p_gold = float(probs.get(p_item.label, 0.0))
            entropy = float(-sum(p * math.log(max(p, 1e-12)) for p in probs.values()))
            longest_k = max(sorted(p_item.options.keys()), key=lambda k: len(p_item.options[k]))

            record = {
                "item_id": p_item.item_id,
                "video_id": p_item.video_id,
                "condition": condition,
                "model_name": runner.model_name,
                "is_mock": runner.is_mock,
                "label": p_item.label,
                "predicted_answer": predicted,
                "is_correct": predicted == p_item.label,
                "longest_option_key": longest_k,
                "picked_longest_option": predicted == longest_k,
                "p_gold": round(p_gold, 8),
                "entropy": round(entropy, 6),
                "probs": probs,
                "log_probs": scored["log_probs"],
                "raw_logits": scored["raw_logits"],
                "total_input_tokens": scored["total_input_tokens"],
                "visual_tokens": scored["visual_tokens"],
                "original_num_frames": p_item.original_num_frames,
                "active_num_frames": p_item.active_num_frames,
                "frame_order_indices": list(p_item.frame_order_indices),
                "order_explicit": p_item.order_explicit,
                "system": p_item.system,
                "organ": p_item.organ,
                "modality": p_item.modality,
                "mean_redundancy": p_item.mean_redundancy,
                "mean_change_energy": p_item.mean_change_energy,
                "manifest_sha256": manifest_sha256,
                "latency_ms": latency_ms,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            }
            out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
            out_f.flush()

            if global_progress is not None:
                global_progress["done"] += 1
                global_progress["run_done"] += 1

            if (step_idx == 5 and len(pending) >= 10) or (step_idx % 25 == 0) or (step_idx == len(pending)):
                sec_per_it = (time.perf_counter() - cond_start) / step_idx
                c_eta = sec_per_it * (len(pending) - step_idx)
                g_str = ""
                if global_progress is not None:
                    g_tot = max(1, global_progress["total"])
                    g_done = global_progress["done"]
                    g_rate = (time.perf_counter() - global_progress["start_time"]) / max(1, global_progress["run_done"])
                    g_eta = g_rate * max(0, g_tot - g_done)
                    g_str = f" | Overall: {g_done}/{g_tot} ({g_done/g_tot*100:.1f}%) | Total ETA: {_format_duration(g_eta)}"
                print(
                    f"[logits:{condition}] {n_done+step_idx}/{n_total} ({(n_done+step_idx)/n_total*100:.1f}%) "
                    f"| {sec_per_it:.2f}s/it | Cond ETA: {_format_duration(c_eta)}{g_str}",
                    flush=True,
                )
    return out_path


# ---------------------------------------------------------------------------
# 3-Prospect Analysis Engine
# ---------------------------------------------------------------------------

def load_logit_predictions(
    logits_dir: Path,
    model_name: str,
    conditions: Sequence[str] = ALL_8_CONDITIONS,
) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """Load logit JSONL predictions keyed by [condition][item_id]."""
    logits_dir = Path(logits_dir)
    san = sanitize_model_name(model_name)
    out: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for cond in conditions:
        p = logits_dir / f"{san}_{cond}.jsonl"
        if p.exists():
            by_id: Dict[str, Dict[str, Any]] = {}
            for ln in p.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    rec = json.loads(ln)
                    by_id[str(rec["item_id"])] = rec
            out[cond] = by_id
    return out


def _tv_distance(p: Dict[str, float], q: Dict[str, float]) -> float:
    keys = sorted(set(p.keys()) | set(q.keys()))
    return 0.5 * sum(abs(float(p.get(k, 0.0)) - float(q.get(k, 0.0))) for k in keys)


def analyze_single_model_three_prospects(
    preds: Dict[str, Dict[str, Dict[str, Any]]],
    model_name: str,
    n_resamples: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute exact zero-truncation metrics for Prospects 1, 2, and 3 on one model."""
    avail_conds = [c for c in ALL_8_CONDITIONS if c in preds and preds[c]]
    if not avail_conds:
        raise ValueError(f"No logit predictions found for model '{model_name}'.")
    common_ids = sorted(set.intersection(*(set(preds[c].keys()) for c in avail_conds)))
    n = len(common_ids)
    if n == 0:
        raise ValueError(f"No overlapping item_ids across conditions for '{model_name}'.")

    # --- Prospect 1: Spatiotemporal Cue Removal (0% parse failures) ---
    cond_summary: Dict[str, Any] = {}
    correct_arrs: Dict[str, np.ndarray] = {}
    pgold_arrs: Dict[str, np.ndarray] = {}
    for idx, cond in enumerate(avail_conds):
        recs = [preds[cond][i] for i in common_ids]
        arr_c = np.array([bool(r["is_correct"]) for r in recs], dtype=bool)
        arr_pg = np.array([float(r["p_gold"]) for r in recs], dtype=float)
        arr_long = np.array([bool(r["picked_longest_option"]) for r in recs], dtype=bool)
        arr_vis = np.array([float(r.get("visual_tokens", 0)) for r in recs], dtype=float)
        arr_tot = np.array([float(r.get("total_input_tokens", 0)) for r in recs], dtype=float)
        arr_lat = np.array([float(r.get("latency_ms", 0.0)) for r in recs], dtype=float)
        arr_frm = np.array([float(r.get("active_num_frames", 0)) for r in recs], dtype=float)
        correct_arrs[cond] = arr_c
        pgold_arrs[cond] = arr_pg
        ci_l, ci_h = bootstrap_ci(
            lambda ridx, a=arr_c: float(np.mean(a[ridx])), n, n_resamples=n_resamples, seed=seed + idx
        )
        cond_summary[cond] = {
            "n": n,
            "correct": int(np.sum(arr_c)),
            "accuracy": float(np.mean(arr_c)),
            "ci_low": ci_l,
            "ci_high": ci_h,
            "mean_p_gold": round(float(np.mean(arr_pg)), 6),
            "longest_option_pick_rate": round(float(np.mean(arr_long)), 6),
            "mean_active_frames": round(float(np.mean(arr_frm)), 3),
            "mean_visual_tokens": round(float(np.mean(arr_vis)), 2),
            "mean_total_tokens": round(float(np.mean(arr_tot)), 2),
            "mean_latency_ms": round(float(np.mean(arr_lat)), 2),
        }

    p1_tests: Dict[str, Any] = {}
    if "full_ordered" in correct_arrs:
        fc = correct_arrs["full_ordered"]
        f_pg = pgold_arrs["full_ordered"]
        for other in avail_conds:
            if other == "full_ordered":
                continue
            mc = mcnemar_test(fc, correct_arrs[other])
            o_pg = pgold_arrs[other]
            if not np.allclose(f_pg, o_pg):
                w_p = float(wilcoxon(f_pg, o_pg).pvalue)
            else:
                w_p = 1.0
            p1_tests[f"full_ordered_vs_{other}"] = {
                **mc,
                "mean_delta_p_gold": round(float(np.mean(f_pg - o_pg)), 6),
                "wilcoxon_p_gold_pvalue": w_p,
            }

    p1_diag: Dict[str, Any] = {}
    if {"full_ordered", "text_only", "single_frame"}.issubset(correct_arrs.keys()):
        fc, tc, sfc = correct_arrs["full_ordered"], correct_arrs["text_only"], correct_arrs["single_frame"]
        n_full = int(np.sum(fc))
        n_txt = int(np.sum(fc & tc))
        n_sf = int(np.sum(fc & ~tc & sfc))
        n_mf = int(np.sum(fc & ~tc & ~sfc))
        p1_diag["text_shortcut_rate"] = round(n_txt / n_full, 6) if n_full else 0.0
        p1_diag["single_frame_shortcut_rate"] = round(n_sf / n_full, 6) if n_full else 0.0
        p1_diag["true_multiframe_synthesis_rate"] = round(n_mf / n, 6)
        p1_diag["counts"] = {"full": n_full, "text_sc": n_txt, "sf_sc": n_sf, "multiframe": n_mf}

    if {"full_ordered", "shuffled_order"}.issubset(preds.keys()):
        exp_mask = np.array([bool(preds["full_ordered"][i]["order_explicit"]) for i in common_ids], dtype=bool)
        same_shuf = np.array(
            [preds["full_ordered"][i]["predicted_answer"] == preds["shuffled_order"][i]["predicted_answer"] for i in common_ids],
            dtype=bool,
        )
        tv_shuf = np.array(
            [_tv_distance(preds["full_ordered"][i]["probs"], preds["shuffled_order"][i]["probs"]) for i in common_ids],
            dtype=float,
        )
        p1_diag["order_blindness_overall"] = round(float(np.mean(same_shuf)), 6)
        p1_diag["order_blindness_explicit"] = round(float(np.mean(same_shuf[exp_mask])), 6) if np.any(exp_mask) else None
        p1_diag["mean_tv_full_vs_shuffled"] = round(float(np.mean(tv_shuf)), 6)

    if {"full_ordered", "frame_mismatched"}.issubset(preds.keys()):
        same_mis = np.array(
            [preds["full_ordered"][i]["predicted_answer"] == preds["frame_mismatched"][i]["predicted_answer"] for i in common_ids],
            dtype=bool,
        )
        tv_mis = np.array(
            [_tv_distance(preds["full_ordered"][i]["probs"], preds["frame_mismatched"][i]["probs"]) for i in common_ids],
            dtype=float,
        )
        p1_diag["partial_contradiction_blindness"] = round(float(np.mean(same_mis)), 6)
        p1_diag["mean_tv_full_vs_mismatched"] = round(float(np.mean(tv_mis)), 6)

    # --- Prospect 2: DRAMA-Med Pruning Pareto Frontier ---
    p2_pareto: Dict[str, Any] = {}
    if "full_ordered" in cond_summary:
        base_vtok = max(1.0, cond_summary["full_ordered"]["mean_visual_tokens"])
        base_ttok = max(1.0, cond_summary["full_ordered"]["mean_total_tokens"])
        base_lat = max(1e-3, cond_summary["full_ordered"]["mean_latency_ms"])
        base_acc = cond_summary["full_ordered"]["accuracy"]
        for c in ("full_ordered", "drama_pruned", "mustard_keyframe_diff", "single_frame"):
            if c not in cond_summary:
                continue
            cs = cond_summary[c]
            vtok_saved = 1.0 - (cs["mean_visual_tokens"] / base_vtok)
            ttok_saved = 1.0 - (cs["mean_total_tokens"] / base_ttok)
            speedup = base_lat / max(1e-3, cs["mean_latency_ms"])
            p2_pareto[c] = {
                "accuracy": cs["accuracy"],
                "delta_accuracy_vs_full": round(cs["accuracy"] - base_acc, 6),
                "mean_active_frames": cs["mean_active_frames"],
                "mean_visual_tokens": cs["mean_visual_tokens"],
                "visual_token_reduction_pct": round(vtok_saved * 100.0, 2),
                "total_token_reduction_pct": round(ttok_saved * 100.0, 2),
                "latency_speedup_x": round(speedup, 3),
                "mcnemar_p_vs_full": p1_tests.get(f"full_ordered_vs_{c}", {}).get("p_value", 1.0),
            }

    # --- Prospect 3: Visual-Lift Contrastive Debiasing (alpha sweep) ---
    p3_sweep: List[Dict[str, Any]] = []
    if {"full_ordered", "text_only"}.issubset(preds.keys()):
        alphas = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25]
        non_longest_ids = [
            i for i in common_ids if preds["full_ordered"][i]["label"] != preds["full_ordered"][i]["longest_option_key"]
        ]
        for alpha in alphas:
            hits_all = []
            hits_non_long = []
            picked_longest = []
            shuf_blind = []
            mis_blind = []

            for iid in common_ids:
                rf = preds["full_ordered"][iid]
                rt = preds["text_only"][iid]
                letters = sorted(rf["log_probs"].keys())

                def _debias_pred(rec_vis: Dict[str, Any]) -> str:
                    return max(
                        letters,
                        key=lambda k: float(rec_vis["log_probs"][k]) - alpha * float(rt["log_probs"][k]),
                    )

                pred_f = _debias_pred(rf)
                ok = pred_f == rf["label"]
                hits_all.append(ok)
                if iid in non_longest_ids:
                    hits_non_long.append(ok)
                picked_longest.append(pred_f == rf["longest_option_key"])

                if "shuffled_order" in preds:
                    shuf_blind.append(_debias_pred(preds["shuffled_order"][iid]) == pred_f)
                if "frame_mismatched" in preds:
                    mis_blind.append(_debias_pred(preds["frame_mismatched"][iid]) == pred_f)

            acc_all = float(np.mean(hits_all))
            acc_nl = float(np.mean(hits_non_long)) if hits_non_long else 0.0
            long_rate = float(np.mean(picked_longest))
            mc_vs_base = mcnemar_test(np.array(hits_all), correct_arrs["full_ordered"])
            p3_sweep.append(
                {
                    "alpha": alpha,
                    "accuracy_all": round(acc_all, 6),
                    "delta_accuracy_vs_alpha0": round(acc_all - float(correct_arrs["full_ordered"].mean()), 6),
                    "accuracy_non_longest_subset": round(acc_nl, 6),
                    "n_non_longest": len(non_longest_ids),
                    "longest_option_pick_rate": round(long_rate, 6),
                    "order_blindness_after_debias": round(float(np.mean(shuf_blind)), 6) if shuf_blind else None,
                    "mismatch_blindness_after_debias": round(float(np.mean(mis_blind)), 6) if mis_blind else None,
                    "mcnemar_p_vs_alpha0": mc_vs_base["p_value"],
                }
            )

    return {
        "model_name": model_name,
        "n_items": n,
        "prospect_1_cue_ladder": {
            "conditions": cond_summary,
            "diagnostics": p1_diag,
            "paired_tests_vs_full": p1_tests,
        },
        "prospect_2_drama_med_pareto": p2_pareto,
        "prospect_3_visual_lift_debiasing": {
            "alpha_sweep": p3_sweep,
            "best_alpha_by_accuracy": max(p3_sweep, key=lambda r: r["accuracy_all"]) if p3_sweep else None,
        },
    }
