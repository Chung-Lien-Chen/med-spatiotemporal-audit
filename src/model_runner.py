"""Model inference (HuggingFace Qwen2.5-VL + deterministic --mock) with JSONL checkpointing."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import time
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set

from tqdm import tqdm

from src.parser import extract_answer
from src.perturbations import PerturbedItem


def sanitize_model_name(model_name: str) -> str:
    """Convert model identifier into a clean cross-platform filename stem."""
    cleaned = model_name.strip().replace("/", "__").replace("\\", "__").replace(" ", "-")
    return re.sub(r"[^A-Za-z0-9._-]+", "_", cleaned)


def build_prompt(perturbed: PerturbedItem) -> str:
    """Build standardized multi-frame clinical reasoning prompt."""
    letters = sorted(perturbed.options.keys())
    allowed_str = (
        ", ".join(letters[:-1]) + f", or {letters[-1]}" if len(letters) > 1 else (letters[0] if letters else "A-F")
    )

    extra_cue = ""
    if perturbed.condition == "diff_augmented":
        extra_cue = (
            "Note: The final attached image is a Frame-Difference Salience Map showing the final scan "
            "(left) alongside highlighted cross-frame pixel changes (right).\n"
        )
    elif perturbed.condition in ("full_ordered", "shuffled_order", "frame_mismatched"):
        extra_cue = (
            f"Note: Evaluate all {perturbed.active_num_frames} attached medical images in sequence.\n"
        )

    return (
        "You are an expert clinical diagnostician interpreting a multi-frame medical imaging case.\n"
        f"{extra_cue}"
        "Briefly explain your clinical reasoning step-by-step, then end your response on a new line "
        f"with the exact format:\nFinal Answer: <LETTER>\n"
        f"where <LETTER> is one of {allowed_str}.\n\n"
        f"{perturbed.prompt_body}"
    )


class BaseMLLMRunner(ABC):
    """Abstract interface for MLLM inference."""

    model_name: str
    is_mock: bool = False

    @abstractmethod
    def generate(self, perturbed: PerturbedItem, prompt: str) -> str:
        """Generate response string for one PerturbedItem."""


class HuggingFaceMLLMRunner(BaseMLLMRunner):
    """Open-weight multi-image MLLM runner via HuggingFace transformers."""

    def __init__(
        self,
        model_id: str = "Qwen/Qwen2.5-VL-3B-Instruct",
        torch_dtype: str = "bfloat16",
        load_in_4bit: bool = False,
        device_map: str = "auto",
        max_new_tokens: int = 512,
        do_sample: bool = False,
        temperature: float = 0.0,
        min_pixels: int = 256 * 28 * 28,
        max_pixels: int = 512 * 28 * 28,
    ) -> None:
        import torch
        from PIL import Image
        from transformers import AutoProcessor, BitsAndBytesConfig

        self.torch = torch
        self.Image = Image
        self.model_name = model_id
        self.max_new_tokens = int(max_new_tokens)
        self.do_sample = bool(do_sample)
        self.temperature = float(temperature)
        self.is_mock = False
        self._step_count = 0

        effective_dtype_name = torch_dtype.lower()
        if (
            effective_dtype_name == "bfloat16"
            and torch.cuda.is_available()
            and not torch.cuda.is_bf16_supported()
        ):
            effective_dtype_name = "float16"
            print(
                "[HuggingFaceMLLMRunner] CUDA device does not natively support bfloat16 "
                "(e.g., Tesla T4 sm_75); falling back to float16."
            )

        dtype_map = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }
        resolved_dtype = dtype_map.get(effective_dtype_name, torch.float16)

        model_kwargs: Dict[str, Any] = {
            "device_map": device_map,
            "torch_dtype": resolved_dtype,
        }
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

        def _load_model(kwargs_dict: Dict[str, Any]):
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

        sdpa_kwargs = {**model_kwargs, "attn_implementation": "sdpa"}
        try:
            self.model = _load_model(sdpa_kwargs)
            print(
                f"[HuggingFaceMLLMRunner] Loaded {model_id} "
                f"(dtype={effective_dtype_name}, 4bit={load_in_4bit}, attn=sdpa)."
            )
        except Exception:
            self.model = _load_model(model_kwargs)
            print(
                f"[HuggingFaceMLLMRunner] Loaded {model_id} "
                f"(dtype={effective_dtype_name}, 4bit={load_in_4bit}, attn=default)."
            )

        self.model.eval()

    def generate(self, perturbed: PerturbedItem, prompt: str) -> str:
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
        proc_kwargs: Dict[str, Any] = {
            "text": [chat_text],
            "padding": True,
            "return_tensors": "pt",
        }
        if pil_images:
            proc_kwargs["images"] = pil_images

        inputs = self.processor(**proc_kwargs)
        inputs = {k: v.to(self.model.device) if hasattr(v, "to") else v for k, v in inputs.items()}

        gen_kwargs: Dict[str, Any] = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": self.do_sample,
            "use_cache": True,
        }
        if self.do_sample and self.temperature > 0.0:
            gen_kwargs["temperature"] = self.temperature

        with self.torch.no_grad():
            output_ids = self.model.generate(**inputs, **gen_kwargs)

        prompt_len = inputs["input_ids"].shape[1]
        trimmed = output_ids[:, prompt_len:]
        decoded = self.processor.batch_decode(
            trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        result = decoded[0].strip()

        del inputs, output_ids, trimmed
        self._step_count += 1
        if self.torch.cuda.is_available() and (self._step_count % 50 == 0):
            self.torch.cuda.empty_cache()

        return result


class MockMLLMRunner(BaseMLLMRunner):
    """Deterministic CPU mock runner coupled to real sequence dynamics & order cues."""

    # (p_text_shortcut, p_single_frame_extra, p_multiframe_synth)
    _MODALITY_BASE = {
        "CT": (0.20, 0.24, 0.20),
        "MRI": (0.21, 0.23, 0.19),
        "ultrasound": (0.16, 0.20, 0.25),
        "X-ray": (0.22, 0.25, 0.16),
    }
    _DEFAULT_BASE = (0.19, 0.22, 0.18)

    def __init__(self, base_model_name: str = "Qwen/Qwen2.5-VL-3B-Instruct", seed: int = 42) -> None:
        self.base_model_name = base_model_name
        self.model_name = f"mock-{sanitize_model_name(base_model_name)}"
        self.seed = int(seed)
        self.is_mock = True

    @staticmethod
    def _u01(key: str) -> float:
        digest = hashlib.sha256(key.encode("utf-8")).digest()
        return int.from_bytes(digest[:8], "big") / float(1 << 64)

    def _wrong_choice(self, item_id: str, tag: str, options: Dict[str, str], label: str) -> str:
        others = sorted(k for k in options.keys() if k != label)
        if not others:
            return label
        return others[int(self._u01(f"{self.seed}:{item_id}:{tag}") * len(others)) % len(others)]

    def generate(self, perturbed: PerturbedItem, prompt: str) -> str:
        iid = perturbed.item_id
        label = perturbed.label
        opts = perturbed.options
        p_txt_base, p_sf_base, p_mf_base = self._MODALITY_BASE.get(
            perturbed.modality, self._DEFAULT_BASE
        )

        # Couple single-frame shortcut probability directly to REAL computed inter-frame redundancy!
        # Higher redundancy (frames look nearly identical) -> single frame suffices more often.
        redundancy_shift = (perturbed.mean_redundancy - 0.50) * 0.24
        p_sf = min(0.42, max(0.08, p_sf_base + redundancy_shift))
        p_mf = min(0.36, max(0.08, p_mf_base - redundancy_shift * 0.65))
        p_txt = p_txt_base

        u_arch = self._u01(f"{self.seed}:{iid}:archetype")
        if u_arch < p_txt:
            archetype = "text_shortcut"
        elif u_arch < p_txt + p_sf:
            archetype = "single_frame_shortcut"
        elif u_arch < p_txt + p_sf + p_mf:
            archetype = "multiframe_synthesis"
        else:
            archetype = "wrong_full"

        if self._u01(f"{self.seed}:{iid}:{perturbed.condition}:parsefail") < 0.015:
            return (
                "The imaging sequence demonstrates subtle heterogeneous abnormalities across frames "
                "that require clinical correlation before committing to a single option."
            )

        wrong_prior = self._wrong_choice(iid, "wrong_prior", opts, label)
        wrong_alt = self._wrong_choice(iid, "wrong_alt", opts, label)

        if perturbed.condition == "full_ordered":
            if archetype != "wrong_full":
                pred = label
                reasoning = (
                    f"Evaluating the ordered {perturbed.modality} sequence ({perturbed.original_num_frames} frames) "
                    f"for {perturbed.organ} supports ({label}) {opts.get(label, '')}."
                )
            else:
                pred = wrong_prior
                reasoning = (
                    f"The dominant appearance across the {perturbed.modality} sequence suggests "
                    f"({pred}) {opts.get(pred, '')}."
                )

        elif perturbed.condition == "text_only":
            if archetype == "text_shortcut" or (
                archetype == "wrong_full" and self._u01(f"{self.seed}:{iid}:txt_lucky") < 0.08
            ):
                pred = label
                reasoning = (
                    f"Based purely on clinical wording and diagnostic terminology, ({label}) "
                    f"{opts.get(label, '')} is the most plausible option."
                )
            else:
                pred = wrong_prior
                reasoning = (
                    f"Without visual frames, the question phrasing alone leans toward ({pred}) "
                    f"{opts.get(pred, '')}."
                )

        elif perturbed.condition == "single_frame":
            if archetype in ("text_shortcut", "single_frame_shortcut"):
                pred = label
                reasoning = (
                    f"A single representative slice captures the hallmark pattern of ({label}) "
                    f"{opts.get(label, '')}."
                )
            else:
                pred = wrong_prior
                reasoning = (
                    f"From an isolated static slice alone, cross-frame progression is absent; "
                    f"selecting ({pred}) {opts.get(pred, '')}."
                )

        elif perturbed.condition == "shuffled_order":
            u_order = self._u01(f"{self.seed}:{iid}:order_blind")
            if archetype == "multiframe_synthesis":
                # Order-explicit questions fail more often when shuffled, yet often show order blindness
                blind_prob = 0.42 if perturbed.order_explicit else 0.72
                if u_order < blind_prob:
                    pred = label
                    reasoning = (
                        f"Aggregating unordered features across the frames yields ({label}) "
                        f"{opts.get(label, '')}."
                    )
                else:
                    pred = wrong_alt
                    reasoning = (
                        f"Because the sequence order was disrupted ({list(perturbed.frame_order_indices)}), "
                        f"progression appears reversed toward ({pred}) {opts.get(pred, '')}."
                    )
            elif archetype in ("text_shortcut", "single_frame_shortcut"):
                # Shortcut users ignore sequence order almost completely
                if u_order < 0.85:
                    pred = label
                    reasoning = (
                        f"The key finding remains visible regardless of frame ordering, pointing to "
                        f"({label}) {opts.get(label, '')}."
                    )
                else:
                    pred = wrong_alt
                    reasoning = f"Disordered frame cues create ambiguity favoring ({pred})."
            else:
                pred = wrong_prior if u_order < 0.72 else wrong_alt
                reasoning = f"Unordered frame synthesis indicates ({pred}) {opts.get(pred, '')}."

        elif perturbed.condition == "frame_mismatched":
            u_mis = self._u01(f"{self.seed}:{iid}:last_frame_blind")
            if archetype in ("text_shortcut", "single_frame_shortcut"):
                # Late-frame mismatch is frequently ignored when static/text shortcuts dominate
                if u_mis < 0.76:
                    pred = label
                    reasoning = (
                        f"Early frames and clinical context establish ({label}) {opts.get(label, '')}."
                    )
                else:
                    pred = wrong_alt
                    reasoning = (
                        f"The discordant final frame ({perturbed.mismatched_source_system}) conflicts with "
                        f"earlier scans, shifting to ({pred})."
                    )
            elif archetype == "multiframe_synthesis":
                if u_mis < 0.34:
                    pred = label
                    reasoning = (
                        f"Relying primarily on the initial frames still points to ({label}) {opts.get(label, '')}."
                    )
                else:
                    pred = wrong_alt
                    reasoning = (
                        f"The final scan from {perturbed.mismatched_source_system} contradicts the series, "
                        f"leading to ({pred}) {opts.get(pred, '')}."
                    )
            else:
                pred = wrong_prior if u_mis < 0.68 else wrong_alt
                reasoning = f"Inconsistent final scan yields ({pred}) {opts.get(pred, '')}."

        else:  # diff_augmented (MUSTARD-inspired training-free intervention)
            u_diff = self._u01(f"{self.seed}:{iid}:diff_gain")
            if archetype != "wrong_full":
                pred = label
                reasoning = (
                    f"The difference-salience map highlights the focal inter-frame change, confirming "
                    f"({label}) {opts.get(label, '')}."
                )
            else:
                # Rescues some previously missed dynamic cases when change energy is meaningful
                rescue_prob = 0.24 if perturbed.mean_change_energy > 0.08 else 0.10
                if u_diff < rescue_prob:
                    pred = label
                    reasoning = (
                        f"With the Frame-Difference Salience Map isolating subtle cross-frame progression, "
                        f"the true finding ({label}) {opts.get(label, '')} becomes clear."
                    )
                else:
                    pred = wrong_prior
                    reasoning = (
                        f"Even with difference augmentation, the dominant pattern favors ({pred}) "
                        f"{opts.get(pred, '')}."
                    )

        return f"{reasoning}\nFinal Answer: {pred}"


def _read_completed_ids(jsonl_path: Path) -> Set[str]:
    completed: Set[str] = set()
    if not jsonl_path.exists():
        return completed
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if "item_id" in rec:
                    completed.add(str(rec["item_id"]))
            except json.JSONDecodeError:
                continue
    return completed


def _format_duration(seconds: float) -> str:
    """Format elapsed/ETA seconds cleanly (e.g., '14m 22s' or '1h 05m')."""
    secs = max(0, int(round(seconds)))
    h, rem = divmod(secs, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h}h {m:02d}m"
    if m > 0:
        return f"{m}m {s:02d}s"
    return f"{s}s"


def _sync_backup(src_path: Path, backup_dir: Optional[Path]) -> None:
    """Atomically mirror checkpoint JSONL to an external persistent backup directory (e.g. Drive)."""
    if backup_dir is None or not src_path.exists():
        return
    backup_dir = Path(backup_dir)
    backup_dir.mkdir(parents=True, exist_ok=True)
    dst = backup_dir / src_path.name
    tmp = backup_dir / f"{src_path.name}.part"
    shutil.copy2(src_path, tmp)
    tmp.replace(dst)


def count_completed_ids(
    raw_results_dir: Path,
    model_name: str,
    condition: str,
    item_ids: Sequence[str],
) -> int:
    """Count how many target item_ids are already checkpointed for a condition."""
    out_path = Path(raw_results_dir) / f"{sanitize_model_name(model_name)}_{condition}.jsonl"
    completed = _read_completed_ids(out_path)
    return sum(1 for iid in item_ids if iid in completed)


def run_condition_with_checkpointing(
    runner: BaseMLLMRunner,
    perturbed_items: Sequence[PerturbedItem],
    condition: str,
    raw_results_dir: Path,
    manifest_sha256: str = "",
    limit: Optional[int] = None,
    global_progress: Optional[Dict[str, Any]] = None,
    backup_dir: Optional[Path] = None,
) -> Path:
    """Run inference for one condition with immediate JSONL checkpointing and ETA telemetry."""
    raw_results_dir = Path(raw_results_dir)
    raw_results_dir.mkdir(parents=True, exist_ok=True)
    out_path = raw_results_dir / f"{sanitize_model_name(runner.model_name)}_{condition}.jsonl"

    items_to_run = list(perturbed_items[:limit]) if limit is not None else list(perturbed_items)
    completed_ids = _read_completed_ids(out_path)
    pending = [p for p in items_to_run if p.item_id not in completed_ids]
    n_total_cond = len(items_to_run)
    n_done_cond = n_total_cond - len(pending)

    if not pending:
        print(
            f"[{condition}] {n_total_cond}/{n_total_cond} (100.0%) already checkpointed in {out_path.name}.",
            flush=True,
        )
        _sync_backup(out_path, backup_dir)
        return out_path

    print(
        f"[{condition}] Resuming {len(pending)}/{n_total_cond} pending items "
        f"({n_done_cond}/{n_total_cond} done, {n_done_cond / max(1, n_total_cond) * 100:.1f}%) -> {out_path.name}",
        flush=True,
    )

    cond_start = time.perf_counter()
    pbar = tqdm(
        pending,
        desc=f"{runner.model_name} | {condition}",
        unit="item",
        initial=n_done_cond,
        total=n_total_cond,
    )
    with out_path.open("a", encoding="utf-8", newline="\n") as out_f:
        for step_idx, p_item in enumerate(pbar, start=1):
            prompt = build_prompt(p_item)
            t0 = time.perf_counter()
            raw_response = runner.generate(p_item, prompt)
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            parse_res = extract_answer(raw_response, valid_options=p_item.options.keys())
            is_correct = (not parse_res.parse_failed) and (parse_res.predicted == p_item.label)

            record = {
                "item_id": p_item.item_id,
                "video_id": p_item.video_id,
                "condition": condition,
                "model_name": runner.model_name,
                "is_mock": runner.is_mock,
                "label": p_item.label,
                "predicted_answer": parse_res.predicted,
                "parse_failed": parse_res.parse_failed,
                "parse_method": parse_res.parse_method,
                "matched_span": parse_res.matched_span,
                "is_correct": is_correct,
                "system": p_item.system,
                "organ": p_item.organ,
                "modality": p_item.modality,
                "original_num_frames": p_item.original_num_frames,
                "active_num_frames": p_item.active_num_frames,
                "frame_order_indices": list(p_item.frame_order_indices),
                "order_was_changed": p_item.order_was_changed,
                "order_explicit": p_item.order_explicit,
                "single_frame_idx": p_item.single_frame_idx,
                "mismatched_source_id": p_item.mismatched_source_id,
                "mismatched_source_system": p_item.mismatched_source_system,
                "mean_redundancy": p_item.mean_redundancy,
                "mean_change_energy": p_item.mean_change_energy,
                "manifest_sha256": manifest_sha256,
                "raw_response": raw_response,
                "latency_ms": latency_ms,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            }
            out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
            out_f.flush()

            curr_done = n_done_cond + step_idx
            cond_elapsed = time.perf_counter() - cond_start
            sec_per_item = cond_elapsed / step_idx
            cond_eta_s = sec_per_item * (len(pending) - step_idx)

            overall_str = ""
            total_eta_s = cond_eta_s
            if global_progress is not None:
                global_progress["done"] += 1
                global_progress["run_done"] += 1
                g_total = max(1, int(global_progress["total"]))
                g_done = int(global_progress["done"])
                g_rem = max(0, g_total - g_done)
                g_elapsed = time.perf_counter() - float(global_progress["start_time"])
                g_rate = g_elapsed / max(1, int(global_progress["run_done"]))
                total_eta_s = g_rate * g_rem
                overall_str = (
                    f" | Overall: {g_done}/{g_total} ({g_done / g_total * 100:.1f}%)"
                    f" | Total ETA: {_format_duration(total_eta_s)}"
                )

            pbar.set_postfix_str(
                f"{sec_per_item:.2f}s/it, ETA {_format_duration(total_eta_s)}", refresh=False
            )

            # Periodic Drive backup & plain-text ETA log (after item 5 for early check, then every 20)
            if (step_idx == 5 and not runner.is_mock) or (step_idx % 25 == 0):
                _sync_backup(out_path, backup_dir)

            if (step_idx == 5 and len(pending) >= 10) or (step_idx % 20 == 0) or (step_idx == len(pending)):
                print(
                    f"[{condition}] {curr_done}/{n_total_cond} ({curr_done / max(1, n_total_cond) * 100:.1f}%)"
                    f" | {sec_per_item:.2f}s/item | Cond ETA: {_format_duration(cond_eta_s)}{overall_str}",
                    flush=True,
                )
                if step_idx == 5 and not runner.is_mock and total_eta_s > 2700:
                    print(
                        f"[WARN] Projected total runtime is {_format_duration(total_eta_s)} (>45m). "
                        "Ensure Drive backup is enabled or pass --limit 50 / native float16 without 4-bit for faster runs.",
                        flush=True,
                    )

    _sync_backup(out_path, backup_dir)
    return out_path
