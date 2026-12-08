"""Strict multi-stage option letter extraction with explicit parse-failure tracking."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Optional, Set

_FINAL_ANSWER_RE = re.compile(
    r"Final\s+Answer\s*:\s*(?:option\s*)?[\(\[\*]*([A-J])[\)\]\*]*(?![A-Za-z])",
    re.IGNORECASE,
)

_EXPLICIT_ANSWER_RE = re.compile(
    r"(?:the\s+)?(?:correct\s+|best\s+)?answer\s*(?:is|:)\s*(?:option\s*)?[\(\[\*]*([A-J])[\)\]\*]*(?![A-Za-z])",
    re.IGNORECASE,
)

_DELIMITED_LETTER_RE = re.compile(r"[\(\[\*]+([A-J])[\)\]\*]+")
_STANDALONE_LETTER_RE = re.compile(r"(?<![A-Za-z])([A-J])(?![A-Za-z])")


@dataclass(frozen=True)
class ParseResult:
    """Result of extracting a multiple-choice answer letter."""

    predicted: Optional[str]
    parse_failed: bool
    parse_method: str
    matched_span: Optional[str]


def _normalize_valid_options(valid_options: Iterable[str]) -> Set[str]:
    return {str(opt).strip().upper() for opt in valid_options if str(opt).strip()}


def _is_english_article_a(segment: str, match_start: int, match_end: int, letter: str) -> bool:
    """Reject 'A' when used as an English indefinite article before prose."""
    if letter != "A":
        return False
    after = segment[match_end:]
    if re.match(r"^\s+[a-z]", after):
        return True
    if re.match(r"^\s+[A-Z][a-z]{2,}", after) and (
        match_start == 0 or segment[match_start - 1] in " \t\n("
    ):
        return True
    return False


def extract_answer(text: str, valid_options: Iterable[str] = "ABCDEF") -> ParseResult:
    """Extract predicted option letter deterministically; never silently drop failures."""
    if not text or not text.strip():
        return ParseResult(predicted=None, parse_failed=True, parse_method="failed", matched_span=None)

    valid_set = _normalize_valid_options(valid_options)

    # Stage 1: Strict "Final Answer: <LETTER>"
    stage1 = list(_FINAL_ANSWER_RE.finditer(text))
    if stage1:
        last = stage1[-1]
        cand = last.group(1).upper()
        if cand in valid_set:
            return ParseResult(cand, False, "final_answer_strict", last.group(0))
        return ParseResult(None, True, "failed_out_of_range", last.group(0))

    # Stage 2: Explicit answer phrase
    stage2 = list(_EXPLICIT_ANSWER_RE.finditer(text))
    if stage2:
        last = stage2[-1]
        cand = last.group(1).upper()
        if cand in valid_set:
            return ParseResult(cand, False, "explicit_answer_phrase", last.group(0))
        return ParseResult(None, True, "failed_out_of_range", last.group(0))

    # Stage 3: Tail fallback
    non_empty_lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    tail_segments = []
    if non_empty_lines:
        tail_segments.append(non_empty_lines[-1])
    if len(non_empty_lines) >= 2:
        tail_segments.append(" ".join(non_empty_lines[-2:]))

    for segment in tail_segments:
        for m in reversed(list(_DELIMITED_LETTER_RE.finditer(segment))):
            cand = m.group(1).upper()
            if cand in valid_set:
                return ParseResult(cand, False, "standalone_letter_fallback", m.group(0))

        for m in reversed(list(_STANDALONE_LETTER_RE.finditer(segment))):
            cand = m.group(1)
            if _is_english_article_a(segment, m.start(), m.end(), cand):
                continue
            if cand in valid_set:
                return ParseResult(cand, False, "standalone_letter_fallback", m.group(0))

    return ParseResult(None, True, "failed", None)
