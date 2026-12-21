"""Transcript clean-up mirrored from Viska (viska/core/engines/base.py).

Non-speech annotations are stripped and known subtitle/outro hallucinations
are dropped when they form whole leading/trailing segments or a whole
first/last sentence of one. Text in brackets that is part of what was said is kept.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

_CONTROL_TOKENS = re.compile(
    r"""
    <\|[^|>]*\|>      # <|nospeech|>, <|sv|> control tokens
    | [♪♫]+           # music notes
    """,
    re.VERBOSE,
)
# (…) or […] without nesting: a known annotation or possibly real speech.
_BRACKETED = re.compile(r"\[[^\[\]]*\]|\([^()]*\)")
_ANNOTATIONS = frozenset({
    "music", "musik", "applause", "applåder", "laughter", "laughing", "skratt", "skrattar",
    "silence", "tystnad", "noise", "brus", "blank_audio", "inaudible", "ohörbart",
    "coughing", "hostar", "sighs", "suck", "cheering", "jubel", "foreign",
    "speaking foreign language",
})
_CONTROL_SYMBOL = re.compile(r"_[a-z]+_\d*")  # [_BEG_], [_TT_123]
_EDGE_PUNCTUATION = " \t\n.,!?…:;\"'«»”“-–—"
_HALLUCINATIONS = Path(__file__).parent / "vendor" / "hallucinations.json"


def _drop_annotation(match: re.Match[str]) -> str:
    content = " ".join(match.group()[1:-1].split()).casefold().strip(" .!?…*")
    if content in _ANNOTATIONS or _CONTROL_SYMBOL.fullmatch(content):
        return " "
    return match.group()


def strip_non_speech(text: str) -> str:
    """Remove non-speech annotations and collapse the leftover whitespace.

    Brackets go only when they are all there is (apart from punctuation) or when
    they hold a known annotation: "Anna (min syster) kommer" stays as it is.
    Call it per segment as well as on joined text, so that a segment which is
    nothing but an unknown annotation is caught.
    """
    cleaned = _CONTROL_TOKENS.sub(" ", text)
    rest, bracketed = _BRACKETED.subn(" ", cleaned)
    if bracketed and not rest.strip(_EDGE_PUNCTUATION):
        return ""
    cleaned = _BRACKETED.sub(_drop_annotation, cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


@lru_cache(maxsize=1)
def _patterns() -> tuple[re.Pattern[str], ...]:
    try:
        entries = json.loads(_HALLUCINATIONS.read_text(encoding="utf-8")).get("patterns", [])
    except (OSError, ValueError):
        return ()
    return tuple(re.compile(entry, re.IGNORECASE) for entry in entries)


def _is_hallucination(text: str) -> bool:
    stripped = strip_non_speech(text).strip(_EDGE_PUNCTUATION)
    return bool(stripped) and any(p.fullmatch(stripped) for p in _patterns())


def _is_junk(text: str) -> bool:
    return not strip_non_speech(text).strip(_EDGE_PUNCTUATION) or _is_hallucination(text)


_SENTENCE_BREAK = re.compile(r"(?<=[.!?…])\s+")


def _strip_edge_sentences(text: str, *, leading: bool) -> str:
    parts = _SENTENCE_BREAK.split(text.strip())
    if len(parts) < 2:
        return text
    index = 0 if leading else -1
    changed = False
    while len(parts) > 1 and _is_hallucination(parts[index]):
        parts.pop(index)
        changed = True
    return " ".join(parts) if changed else text


def join_segments(texts: list[str]) -> str:
    """Drop edge hallucinations, join, and strip non-speech (like Viska)."""
    start, end = 0, len(texts)
    while start < end and _is_junk(texts[start]):
        start += 1
    while end > start and _is_junk(texts[end - 1]):
        end -= 1
    kept = list(texts[start:end])
    if kept:
        kept[0] = _strip_edge_sentences(kept[0], leading=True)
        kept[-1] = _strip_edge_sentences(kept[-1], leading=False)
    # Per segment, so that one which is nothing but an annotation goes, then on the whole.
    return strip_non_speech(" ".join(filter(None, map(strip_non_speech, kept))))
