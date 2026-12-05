"""Narrow LingPy diagnostics for explicitly phonetic input only."""

from __future__ import annotations

import os
from dataclasses import dataclass

from .config import CACHE_ROOT


@dataclass(frozen=True, slots=True)
class LingPyAlignment:
    left_input: str
    right_input: str
    left_tokens: tuple[str, ...]
    right_tokens: tuple[str, ...]
    left_sound_classes: tuple[str, ...]
    right_sound_classes: tuple[str, ...]
    aligned_left: tuple[str, ...]
    aligned_right: tuple[str, ...]
    score: float
    model: str
    lingpy_version: str
    diagnostic_role: str = "experimental_phonetic_diagnostic"


def _lingpy():
    # LingPy compiles model caches on first import; keep that package state local.
    prior = os.environ.get("XDG_CACHE_HOME")
    os.environ["XDG_CACHE_HOME"] = str(CACHE_ROOT / "lingpy")
    try:
        import lingpy
    finally:
        if prior is None:
            os.environ.pop("XDG_CACHE_HOME", None)
        else:
            os.environ["XDG_CACHE_HOME"] = prior
    return lingpy


def tokenize_phonetic(sequence: str) -> tuple[str, ...]:
    """Tokenize caller-declared phonetic text; orthography is never inferred."""

    if not sequence.strip():
        raise ValueError("explicit phonetic sequence must not be empty")
    return tuple(_lingpy().ipa2tokens(sequence))


def sound_classes(tokens: tuple[str, ...], model: str = "sca") -> tuple[str, ...]:
    if not tokens:
        raise ValueError("explicit phonetic tokens must not be empty")
    return tuple(_lingpy().tokens2class(list(tokens), model))


def align_phonetic(
    left: str,
    right: str,
    *,
    model: str = "sca",
) -> LingPyAlignment:
    lingpy = _lingpy()
    left_tokens, right_tokens = tokenize_phonetic(left), tokenize_phonetic(right)
    aligned_left, aligned_right, score = lingpy.pw_align(
        list(left_tokens), list(right_tokens), mode="global"
    )
    return LingPyAlignment(
        left_input=left,
        right_input=right,
        left_tokens=left_tokens,
        right_tokens=right_tokens,
        left_sound_classes=sound_classes(left_tokens, model),
        right_sound_classes=sound_classes(right_tokens, model),
        aligned_left=tuple(aligned_left),
        aligned_right=tuple(aligned_right),
        score=float(score),
        model=model,
        lingpy_version=lingpy.__version__,
    )


__all__ = ["LingPyAlignment", "align_phonetic", "sound_classes", "tokenize_phonetic"]
