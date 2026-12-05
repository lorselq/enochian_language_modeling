from __future__ import annotations

import importlib.util

import pytest

pytestmark = pytest.mark.optional_dependency


def test_lingpy_adapter_uses_explicit_phonetic_input_and_public_outputs() -> None:
    if importlib.util.find_spec("lingpy") is None:
        pytest.skip("LingPy is not installed")
    from enochian_lm.lexical_echoes.lingpy_adapter import (
        align_phonetic,
        sound_classes,
        tokenize_phonetic,
    )

    tokens = tokenize_phonetic("tʃa")
    alignment = align_phonetic("ta", "da")

    assert tokens == ("t", "ʃ", "a")
    assert sound_classes(("t", "a"), "sca") == ("T", "A")
    assert alignment.left_input == "ta"
    assert alignment.right_input == "da"
    assert alignment.model == "sca"
    assert alignment.diagnostic_role == "experimental_phonetic_diagnostic"
    assert alignment.lingpy_version


def test_lingpy_adapter_rejects_missing_phonetic_input() -> None:
    if importlib.util.find_spec("lingpy") is None:
        pytest.skip("LingPy is not installed")
    from enochian_lm.lexical_echoes.lingpy_adapter import tokenize_phonetic

    with pytest.raises(ValueError, match="phonetic"):
        tokenize_phonetic(" ")
