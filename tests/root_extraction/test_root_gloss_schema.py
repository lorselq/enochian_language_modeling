from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from enochian_lm.root_extraction.tools.root_gloss_schema import (
    RootGloss,
    RootGlossGeneration,
    root_gloss_template,
)


def test_rejected_template_is_complete_and_canonical() -> None:
    payload = root_gloss_template("io")

    gloss = RootGloss.model_validate(
        payload,
        strict=True,
        context={"expected_root": "IO"},
    )
    canonical = gloss.canonical_json()

    assert json.loads(canonical) == payload
    assert list(json.loads(canonical)) == [
        "ROOT",
        "EVALUATION",
        "REASON",
        "DEFINITION",
        "EXAMPLE",
        "DECODING_GUIDE",
        "SEMANTIC_CORE",
        "NEGATIVE_CONTRAST",
        "CONTRIBUTION",
        "POS_BIAS",
        "ATTACHMENT",
        "RESIDUAL_IMPACT",
        "EVIDENCE",
        "CONFIDENCE",
    ]


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda value: value.update(ROOT="OH"), "exactly match"),
        (lambda value: value.update(EXAMPLE="not a list"), "valid list"),
        (
            lambda value: value["RESIDUAL_IMPACT"].update(n_examples="3"),
            "valid integer",
        ),
        (lambda value: value.update(UNKNOWN="nope"), "Extra inputs"),
        (lambda value: value["CONFIDENCE"].update(score=1.2), "less than or equal"),
        (
            lambda value: value.update(
                DECODING_GUIDE=" ".join(f"word{i}" for i in range(26))
            ),
            "at most 25 words",
        ),
    ],
)
def test_schema_rejects_malformed_glosses(mutate, message: str) -> None:
    payload = root_gloss_template("IO")
    mutate(payload)

    with pytest.raises(ValidationError, match=message):
        RootGloss.model_validate(
            payload,
            strict=True,
            context={"expected_root": "IO"},
        )


def test_schema_accepts_negative_evidence_alignment() -> None:
    payload = root_gloss_template("IO")
    payload["EVIDENCE"] = [
        {
            "word": "OHIO",
            "sense": "woe",
            "loc": "dict/corpus",
            "note": {
                "role": "infix",
                "effect": "IO marks an afflicted condition.",
                "sense_alignment": -0.25,
                "confidence": 0.8,
                "note": "The negative alignment records counter-evidence.",
            },
        }
    ]

    gloss = RootGloss.model_validate(
        payload,
        strict=True,
        context={"expected_root": "IO"},
    )

    assert gloss.evidence[0].note.sense_alignment == -0.25


def test_schema_rejects_degenerate_repetition() -> None:
    payload = root_gloss_template("IO")
    payload["REASON"] = "Insufficient evidence " + "-driven-by" * 35

    with pytest.raises(ValidationError, match="degenerate repetition"):
        RootGloss.model_validate(
            payload,
            strict=True,
            context={"expected_root": "IO"},
        )


def test_provider_schema_uses_bounded_contributions_and_canonicalizes_to_map() -> None:
    payload = root_gloss_template("IO")
    payload["EVALUATION"] = "accepted"
    payload["REASON"] = "Two internally consistent examples support the root."
    payload["CONTRIBUTION"] = [
        {"lemma": "distress", "weight": 0.9},
        {"lemma": "affliction", "weight": 0.75},
    ]

    generated = RootGlossGeneration.model_validate(
        payload,
        strict=True,
        context={"expected_root": "IO"},
    )
    canonical = json.loads(generated.canonical_json())
    provider_schema = RootGlossGeneration.model_json_schema()

    assert provider_schema["properties"]["CONTRIBUTION"]["type"] == "array"
    assert provider_schema["properties"]["CONTRIBUTION"]["maxItems"] == 8
    assert canonical["CONTRIBUTION"] == {"distress": 0.9, "affliction": 0.75}


def test_provider_schema_requires_rejected_analytical_values_to_be_empty() -> None:
    payload = root_gloss_template("IO")
    payload["CONTRIBUTION"] = [{"lemma": "ALPHABET_KEY", "weight": 0.0}]

    with pytest.raises(ValidationError, match="rejected glosses must use empty"):
        RootGlossGeneration.model_validate(
            payload,
            strict=True,
            context={"expected_root": "IO"},
        )
