from __future__ import annotations

import json
from pathlib import Path

from enochian_lm.root_extraction.utils.build_ngram_sidecar import (
    collect_letter_out_rules,
    collect_seq_out_rules,
)
from enochian_lm.root_extraction.utils.variant_utils import (
    apply_sequence_compressions,
    generate_variants,
)


DATA_DIR = Path(__file__).parents[2] / "src/enochian_lm/root_extraction/data"
VALID_DIRECTIONS = {"canon_to_alternate", "alternate_to_canon", "both"}


def test_variant_configs_use_explicit_directions() -> None:
    substitutions = json.loads(
        (DATA_DIR / "substitution_map.json").read_text(encoding="utf-8")
    )
    compressions = json.loads(
        (DATA_DIR / "sequence_compressions.json").read_text(encoding="utf-8")
    )

    substitution_directions = {
        alternate["direction"]
        for spec in substitutions.values()
        for alternate in spec["alternates"]
    }
    compression_directions = {rule["direction"] for rule in compressions}

    assert substitution_directions <= VALID_DIRECTIONS
    assert compression_directions <= VALID_DIRECTIONS
    assert substitutions["a"]["alternates"][0]["direction"] == "canon_to_alternate"
    assert substitutions["a"]["alternates"][1]["direction"] == "alternate_to_canon"
    assert compressions[0]["direction"] == "alternate_to_canon"
    assert compressions[2]["direction"] == "canon_to_alternate"


def test_direction_consumers_apply_only_the_enabled_flow() -> None:
    substitutions = {
        "c": {
            "canonical": "c",
            "alternates": [
                {
                    "value": "k",
                    "confidence": "high",
                    "direction": "canon_to_alternate",
                },
                {
                    "value": "x",
                    "confidence": "high",
                    "direction": "alternate_to_canon",
                },
                {"value": "t", "confidence": "high", "direction": "both"},
            ],
        }
    }
    compressions = [
        {"from": "na", "to": "enai", "direction": "canon_to_alternate"},
        {"from": "pirg", "to": "prg", "direction": "alternate_to_canon"},
        {"from": "qu", "to": "q", "direction": "both"},
    ]

    assert collect_letter_out_rules(substitutions) == [("C", "K"), ("C", "T")]
    assert collect_seq_out_rules(compressions) == [("ENAI", "NA"), ("Q", "QU")]
    assert set(generate_variants("c", substitutions)) == {"c", "k", "t"}
    assert apply_sequence_compressions("pirgqu", compressions) == "prgq"
