from __future__ import annotations

import json

from enochian_lm.root_extraction.utils.substitution_rules import (
    load_established_substitution_rules,
)


def test_neutral_substitution_reader_preserves_declared_metadata(tmp_path) -> None:
    character_path = tmp_path / "characters.json"
    sequence_path = tmp_path / "sequences.json"
    character_path.write_text(
        json.dumps(
            {
                "q": {
                    "canonical": "q",
                    "alternates": [
                        {
                            "value": "qu",
                            "confidence": "high",
                            "direction": "both",
                            "type": "declared-upstream-type",
                        }
                    ],
                }
            }
        ),
        encoding="utf-8",
    )
    sequence_path.write_text(
        json.dumps(
            [
                {
                    "from": "purg",
                    "to": "prg",
                    "confidence": "high",
                    "direction": "alternate_to_canon",
                }
            ]
        ),
        encoding="utf-8",
    )

    rules = load_established_substitution_rules(character_path, sequence_path)

    assert rules.character_rules[0].canonical == "q"
    assert rules.character_rules[0].alternate == "qu"
    assert rules.character_rules[0].confidence == "high"
    assert rules.character_rules[0].direction == "both"
    assert rules.character_rules[0].rule_type == "declared-upstream-type"
    assert rules.sequence_rules[0].from_form == "purg"
    assert rules.sequence_rules[0].to_form == "prg"
    assert rules.sequence_rules[0].rule_type is None
