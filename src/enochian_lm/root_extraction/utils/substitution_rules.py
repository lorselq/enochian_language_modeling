"""Read the established Enochian substitution resources without expanding forms."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from enochian_lm.common.config import get_config_paths


_DIRECTIONS = {"canon_to_alternate", "alternate_to_canon", "both"}
_CONFIDENCE_LEVELS = {"high", "medium", "low"}


@dataclass(frozen=True, slots=True)
class CharacterSubstitutionRule:
    canonical: str
    alternate: str
    confidence: str
    direction: str
    rule_type: str | None


@dataclass(frozen=True, slots=True)
class SequenceSubstitutionRule:
    from_form: str
    to_form: str
    confidence: str
    direction: str
    rule_type: str | None


@dataclass(frozen=True, slots=True)
class EstablishedSubstitutionRules:
    character_rules: tuple[CharacterSubstitutionRule, ...]
    sequence_rules: tuple[SequenceSubstitutionRule, ...]


def _required_text(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value


def _classification(value: object, allowed: set[str], field: str) -> str:
    text = _required_text(value, field)
    if text not in allowed:
        raise ValueError(f"{field} must be one of: {', '.join(sorted(allowed))}")
    return text


def _optional_type(value: object, field: str) -> str | None:
    if value is None:
        return None
    return _required_text(value, field)


def load_established_substitution_rules(
    substitution_path: Path | None = None,
    sequence_path: Path | None = None,
) -> EstablishedSubstitutionRules:
    """Load immutable rule records; this function never applies or composes them."""

    paths = get_config_paths()
    character_data = json.loads(
        (substitution_path or paths["substitution_map"]).read_text(encoding="utf-8")
    )
    sequence_data = json.loads(
        (sequence_path or paths["sequence_compressions"]).read_text(encoding="utf-8")
    )
    if not isinstance(character_data, dict):
        raise ValueError("substitution_map must contain an object")
    if not isinstance(sequence_data, list):
        raise ValueError("sequence_compressions must contain a list")

    character_rules: list[CharacterSubstitutionRule] = []
    for key, raw_spec in character_data.items():
        if not isinstance(raw_spec, dict) or not isinstance(
            raw_spec.get("alternates"), list
        ):
            raise ValueError(f"substitution_map[{key!r}] must define alternates")
        canonical = _required_text(
            raw_spec.get("canonical"), f"substitution_map[{key!r}].canonical"
        )
        for index, raw_alternate in enumerate(raw_spec["alternates"]):
            if not isinstance(raw_alternate, dict):
                raise ValueError(
                    f"substitution_map[{key!r}].alternates[{index}] must be an object"
                )
            field = f"substitution_map[{key!r}].alternates[{index}]"
            character_rules.append(
                CharacterSubstitutionRule(
                    canonical=canonical,
                    alternate=_required_text(raw_alternate.get("value"), f"{field}.value"),
                    confidence=_classification(
                        raw_alternate.get("confidence"),
                        _CONFIDENCE_LEVELS,
                        f"{field}.confidence",
                    ),
                    direction=_classification(
                        raw_alternate.get("direction"), _DIRECTIONS, f"{field}.direction"
                    ),
                    rule_type=_optional_type(raw_alternate.get("type"), f"{field}.type"),
                )
            )

    sequence_rules: list[SequenceSubstitutionRule] = []
    for index, raw_rule in enumerate(sequence_data):
        if not isinstance(raw_rule, dict):
            raise ValueError(f"sequence_compressions[{index}] must be an object")
        field = f"sequence_compressions[{index}]"
        sequence_rules.append(
            SequenceSubstitutionRule(
                from_form=_required_text(raw_rule.get("from"), f"{field}.from"),
                to_form=_required_text(raw_rule.get("to"), f"{field}.to"),
                confidence=_classification(
                    raw_rule.get("confidence"), _CONFIDENCE_LEVELS, f"{field}.confidence"
                ),
                direction=_classification(
                    raw_rule.get("direction"), _DIRECTIONS, f"{field}.direction"
                ),
                rule_type=_optional_type(raw_rule.get("type"), f"{field}.type"),
            )
        )

    return EstablishedSubstitutionRules(
        character_rules=tuple(character_rules),
        sequence_rules=tuple(sequence_rules),
    )


__all__ = [
    "CharacterSubstitutionRule",
    "EstablishedSubstitutionRules",
    "SequenceSubstitutionRule",
    "load_established_substitution_rules",
]
