from __future__ import annotations

import re
from collections import Counter
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationInfo,
    field_validator,
    model_validator,
)


Probability = Annotated[float, Field(ge=0.0, le=1.0)]
Alignment = Annotated[float, Field(ge=-1.0, le=1.0)]
RootToken = Annotated[str, Field(min_length=1, max_length=64)]
ReasonText = Annotated[str, Field(max_length=600)]
DefinitionText = Annotated[str, Field(max_length=800)]
ExampleText = Annotated[str, Field(max_length=300)]
GuideText = Annotated[str, Field(max_length=300)]
CoreText = Annotated[str, Field(max_length=120)]
ContrastText = Annotated[str, Field(max_length=160)]
ExceptionText = Annotated[str, Field(max_length=300)]
EvidenceWord = Annotated[str, Field(max_length=100)]
EvidenceSense = Annotated[str, Field(max_length=800)]
EvidenceLocation = Annotated[str, Field(max_length=240)]
EvidenceExplanation = Annotated[str, Field(max_length=600)]
ConfidenceText = Annotated[str, Field(max_length=240)]
ContributionKey = Annotated[str, Field(min_length=1, max_length=100)]
ContributionLemma = Annotated[str, Field(min_length=1, max_length=100)]


def _looks_degenerately_repetitive(value: str) -> bool:
    if len(value) < 120:
        return False
    normalized = value.casefold()
    if re.search(r"(.{2,32}?)\1{5,}", normalized):
        return True
    tokens = re.findall(r"[\w]+", normalized)
    if len(tokens) < 20:
        return False
    most_common_count = Counter(tokens).most_common(1)[0][1]
    return most_common_count >= 10 and most_common_count / len(tokens) >= 0.35


class _StrictGlossModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        populate_by_name=True,
        allow_inf_nan=False,
    )

    @model_validator(mode="after")
    def reject_degenerate_repetition(self) -> "_StrictGlossModel":
        def _walk(value: object, path: str) -> None:
            if isinstance(value, str):
                if _looks_degenerately_repetitive(value):
                    raise ValueError(f"degenerate repetition detected in {path}")
                return
            if isinstance(value, dict):
                for key, item in value.items():
                    _walk(str(key), f"{path}.<key>")
                    _walk(item, f"{path}.{key}")
                return
            if isinstance(value, list):
                for index, item in enumerate(value):
                    _walk(item, f"{path}[{index}]")

        _walk(self.model_dump(by_alias=True), type(self).__name__)
        return self


class AttachmentProbability(_StrictGlossModel):
    prob: Probability


class PosBias(_StrictGlossModel):
    nounness: Probability
    modifier: Probability
    verbness: Probability


class Attachment(_StrictGlossModel):
    prefix: AttachmentProbability
    suffix: AttachmentProbability
    free: AttachmentProbability
    productivity: Probability
    exceptions: Annotated[list[ExceptionText], Field(max_length=10)]


class ResidualImpact(_StrictGlossModel):
    coverage_gain_mean: Probability
    residual_drop_mean: Probability
    n_examples: Annotated[int, Field(ge=0)]


class EvidenceNote(_StrictGlossModel):
    role: Literal["prefix", "suffix", "free", "infix"]
    effect: EvidenceExplanation
    sense_alignment: Alignment
    confidence: Probability
    note: EvidenceExplanation


class EvidenceItem(_StrictGlossModel):
    word: EvidenceWord
    sense: EvidenceSense
    loc: EvidenceLocation
    note: EvidenceNote


class GlossConfidence(_StrictGlossModel):
    score: Probability
    drivers: Annotated[list[ConfidenceText], Field(max_length=3)]
    risks: Annotated[list[ConfidenceText], Field(max_length=3)]


class ContributionItem(_StrictGlossModel):
    lemma: ContributionLemma
    weight: Probability


class RootGloss(_StrictGlossModel):
    """Canonical result shared by regular solo and debate root extraction."""

    root: RootToken = Field(alias="ROOT")
    evaluation: Literal["accepted", "rejected"] = Field(alias="EVALUATION")
    reason: ReasonText = Field(alias="REASON")
    definition: DefinitionText = Field(alias="DEFINITION")
    example: Annotated[list[ExampleText], Field(max_length=3)] = Field(
        alias="EXAMPLE"
    )
    decoding_guide: GuideText = Field(alias="DECODING_GUIDE")
    semantic_core: Annotated[list[CoreText], Field(max_length=3)] = Field(
        alias="SEMANTIC_CORE"
    )
    negative_contrast: Annotated[list[ContrastText], Field(max_length=4)] = Field(
        alias="NEGATIVE_CONTRAST"
    )
    contribution: dict[ContributionKey, Probability] = Field(alias="CONTRIBUTION")
    pos_bias: PosBias = Field(alias="POS_BIAS")
    attachment: Attachment = Field(alias="ATTACHMENT")
    residual_impact: ResidualImpact = Field(alias="RESIDUAL_IMPACT")
    evidence: Annotated[list[EvidenceItem], Field(max_length=50)] = Field(
        alias="EVIDENCE"
    )
    confidence: GlossConfidence = Field(alias="CONFIDENCE")

    @field_validator("root")
    @classmethod
    def validate_requested_root(cls, value: str, info: ValidationInfo) -> str:
        root = value.strip()
        if not root:
            raise ValueError("ROOT must not be empty")
        expected = str((info.context or {}).get("expected_root") or "").strip()
        if expected and root != expected:
            raise ValueError(f"ROOT must exactly match requested root {expected!r}")
        return root

    @field_validator("reason")
    @classmethod
    def validate_reason(cls, value: str) -> str:
        reason = value.strip()
        if not reason:
            raise ValueError("REASON must not be empty")
        return reason

    @field_validator("decoding_guide")
    @classmethod
    def validate_decoding_guide(cls, value: str) -> str:
        guide = value.strip()
        if guide and len(guide.split()) > 25:
            raise ValueError("DECODING_GUIDE must contain at most 25 words")
        return guide

    def canonical_json(self) -> str:
        return self.model_dump_json(by_alias=True, indent=2)


class RootGlossGeneration(_StrictGlossModel):
    """Provider-safe shape converted into the canonical ``RootGloss`` contract."""

    root: RootToken = Field(alias="ROOT")
    evaluation: Literal["accepted", "rejected"] = Field(alias="EVALUATION")
    reason: ReasonText = Field(alias="REASON")
    definition: DefinitionText = Field(alias="DEFINITION")
    example: Annotated[list[ExampleText], Field(max_length=3)] = Field(
        alias="EXAMPLE"
    )
    decoding_guide: GuideText = Field(alias="DECODING_GUIDE")
    semantic_core: Annotated[list[CoreText], Field(max_length=3)] = Field(
        alias="SEMANTIC_CORE"
    )
    negative_contrast: Annotated[list[ContrastText], Field(max_length=4)] = Field(
        alias="NEGATIVE_CONTRAST"
    )
    contribution: Annotated[list[ContributionItem], Field(max_length=8)] = Field(
        alias="CONTRIBUTION"
    )
    pos_bias: PosBias = Field(alias="POS_BIAS")
    attachment: Attachment = Field(alias="ATTACHMENT")
    residual_impact: ResidualImpact = Field(alias="RESIDUAL_IMPACT")
    evidence: Annotated[list[EvidenceItem], Field(max_length=50)] = Field(
        alias="EVIDENCE"
    )
    confidence: GlossConfidence = Field(alias="CONFIDENCE")

    @field_validator("root")
    @classmethod
    def validate_requested_root(cls, value: str, info: ValidationInfo) -> str:
        root = value.strip()
        expected = str((info.context or {}).get("expected_root") or "").strip()
        if expected and root != expected:
            raise ValueError(f"ROOT must exactly match requested root {expected!r}")
        return root

    @field_validator("reason")
    @classmethod
    def validate_reason(cls, value: str) -> str:
        reason = value.strip()
        if not reason:
            raise ValueError("REASON must not be empty")
        return reason

    @field_validator("decoding_guide")
    @classmethod
    def validate_decoding_guide(cls, value: str) -> str:
        guide = value.strip()
        if guide and len(guide.split()) > 25:
            raise ValueError("DECODING_GUIDE must contain at most 25 words")
        return guide

    @field_validator("contribution")
    @classmethod
    def validate_unique_contribution_lemmas(
        cls,
        value: list[ContributionItem],
    ) -> list[ContributionItem]:
        lemmas = [item.lemma for item in value]
        if len(lemmas) != len(set(lemmas)):
            raise ValueError("CONTRIBUTION lemmas must be unique")
        return value

    @model_validator(mode="after")
    def validate_rejected_shape(self) -> "RootGlossGeneration":
        if self.evaluation != "rejected":
            return self
        analytical_values: tuple[object, ...] = (
            self.definition,
            self.example,
            self.decoding_guide,
            self.semantic_core,
            self.negative_contrast,
            self.contribution,
            self.evidence,
            self.attachment.exceptions,
            self.confidence.drivers,
            self.confidence.risks,
        )
        numeric_values = (
            self.pos_bias.nounness,
            self.pos_bias.modifier,
            self.pos_bias.verbness,
            self.attachment.prefix.prob,
            self.attachment.suffix.prob,
            self.attachment.free.prob,
            self.attachment.productivity,
            self.residual_impact.coverage_gain_mean,
            self.residual_impact.residual_drop_mean,
            self.residual_impact.n_examples,
            self.confidence.score,
        )
        if any(analytical_values) or any(value != 0 for value in numeric_values):
            raise ValueError(
                "rejected glosses must use empty analytical values and zero scores"
            )
        return self

    def to_root_gloss(self) -> RootGloss:
        payload = self.model_dump(by_alias=True)
        payload["CONTRIBUTION"] = {
            item.lemma: item.weight for item in self.contribution
        }
        return RootGloss.model_validate(
            payload,
            strict=True,
            context={"expected_root": self.root},
        )

    def canonical_json(self) -> str:
        return self.to_root_gloss().canonical_json()


def root_gloss_template(root: str) -> dict[str, object]:
    """Return a complete, JSON-serializable rejected-result shape for prompts."""

    return {
        "ROOT": root.upper(),
        "EVALUATION": "rejected",
        "REASON": "Insufficient internally consistent evidence supports this root.",
        "DEFINITION": "",
        "EXAMPLE": [],
        "DECODING_GUIDE": "",
        "SEMANTIC_CORE": [],
        "NEGATIVE_CONTRAST": [],
        "CONTRIBUTION": {},
        "POS_BIAS": {"nounness": 0.0, "modifier": 0.0, "verbness": 0.0},
        "ATTACHMENT": {
            "prefix": {"prob": 0.0},
            "suffix": {"prob": 0.0},
            "free": {"prob": 0.0},
            "productivity": 0.0,
            "exceptions": [],
        },
        "RESIDUAL_IMPACT": {
            "coverage_gain_mean": 0.0,
            "residual_drop_mean": 0.0,
            "n_examples": 0,
        },
        "EVIDENCE": [],
        "CONFIDENCE": {"score": 0.0, "drivers": [], "risks": []},
    }
