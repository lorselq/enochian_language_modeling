# FILE FOR ARCHIVAL PURPOSES ONLY
"""Shared prompt wording for evidence-bound root glosses.

The root extraction engines build several prompt variants, but they all write
into the same persisted gloss schema. This module centralizes the wording that
keeps definitions concrete and evidence-bound so solo and debate modes do not
drift into generic abstractions or acquire semantic suggestions from the prompt
itself.
"""

from __future__ import annotations

import textwrap


EVIDENCE_BOUND_GLOSS_STYLE_MARKER = "EVIDENCE-BOUND GLOSS STYLE"


def evidence_bound_gloss_style_directive() -> str:
    """Return the shared glossing policy used by solo and debate prompts.

    Why: root glosses are downstream evidence for translation and residual
    analysis, so vague definitions like "state of being" leave too little for
    later systems to work with.
    How: each engine injects this block near the task or gloss schema, where it
    can steer DEFINITION, SEMANTIC_CORE, CONTRIBUTION, examples, and evidence.
    Responsibility: preserve all distinctions carried by the provided internal
    evidence without suggesting a candidate meaning or changing the schema.
    """

    return textwrap.dedent(
        f"""
        {EVIDENCE_BOUND_GLOSS_STYLE_MARKER}
        - Derive every semantic term from the supplied INPUT. Instructions,
          schema labels, and formatting examples are not evidence and must not
          supply or privilege a possible reading.
        - Write affirmative dictionary-style glosses while retaining the
          evidence's concrete distinctions, including polarity, intensity,
          agency, affectedness, and affect when they are present.
        - Do not replace a specific attested sense with a broader abstraction
          unless the INPUT supports that abstraction and the attested
          distinctions remain explicit.
        - Apply this evidence-bound rule independently to DEFINITION,
          SEMANTIC_CORE, CONTRIBUTION, EXAMPLE, DECODING_GUIDE, and EVIDENCE.
          Do not import a named precedent or stock gloss from another analysis.
        """
    ).strip()


def glossator_system_prompt() -> str:
    """Return the shared system prompt for final dictionary-style glossing.

    Why: debate and residual-debate glossators previously had identical prose
    copied inline, which made it easy for prompt policy to diverge.
    How: debate engines pass this system prompt to the final Glossator tool.
    Responsibility: define the final glossator persona and include the shared
    anti-laundering directive without altering model I/O contracts.
    """

    return (
        "You are a highly precise Enochian glossator. Your role is to propose "
        "a single, clear, authoritative dictionary-style definition for a root "
        "word that has been approved by an adjudicator. Use the prior "
        "linguistic analysis to distill the core conceptual meaning of the "
        "word, based solely on its internal usage patterns, morphology, and "
        "semantic range across the cited examples. Avoid descriptive "
        "summaries. Instead, craft a definition that would be suitable for "
        "formal inclusion in a lexicon. This definition should be concise "
        "(1-2 lines), but maximally informative. You must not reference "
        "English or natural-language etymology. Write in an academic tone, as "
        "if submitting this to a linguistic corpus project.\n\n"
        f"{evidence_bound_gloss_style_directive()}"
    )


def definition_instruction() -> str:
    """Return schema wording for the DEFINITION field.

    Why: the old wording could suppress marked evidence or inject a preferred
    reading.
    How: prompt templates use this instruction as the DEFINITION placeholder.
    Responsibility: ask for affirmative, concrete prose while preserving
    evidence-backed valence.
    """

    return (
        "1-3 sentences of core semantics; use only meanings supported by "
        "INPUT; preserve its specificity, polarity, and intensity; do not "
        "broaden a concrete sense without evidence"
    )


def example_instruction() -> str:
    """Return schema wording for the EXAMPLE field.

    Why: examples are a quick human check that the gloss has operational force.
    How: prompt templates use this instruction without adding new JSON fields.
    Responsibility: make examples show the concrete English force of the root.
    """

    return (
        "give 1-3 short English examples that instantiate the accepted gloss "
        "without adding semantic content absent from INPUT"
    )


def decoding_guide_instruction() -> str:
    """Return schema wording for the DECODING_GUIDE field.

    Why: downstream translation needs a compact rule that says what the root
    contributes, not just an abstract label.
    How: prompt templates use this instruction inside the existing schema.
    Responsibility: require concrete compound-resolution guidance.
    """

    return (
        "concrete rules to resolve compound words, <=25 words; state only the "
        "root contribution supported by INPUT"
    )


def semantic_core_instruction(root: str) -> str:
    """Return schema wording for SEMANTIC_CORE.

    Why: semantic cores feed clustering and reports, so generic nouns alone
    make roots harder to use.
    How: prompt templates pass the current root into this instruction.
    Responsibility: push compact labels toward concrete domains or forces.
    """

    root_name = root.upper()
    return (
        "up to three concrete nouns or gerunds for the meaning of "
        f"{root_name}, each grounded in INPUT; do not use an instruction "
        "example or an imported precedent as evidence"
    )


def contribution_instruction(root: str) -> str:
    """Return schema wording for CONTRIBUTION.

    Why: contribution weights are later consumed as semantic priors, so their
    keys should be usable lemmas rather than bland ontology labels.
    How: prompt templates pass the current root into this instruction.
    Responsibility: request weighted concrete meanings in the existing object.
    """

    root_name = root.upper()
    return (
        f"concrete, INPUT-supported lemmas describing what {root_name} "
        "contributes, accompanied by semantic composition ratings"
    )


def evidence_effect_instruction(root: str, word: str) -> str:
    """Return schema wording for an EVIDENCE note.effect value.

    Why: evidence rows should explain how a root changes a host word rather
    than repeat that it has an "effect".
    How: candidate evidence templates use this value for each attested word.
    Responsibility: make the LLM name a concrete semantic contribution without
    supplying a candidate contribution in the instruction.
    """

    root_name = root.upper()
    word_name = word.upper() if word != "<word>" else word
    return (
        f"concrete effect of {root_name} on {word_name}; infer it only from "
        "this item's sense and other INPUT evidence, preserving all supported "
        "semantic distinctions"
    )


def evidence_note_instruction(root: str, word: str) -> str:
    """Return schema wording for an EVIDENCE note.note value.

    Why: note.note is the place where humans can audit whether a gloss follows
    the actual host meaning.
    How: candidate evidence templates use this wording for each attested word.
    Responsibility: prevent both unsupported abstraction and prompt-seeded
    explanations.
    """

    root_name = root.upper()
    word_name = word.upper() if word != "<word>" else word
    return (
        f"break down how {root_name} contributes to {word_name} using only "
        "INPUT evidence; do not add a reading supplied by instructions or an "
        "unrelated precedent"
    )
