from __future__ import annotations

import json
import logging
import textwrap
from enochian_lm.common.sqlite_bootstrap import sqlite3

from crewai import Task

from enochian_lm.root_extraction.tools.query_model_tool import QueryModelTool
from enochian_lm.root_extraction.tools.root_gloss_schema import RootGlossGeneration
from enochian_lm.root_extraction.utils.types_lexicon import EntryRecord
from enochian_lm.root_extraction.utils.embeddings import (
    get_sentence_transformer,
    select_definitions,
    stream_text,
)

logging.getLogger("openai").setLevel(logging.WARNING)
logging.getLogger("openai.api_requestor").setLevel(logging.WARNING)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)

embedder = get_sentence_transformer("all-MiniLM-L6-v2")


def _get_field(item, field, default=""):
    if isinstance(item, dict):
        return item.get(field, default)
    return getattr(item, field, default)


def solo_agent_ngram_analysis(
    root: str,
    candidates: list[EntryRecord],
    stats_summary: str,
    stream_callback=None,
    root_entry: EntryRecord | None = None,
    use_remote: bool = True,
    residual_prompt: str | None = None,
    residual_guidance: dict | None = None,
    query_db: sqlite3.Connection | None = None,
    query_run_id: str | None = None,
):
    joined_defs = []
    evidence_prompt_portion = []
    candidate_list = ", ".join(_get_field(c, "word", "").upper() for c in candidates)

    for c in candidates:
        word = _get_field(c, "word", "")
        definition = _get_field(c, "enhanced_definition", "")
        fasttext = round(float(_get_field(c, "fasttext", "0.0")), 3)
        semantic = round(float(_get_field(c, "semantic", "0.0")), 3)
        tier = _get_field(c, "tier", "Untiered")

        if word and definition:
            line = (
                f"{word.strip()} — {definition.strip()} "
                f"<fasttext:{fasttext}, semantic similarity:{semantic}, tier:{tier}>"
                if fasttext > 0 or semantic > 0 or tier != "Untiered"
                else ""
            )
            joined_defs.append(line)

        if word:
            evidence_prompt_portion.append(
                json.dumps(
                    {
                        "word": word,
                        "sense": definition,
                        "loc": "dict/corpus",
                        "note": {
                            "role": 'must be one of: "prefix", "suffix", "free", "infix" (choose exactly one)',
                            "effect": f"concrete effect of {root.upper()} on {word}; preserve hardship, distress, judgment, affective force, or other valence if the host sense shows it",
                            "sense_alignment": (
                                "cosine-ish semantic alignment between the sense of "
                                f"{word} and {root.upper()}'s proposed semantics"
                            ),
                            "confidence": "must be a float between 0.0 and 1.0 (e.g., 0.75, 0.92)",
                            "note": (
                                f"break down how {root.upper()} contributes to the sense of {word}; do not reduce woe, suffering, judgment, or other concrete force to a bare state or condition"
                            ),
                        },
                    },
                    ensure_ascii=False,
                )
            )
    evidence_prompt_text = (
        ",\n    ".join(evidence_prompt_portion) if evidence_prompt_portion else ""
    )

    if root_entry is None:
        root_entry = next(
            (
                c
                for c in candidates
                if _get_field(c, "normalized", "").lower() == root.lower()
            ),
            None,
        )
    selected_defs = select_definitions(joined_defs, max_words=300)
    root_def_summary = " | ".join(selected_defs) + (
        "..." if len(joined_defs) > len(selected_defs) else ""
    )

    if root_entry and _get_field(root_entry, "definition", ""):
        definition = _get_field(root_entry, "definition", "")
        extra_prompt = f"⚠️ Reminder: The root '{root.upper()}' is already defined in the corpus as '{definition}'. Consider this as a potential anchor.\n"
    else:
        extra_prompt = ""

    residual_section = (
        f"Residual morphology diagnostics (segments vs. residue):\n{residual_prompt}\n"
        if residual_prompt
        else ""
    )
    residual_guidance_section = ""
    if residual_guidance:
        residual_guidance_section = (
            "Residual fragment dataset (treat as a second micro-prompt to decode leftover pieces):\n"
            + json.dumps(residual_guidance, ensure_ascii=False, indent=2)
            + "\n"
        )
    combined_residual_section = residual_section + residual_guidance_section

    # === AGENT ===
    lexicographer = QueryModelTool(
        system_prompt=f"""
You are a **disciplined and insightful computational linguist** specializing in the Enochian language—a constructed system with irregular morphology, cryptic derivations, and unknown origin.

⚠️ DO NOT reference natural language etymologies (e.g., English, Greek, Latin, Hebrew). No speculative outside sources.
All reasoning must rely exclusively on **internal evidence**—relationships and patterns among the Enochian words themselves.

Your tone must be confident, scholarly, and analytical.

Be thorough, avoid vague generalizations, and always back claims with observed data.""",
        name="Lexicographer",
        description="",
        use_remote=use_remote,
    )

    if query_db is not None and query_run_id is not None:
        lexicographer.attach_logging(query_db, query_run_id)

    no_outside_speculation = "Use only the items provided in this prompt. Do **not** assume any extra-textual theology, mythology, or etymology."
    about_metrics = "The metrics are as follows:\n- FastText Score—measures surface-level similarity based on character n-grams; ranges 0.0 to 1.0, with higher being more morphologically similar.\n- Semantic Similarity: Compares word definitions using sentence embeddings; ranges 0.0 to 1.0, with the higher the number the more conceptually aligned.\n- Tier: a very strong connection begins/ends with the root and has a high combined score and should be taken into special consideration; from there, possible connection > somewhat possible connection > weak or no connection.\n\nUse the above metrics to weigh how directly a word supports the root hypothesis. Strong surface matches without definition alignment may be coincidental; strong semantic links without morphology might indicate metaphor or drift. Prioritize overlap when possible."

    # === TASK ===
    default_evidence_entry = json.dumps(
        {
            "word": "<word>",
            "sense": "<definition>",
            "loc": "dict/corpus",
            "note": {
                "role": 'must be one of: "prefix", "suffix", "free", "infix" (choose exactly one)',
                "effect": f"concrete effect of {root.upper()} on <word>; preserve hardship, distress, judgment, affective force, or other valence if the host sense shows it",
                "sense_alignment": (
                    "cosine-ish semantic alignment between the sense of <word> and "
                    f"{root.upper()}'s proposed semantics"
                ),
                "confidence": "must be a float between 0.0 and 1.0 (e.g., 0.75, 0.92)",
                "note": f"break down how {root.upper()} contributes to the sense of <word>; do not reduce woe, suffering, judgment, or other concrete force to a bare state or condition",
            },
        },
        ensure_ascii=False,
    )
    evidence_entries = evidence_prompt_text or default_evidence_entry
    indented_evidence = textwrap.indent(evidence_entries, "    ")

    output_template = textwrap.dedent(
        f"""
        {{
          "ROOT": "{root.upper()}",
          "EVALUATION": "accepted or rejected (choose exactly one)",
          "REASON": "1-3 sentences explaining the reason for the evaluation selected",
          "DEFINITION": "1-3 sentences of core semantics; use affirmative dictionary-style phrasing, but preserve evidence-backed hardship, distress, judgment, or affective force; avoid vague abstractions by themselves",
          "EXAMPLE": ["give 1-3 short English examples that show the concrete force of the gloss, including hardship or judgment when the evidence supports it"],
          "DECODING_GUIDE": "concrete rules to resolve compound words, <=25 words; name the semantic force the root adds, not only an abstract category",
          "SEMANTIC_CORE": ["up to three concrete nouns or gerunds that capture the semantic force of the root {root.upper()}; pair abstractions like state/presence with the specific affect, judgment, hardship, or action when present"],
          "NEGATIVE_CONTRAST": ["max 4 phrases (e.g., 'non-temporal', 'non-agentive')"],
          "CONTRIBUTION": [{{"lemma": "concrete semantic contribution from {root.upper()}, including valence-bearing lemmas when supported", "weight": 0.0}}],
          "POS_BIAS": {{"nounness": 0.0, "modifier": 0.0, "verbness": 0.0}},
          "ATTACHMENT": {{
            "prefix": {{"prob": 0.0}},
            "suffix": {{"prob": 0.0}},
            "free": {{"prob": 0.0}},
            "productivity": 0.0,
            "exceptions": ["descriptions of exceptions found with one string per exception"]
          }},
          "RESIDUAL_IMPACT": {{
            "coverage_gain_mean": 0.0,
            "residual_drop_mean": 0.0,
            "n_examples": 0
          }},
          "EVIDENCE": [
{indented_evidence}
          ],
          "CONFIDENCE": {{
            "score": 0.0,
            "drivers": ["list of one to three short phrases that explain why you are confident in this analysis"],
            "risks": ["list of one to three short phrases that explain where your reservations are in this analysis"]
          }}
        }}
        """
    ).strip()

    special_notes = extra_prompt if extra_prompt else "none"
    task_description = textwrap.dedent(
        f"""
        Respond with one JSON object only—no prose, no Markdown, no comments.
        If uncertain or any constraint cannot be met, set "evaluation": "rejected".

        You are the Chief Enochian Lexicographer and GLOSSATOR. Use only internal Enochian evidence provided below. Apply strict-but-gracious micro-corpus standards.

        OPINIONATED GLOSS STYLE
        -----------------------
        - Write affirmative dictionary-style glosses, but preserve negative, painful, judgmental, affective, or hardship valence when the evidence carries it.
        - Do not launder evidence into generic abstractions. If a source sense is "woe", "suffering", "distress", "judgment", "curse", or another forceful condition, keep that force visible in DEFINITION, SEMANTIC_CORE, CONTRIBUTION, EXAMPLE, DECODING_GUIDE, and EVIDENCE.
        - Abstractions such as "state", "condition", "presence", "existence", or "manifestation" are allowed only when paired with the concrete force they carry, such as "manifested distress", "afflicted condition", or "judgment-laden proclamation".
        - For OHIO-style evidence, prefer concrete readings like distress, affliction, woe-manifestation, vocalized judgment, or suffered condition over bare phrases like "state of being".

        INPUT

        Root: {root.upper()}

        Special notes: {special_notes}

        Candidates (contain {root.upper()}): {candidate_list}

        Related definitions & citations: {root_def_summary}

        Stats summary: {stats_summary}

        {combined_residual_section}

        Metrics: {about_metrics}

        Limited context: {no_outside_speculation}

        VALIDATION RULES

        MUST ACCEPT IF ALL TRUE

        ≥70% of related words cohere semantically (abstract OK)

        ≥1 derivational pattern (prefix/suffix/infix)

        No incompatible meanings (e.g., "light" vs "dark")

        IMMEDIATE REJECTION IF ANY TRUE

        30% irreconcilable meaning scatter

        0 derivational patterns

        Abundant counter-evidence against proposed core meaning

        IGNORE PERMANENTLY

        Cross-root morphological consistency

        External cognates/etymologies

        Unusual infixation patterns

        OUTPUT (JSON ONLY; use double quotes; no trailing commas)

        If "evaluation":"rejected" → populate "reason" with the reason for the rejection. Keep every schema key and use typed empty values: strings "", arrays [] (including CONTRIBUTION), and zero-valued nested numeric objects.

        If "evaluation":"accepted" → populate "reason" with the reason for acceptance. Fill remaining fields per the schema

        Numeric scores are floats 0.00–1.00.

        The following JSON is a template for what keys there are and what the requirements are for each value. CONTRIBUTION is a bounded list whose lemma values are the only dynamic labels. All other keys remain the same. If the value is a number, it is an example; if the value is a string, it contains instructions; if the value is either an array or an object, the value must have that structure (and again, string values are instructions and numbers are examples).

        {output_template}

        CONSTRAINTS
        - Use only data in INPUT; no external etymologies or languages.
        - Do not cite or invent Enochian items beyond {candidate_list}.
        - Be concise; no hedging. If any required field cannot be confidently filled, set "evaluation":"rejected".
        """
    ).strip()

    example_output = textwrap.dedent(
        """
        {
          "ROOT": "MARINE",
          "EVALUATION": "accepted",
          "REASON": "The root 'MARINE' consistently appears in words describing sea-related concepts with clear semantic alignment.",
          "DEFINITION": "Relating to the sea or saltwater environments; specifically applicable to naval operations, marine biology, and coastal ecosystems.",
          "EXAMPLE": [
            "The submarine conducted deep-sea research.",
            "A seasoned mariner navigated the ship through the channel."
          ],
          "DECODING_GUIDE": "Prefix 'sub-' = underwater; suffix '-er' = agent. 'Marine' as base = sea-related. Compounds follow literal structural meaning.",
          "SEMANTIC_CORE": ["sea", "ocean", "navigation"],
          "NEGATIVE_CONTRAST": ["freshwater", "terrestrial", "inland", "non-aquatic"],
          "CONTRIBUTION": [
            {"lemma": "sea", "weight": 0.95},
            {"lemma": "ocean", "weight": 0.9},
            {"lemma": "saltwater", "weight": 0.85},
            {"lemma": "naval", "weight": 0.75}
          ],
          "POS_BIAS": {
            "nounness": 0.95,
            "modifier": 0.3,
            "verbness": 0.05
          },
          "ATTACHMENT": {
            "prefix": {
              "prob": 0.8
            },
            "suffix": {
              "prob": 0.85
            },
            "free": {
              "prob": 0.1
            },
            "productivity": 0.75,
            "exceptions": [
              "'Maritime' is a distinct adjective form not directly formed with 'marine' as a suffix/prefix"
            ]
          },
          "RESIDUAL_IMPACT": {
            "coverage_gain_mean": 0.8,
            "residual_drop_mean": 0.15,
            "n_examples": 5
          },
          "EVIDENCE": [
            {
              "word": "submarine",
              "sense": "An underwater vessel",
              "loc": "dict/corpus",
              "note": {
                "role": "prefix",
                "effect": "The prefix 'sub-' adds 'underwater' meaning to 'marine'",
                "sense_alignment": 0.85,
                "confidence": 0.9,
                "note": "'Marine' contributes the sea-related aspect; 'sub-' specifies location"
              }
            },
            {
              "word": "mariner",
              "sense": "A sailor or navigator",
              "loc": "dict/corpus",
              "note": {
                "role": "suffix",
                "effect": "The suffix '-er' denotes an agent acting within maritime environments",
                "sense_alignment": 0.9,
                "confidence": 0.95,
                "note": "'Marine' as base refers to sea contexts; '-er' creates an agent noun"
              }
            }
          ],
          "CONFIDENCE": {
            "score": 0.92,
            "drivers": [
              "strong etymological consistency",
              "clear semantic alignment in examples"
            ],
            "risks": [
              "overlap with 'maritime' requires manual disambiguation"
            ]
          }
        }
        """
    ).strip()

    do_it_all = Task(
        description=task_description,
        expected_output=example_output,
    )

    # === Direct Tool Access with Streaming ===
    GRAY = "\033[38;5;250m"
    RESET = "\033[0m"

    lexicographer_cb = (
        (lambda _role, content: stream_callback("Lexicographer", content))
        if stream_callback
        else None
    )

    # separator between words
    print(
        f"\n==={(len('Now examining the possible root word ') + len(f'<{root.upper()}>')) * '='}==="
    )
    print(f"===Now examining the possible root word '{root.upper()}'===")
    print(
        f"==={(len('Now examining the possible root word ') + len(f'<{root.upper()}>')) * '='}==="
    )

    print(f"{GRAY}Starting prompt for lexicographer:", end=" ")
    stream_text(do_it_all.description)
    print(f"\n{RESET}\n")

    raw_response = lexicographer._run_structured(
        prompt=do_it_all.description,
        response_model=RootGlossGeneration,
        validation_context={"expected_root": root.upper()},
        stream_callback=lexicographer_cb,
        print_chunks=True,
        role_name="👩‍🏫\tGlossator",
    )
    response = raw_response["response_text"]
    model = raw_response["gloss_model"]

    archivist = [
        "\n\n\n========================\n====== TRANSCRIPT ======\n========================\n\n"
    ]
    archivist.append("=== 📖 PROMPT FOR LEXICOGRAPHER ===\n")
    archivist.append(do_it_all.description)
    archivist.append("\n\n")
    archivist.append("=== 👩‍🏫 LEXICOGRAPHER ===\n")
    archivist.append(response)
    archivist_recording = "\n".join(archivist)

    return {
        "Glossator": response,
        "Glossator_Prompt": do_it_all.description,
        "Glossator_Model": model,
        "Archivist": archivist_recording,
        "raw_output": {
            "Glossator": response,
            "Glossator_Prompt": do_it_all.description,
            "Glossator_Model": model,
            "Archivist": archivist_recording,
        },
    }
