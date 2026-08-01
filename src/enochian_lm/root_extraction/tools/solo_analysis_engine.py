from __future__ import annotations

import json
import logging
import textwrap
from enochian_lm.common.sqlite_bootstrap import sqlite3

from crewai import Task

from enochian_lm.root_extraction.tools.query_model_tool import QueryModelTool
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

GLOSS_SPECIFICITY_POLICY = """
MAXIMUM EVIDENCE-SUPPORTED SPECIFICITY (NON-NEGOTIABLE)
------------------------------------------------------
- State the narrowest meaning licensed by the strongest coherent INPUT evidence. Specificity is not speculation: never add an unsupported detail, and never discard a supported one.
- Preserve the most specific head noun or predicate and every supported distinguishing feature, including subtype, physical form, geometry, material, function, action, manner, result, participants, polarity, intensity, agency, affectedness, and affect.
- Do not use a generic hypernym, bare abstraction, or existential/copular placeholder (for example: "thing", "entity", "object", "form", "shape", "state", "quality", "being", "existence", "exists", "is", "does", or "has") when INPUT identifies the kind of thing, shape, state, quality, action, or relation. Name that narrow kind directly.
- If the evidence is genuinely abstract, name the most specific evidenced relation, process, condition, or state; never retreat to an uninformative gloss such as "exists".
- Apply exactly the same specificity standard to positive, negative, neutral, mixed, harmful, beneficial, sacred, taboo, or otherwise connoted evidence. Never sanitize, euphemize, neutralize, intensify, or reverse the attested connotation.
- If INPUT supports multiple distinct narrow senses, state those supported senses explicitly rather than collapsing them into a vague umbrella term. Reject the gloss if the evidence cannot support a precise formulation.
- Specificity outranks brevity. Before returning, perform a specificity check on DEFINITION, SEMANTIC_CORE, CONTRIBUTION, EXAMPLE, DECODING_GUIDE, and every EVIDENCE effect: replace avoidable generic wording with the narrowest INPUT-supported wording and retain every supported distinction.
""".strip()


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
                            "effect": f"concrete effect of {root.upper()} on {word}; infer it only from this item's sense and other INPUT evidence, preserving all supported semantic distinctions",
                            "sense_alignment": (
                                "cosine-ish semantic alignment between the sense of "
                                f"{word} and {root.upper()}'s proposed semantics"
                            ),
                            "confidence": "must be a float between 0.0 and 1.0 (e.g., 0.75, 0.92)",
                            "note": (
                                f"break down how {root.upper()} contributes to the sense of {word} using only INPUT evidence; do not add a reading supplied by instructions or an unrelated precedent"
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

Be thorough, avoid vague generalizations, and always back claims with observed data.

{GLOSS_SPECIFICITY_POLICY}""",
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
                "effect": f"concrete effect of {root.upper()} on <word>; infer it only from this item's sense and other INPUT evidence, preserving all supported semantic distinctions",
                "sense_alignment": (
                    "cosine-ish semantic alignment between the sense of <word> and "
                    f"{root.upper()}'s proposed semantics"
                ),
                "confidence": "must be a float between 0.0 and 1.0 (e.g., 0.75, 0.92)",
                "note": f"break down how {root.upper()} contributes to the sense of <word> using only INPUT evidence; do not add a reading supplied by instructions or an unrelated precedent",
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
          "DEFINITION": "1-3 sentences giving the narrowest INPUT-supported dictionary gloss; retain the most specific head noun or predicate, every supported distinguishing feature, polarity, and intensity; specificity outranks brevity",
          "EXAMPLE": ["give 1-3 short English examples that instantiate the full specificity and connotation of the accepted gloss without adding semantic content absent from INPUT"],
          "DECODING_GUIDE": "concrete rules to resolve compound words, <=25 words; state the narrowest INPUT-supported root contribution without generalizing away a distinguishing feature",
          "SEMANTIC_CORE": ["up to three maximally specific INPUT-supported nouns or gerunds for {root.upper()}; do not use generic hypernyms or existential placeholders when INPUT supports a narrower term"],
          "NEGATIVE_CONTRAST": ["max 4 contrast phrases supported by INPUT"],
          "CONTRIBUTION": {{"narrowest INPUT-supported semantic contribution from {root.upper()}, retaining all supported distinctions and connotation": 0.0}},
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

        EVIDENCE-BOUND GLOSS STYLE
        --------------------------
        - Derive every semantic term from the supplied INPUT, then express it at maximum evidence-supported specificity. Instructions, schema labels, and formatting examples are not evidence and must not supply or privilege a possible reading.
        - Write affirmative dictionary-style glosses while retaining the evidence's concrete distinctions, including polarity, intensity, agency, affectedness, and affect when they are present.
        - Do not replace a specific attested sense with a broader abstraction unless the INPUT supports that abstraction and the attested distinctions remain explicit.
        - Apply this evidence-bound rule independently to DEFINITION, SEMANTIC_CORE, CONTRIBUTION, EXAMPLE, DECODING_GUIDE, and EVIDENCE. Do not import a named precedent or stock gloss from another analysis.

        {GLOSS_SPECIFICITY_POLICY}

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

        ≥70% of related words cohere semantically (an abstract reading is acceptable only when genuinely required by INPUT, and must still name the narrowest evidenced relation, process, condition, or state)

        ≥1 derivational pattern (prefix/suffix/infix)

        No incompatible meanings

        IMMEDIATE REJECTION IF ANY TRUE

        30% irreconcilable meaning scatter

        0 derivational patterns

        Abundant counter-evidence against proposed core meaning

        IGNORE PERMANENTLY

        Cross-root morphological consistency

        External cognates/etymologies

        Unusual infixation patterns

        OUTPUT (JSON ONLY; use double quotes; no trailing commas)

        If "evaluation":"rejected" → populate "reason" with the reason for the rejection. Keep every schema key and use typed empty values: strings "", arrays [], CONTRIBUTION {{}}, and zero-valued nested numeric objects.

        If "evaluation":"accepted" → populate "reason" with the reason for acceptance. Fill remaining fields per the schema

        Numeric scores are floats 0.00–1.00.

        The following JSON is a template for what keys there are and what the requirements are for each value. CONTRIBUTION is an object whose dynamic keys are INPUT-supported lemma labels and whose numeric values are weights. All other keys remain the same. If the value is a number, it is an example; if the value is a string, it contains instructions; if the value is either an array or an object, the value must have that structure (and again, string values are instructions and numbers are examples).

        {output_template}

        CONSTRAINTS
        - Use only data in INPUT; no external etymologies or languages.
        - Do not cite or invent Enochian items beyond {candidate_list}.
        - Be economical and do not hedge, but never shorten away evidence-supported specificity. If any required field cannot be confidently filled, set "evaluation":"rejected".
        """
    ).strip()

    expected_output = output_template

    do_it_all = Task(
        description=task_description,
        expected_output=expected_output,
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

    raw_response = lexicographer._run(
        prompt=do_it_all.description,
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
