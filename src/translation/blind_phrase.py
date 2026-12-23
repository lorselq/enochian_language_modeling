"""Reconstruct pasted passages from one jointly held-out, masked lexicon."""

from collections import defaultdict
import json

from . import blind_test, composition, phrase_reading
from .llm_synthesis import DEFAULT_LLM_CONTEXT
from .research_corpus import tokens
from .research_session import windows

SYSTEM = phrase_reading.SYSTEM + """
W numbers are anonymous word identifiers. Never print them. All meanings are
tentative. Use recurring words consistently. Partial roles describe possible
components of unresolved words. Do not treat them as whole-word translations.
Keep the interpretation close to the supplied evidence and preserve each clause."""


def run(text, constraints, sources, *, generate=False, remote=False, dictionary=False,
        depth="standard", max_calls=None, historical=DEFAULT_LLM_CONTEXT, reading="both", model=None):
    original = tokens(text)
    if not original:
        raise ValueError("Blind reconstruction needs at least one word.")
    words = [row["token"] for row in original]
    # Fit once, before splitting into windows. No word in a later window can
    # supply its own answer as a donor, a neighbor gloss or a training label.
    corpus = composition.evidence(blind_test.get_config_paths(), sources, set(words), dictionary=dictionary)
    prepared = (corpus, *composition.train(corpus))
    fixed = defaultdict(list)
    for c in constraints:
        fixed[c.token_index].append(c.word_local())
    targets = [(word, tuple(sorted(fixed[i]))) for i, word in enumerate(words)]
    keys = {key: f"W{i}" for i, key in enumerate(dict.fromkeys(targets), 1)}
    labels = [keys[key] for key in targets]
    tasks = list(windows(text))
    generate = generate and max_calls != 0 and reading != "grounded"
    rounds = 1 if depth == "quick" else 2
    spent = 0
    warnings = []
    reports = {}

    def allowance(later):
        if not generate:
            return 0
        if max_calls is None:
            return rounds
        remaining = max_calls - spent
        return min(rounds, max(1, remaining - later)) if remaining > 0 else 0

    # An explicit budget is global. Prioritize first drafts over second passes.
    for i, ((word, parts), label) in enumerate(keys.items(), 1):
        if max_calls is not None and spent >= max(1, max_calls - len(tasks)):
            calls = 0
        else:
            calls = allowance(len(keys) - i + len(tasks))
        report = blind_test.run(word, parts, sources, generate=generate, remote=remote,
                                calls=calls, dictionary=dictionary, surrounding=words,
                                prepared=prepared, model=model)
        spent += report["usage"]["calls"]
        reports[label] = report
        if generate and report["status"] == "preview":
            report["status"] = "budget exhausted"
        if report["status"] in ("generation failed", "invalid response"):
            warnings.append(f"{label} word reconstruction failed ({report['status']}).")
    word_calls = spent
    if any(r["status"] == "budget exhausted" for r in reports.values()):
        warnings.append("The call limit left some word analyses without a prediction attempt.")

    rendered = []
    fragments = []
    previous = ""
    if historical == DEFAULT_LLM_CONTEXT:
        historical = "Clear Early Modern English prose."
    for start, stop, passage, context in tasks:
        rows = []
        for offset, token in enumerate(tokens(passage), start):
            label = labels[offset]
            report = reports[label]
            answer = report.get("answer", {})
            components = report["analysis"]["components"]
            roles = answer.get("roles", [])
            morphs = [token["token"][slice(*components[p]["span"])] for p, _, _ in roles]
            meaning = report["prediction"]
            rows.append(dict(**token, index=offset, mask=label, meaning=meaning, grounded=None,
                             morphs=morphs or [token["token"]], evidence=[label],
                             clues=[g for _, g, refs in roles if g and refs and not meaning],
                             status="conjectured" if meaning else "unknown"))
        if [row["token"] for row in rows] != words[start:stop]:
            raise ValueError("Masked passage alignment lost a source position.")
        usage = dict(calls=0)
        notes, attempts = [], []

        def render(prompt):
            attempt = dict(prompt=prompt)
            attempts.append(attempt)
            raw = model(prompt) if model else blind_test.ask(prompt, remote, usage, system=SYSTEM, phrase=True)
            attempt["response"] = raw
            return raw

        calls = allowance(len(tasks) - len(rendered) - 1)
        if not any(row["meaning"] or row["clues"] for row in rows):
            calls = 0
            if generate:
                notes.append("No word predictions or partial roles available for prose.")
        # Only pass masked context and completely rendered English. A fallback
        # includes original spellings and must never feed the next model call.
        masked_context = dict(before=labels[max(0, start - 4):start], after=labels[stop:stop + 4],
                              previous_english=previous)
        fragment = phrase_reading.translate(
            passage, rows, masked_context, historical, render if calls else None,
            usage, notes, calls=calls, masked=True,
        )
        spent += usage["calls"]
        previous = fragment[-450:] if usage["render"] == "model" else ""
        fragments.append(fragment)
        rendered.append(dict(location=f"Words {start + 1}–{stop}", alignments=rows,
                             evidence_index={}, usage=usage, warnings=notes, attempts=attempts,
                             translation=fragment))
    proposed = sum(bool(reports[k]["prediction"]) for k in labels)
    readings = {}
    if reading != "interpretive":
        readings["grounded"] = text
    if reading != "grounded":
        readings["interpretive"] = " ".join(fragments)
    status = "preview" if not generate else "conjecture" if proposed else "unresolved"
    if generate and not proposed and warnings and not any(w["usage"]["calls"] for w in rendered):
        status = "generation failed"
    return dict(
        request=dict(text=text, kind="phrase", evaluation_mode="blind_phrase", sources=sources,
                     dictionary_enabled=dictionary, whole_word_enabled=False, reading=reading,
                     required_segments=[c.as_dict() for c in constraints]),
        status=status, readings=readings, windows=rendered, compositions=reports, warnings=warnings,
        rendering_system=SYSTEM, coverage=dict(tokens=len(words), grounded=0, proposed=proposed,
                                              unresolved=len(words)-proposed, distinct_words=len(set(words))),
        usage=dict(calls=spent, word_calls=word_calls, prose_calls=spent-word_calls, windows=len(tasks)),
        final_recommendation=dict(translation=readings.get("interpretive", text)),
    )


def markdown(report, full=False):
    lines = [phrase_reading.markdown(report), "## Masked word analyses", ""]
    for key, result in report["compositions"].items():
        lines.append(f"- {key} · **{result['target']}** — {result['prediction'] or result['status']}")
    if full:
        for key, result in report["compositions"].items():
            lines.extend(["", f"## {key}", "", blind_test.markdown(result, full=True)])
        lines.extend(["", "## Masked sentence requests", "", "Variables beginning with W identify words.", "",
                      "~~~json", json.dumps(dict(system=SYSTEM, windows=[w["attempts"] for w in report["windows"]]),
                                           ensure_ascii=False, indent=2), "~~~"])
    return "\n".join(lines) + "\n"
