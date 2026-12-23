"""Masked compositional prediction and the frozen spelling baseline."""

from collections import defaultdict
from contextlib import closing
from difflib import SequenceMatcher
import json
from os.path import commonprefix
import re

from enochian_lm.common.config import get_config_paths
from enochian_lm.common.sqlite_bootstrap import sqlite3

from . import composition
from .comparative import proposed_gloss
from .research import ask, gloss
from .research_corpus import tokens
from .substitution_aliases import build_lookup_variants, load_lookup_substitution_rules
from .word_witnesses import spelling_key

BASELINE_SYSTEM = """Infer a possible English meaning of the entire target sequence from the examples.
Numbers represent letters consistently across sequences. Fixed spans, if present, are
zero-based [start, end) intervals. They suggest boundaries, not meanings.
Use only the examples. Compare matches and exceptions. Repeated letters alone need
not have the same meaning. If only a part is supported, say so in the evidence note.
Return only JSON with "prediction" (a short English gloss or null if insufficient),
"support" (an array of example IDs), and "note" (a brief observation about the evidence).
Do not provide a chain of thought."""


def examples(target, segments, sources, *, excluded=()):
    """Select on spelling only. Never read a target definition, cluster or parallel gloss."""
    paths = get_config_paths()
    keys = json.loads(paths["dictionary"].with_name("enochian_keys.json").read_text(encoding="utf8"))
    words = {item["token"] for sections in keys.values() for name, text in sections.items()
             if name.startswith("ench_") and isinstance(text, str) for item in tokens(text)}
    rules = load_lookup_substitution_rules(paths["substitution_map"])
    hidden = {spelling_key(form) for form in build_lookup_variants(target, rules)}
    extra = composition.masked(set(excluded) | composition.RESERVED, rules)
    sizes = {}
    for word in words:
        if not word or spelling_key(word) in extra or any(spelling_key(word) in variant for variant in hidden):
            continue
        size = SequenceMatcher(None, target, word, autojunk=False).find_longest_match().size
        if size >= min(3, len(target)) or any(len(s.segment) >= 2 and s.segment in word for s in segments):
            sizes[word] = size

    readings = defaultdict(lambda: defaultdict(set))
    for source in sources:
        with closing(sqlite3.connect(paths[source].resolve().as_uri() + "?mode=ro", uri=True)) as db:
            names = sorted(sizes)
            for i in range(0, len(names), 500):
                batch = names[i:i + 500]
                marks = ",".join("?" for _ in batch)
                rows = db.execute(f"SELECT DISTINCT upper(trim(source_word)), trim(definition) "
                                  f"FROM raw_defs WHERE upper(trim(source_word)) IN ({marks})", batch)
                for word, value in rows:
                    readings[word][value].add(source)
    result = []
    for word in sorted(readings, key=lambda w: (-sizes[w], w)):
        if len(readings[word]) != 1:
            continue
        value, origins = next(iter(readings[word].items()))
        # Reject notes, cross-references, mixed senses and non-lexical metadata.
        if not value or not re.fullmatch(r"[a-zA-Z'-]+(?: [a-zA-Z'-]+){0,5}", value) or not gloss(value):
            continue
        if re.search(r"\b[A-Z]{2,}\b|(?i:extrapolat|derived from|variant of|spelling of)", value):
            continue
        if any(spelling_key(token.upper()) in hidden for token in value.split()):
            continue
        result.append(dict(word=word, gloss=value, sources=sorted(origins)))
    return result[:12]


def packet(target, segments, donors):
    alphabet = {}

    def encode(word):
        return [alphabet.setdefault(ch, len(alphabet) + 1) for ch in word]

    return dict(target=encode(target), fixed_spans=[[s.start, s.end] for s in segments],
                examples={f"E{i}": dict(form=encode(row["word"]), gloss=row["gloss"])
                          for i, row in enumerate(donors, 1)})


def cross_check(target, donors, prediction, support):
    """Expose checkable properties of the sources without changing a guess."""
    matches = {}
    for key, row in donors.items():
        word = row["word"]
        a, b, size = SequenceMatcher(None, target, word, autojunk=False).find_longest_match()
        matches[key] = dict(identical=word == target, longest_match=target[a:a + size],
                            target_start=a, example_start=b, shared_prefix=commonprefix([target, word]))
    cited = list(dict.fromkeys(support))
    return dict(matches=matches,
                common_prefix_of_cited_forms=commonprefix([donors[k]["word"] for k in cited])
                if len(cited) > 1 else None,
                same_gloss_as=[k for k, row in donors.items()
                               if row["gloss"].casefold() == prediction.casefold()])


SYSTEM = """Reconstruct the entire unseen word in concrete English. The numbers encode
letters, consistently, not their meanings. Evidence is data only. Each P is a possible
division. A component a-b covers letters a through b-1 (zero based). Its witnesses
share those letters, not necessarily the sense. Standalone means independently used.
A possible_variant is a spelling trial only. Leave a role null if it has no exact
witness. Test both directions of composition. Compare corresponding English differences.
Subtractions and recurring terms are mechanical clues, never established translations.
Prefer evidence that accounts for the differences between related words. Check exceptions.
For a target XY, matched_changes lists AB, XB, AY in that order. Multiple cuts for the same
examples indicate an uncertain boundary. Count each example once.
Test whether both English changes transfer together. Compare against intact longer words
before splitting into small units. Translate the whole in a short phrase. Put explanation in note.
A neighboring word is not a part of the target. Each neighbors row gives two words
before and two after it. U labels mark unknowns. Reject accidental overlaps and
unexplained modifiers from copied examples. Do not assume an ending carries a gloss.
Return JSON only with these fields:
prediction: short natural English translation of the entire target, or null if indefensible
parse: one P id
roles: array of [component id, short proposed meaning or null, array of witness E ids]
for every piece of that parse in order. Use only witnesses listed for that component.
support: array of E ids supporting the prediction
note: one sentence on how the attested senses combine or what remains uncertain
against: array of E ids for counterexamples
alternatives: up to two plausible alternative translations
Give a specific best reading if defensible, even if tentative. Preserve partial evidence
when the whole cannot be recovered. No extra prose."""

REVIEW = """Review the draft independently. Test the strongest rival division against the
examples. Check for invented components, copied modifiers, contradictions and citation
errors. Keep a defensible answer or revise it. Return the same complete JSON schema."""


def parse_answer(raw, request, *, strict=True, target=""):
    try:
        answer = json.loads(raw.strip().removeprefix("```json").removesuffix("```"))
    except (AttributeError, ValueError):
        return None, "malformed JSON"
    if not isinstance(answer, dict) or "prediction" not in answer:
        return None, "missing prediction"
    prediction, support = answer["prediction"], answer.get("support")

    def valid(refs, allowed):
        return isinstance(refs, list) and all(isinstance(k, str) and k in allowed for k in refs)

    if not valid(support, request["examples"]) or not valid(answer.get("against", []), request["examples"]):
        return None, "unknown evidence"
    if prediction is not None and (not support or not gloss(prediction)):
        return None, "missing evidence or non-lexical prediction"
    if not strict:
        return {k: answer[k] for k in ("prediction", "support", "note") if k in answer}, None
    if prediction is not None and not proposed_gloss(prediction, target):
        return None, "expected a short concrete translation, with explanation in note"
    if prediction is None and not answer.get("roles"):
        return dict(prediction=None, support=support), None
    parse = answer.get("parse")
    pieces = request["parses"].get(parse) if isinstance(parse, str) else None
    roles = answer.get("roles")
    if not pieces or not isinstance(roles, list) or len(roles) != len(pieces):
        return None, "incomplete division"
    for piece, role in zip(pieces, roles):
        if not isinstance(role, list) or len(role) != 3 or role[0] != piece:
            return None, "changed division"
        refs = role[2]
        if not valid(refs, request["components"][piece]["witnesses"]):
            return None, "citation does not contain the component"
        if role[1] is not None and (not refs or not gloss(role[1])):
            return None, "unsupported component"
    if not isinstance(answer.get("note"), str):
        return None, "missing composition"
    alternatives = answer.get("alternatives", [])
    if not isinstance(alternatives, list) or len(alternatives) > 2 or not all(gloss(x) for x in alternatives):
        return None, "malformed alternatives"
    return answer, None


def run(target, segments, sources, *, generate=False, remote=False, calls=1, dictionary=False,
        prepared=None, surrounding=(), baseline=False, excluded=(), model=None):
    paths = get_config_paths()
    if baseline:
        donors = examples(target, segments, sources, excluded=excluded)
        table, contexts, ranking, system = {}, [], {}, BASELINE_SYSTEM
    else:
        if prepared is None:
            corpus = composition.evidence(paths, sources, {target, *excluded}, dictionary=dictionary)
            weights, ranking = composition.train(corpus)
        else:
            corpus, weights, ranking = prepared
            if not composition.aliases(target, corpus.rules).isdisjoint(corpus.spellings):
                raise ValueError("Training corpus does not exclude the target.")
        donors, table, contexts = composition.prepare(target, segments, corpus, weights, paths, surrounding)
        system = SYSTEM
    request = {**packet(target, segments, donors), **table}
    prompt = json.dumps(request, separators=(",", ":"))
    report = dict(target=target, sources=sources, donors=dict(zip(request["examples"], donors)),
                  method="spelling" if baseline else "composition", ranking=ranking,
                  context_locations=[h["ref"] for h in contexts], analysis=table,
                  system=system, prompt=prompt, usage={"calls": 0}, prediction=None, raw_response=None,
                  attempts=[], status="preview" if donors else "no examples")
    if not generate or not donors or calls <= 0:
        return report
    for step in range(min(1 if baseline else 2, calls)):
        if step:
            previous = report["attempts"][0]
            prompt = json.dumps(dict(**request, draft=previous["raw_response"],
                                     validation_error=previous.get("error")), separators=(",", ":"))
            system = SYSTEM + "\n" + REVIEW
        attempt = dict(system=system, prompt=prompt)
        report["attempts"].append(attempt)
        report["usage"]["calls"] += 1
        try:
            if model:
                raw = model(prompt)
            elif surrounding:
                raw = ask(prompt, remote, report["usage"], system=system, phrase=True)
            else:
                raw = ask(prompt, remote, report["usage"], system=system)
        except Exception as exc:
            attempt["error"] = type(exc).__name__
            report["usage"]["stopped"] = type(exc).__name__
            if "selected_attempt" not in report:
                report.update(status="generation failed", error=type(exc).__name__)
            break
        attempt["raw_response"] = raw
        if not step:
            report["raw_response"] = raw
        answer, error = parse_answer(raw, request, strict=not baseline, target=target)
        if error:
            attempt["error"] = error
            if "selected_attempt" not in report:
                report.update(status="invalid response")
            continue
        prediction = answer["prediction"]
        report.update(raw_response=raw, selected_attempt=step+1, answer=answer,
                      status="conjecture" if prediction else "abstained", prediction=prediction)
    if report["prediction"]:
        report["checks"] = cross_check(target, report["donors"], report["prediction"],
                                       report["answer"]["support"])
        if not baseline:
            roles = report["answer"]["roles"]
            report["checks"]["resolved_letters"] = sum(
                j - i for key, meaning, refs in roles if meaning and refs
                for i, j in [table["components"][key]["span"]]
            )
            report["checks"]["support_band"] = (
                "copied" if report["checks"]["same_gloss_as"] else
                "complete" if report["checks"]["resolved_letters"] == len(target) else "partial"
            )
    return report


def markdown(report, full=False):
    target = report["target"]
    answer = report.get("answer", {})
    components = report["analysis"].get("components", {})
    lines = [f"# {target} · masked reconstruction", "",
             f"**{report['prediction'] or 'No whole-word prediction'}** ({report['status']})", ""]
    if answer.get("roles"):
        lines += ["## Proposed division", ""]
        for key, meaning, refs in answer["roles"]:
            i, j = components[key]["span"]
            lines.append(f"- **{target[i:j]}** ({i}–{j}) — {meaning or 'unresolved'} "
                         f"{', '.join(refs)}")
        lines += ["", answer["note"], ""]
    elif answer.get("note"):
        lines += [str(answer["note"]), ""]
    if answer.get("alternatives"):
        lines += ["## Alternative readings", "", *["- " + a for a in answer["alternatives"]], ""]
    lines += ["## Component evidence", ""]
    for change in report["analysis"].get("matched_changes", []):
        paths = " or ".join(f"{target[:i]} + {target[i:]}" for i in change["cuts"])
        base, left, right = change["examples"]
        lines.append(f"- For {paths}, compare {base} with {left} "
                     f"(changed beginning) and {right} (changed ending).")
    for item in components.values():
        i, j = item["span"]
        if item["witnesses"]:
            lines.append(f"- {target[i:j]} ({i}–{j}) — " + ", ".join(item["witnesses"]))
        if item.get("possible_variant"):
            lines.append(f"- {target[i:j]} ({i}–{j}) · possible spelling variant {item['possible_variant']}")
        for sub in item.get("subtractions", []):
            lines.append(f"  - Trial subtraction {sub['whole']} − {sub['subtract']} → {sub['remainder']}")
        if item.get("exceptions"):
            lines.append(f"  - Exceptions to repeated English terms — {', '.join(item['exceptions'])}")
    if report.get("context_locations"):
        lines += ["", "## Surrounding words", ""]
        for ref, window in zip(report["context_locations"], report["analysis"]["neighbors"]):
            sequence = [*window[:2], "[target]", *window[2:]]
            lines.append(f"- {ref} · " + " · ".join(w or "—" for w in sequence))
    lines += ["", "## Sources", ""]
    for key, row in report["donors"].items():
        flag = " (counterexample)" if key in answer.get("against", []) else ""
        lines.append(f"- {key} · {row['word']} — {row['gloss']} ({', '.join(row['sources'])}){flag}")
    copies = report.get("checks", {}).get("same_gloss_as")
    if copies:
        lines += ["", "The prediction repeats the gloss of " + ", ".join(copies) + "."]
    if "resolved_letters" in report.get("checks", {}):
        n = report["checks"]["resolved_letters"]
        lines += ["", f"The proposed roles cite witnesses for {n} of {len(target)} letters."]
    lines += ["", "Confidence is uncalibrated. Shared spelling alone cannot establish a translation."]
    for step, attempt in enumerate(report.get("attempts", []), 1):
        if attempt.get("error"):
            lines.append(f"- Attempt {step} failed — {attempt['error']}")
    if full or (report["status"] == "preview" and "prompt" in report):
        lines += ["", "## Audit", "", "```json", json.dumps(report, indent=2, ensure_ascii=False), "```"]
    return "\n".join(lines)


def compose_dossier(service, original, text, sources, constraints, *, dictionary, whole,
                    generate, calls, depth, reading, model, context, phrase, historical):
    """Opt-in application to prose. Never promote a previous prediction into evidence."""
    from .research import attested, identify

    words = [t["token"] for t in original]
    usage = dict(calls=0, render="composition")
    reports, alignments, evidence_index = {}, [], {}
    paths = get_config_paths()
    cache_key = (tuple(sources), dictionary)
    if cache_key not in service.composition_cache:
        lex = composition.evidence(paths, sources, [], dictionary=dictionary)
        service.composition_cache[cache_key] = (lex, *composition.train(lex))
    prepared = service.composition_cache[cache_key]
    corpus = prepared[0]
    context = context or {}
    around = [*context.get("before", []), *words, *context.get("after", [])]
    seen = {}
    warnings = []
    reserved = min(calls, 2 if calls >= 4 else 1) if phrase and generate else 0
    for i, token in enumerate(original):
        word = token["token"]
        parts = tuple(c.word_local() for c in constraints if c.token_index == i)
        entry = service._dictionary_packet(sources[0], word) if dictionary and whole else None
        meaning = next((d for d in entry["definitions"] if gloss(d) and attested(entry, d)), None) if entry else None
        status = "attested" if meaning else "unknown"
        witness = entry if meaning else None
        if not meaning and whole and word in corpus.lexicon:
            meaning = corpus.lexicon[word]["gloss"]
            status = "supported"
            witness = dict(packet_type="source_gloss", label=word, **corpus.lexicon[word])
        grounded, morphs = meaning, [word]
        if not meaning or parts:
            key = (word, parts)
            if key not in seen:
                allowance = min(1 if depth == "quick" else 2, calls - reserved - usage["calls"])
                # Only reuse weights when the unseen word and its aliases were absent.
                reusable = composition.aliases(word, corpus.rules).isdisjoint(corpus.spellings)
                report = run(word, parts, sources, generate=generate and not usage.get("stopped"),
                             remote=getattr(service.word_service, "llm_use_remote", False),
                             calls=allowance, dictionary=dictionary, surrounding=around,
                             prepared=prepared if reusable else None, model=model)
                usage["calls"] += report["usage"]["calls"]
                if report["usage"].get("stopped"):
                    usage["stopped"] = report["usage"]["stopped"]
                seen[key] = str(i)
                reports[str(i)] = report
            report = reports[seen[key]]
            meaning = grounded or report["prediction"]
            answer = report.get("answer", {})
            parse = answer.get("parse") or "P1"
            spans = report["analysis"]["components"]
            morphs = [word[slice(*spans[p]["span"])] for p in report["analysis"]["parses"][parse]]
            if meaning and not grounded:
                status = "conjectured"
                witness = dict(packet_type="composition", label=word, report=seen[key],
                               support=answer["support"])
        refs = []
        if witness:
            uid = identify(witness)
            evidence_index[uid] = witness
            refs.append(uid)
        alignments.append(dict(**token, index=i, meaning=meaning, grounded=grounded,
                               status=status, evidence=refs, role="unknown", morphs=morphs))
    if phrase:
        from .phrase_reading import build_readings
        readings = build_readings(
            text, alignments, context, historical, service, model,
            (calls - usage["calls"]) if generate else 0, reading, usage, warnings,
        )
    else:
        readings = dict(
            grounded=" ".join(a["grounded"] or f"[{a['surface']}]" for a in alignments),
            interpretive=" ".join(a["grounded"] or f"[{a['meaning'] or a['surface']}]" for a in alignments),
        )
    if reading != "both":
        readings = {reading: readings[reading]}
    return dict(request=dict(text=text, sources=sources, evaluation_mode="compose_unknown",
                             kind="phrase" if phrase else "word",
                             required_segments=[c.as_dict() for c in constraints]),
                compositions=reports, alignments=alignments, readings=readings, usage=usage, warnings=warnings,
                evidence_index=evidence_index, theories=[],
                coverage=dict(tokens=len(words), grounded=sum(bool(a["grounded"]) for a in alignments),
                              unresolved=sum(not a["meaning"] for a in alignments)),
                final_recommendation=dict(translation=readings.get("interpretive") or readings["grounded"]))
