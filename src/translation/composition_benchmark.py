"""Reproducible masked evaluation. Generate predictions before opening the answer key."""

from __future__ import annotations

import argparse
import atexit
from collections import Counter
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import re
import sys

from enochian_lm.common.config import get_config_paths

from . import blind_test, composition
from .word_witnesses import spelling_key
from .substitution_aliases import load_lookup_substitution_rules


def split(paths):
    """Stratify by length and observable structure only, without reading glosses."""
    rules = load_lookup_substitution_rules(paths["substitution_map"])
    hidden = composition.masked(composition.RESERVED, rules)
    vocab = sorted({w for _, line in composition.source_lines(paths) for w in line
                    if spelling_key(w) not in hidden})
    dev = ["NAZ", "MADRIAX", "NAZPSAD", "PIRIPSAX"]
    seen = composition.masked(dev, rules)
    pool = [w for w in vocab if len(w) >= 2 and spelling_key(w) not in seen
            and not w.startswith("NAZ") and not w.endswith("AX")]
    rng = random.Random(617)
    rng.shuffle(pool)
    forms = set(vocab)
    cases = []
    for short in (True, False):
        group = [w for w in pool if (len(w) <= 4) == short]
        def choose(label, count, criterion):
            for word in group:
                if spelling_key(word) in seen or not criterion(word):
                    continue
                cases.append(dict(target=word, length="short" if short else "long", stratum=label))
                seen.update(composition.aliases(word, rules))
                count -= 1
                if count == 0:
                    break
        choose("possible compound", 5,
               lambda w: any(w[:i] in forms and w[i:] in forms for i in range(1, len(w))))
        choose("family held out", 5,
               lambda w: len(w) >= 3 and any(x != w and x.startswith(w[:3]) for x in vocab))
        choose("near relative", 5,
               lambda w: any(x != w and len(x) >= len(w) and (x.startswith(w) or x.endswith(w))
                             for x in vocab))
        total = sum((case["length"] == "short") == short for case in cases)
        choose("random", 20-total, lambda w: True)
    if len(cases) != 40:
        raise ValueError("Insufficient distinct test words")
    prefixes = {c["target"][:3] for c in cases if c["stratum"] == "family held out"}
    excluded = sorted(set(dev) | {c["target"] for c in cases} |
                      {w for w in vocab if w[:3] in prefixes})
    return dict(dev=dev, cases=cases, excluded=excluded)


def write(path, value):
    with path.open("x", encoding="utf8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
        f.write("\n")


def run(directory, stage, sources, resume=False):
    from dotenv import find_dotenv, load_dotenv
    from enochian_lm.root_extraction.utils.local_env_refresher import (
        _extract_loaded_llm_ids, _fetch_json, _lm_studio_root_from_api_base,
    )

    load_dotenv(find_dotenv(".env_local"), override=True)
    root = _lm_studio_root_from_api_base(os.getenv("LOCAL_OPENAI_API_BASE", ""))
    if not root:
        raise ValueError("Configure LOCAL_OPENAI_API_BASE for LM Studio.")
    loaded = _extract_loaded_llm_ids(_fetch_json(root + "/api/v0/models", 3))
    if not loaded:
        raise ValueError("No local model loaded.")
    if os.getenv("LOCAL_MODEL_NAME") not in loaded:
        os.environ["LOCAL_MODEL_NAME"] = loaded[0]
    paths = get_config_paths()
    manifest = split(paths)
    excluded = manifest["excluded"]
    corpus = composition.evidence(paths, sources, excluded)
    weights, ranking = composition.train(corpus)
    manifest.update(stage=stage, sources=sources, model=os.environ["LOCAL_MODEL_NAME"],
                    ranking=ranking, reserved=sorted(composition.RESERVED),
                    inputs=sha256(json.dumps([corpus.lexicon, corpus.lines], sort_keys=True).encode()).hexdigest(),
                    code={p.name: sha256(p.read_bytes()).hexdigest() for p in
                          (Path(m.__file__) for m in (blind_test, composition, sys.modules[__name__]))})
    if not resume:
        directory.mkdir(parents=True, exist_ok=False)
    if resume:
        if manifest != json.loads((directory / "manifest.json").read_text()):
            raise ValueError("Model, inputs or code changed. Start in a new directory.")
    else:
        write(directory / "manifest.json", manifest)
    targets = manifest["dev"] if stage == "dev" else [c["target"] for c in manifest["cases"]]
    for word in targets:
        for method in ("spelling", "composition"):
            path = directory / f"{word}-{method}.json"
            if resume and path.exists():
                continue
            result = blind_test.run(word, [], sources, generate=True, calls=2, excluded=excluded,
                                    baseline=method == "spelling", prepared=(corpus, weights, ranking))
            if result["status"] == "generation failed":
                raise RuntimeError(f"{word} failed. Resume after checking the local provider.")
            write(path, result)
            (directory / f"{word}-{method}.md").write_text(blind_test.markdown(result))
            print(word, method, result["status"], flush=True)
            if result["usage"].get("stopped"):
                raise RuntimeError("Generation stopped. Review the saved attempt before resuming.")


def norm(text):
    return " ".join(re.findall("[a-z0-9]+", (text or "").lower()))


def review(directory):
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest["stage"] != "test":
        raise ValueError("Review requires a completed test run.")
    rows = []
    for case in manifest["cases"]:
        word = case["target"]
        for method in ("composition", "spelling"):
            data = json.loads((directory / f"{word}-{method}.json").read_text())
            answer = data.get("answer", {})
            rows.append(dict(**case, method=method, prediction=data["prediction"], status=data["status"],
                             alternatives=answer.get("alternatives", []), roles=answer.get("roles", []),
                             band=data.get("checks", {}).get("support_band"),
                             note=answer.get("note", ""), donors=data.get("donors", {})))
            if method == "spelling":
                donor = data["donors"].get("E1", {})
                rows.append(dict(**case, method="nearest", prediction=donor.get("gloss"),
                                 status="copy" if donor else "no examples", alternatives=[], roles=[]))
    # Only the review process sees references, after all methods have finished.
    words = {r["target"] for r in rows}
    references = {}
    for entry in json.loads(get_config_paths()["dictionary"].read_text()):
        if entry["word"] in words and entry.get("canon_word") and entry.get("definition"):
            references.setdefault(entry["word"], []).append(entry["definition"])
    random.Random(58).shuffle(rows)
    with (directory / "review.csv").open("x", newline="", encoding="utf8") as out:
        writer = csv.writer(out)
        writer.writerow(["id", "target", "references", "prediction", "alternatives", "score",
                         "best_of_three", "correct_roles", "judged_roles", "unsupported_claims"])
        for i, row in enumerate(rows):
            refs = references.get(row["target"], [])
            row.update(id=i, scorable=bool(refs), exact=norm(row["prediction"]) in {norm(r) for r in refs})
            writer.writerow([i, row["target"], " / ".join(refs), row["prediction"],
                             " / ".join(row["alternatives"]), "", "", "", "", ""])
    write(directory / "review-key.json", rows)
    print(json.dumps(summary(rows), indent=2))


def summary(rows):
    results = {}
    for method in ("nearest", "spelling", "composition"):
        for subset in ("all", "short", "long", "family held out", "possible compound"):
            cases = [r for r in rows if r["method"] == method and subset in ("all", r["length"], r["stratum"])]
            scored = [r for r in cases if r["scorable"]]
            stats = dict(n=len(cases), scorable=len(scored), exact=sum(r["exact"] for r in scored),
                         outcomes=dict(Counter(r["status"] for r in cases)))
            if scored and "score" in scored[0]:
                stats.update(mean=sum(r["score"] for r in scored) / len(scored),
                             core_recovered=sum(r["score"] >= 3 for r in scored),
                             top_three=sum(r["best_of_three"] >= 3 for r in scored),
                             unsupported=sum(r["unsupported_claims"] for r in scored),
                             roles_correct=sum(r["correct_roles"] for r in scored),
                             roles_judged=sum(r["judged_roles"] for r in scored))
            results[f"{method}/{subset}"] = stats
    if rows and any("score" in r for r in rows):
        for band in ("copied", "partial", "complete"):
            group = [r for r in rows if r.get("band") == band and r["scorable"]]
            results[f"reliability/{band}"] = dict(n=len(group),
                core_recovered=sum(r["score"] >= 3 for r in group))
    return results


def score(directory):
    rows = json.loads((directory / "review-key.json").read_text())
    with (directory / "review.csv").open(newline="", encoding="utf8") as f:
        reviewed = {int(r["id"]): r for r in csv.DictReader(f)}
    for row in rows:
        if not row["scorable"]:
            continue
        item = reviewed[row["id"]]
        if item["target"] != row["target"] or item["prediction"] != (row["prediction"] or ""):
            raise ValueError("Review rows do not match the frozen predictions.")
        for key in ("score", "best_of_three", "correct_roles", "judged_roles", "unsupported_claims"):
            if not item[key] and key in ("score", "best_of_three", "unsupported_claims"):
                raise ValueError(f"Review {row['id']} needs a value for {key}.")
            row[key] = int(item[key] or "0")
        if not 0 <= row["correct_roles"] <= row["judged_roles"] or row["unsupported_claims"] < 0:
            raise ValueError("Invalid role or unsupported claim counts.")
        if not 0 <= row["score"] <= row["best_of_three"] <= 4:
            raise ValueError("Scores must satisfy 0 <= score <= best_of_three <= 4.")
    results = summary(rows)
    if any("score" in r for r in rows):
        gates = {}
        for subset in ("all", "short", "long"):
            current = results[f"composition/{subset}"]
            gates[subset] = bool(current["scorable"]) and all(
                current["mean"] > results[f"{method}/{subset}"]["mean"]
                for method in ("nearest", "spelling"))
        gates["fewer_unsupported"] = (results["composition/all"]["unsupported"]
                                     < results["spelling/all"]["unsupported"])
        results["acceptance_checks"] = gates
    print(json.dumps(results, indent=2))


def main():
    events = sys.modules.get("crewai.events.event_bus")
    if events:
        atexit.unregister(events.crewai_event_bus.shutdown)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["dev", "test", "review", "score"])
    parser.add_argument("directory", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--analysis-source", choices=["solo", "debate", "both"], default="solo")
    args = parser.parse_args()
    if args.stage in ("dev", "test"):
        sources = ["solo", "debate"] if args.analysis_source == "both" else [args.analysis_source]
        run(args.directory, args.stage, sources, args.resume)
    else:
        (review if args.stage == "review" else score)(args.directory)


if __name__ == "__main__":
    main()
