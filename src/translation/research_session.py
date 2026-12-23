"""Bounded prose windows and opt-in, isolated research checkpoints."""

from __future__ import annotations

from collections import defaultdict
from contextlib import closing
from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sqlite3
import zlib

from .research_corpus import corpus, tokens


def windows(text):
    words = tokens(text)
    start = 0
    while start < len(words):
        stop = min(start + 32, len(words))
        if stop < len(words):
            # Keep a natural sentence intact even if its ending lies just beyond
            # the usual window. Unpunctuated passages stay bounded at 32 tokens.
            def gap(j):
                hi = words[j]["start"] if j < len(words) else len(text)
                return text[words[j-1]["end"]:hi]

            ends = [j for j in range(start+1, min(start+48, len(words))+1)
                    if re.search(r"[.!?]|\n\s*\n", gap(j))]
            sentence_end = next((j for j in reversed(ends) if start+16 <= j <= stop),
                                ends[-1] if ends else None)
            if sentence_end is not None:
                stop = sentence_end
            else:
                stop = next((j for j in range(stop, start+15, -1)
                             if re.search("[,;:]", gap(j))), stop)
        lo = words[start]["start"] if start else 0
        hi = words[stop]["start"] if stop < len(words) else len(text)
        yield start, stop, text[lo:hi], {
            "passage": True,
            "before": [w["surface"] for w in words[max(0, start - 4) : start]],
            "after": [w["surface"] for w in words[stop : stop + 4]],
            "offset": lo,
        }
        start = stop


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def translate_passage(
    service, text, *, leaf=None, block=None, session=None, resume=False, full=False, **options
):
    if session and not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", session):
        raise ValueError("Use letters, digits, underscores or hyphens for session names.")
    if resume and not session:
        raise ValueError("--resume requires --session.")
    if leaf:
        blocks = corpus().leaves.get(leaf)
        if not blocks:
            raise ValueError(f"Missing leaf {leaf}: {corpus().warnings}")
        if block is not None and not 1 <= block <= len(blocks):
            raise ValueError(f"Block must be between 1 and {len(blocks)}.")
        parts = [(f"{leaf}.{i}", b) for i, b in enumerate(blocks, 1) if block is None or block == i]
    else:
        parts = [(digest(text)[:10], text)]
    tasks = [
        (f"{ref}:{start+1}-{end}", start, end, target, context)
        for ref, passage in parts
        for start, end, target, context in windows(passage)
    ]
    if not tasks:
        raise ValueError("No translatable prose found.")
    previous_ref = {task[0]: tasks[i-1][0] for i, task in enumerate(tasks) if i}
    path = ":memory:"
    if session:
        root = Path("runs") / "agentic"
        root.mkdir(parents=True, exist_ok=True)
        path = root / f"{session}.sqlite3"
    with closing(sqlite3.connect(path)) as db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS checkpoints (job TEXT, ref TEXT, data BLOB, PRIMARY KEY(job,ref))"
        )
        db.execute(
            "CREATE TABLE IF NOT EXISTS observations (scope TEXT, ref TEXT, word TEXT, data TEXT)"
        )
        backend = "REMOTE" if getattr(service.word_service, "llm_use_remote", False) else "LOCAL"
        scope = digest([4, options, backend, os.environ.get(backend + "_MODEL_NAME")])
        job = digest([scope, tasks, full])
        history = defaultdict(list)
        for word, data in db.execute(
            "SELECT word,data FROM observations WHERE scope=? ORDER BY rowid", (scope,)
        ):
            history[word].append(json.loads(data))
        out = {}
        remaining = options.get("max_llm_calls")
        spent = 0
        constraints = options.get("required_segments", [])
        def run(task, later):
            nonlocal spent
            ref, start, end, target, context = task
            if resume:
                row = db.execute(
                    "SELECT data FROM checkpoints WHERE job=? AND ref=?", (job, ref)
                ).fetchone()
                if row:
                    out[ref] = json.loads(zlib.decompress(row[0]))
                    out[ref]["usage"].update(calls=0, resumed=True)
                    return
            words = {t["token"] for t in tokens(target)}
            priors = {}
            for word in words:
                other = [o for o in history[word] if o["ref"] != ref and o["status"] != "rejected"]
                if other:
                    best = max(other, key=lambda o: o["status"] in ("supported", "corroborated"))
                    priors[word] = {**best, "alternatives": sorted({o["meaning"] for o in other})[:5]}
            prior_window = out.get(previous_ref.get(ref))
            if prior_window:
                context = dict(context, previous_english=prior_window["final_recommendation"]["translation"][-450:])
            opts = dict(
                options,
                priors=priors,
                context=context,
                required_segments=[
                    replace(c, token_index=c.token_index - start)
                    for c in constraints
                    if start <= c.token_index < end
                ],
            )
            if len(tasks) > 1 and opts.get("kind", "auto") == "auto":
                opts["kind"] = "phrase"
            if remaining is not None:
                # Spend scarce calls on first drafts before optional revisions.
                available = max(0, remaining - spent)
                opts["max_llm_calls"] = max(1, available - later) if available else 0
            result = service.build_dossier(target, **opts)
            spent += result["usage"]["calls"]
            result["location"] = ref
            result["revisions"] = []
            for a in result["alignments"]:
                word = a["token"]
                if not a["meaning"] or a["status"] == "attested":
                    continue
                # Dependencies strictly shorten the word, excluding self support and cycles.
                dependencies = [m for m in a["morphs"] if m in word and len(m) < len(word)]
                previous = [
                    o
                    for o in history[word]
                    if o["meaning"] != a["meaning"] and o["status"] != "rejected"
                ]
                if previous:
                    result["revisions"].append(
                        dict(
                            word=word,
                            alternatives=sorted({o["meaning"] for o in previous}),
                            proposed=a["meaning"],
                        )
                    )
                obs = dict(
                    ref=ref,
                    meaning=a["meaning"],
                    status=a["status"],
                    role=a["role"],
                    evidence=a["evidence"],
                    dependencies=dependencies,
                )
                if obs not in history[word]:
                    history[word].append(obs)
                    db.execute(
                        "INSERT INTO observations VALUES (?,?,?,?)", (scope, ref, word, json.dumps(obs))
                    )
            for theory in result["theories"]:
                if theory["status"] == "rejected":
                    word = result["alignments"][theory["index"]]["token"]
                    obs = dict(ref=ref, **theory)
                    if obs not in history[word]:
                        history[word].append(obs)
                        db.execute(
                            "INSERT INTO observations VALUES (?,?,?,?)",
                            (scope, ref, word, json.dumps(obs)),
                        )
            if not full:
                result = service.compact_dossier(result)
            out[ref] = result
            if session:
                data = zlib.compress(json.dumps(result).encode())
                db.execute("INSERT OR REPLACE INTO checkpoints VALUES (?,?,?)", (job, ref, data))
            db.commit()

        for i, task in enumerate(tasks):
            run(task, len(tasks)-i-1)
        results = [out[task[0]] for task in tasks]
        for (_, start, end, target, _), result in zip(tasks, results):
            expected = [t["surface"] for t in tokens(target)]
            actual = [a["surface"] for a in result["alignments"]]
            if expected != actual or len(actual) != end - start:
                raise ValueError(f"Source coverage mismatch in {result['location']}.")
        if sum(w["coverage"]["tokens"] for w in results) != sum(len(tokens(t)) for _, t in parts):
            raise ValueError("Incomplete passage coverage.")
        if len(results) == 1:
            return results[0]
        readings = {}
        for key in results[0]["readings"]:
            fragments = []
            for (_, start, _, _, _), window in zip(tasks, results):
                if fragments:
                    fragments.append(" " if start else "\n\n")
                fragments.append(window["readings"][key])
            readings[key] = "".join(fragments)
        return dict(
            request=dict(kind="phrase", text="\n\n".join(t for _, t in parts),
                         analysis_source=options.get("analysis_source", "both")),
            windows=results,
            readings=readings,
            usage={"calls": spent, "windows": len(results),
                   "failed_windows": [w["location"] for w in results if w["usage"].get("stopped")]},
            warnings=[f"{w['location']} · {message}" for w in results for message in w.get("warnings", [])],
            coverage={k: sum(w["coverage"][k] for w in results) for k in results[0]["coverage"]},
            final_recommendation={"translation": readings.get("interpretive") or readings["grounded"]},
        )
