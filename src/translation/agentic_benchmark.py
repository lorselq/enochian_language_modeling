"""Generate reproducible translation cases and evaluate offline recovery proxies.

Run with poetry run python -m translation.agentic_benchmark [--run --limit N].
Reference translations are kept outside the research prompts. Derived databases
may have seen the Keys. Treat every such score as potentially contaminated.
"""

import argparse
import atexit
import json
import random
import re
import sys
import time

from enochian_lm.common.config import get_config_paths
from translation.research_corpus import corpus, tokens


def cases():
    directory = get_config_paths()["dictionary"].parent
    entries = json.loads((directory / "dictionary_enriched.json").read_text())
    keys = json.loads((directory / "enochian_keys.json").read_text())
    forms = {
        t["token"]
        for key in keys.values()
        for section, line in key.items()
        if section.startswith("ench_") and isinstance(line, str)
        for t in tokens(line)
    }
    seen = set()
    for entry in sorted(entries, key=lambda e: e["word"]):
        word = entry["word"]
        if (
            word not in forms
            or len(word) < 5
            or not entry.get("canon_word")
            or word[:4] in seen
            or not entry.get("definition")
        ):
            continue
        seen.add(word[:4])
        yield dict(
            group="word",
            text=word,
            reference=entry["definition"],
            split="dev" if len(seen) <= 20 else "test",
        )
        if len(seen) == 100:
            break
    n = 0
    for key, sections in keys.items():
        for suffix in ("inv", "chg"):
            line = sections.get("ench_" + suffix)
            if not line or n >= 30:
                continue
            n += 1
            yield dict(
                group="phrase",
                text=line,
                reference=sections.get("ctmp_" + suffix),
                location=key,
                split="dev" if n <= 6 else "test",
            )
    for leaf, blocks in corpus().leaves.items():
        for i in range(10):
            idx = i * len(blocks) // 10
            yield dict(group="prose", location=f"{leaf}.{idx+1}", text=blocks[idx], split="test")
    shuffled = corpus().leaves["1a"][0].split()
    random.Random(17).shuffle(shuffled)
    for text in (" ".join(shuffled), "ZQXQZ YQQVZ", "a a a od a", "gón gó n [LACUNA]"):
        yield dict(group="control", text=text, split="test")


def evaluate(service, case):
    from translation.research_session import translate_passage

    blind = case["group"] in ("word", "phrase")
    started = time.monotonic()
    result = translate_passage(
        service,
        case["text"],
        full=True,
        allow_dictionary=not blind,
        allow_whole_word=not blind,
        research_depth="quick",
        llm=False,
    )
    windows = result.get("windows", [result])
    links = [(k, w) for w in windows for a in w["alignments"] for k in a["evidence"]]
    report = dict(
        case=case,
        seconds=round(time.monotonic() - started, 2),
        coverage=result["coverage"],
        readings=result["readings"],
        accounted=result["coverage"]["tokens"] == len(tokens(case["text"])),
        invalid_links=sum(k not in w["evidence_index"] for k, w in links),
        derived_leakage_possible=blind,
    )
    if case["group"] == "word":
        meanings = [result["final_recommendation"]] + result["final_recommendation"]["alternatives"][:2]
        reference = set(re.findall(r"[a-z]{4,}", case["reference"].lower()))
        report["top3_lexical_overlap"] = any(
            reference.intersection(re.findall(r"[a-z]{4,}", m["translation"].lower())) for m in meanings
        )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--group", choices=("word", "phrase", "prose", "control"))
    args = parser.parse_args()
    selected = [c for c in cases() if not args.group or c["group"] == args.group][: args.limit]
    events = sys.modules.get("crewai.events.event_bus")
    if events:
        atexit.unregister(events.crewai_event_bus.shutdown)
    if not args.run:
        for case in selected:
            print(json.dumps(case, ensure_ascii=False))
        return
    from translation.agentic_service import AgenticTranslationService

    with AgenticTranslationService.from_config() as service:
        for case in selected:
            print(json.dumps(evaluate(service, case), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
