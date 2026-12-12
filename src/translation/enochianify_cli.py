"""Poetry entry point for evidence-backed English-to-Enochian translation."""

from __future__ import annotations

import argparse
import atexit
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock

from dotenv import find_dotenv, load_dotenv
from pydantic import BaseModel

from enochian_lm.common.config import get_config_paths
from enochian_lm.common.sqlite_bootstrap import sqlite3

from .cli import TranslationCLIProgressRenderer
from .enochianify import LANGUAGE_INSTRUCTIONS, PROMPTS, ClarificationRequired, Enochianify, Model, render
from .enochianify_evidence import load_evidence

try:
    from pysqlite3.dbapi2 import Error as EnhancedSQLiteError
except ImportError:
    EnhancedSQLiteError = sqlite3.Error


def _model_for_mode(mode: str, progress: TranslationCLIProgressRenderer) -> Model:
    from enochian_lm.root_extraction.tools.query_model_tool import QueryModelTool

    env_file = find_dotenv(f".env_{mode}", usecwd=True)
    if env_file:
        load_dotenv(env_file, override=True)
    prefix = mode.upper()
    missing = [
        f"{prefix}_{name}" for name in ("OPENAI_API_BASE", "OPENAI_API_KEY", "MODEL_NAME")
        if not os.environ.get(f"{prefix}_{name}")
    ]
    if missing:
        raise ValueError(f"Configure {', '.join(missing)} in .env_{mode} or the environment.")

    def request(stage: str, payload: dict, schema: type[BaseModel]) -> str:
        label = {
            "interpret": "Interpreting the English input",
            "compose": "Composing candidate forms",
            "review": "Reviewing candidates and citations",
        }[stage]
        if payload.get("retry"):
            label += " (retry)"
        progress.end_line()
        progress.stage(label, stage_id=label, elapsed_seconds=0.0)
        active_status: tuple[object, ...] | None = None
        update_lock = Lock()

        def update(event: dict[str, object]) -> None:
            nonlocal active_status
            status = (
                event.get("state"),
                event.get("source"),
                event.get("attempt"),
                event.get("recovery_attempt"),
            )
            warning = event.get("warning")
            with update_lock:
                same_status = status == active_status
                if event.get("heartbeat"):
                    # The heartbeat thread can deliver a snapshot after its status has passed.
                    if not same_status:
                        return
                elif same_status and not warning:
                    return
                if not same_status:
                    progress.end_line()
                active_status = status
                details = {key: value for key, value in event.items() if key != "warning"}
                progress.llm_status({**details, "label": label})
                if warning:
                    progress.end_line()
                    active_status = None

        tool = QueryModelTool(
            name=f"Enochianify {stage}",
            system_prompt=f"{LANGUAGE_INSTRUCTIONS}\n\n{PROMPTS[stage]}",
            use_remote=mode == "remote",
            local_fallback_enabled=False,
            remote_attempts=2,
            progress_style="silent",
        )
        prompt = (
            "Return only a JSON object matching this schema.\n"
            + json.dumps(schema.model_json_schema(), ensure_ascii=False)
            + "\n\nInput data\n"
            + json.dumps(payload, ensure_ascii=False)
        )
        try:
            return tool._run(prompt, print_chunks=False, progress_callback=update)["response_text"]
        except Exception as error:
            raise ValueError(f"The {mode} model failed during {stage} ({type(error).__name__}).") from error
        finally:
            with update_lock:
                active_status = None
                progress.end_line()

    return request


def _nonnegative(value: str) -> int:
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be zero or a positive integer")
    return number


def _save_report(destination: Path, database: Path, report: str) -> None:
    destination = destination.expanduser().resolve()
    try:
        is_database = destination.samefile(database)
    except FileNotFoundError:
        is_database = False
    if is_database or destination == database.resolve():
        raise ValueError("the output path is the selected insights database")

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with NamedTemporaryFile(
            mode="w", dir=destination.parent, encoding="utf-8", newline="\n", delete=False
        ) as temporary:
            temporary_path = Path(temporary.name)
            temporary.write(report + "\n")
            temporary.flush()
            os.fsync(temporary.fileno())
        temporary_path.replace(destination)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _run(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(description="Translate an English word or concept into an evidence-backed Enochian form.")
    parser.add_argument("target", help="English word or short concept")
    parser.add_argument("--sense", default="", help="Limit translation to this English meaning or context")
    parser.add_argument("--altsenses", type=_nonnegative, default=0, metavar="N",
                        help="Maximum additional English senses without --sense (default 0)")
    parser.add_argument("--altproposals", type=_nonnegative, default=0, metavar="N",
                        help="Maximum additional Enochian forms per sense (default 0)")
    parser.add_argument("--db", type=Path, help="Insights SQLite database (default: configured solo database)")
    parser.add_argument("--output", type=Path, metavar="PATH", help="Also save the report to this file, replacing it if it exists")
    backend = parser.add_mutually_exclusive_group()
    backend.add_argument("--local", dest="llm_mode", action="store_const", const="local",
                         help="Use the local model configured in .env_local (default)")
    backend.add_argument("--remote", dest="llm_mode", action="store_const", const="remote",
                         help="Use the remote model configured in .env_remote")
    backend.add_argument("--llm-mode", choices=("local", "remote"), help="Select the model backend")
    parser.set_defaults(llm_mode="local")
    args = parser.parse_args(argv)
    target = args.target.strip()
    if not target:
        parser.error("target must contain an English word or concept")
    path = args.db if args.db is not None else get_config_paths()["solo"]
    progress = TranslationCLIProgressRenderer()

    def report_stage(message: str) -> None:
        progress.end_line()
        progress.stage(message, stage_id=message)

    try:
        report_stage("Reading accepted glosses and dictionary entries")
        evidence = load_evidence(path)
        service = Enochianify(
            evidence,
            _model_for_mode(args.llm_mode, progress),
            progress=report_stage,
        )
        try:
            results = service.translate(
                target, sense_hint=args.sense.strip(), alt_senses=args.altsenses, alt_proposals=args.altproposals,
            )
        except ClarificationRequired as error:
            if args.sense.strip() or not sys.stdin.isatty():
                raise ValueError(f"{error} Specify the intended meaning with --sense.") from error
            progress.end_line()
            print(error, file=sys.stderr)
            print("Sense to translate: ", file=sys.stderr, end="", flush=True)
            sense = input().strip()
            if not sense:
                raise ValueError("Specify the intended meaning with --sense.") from error
            results = service.translate(target, sense_hint=sense, alt_proposals=args.altproposals)
        progress.end_line()
        progress.done()
    except (OSError, EOFError, ValueError, sqlite3.Error, EnhancedSQLiteError) as error:
        progress.end_line()
        print(f"enochianify — {error}", file=sys.stderr)
        return 2
    finally:
        progress.end_line()
    for result in results:
        if result.compose_problem:
            message = "Some alternatives were unavailable" if result.results else "Could not compose a form"
            print(f"enochianify — {message} for {result.meaning}. {result.compose_problem}", file=sys.stderr)
        if result.review_problem:
            print(f"enochianify — Incomplete model review for {result.meaning}. {result.review_problem}", file=sys.stderr)
    report = render(results, evidence)
    try:
        if args.output is not None:
            _save_report(args.output, path, report)
    except (OSError, RuntimeError, ValueError) as error:
        print(f"enochianify — Could not save report to {args.output}: {error}", file=sys.stderr)
        return 2
    finally:
        print(report)
    if any(result.results for result in results):
        return 0
    return 2 if any(result.compose_problem or result.review_problem for result in results) else 1


def main(argv: Sequence[str] | None = None) -> int:
    if argv is not None:
        return _run(argv)
    try:
        return _run(sys.argv[1:])
    finally:
        # The CLI invokes the model synchronously and submits no CrewAI jobs.
        # CrewAI's event-loop exit hook can hang under Poetry's script runner.
        events = sys.modules.get("crewai.events.event_bus")
        if events is not None:
            atexit.unregister(events.crewai_event_bus.shutdown)


if __name__ == "__main__":
    raise SystemExit(main())
