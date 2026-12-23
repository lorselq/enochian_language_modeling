"""Command-line interface for interpretation and translation workflows.

This module deliberately houses both the interpret-text workflow (legacy
entrypoint behavior) and the word/phrase translation CLIs. Keeping them
together reduces drift in shared behaviors such as output rendering, variant
selection, and error handling.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import threading
import time
import textwrap
from pathlib import Path
from collections.abc import Iterable, Sequence

from dotenv import find_dotenv, load_dotenv

from enochian_lm.common.config import get_config_paths
from enochian_lm.root_extraction.utils.dictionary_loader import load_dictionary
from enochian_lm.root_extraction.utils.local_env_refresher import sync_local_model_name

from .llm_synthesis import DEFAULT_LLM_CONTEXT, LLMRequestProgress
from .phrase_service import PhraseTranslationService
from .repository import InsightsRepository
from .segment_constraints import (
    RequiredSegment,
    preflight_required_root_support,
    resolve_required_segment_specs,
)
from .service import InterpretationService, SingleWordTranslationService
from .tokenization import tokenize_words

INTERPRET_COMMAND = "interpret-text"
TRANSLATE_WORD_COMMAND = "translate-word"
TRANSLATE_PHRASE_COMMAND = "translate-phrase"
AGENTIC_TRANSLATE_COMMAND = "agentic-translate"
COMMAND_ALIASES = {
    "interpret": INTERPRET_COMMAND,
    INTERPRET_COMMAND: INTERPRET_COMMAND,
    TRANSLATE_WORD_COMMAND: TRANSLATE_WORD_COMMAND,
    TRANSLATE_PHRASE_COMMAND: TRANSLATE_PHRASE_COMMAND,
    AGENTIC_TRANSLATE_COMMAND: AGENTIC_TRANSLATE_COMMAND,
}

class _LazyAgenticTranslationService:
    """Defer agentic service imports until the dossier command actually runs."""

    @classmethod
    def from_config(cls, *args, **kwargs):
        from .agentic_service import AgenticTranslationService as service_cls

        return service_cls.from_config(*args, **kwargs)


AgenticTranslationService = _LazyAgenticTranslationService


class TranslationCLIProgressRenderer:
    """Render timed translation progress updates for long-running CLI work.

    Phrase translation now spends meaningful time in deterministic token
    analysis and in opaque remote render calls. This renderer keeps both of
    those stages visibly alive with elapsed timers, variant labels, and honest
    ETA reporting where the pipeline actually has enough information.
    """

    def __init__(self, stream=None, *, clock=None, overwrite: bool = True) -> None:
        self.stream = stream or sys.stderr
        self._overwrite_line = overwrite and bool(getattr(self.stream, "isatty", lambda: False)())
        self._active = False
        self._clock = clock or time.monotonic
        started = self._clock()
        self._overall_started = started
        self._stage_started = started
        self._stage_id: str | None = None
        self._token_phase_started: float | None = None
        self._current_variant: str | None = None
        self._current_variant_index: int | None = None
        self._current_variant_total: int | None = None
        self._heartbeat_stop: threading.Event | None = None
        self._heartbeat_thread: threading.Thread | None = None
        self._heartbeat_message: str | None = None
        self._lock = threading.Lock()

    def prepare(self, progress: LLMRequestProgress) -> None:
        suffix = ""
        if progress.total_primary_requests > 0:
            suffix = f" ({progress.total_primary_requests} planned request"
            suffix += "s" if progress.total_primary_requests != 1 else ""
            suffix += ")"
        self.stage(
            f"Preparing LLM synthesis...{suffix}",
            stage_id="llm_prepare",
        )

    def stage(self, message: str, **metadata: object) -> None:
        """Render deterministic phrase-translation stage updates.

        Phrase translation now exposes several non-LLM stages that can still
        take noticeable time. Reusing the shared CLI renderer keeps those status
        lines visually aligned with the existing single-word LLM progress path.
        """

        with self._lock:
            now = self._clock()
            self._apply_context(metadata)
            stage_id = metadata.get("stage_id")
            if isinstance(stage_id, str):
                self._begin_stage(stage_id, now)
            elif self._stage_id is None:
                self._begin_stage("generic", now)
            if self._heartbeat_stop is not None:
                self._heartbeat_message = message

            elapsed = metadata.get("elapsed_seconds")
            elapsed_seconds = (
                float(elapsed)
                if isinstance(elapsed, (int, float))
                else max(0.0, now - self._stage_started)
            )
            extras = self._common_extras(elapsed_seconds)
            current = metadata.get("current")
            total = metadata.get("total")
            if (
                self._stage_id == "token_analysis"
                and isinstance(current, int)
                and isinstance(total, int)
                and current > 0
                and self._token_phase_started is not None
            ):
                token_elapsed = max(0.0, now - self._token_phase_started)
                avg = token_elapsed / float(current)
                extras.append(f"avg {avg:.1f}s/token")
                if total > current:
                    extras.append(
                        f"eta {self._format_duration((total - current) * avg)}"
                    )
            self._write(self._compose_line(message, extras))

    def start_primary(self, *, phase: str, current: int, total: int) -> None:
        self.stage(
            f"{self._phase_label(phase)} ({current}/{total})",
            stage_id=f"llm_{phase}",
        )

    def start_validation(
        self,
        *,
        phase: str,
        current: int,
        total: int,
        kind: str,
    ) -> None:
        label = self._phase_label(phase)
        if total > 0 and current > 0:
            self.stage(
                f"{label} ({current}/{total}, validation {kind})",
                stage_id=f"llm_{phase}_validation",
            )
        else:
            self.stage(
                f"{label} (validation {kind})",
                stage_id=f"llm_{phase}_validation",
            )

    def llm_status(self, event: dict[str, object]) -> None:
        """Render low-level LLM wait/retry events on the active progress line.

        Remote render calls can stall for minutes while connecting, waiting for
        the first token, or retrying after provider failures. This method turns
        structured model-tool events into a single, continuously updated status
        line so the CLI visibly proves the process is still alive.
        """

        with self._lock:
            now = self._clock()
            self._apply_context(event)
            label = str(event.get("label") or "LLM request")
            stage_id = str(event.get("stage_id") or label)
            self._begin_stage(stage_id, now)
            state = str(event.get("state") or "working")
            warning = event.get("warning")
            if isinstance(warning, str) and warning.strip():
                warning_head = warning.split(":", 1)[0].strip()
                base = f"{label} | {state} ({warning_head})"
            else:
                base = f"{label} | {state}"
            if self._heartbeat_stop is not None:
                self._heartbeat_message = base
            extras = []
            variant_label = self._variant_label()
            if variant_label:
                extras.append(variant_label)
            source = event.get("source")
            attempt = event.get("attempt")
            max_attempts = event.get("max_attempts")
            if isinstance(source, str) and source:
                if isinstance(attempt, int) and isinstance(max_attempts, int):
                    extras.append(f"{source} attempt {attempt}/{max_attempts}")
                else:
                    extras.append(source)
            retry_delay = event.get("retry_delay_seconds")
            if isinstance(retry_delay, (int, float)) and retry_delay > 0:
                extras.append(f"next retry {self._format_duration(float(retry_delay))}")
            chunk_count = event.get("chunk_count")
            if isinstance(chunk_count, int) and chunk_count > 0:
                extras.append(f"chunks {chunk_count}")
            char_count = event.get("char_count")
            if isinstance(char_count, int) and char_count > 0:
                extras.append(f"chars {char_count}")
            elapsed = event.get("elapsed_seconds")
            elapsed_seconds = (
                float(elapsed)
                if isinstance(elapsed, (int, float))
                else max(0.0, now - self._stage_started)
            )
            extras.append(f"elapsed {self._format_duration(elapsed_seconds)}")
            self._write(self._compose_line(base, extras))

    def start_heartbeat(
        self,
        message: str,
        *,
        stage_id: str,
        interval_seconds: float = 5.0,
        **metadata: object,
    ) -> None:
        """Emit periodic progress while a blocking translation stage runs."""

        self.stop_heartbeat()
        with self._lock:
            now = self._clock()
            self._apply_context(metadata)
            self._begin_stage(stage_id, now)
            self._write(self._compose_line(message, self._common_extras(0.0)))

        stop_event = threading.Event()
        self._heartbeat_stop = stop_event
        self._heartbeat_message = message

        def _loop() -> None:
            while not stop_event.wait(max(0.5, float(interval_seconds))):
                with self._lock:
                    now = self._clock()
                    elapsed_seconds = max(0.0, now - self._stage_started)
                    active_message = self._heartbeat_message or message
                    self._write(
                        self._compose_line(
                            active_message,
                            self._common_extras(elapsed_seconds),
                        )
                    )

        thread = threading.Thread(
            target=_loop,
            name="translation-cli-progress-heartbeat",
            daemon=True,
        )
        self._heartbeat_thread = thread
        thread.start()

    def stop_heartbeat(self) -> None:
        stop_event = self._heartbeat_stop
        thread = self._heartbeat_thread
        self._heartbeat_stop = None
        self._heartbeat_thread = None
        self._heartbeat_message = None
        if stop_event is not None:
            stop_event.set()
        if thread is not None and thread.is_alive():
            thread.join(timeout=0.25)

    def done(self) -> None:
        self.stop_heartbeat()
        with self._lock:
            total_elapsed = max(0.0, self._clock() - self._overall_started)
            line = self._compose_line(
                "Done.",
                [f"elapsed {self._format_duration(total_elapsed)}"],
            )
            self._write(line, final=True)

    def end_line(self) -> None:
        """Leave the status line before a prompt or an error."""
        self.stop_heartbeat()
        with self._lock:
            if self._active:
                self.stream.write("\n")
                self.stream.flush()
                self._active = False

    @staticmethod
    def _phase_label(phase: str) -> str:
        if phase == "consensus":
            return "Building consensus..."
        return "Synthesizing top candidates..."

    def _apply_context(self, metadata: dict[str, object]) -> None:
        variant = metadata.get("variant")
        if isinstance(variant, str) and variant:
            self._current_variant = variant
        variant_index = metadata.get("variant_index")
        if isinstance(variant_index, int):
            self._current_variant_index = variant_index
        variant_total = metadata.get("variant_total")
        if isinstance(variant_total, int):
            self._current_variant_total = variant_total

    def _begin_stage(self, stage_id: str, now: float) -> None:
        if stage_id == self._stage_id:
            return
        self._stage_id = stage_id
        self._stage_started = now
        if stage_id == "token_analysis":
            self._token_phase_started = now
        else:
            self._token_phase_started = None

    def _common_extras(self, elapsed_seconds: float) -> list[str]:
        extras: list[str] = []
        variant_label = self._variant_label()
        if variant_label:
            extras.append(variant_label)
        extras.append(f"elapsed {self._format_duration(elapsed_seconds)}")
        return extras

    def _variant_label(self) -> str | None:
        if not self._current_variant:
            return None
        if isinstance(self._current_variant_index, int) and isinstance(
            self._current_variant_total, int
        ):
            return (
                f"{self._current_variant} "
                f"{self._current_variant_index}/{self._current_variant_total}"
            )
        return self._current_variant

    @staticmethod
    def _format_duration(seconds: float) -> str:
        total_seconds = max(0, int(round(seconds)))
        minutes, secs = divmod(total_seconds, 60)
        hours, minutes = divmod(minutes, 60)
        if hours > 0:
            return f"{hours:d}:{minutes:02d}:{secs:02d}"
        return f"{minutes:02d}:{secs:02d}"

    def _compose_line(self, message: str, extras: Sequence[str]) -> str:
        visible_extras = [item for item in extras if item]
        if not self._overwrite_line:
            return " | ".join([message, *visible_extras])
        columns = shutil.get_terminal_size(fallback=(120, 20)).columns
        try:
            stream_columns = os.get_terminal_size(self.stream.fileno()).columns
        except (AttributeError, OSError, ValueError):
            stream_columns = 0
        width = max(1, min(columns, stream_columns or columns) - 1)
        suffix = " | ".join(visible_extras)
        while len(visible_extras) > 1 and len(message) + len(suffix) + 1 > width:
            visible_extras.pop(0)
            suffix = " | ".join(visible_extras)
        if suffix and len(suffix) + 2 <= width:
            message_width = width - len(suffix)
            message = textwrap.shorten(message, width=message_width - 1, placeholder="…")
            return f"{message:<{message_width}}{suffix}"
        return textwrap.shorten(message, width=width, placeholder="…")

    def _write(self, message: str, *, final: bool = False) -> None:
        if self._overwrite_line:
            self.stream.write(f"\r\033[2K{message}")
            if final:
                self.stream.write("\n")
                self._active = False
            else:
                self._active = True
            self.stream.flush()
            return

        self.stream.write(message + "\n")
        self.stream.flush()


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level CLI parser with subcommands.

    The subcommand layout makes intent explicit:
    - ``interpret-text`` for sentence/phrase inspection
    - ``translate-word`` for single-word translation

    We still keep a legacy mode for scripts that call the entry point without a
    subcommand.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Interpret unseen Enochian text or translate individual words using "
            "stored analysis insights."
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    interpret_parser = subparsers.add_parser(
        INTERPRET_COMMAND,
        help="Interpret unseen text using stored analysis insights.",
    )
    _add_interpret_arguments(interpret_parser)
    interpret_parser.set_defaults(handler=_run_interpret_text)

    translate_word_parser = subparsers.add_parser(
        TRANSLATE_WORD_COMMAND,
        help="Translate a single Enochian word using stored insights.",
    )
    configure_translate_word_parser(translate_word_parser)
    translate_word_parser.set_defaults(handler=_run_translate_word)

    translate_phrase_parser = subparsers.add_parser(
        TRANSLATE_PHRASE_COMMAND,
        help="Translate a phrase using token analyses and global parse search.",
    )
    configure_translate_phrase_parser(translate_phrase_parser)
    translate_phrase_parser.set_defaults(handler=_run_translate_phrase)

    agentic_translate_parser = subparsers.add_parser(
        AGENTIC_TRANSLATE_COMMAND,
        help="Build a read-only agentic translation dossier.",
    )
    configure_agentic_translate_parser(agentic_translate_parser)
    agentic_translate_parser.set_defaults(handler=_run_agentic_translate)

    return parser


def configure_translate_word_parser(parser: argparse.ArgumentParser) -> None:
    """Register translate-word CLI arguments on an existing parser.

    This helper exists so the translation CLI and the main ``enlm`` CLI share
    the same flags, defaults, and help text. It keeps the single-word UX stable
    across entry points without copying argument definitions in multiple places.
    """
    parser.add_argument("word", help="Single word to translate.")
    parser.add_argument(
        "--require-segment",
        action="append",
        nargs="+",
        default=[],
        metavar="SEGMENT[@OFFSET]",
        help=(
            "Require one or more literal standalone morph spans. Offsets are "
            "zero-based; omit @OFFSET when the segment occurs exactly once. "
            "The option may be repeated."
        ),
    )
    parser.add_argument(
        "--variant",
        choices=["solo", "debate", "both"],
        default="both",
        help="Insights variant to query (default: both).",
    )
    parser.add_argument(
        "--strategy",
        choices=["prefer-fewer", "prefer-known", "prefer-balance"],
        default="prefer-balance",
        help="Reranking strategy to apply (default: prefer-balance).",
    )
    parser.add_argument(
        "--evidence-mode",
        choices=["all", "clusters-only", "residuals-only"],
        default="all",
        help=(
            "Evidence sources to use when scoring/filtering decompositions "
            "(default: all)."
        ),
    )
    parser.add_argument(
        "--weight",
        type=_parse_bool,
        default=True,
        help="Enable weighted scoring (default: true).",
    )
    parser.add_argument(
        "--no-weight",
        dest="weight",
        action="store_false",
        help="Disable weighted scoring.",
    )
    parser.add_argument(
        "--no-dictionary",
        dest="allow_dictionary",
        action="store_false",
        default=True,
        help=(
            "Suppress exact dictionary matches while still allowing exact DB "
            "matches and single-piece whole-word decompositions."
        ),
    )

    llm_group = parser.add_mutually_exclusive_group()
    llm_group.add_argument(
        "--llm",
        action="store_true",
        help="Enable LLM synthesis for the top-ranked candidate.",
    )
    llm_group.add_argument(
        "--no-llm",
        action="store_true",
        help="Disable LLM synthesis (default).",
    )
    parser.add_argument(
        "--llm-mode",
        choices=["local", "remote"],
        default="remote",
        help=(
            "Choose which LLM backend to use when --llm is enabled. "
            "'local' loads .env_local; 'remote' loads .env_remote and falls back "
            "to .env_local if available (default: remote)."
        ),
    )
    parser.add_argument(
        "--llm-context",
        default=DEFAULT_LLM_CONTEXT,
        help=(
            "Historical prose/context scope for LLM synthesis. Defaults to "
            "16th-century British Christian prose aligned with John Dee's era."
        ),
    )

    parser.add_argument(
        "--format",
        choices=["text", "json"],
        default="text",
        help="Output format (default: text).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional path to write the output. Defaults to stdout.",
    )
    parser.add_argument(
        "--pretty",
        action="store_true",
        help="Pretty-print JSON output with indentation.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Number of candidate definitions to return (default: 3).",
    )
    parser.add_argument(
        "--fallback-top-n",
        type=int,
        default=5,
        help=(
            "When hard filters remove all candidates, keep the top-N "
            "fallback decompositions that meet the minimum coverage ratio "
            "(default: 5)."
        ),
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Include diagnostic details such as FastText metadata and reasoning.",
    )
    parser.add_argument(
        "--trace-filters",
        action="store_true",
        help="Include per-decomposition filter traces in verbose diagnostics.",
    )
    parser.add_argument(
        "--with-root-groups",
        action="store_true",
        help=(
            "Attach compact surviving root-group diagnostics for returned "
            "candidate morphs without changing ranking."
        ),
    )
    parser.add_argument(
        "--use-root-groups-for-ranking",
        action="store_true",
        help=(
            "Experimental: add a small root-group alignment component to "
            "candidate ranking. Implies --with-root-groups."
        ),
    )
    parser.add_argument(
        "--speculative",
        action="store_true",
        help="Include bounded speculative decomposition hypotheses in diagnostics.",
    )
    parser.add_argument(
        "--speculative-profile",
        default="default",
        help="Named speculative heuristic profile to use (default: default).",
    )
    parser.add_argument(
        "--translation-profile",
        default="default",
        help="Named translation profile for soft motif/head-modifier scoring.",
    )
    parser.add_argument(
        "--allow-whole-word",
        dest="allow_whole_word",
        action="store_true",
        default=True,
        help="Allow whole-word decompositions (default: true).",
    )
    parser.add_argument(
        "--no-whole-word",
        "--no-whole-words",
        dest="allow_whole_word",
        action="store_false",
        help=(
            "Blind retranslation mode: suppress exact dictionary matches, suppress "
            "whole-word DB anchors longer than 4 characters, and disallow "
            "single-piece whole-word decompositions. Short 1-4 character DB roots "
            "and non-dictionary provisional exact reads may still appear."
        ),
    )


def configure_translate_phrase_parser(parser: argparse.ArgumentParser) -> None:
    """Register translate-phrase CLI arguments on an existing parser.

    Phrase translation reuses the same lexical evidence and LLM controls as
    single-word translation, but adds memory persistence so unknown canonical
    words can accumulate cautious evidence across many phrases.
    """
    parser.add_argument("phrase", help="Phrase to translate.")
    parser.add_argument(
        "--variant",
        choices=["solo", "debate", "both"],
        default="both",
        help="Insights variant to query (default: both).",
    )
    parser.add_argument(
        "--strategy",
        choices=["prefer-fewer", "prefer-known", "prefer-balance"],
        default="prefer-balance",
        help="Word-level reranking strategy to apply inside the phrase parser.",
    )
    parser.add_argument(
        "--evidence-mode",
        choices=["all", "clusters-only", "residuals-only"],
        default="all",
        help="Evidence sources to use while building token analyses.",
    )
    parser.add_argument(
        "--weight",
        type=_parse_bool,
        default=True,
        help="Enable weighted word-level scoring (default: true).",
    )
    parser.add_argument(
        "--no-weight",
        dest="weight",
        action="store_false",
        help="Disable weighted word-level scoring.",
    )
    parser.add_argument(
        "--no-dictionary",
        dest="allow_dictionary",
        action="store_false",
        default=True,
        help=(
            "Suppress exact dictionary matches in token analyses while still "
            "allowing exact DB matches and single-piece whole-word decompositions."
        ),
    )

    llm_group = parser.add_mutually_exclusive_group()
    llm_group.add_argument(
        "--llm",
        action="store_true",
        help=(
            "Enable an additional constrained/historical LLM render for the "
            "chosen phrase parse, including the lay translation and footnotes."
        ),
    )
    llm_group.add_argument(
        "--no-llm",
        action="store_true",
        help=(
            "Disable all phrase-level LLM rendering and use only deterministic "
            "algorithmic output (default behavior)."
        ),
    )
    parser.add_argument(
        "--llm-mode",
        choices=["local", "remote"],
        default="remote",
        help="Choose which LLM backend to use when phrase-level rendering is enabled.",
    )
    parser.add_argument(
        "--llm-context",
        default=DEFAULT_LLM_CONTEXT,
        help="Historical/context scope for LLM rendering.",
    )
    parser.add_argument(
        "--llm-unknown-context",
        action="store_true",
        help=(
            "When --llm is enabled, run an additional unknown-token-only context "
            "refinement pass after parse selection."
        ),
    )
    speculative_group = parser.add_mutually_exclusive_group()
    speculative_group.add_argument(
        "--speculative",
        dest="speculative",
        action="store_true",
        default=True,
        help="Allow bounded speculative token candidates to compete in phrase parsing.",
    )
    speculative_group.add_argument(
        "--no-speculative",
        dest="speculative",
        action="store_false",
        help="Disable speculative token candidates in phrase parsing.",
    )
    parser.add_argument(
        "--speculative-profile",
        default="default",
        help="Named speculative heuristic profile to use (default: default).",
    )
    parser.add_argument(
        "--translation-profile",
        default="default",
        help="Named translation profile for soft motif/head-modifier scoring.",
    )
    parser.add_argument(
        "--format",
        choices=["text", "json"],
        default="text",
        help="Output format (default: text).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional path to write the output. Defaults to stdout.",
    )
    parser.add_argument(
        "--pretty",
        action="store_true",
        help="Pretty-print JSON output with indentation.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Number of token candidates and parse candidates to retain.",
    )
    parser.add_argument(
        "--memory-db",
        type=Path,
        help=(
            "Optional translation-memory SQLite path used only with "
            "--use-memory or --update-memory."
        ),
    )
    parser.add_argument(
        "--use-memory",
        action="store_true",
        help=(
            "Allow phrase translation to read provisional translation memory. "
            "Default: disabled."
        ),
    )
    parser.add_argument(
        "--do-not-use-memory",
        dest="use_memory",
        action="store_false",
        help="Keep translation memory lookup disabled (default).",
    )
    parser.add_argument(
        "--update-memory",
        action="store_true",
        help=(
            "Write provisional unknown-word observations to translation memory. "
            "Default: disabled."
        ),
    )
    parser.add_argument(
        "--no-memory-update",
        dest="update_memory",
        action="store_false",
        default=False,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Include token analyses and parse candidates in text output.",
    )
    parser.add_argument(
        "--with-root-groups",
        action="store_true",
        help=(
            "Attach compact surviving root-group diagnostics for chosen parse "
            "morphs without changing ranking."
        ),
    )
    parser.add_argument(
        "--use-root-groups-for-ranking",
        action="store_true",
        help=(
            "Experimental: use root-group alignment in token ranking. Implies "
            "--with-root-groups."
        ),
    )
    parser.add_argument(
        "--allow-whole-word",
        dest="allow_whole_word",
        action="store_true",
        default=True,
        help="Allow whole-word token analyses (default: true).",
    )
    parser.add_argument(
        "--no-whole-word",
        "--no-whole-words",
        dest="allow_whole_word",
        action="store_false",
        help=(
            "Blind retranslation mode: suppress exact dictionary matches, suppress "
            "whole-word DB anchors longer than 4 characters, and disallow "
            "single-piece whole-word token analyses. Short 1-4 character DB roots "
            "and non-dictionary provisional exact reads may still appear."
        ),
    )


def configure_agentic_translate_parser(parser: argparse.ArgumentParser) -> None:
    """Register the read-only agentic dossier CLI arguments.

    The agentic command intentionally lives beside, not inside, the current
    word/phrase translators. That keeps existing output contracts stable while
    exposing a richer researcher workflow with explicit solo/debate provenance.
    """

    parser.formatter_class = argparse.RawDescriptionHelpFormatter
    parser.epilog = (
        "Examples of --require-segment:\n"
        "  PIRIPS -> PIR | IPS; examine PIRIPSAX as PIR | IPS | AX:\n"
        "    poetry run %(prog)s PIRIPSAX \\\n"
        "      --require-segment PIR@0 IPS@3 AX@6 \\\n"
        "      --format json --detail full --pretty\n"
        "  Require only the suffix (PIRIPS may split differently):\n"
        "    poetry run %(prog)s PIRIPSAX --require-segment AX@6\n"
        "  In a phrase, token 1 is the second word:\n"
        '    poetry run %(prog)s "OL PIRIPSAX" --require-segment 1:AX@6\n\n'
        "Required pieces need accepted root evidence. These constraints fix "
        "morph spans, not definitions."
    )
    parser.add_argument("text", nargs="?", help="Word or passage to translate.")
    parser.add_argument("--leaf", choices=["1a", "1b"])
    parser.add_argument("--block", type=int, help="One-based prose block within --leaf.")
    parser.add_argument("--session", help="Persist research separately under runs/agentic.")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--reading", choices=["both", "grounded", "interpretive"], default="both")
    parser.add_argument("--research-depth", choices=["quick", "standard", "deep"], default="standard")
    parser.add_argument("--max-llm-calls", type=int, help="Invocation-wide research call limit.")
    parser.add_argument(
        "--require-segment",
        action="append",
        nargs="+",
        default=[],
        metavar="REQUIRED_SEGMENT",
        help=(
            "Require each literal substring as one standalone morph. List every "
            "piece to fix a complete split. Use SEGMENT[@OFFSET] for a word or "
            "TOKEN:SEGMENT[@OFFSET] for a phrase; indexes start at zero. Omit "
            "@OFFSET when the piece occurs once in its word. Accepts multiple "
            "values or repeated flags."
        ),
    )
    parser.add_argument(
        "--kind",
        choices=["auto", "word", "phrase"],
        default="auto",
        help="Treat input as a word, phrase, or infer from token count (default: auto).",
    )
    parser.add_argument(
        "--analysis-source",
        choices=["solo", "debate", "both"],
        default="both",
        help="Analysis corpus to inspect while preserving source provenance.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Number of baseline candidates to carry into the dossier.",
    )
    parser.add_argument(
        "--exploration-budget",
        type=int,
        default=None,
        help="Override the research action limit per window.",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--compose-unknown",
        action="store_true",
        help="Keep known readings and try masked composition for unknown words in text or leaves.",
    )
    mode.add_argument(
        "--blind-test",
        action="store_true",
        help="Mask a word or passage, withholding all its words from the evidence. Preview unless --llm.",
    )
    parser.add_argument(
        "--no-dictionary",
        dest="allow_dictionary",
        action="store_false",
        default=True,
        help="Skip dictionary lookups. Source glosses can still reveal the answer.",
    )
    parser.add_argument(
        "--allow-whole-word",
        dest="allow_whole_word",
        action="store_true",
        default=True,
        help="Allow whole-word baseline analyses (default: true).",
    )
    parser.add_argument(
        "--no-whole-word",
        "--no-whole-words",
        dest="allow_whole_word",
        action="store_false",
        help="Suppress whole-word anchors. Parallel text and derived evidence can still reveal the answer.",
    )

    llm_group = parser.add_mutually_exclusive_group()
    llm_group.add_argument(
        "--llm",
        action="store_true",
        help="Run bounded research and interpretive synthesis.",
    )
    llm_group.add_argument(
        "--no-llm",
        action="store_true",
        help="Disable LLM synthesis/rendering (default).",
    )
    parser.add_argument(
        "--llm-mode",
        choices=["local", "remote"],
        default="remote",
        help="Choose which LLM backend to use when --llm is enabled.",
    )
    parser.add_argument(
        "--llm-context",
        default=DEFAULT_LLM_CONTEXT,
        help="Historical/context scope for any enabled LLM synthesis.",
    )
    speculative_group = parser.add_mutually_exclusive_group()
    speculative_group.add_argument(
        "--speculative",
        dest="speculative",
        action="store_true",
        default=True,
        help="Include bounded speculative decomposition hypotheses.",
    )
    speculative_group.add_argument(
        "--no-speculative",
        dest="speculative",
        action="store_false",
        help="Disable speculative decomposition hypotheses.",
    )
    parser.add_argument(
        "--speculative-profile",
        default="default",
        help="Named speculative heuristic profile to use (default: default).",
    )
    parser.add_argument(
        "--translation-profile",
        default="default",
        help="Named translation profile for soft motif/head-modifier scoring.",
    )
    parser.add_argument(
        "--format",
        choices=["text", "markdown", "json"],
        default="text",
        help=(
            "Output Markdown-oriented text, explicit markdown, or structured JSON "
            "(default: text)."
        ),
    )
    parser.add_argument(
        "--detail",
        choices=["summary", "full"],
        default="summary",
        help="For JSON output, emit the compact summary or full raw dossier.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional path to write the dossier. Defaults to stdout.",
    )
    parser.add_argument(
        "--pretty",
        action="store_true",
        help="Pretty-print JSON output with indentation.",
    )


def build_interpret_parser() -> argparse.ArgumentParser:
    """Return a standalone parser for text interpretation.

    The interpret-text command predates the consolidated CLI. Keeping a dedicated
    parser here preserves backward compatibility for tooling that still invokes
    ``enochian-interpret`` without a subcommand.
    """
    parser = argparse.ArgumentParser(
        description="Interpret unseen text using stored enochian analysis insights.",
    )
    _add_interpret_arguments(parser)
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    """Dispatch the CLI while preserving backward compatibility.

    The entry point supports two invocation styles:
    1. Modern subcommands (``interpret-text`` / ``translate-word``).
    2. Legacy interpret-only usage where no subcommand is provided.
    """
    args_list = list(argv) if argv is not None else sys.argv[1:]
    if not args_list or args_list[0] in {"-h", "--help"}:
        parser = build_parser()
        args = parser.parse_args(args_list)
        return args.handler(args)

    command = _resolve_command(args_list[0])
    if command:
        args_list[0] = command
        parser = build_parser()
        args = parser.parse_args(args_list)
        return args.handler(args)

    parser = build_interpret_parser()
    args = parser.parse_args(args_list)
    return _run_interpret_text(args)


def _resolve_command(raw: str) -> str | None:
    """Resolve a raw CLI token into a supported command.

    Aliases are mapped to canonical command names to keep CLI usage flexible
    without duplicating parser registrations.
    """
    return COMMAND_ALIASES.get(raw)


def _add_interpret_arguments(parser: argparse.ArgumentParser) -> None:
    """Attach interpretation flags to the supplied parser.

    These are extracted into a helper so both the legacy parser and the
    subcommand parser share identical flag definitions.
    """
    parser.add_argument(
        "--text",
        help="Text to interpret. Use --input-file or stdin for longer passages.",
    )
    parser.add_argument(
        "--input-file",
        type=Path,
        help="Path to a UTF-8 text file (or '-' for stdin).",
    )
    parser.add_argument(
        "--variant",
        action="append",
        choices=["solo", "debate"],
        help="Restrict interpretation to specific insight variants. May be repeated.",
    )
    parser.add_argument(
        "--max-ngram",
        type=int,
        default=7,
        help="Maximum character length for generated n-grams (default: 7).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional path to write the JSON report. Defaults to stdout.",
    )
    parser.add_argument(
        "--pretty",
        action="store_true",
        help="Pretty-print JSON output with indentation.",
    )


def _run_interpret_text(args: argparse.Namespace) -> int:
    """Run the text interpretation pipeline and emit a JSON report.

    Interpretation is designed for exploratory analysis of longer spans (e.g.,
    sentences) where n-gram overlaps provide contextual hints. It always emits
    JSON so the downstream consumer can inspect per-span details.
    """
    text = _resolve_text(args)
    if not text.strip():
        raise SystemExit("Provided text is empty after stripping whitespace.")

    variants = _dedupe_variants(args.variant)
    max_ngram = max(1, args.max_ngram)

    with InterpretationService.from_config(
        variants=variants,
        max_ngram_len=max_ngram,
    ) as service:
        report = service.interpret_text(
            text,
            max_ngram_len=max_ngram,
            variants=variants,
        )

    rendered = _render_json(report, pretty=args.pretty)
    _emit_output(rendered, output_path=args.output, newline=bool(args.pretty))
    return 0


def _run_translate_word(args: argparse.Namespace) -> int:
    """Run the single-word translation pipeline and emit text or JSON output."""
    return translate_word_from_args(args)


def _run_translate_phrase(args: argparse.Namespace) -> int:
    """Run the phrase translation pipeline and emit text or JSON output."""
    return translate_phrase_from_args(args)


def _run_agentic_translate(args: argparse.Namespace) -> int:
    """Run the read-only agentic translation dossier workflow."""
    return agentic_translate_from_args(args)


def agentic_translate_from_args(args: argparse.Namespace) -> int:
    """Build an agentic translation dossier from parsed CLI arguments.

    The command is intentionally read-only: it preflights DB paths, optionally
    loads LLM environment variables, delegates evidence gathering to
    `AgenticTranslationService`, and renders either Markdown-oriented text or
    stable JSON.
    """

    # As in enochianify, synchronous CLI runs submit no CrewAI jobs.
    import atexit

    events = sys.modules.get("crewai.events.event_bus")
    if events is not None:
        atexit.unregister(events.crewai_event_bus.shutdown)

    text = (args.text or "").strip()
    from .research_corpus import tokens
    from .research_session import translate_passage

    if bool(text) == bool(args.leaf) or (args.block is not None and not args.leaf):
        _emit_error("Provide either text or --leaf. --block requires --leaf.")
        return 2
    if args.leaf and (args.require_segment or args.kind == "word"):
        _emit_error("Use pasted text for word mode or required segments.")
        return 2
    if any(n is not None and n < 0 for n in (args.max_llm_calls, args.exploration_budget)):
        _emit_error("Research limits cannot be negative.")
        return 2
    if args.blind_test and args.leaf:
        from .research_corpus import read_leaf

        try:
            blocks = read_leaf(args.leaf, get_config_paths(), [])
        except (OSError, ValueError) as exc:
            _emit_error(str(exc))
            return 2
        if args.block is not None and not 1 <= args.block <= len(blocks):
            _emit_error(f"Block must be between 1 and {len(blocks)}.")
            return 2
        text = blocks[args.block - 1] if args.block else "\n\n".join(blocks)
    words = tokens(text)
    agentic_phrase = args.kind == "phrase" or (args.kind == "auto" and len(words) > 1)
    try:
        required_segments = resolve_required_segment_specs(
            " ".join(w["token"] for w in words),
            _flatten_required_segment_args(getattr(args, "require_segment", [])),
            phrase=agentic_phrase,
        )
    except ValueError as exc:
        _emit_error(str(exc))
        return 2

    variants = _resolve_variants(args.analysis_source)
    missing = _missing_db_paths(variants)
    if missing:
        _emit_error("Missing insights database file(s): " + ", ".join(str(path) for path in missing))
        return 2

    if args.blind_test:
        if args.session or args.resume:
            _emit_error("--blind-test does not use saved research sessions.")
            return 2
        if not words or (args.kind == "word" and len(words) != 1):
            _emit_error("Supply one word for word mode, or use --kind phrase for a passage.")
            return 2
    elif not args.compose_unknown:
        try:
            _preflight_required_segments_from_config(
                required_segments,
                variants=variants,
                allow_dictionary=bool(args.allow_dictionary),
            )
        except (FileNotFoundError, ValueError) as exc:
            _emit_error(str(exc))
            return 2

    llm_enabled = bool(args.llm)
    if (args.blind_test or args.compose_unknown) and (
        args.max_llm_calls == 0 or not args.speculative or args.reading == "grounded"
    ):
        llm_enabled = False
    llm_use_remote = args.llm_mode == "remote"
    if llm_enabled:
        # Resolve the loaded model in memory, without rewriting the user's env file.
        env = find_dotenv(".env_remote" if llm_use_remote else ".env_local")
        if env:
            load_dotenv(env, override=True)
        if not llm_use_remote:
            from enochian_lm.root_extraction.utils.local_env_refresher import (
                _extract_loaded_llm_ids,
                _fetch_json,
                _lm_studio_root_from_api_base,
            )

            root = _lm_studio_root_from_api_base(os.getenv("LOCAL_OPENAI_API_BASE", ""))
            if root:
                loaded = _extract_loaded_llm_ids(_fetch_json(root + "/api/v0/models", 3))
                if loaded and os.getenv("LOCAL_MODEL_NAME") not in loaded:
                    os.environ["LOCAL_MODEL_NAME"] = loaded[0]

    try:
        if args.blind_test:
            from . import blind_test

            if agentic_phrase or args.leaf:
                from . import blind_phrase

                report = blind_phrase.run(
                    text, required_segments, variants, generate=llm_enabled, remote=llm_use_remote,
                    dictionary=args.allow_dictionary, depth=args.research_depth,
                    max_calls=args.max_llm_calls, historical=args.llm_context, reading=args.reading,
                )
                rendered = (_render_json(report, pretty=args.pretty) if args.format == "json"
                            else blind_phrase.markdown(report, full=args.detail == "full"))
                _emit_output(rendered, output_path=args.output, newline=True)
                return int(report["status"] == "generation failed")

            report = blind_test.run(words[0]["token"], required_segments, variants,
                                    generate=llm_enabled, remote=llm_use_remote,
                                    dictionary=args.allow_dictionary,
                                    calls=min(1 if args.research_depth == "quick" else 2,
                                              2 if args.max_llm_calls is None else args.max_llm_calls))
            rendered = (_render_json(report, pretty=args.pretty) if args.format == "json"
                        else blind_test.markdown(report, full=args.detail == "full"))
            _emit_output(rendered, output_path=args.output, newline=True)
            return int(report["status"] in ("generation failed", "invalid response"))

        with AgenticTranslationService.from_config(
            sources=variants,
            llm_enabled=llm_enabled,
            llm_use_remote=llm_use_remote,
        ) as service:
            options = dict(
                reading=args.reading,
                research_depth=args.research_depth,
                max_llm_calls=args.max_llm_calls,
                kind=args.kind,
                analysis_source=args.analysis_source,
                top_k=max(1, int(args.top_k)),
                exploration_budget=args.exploration_budget,
                llm=llm_enabled,
                llm_context=args.llm_context,
                allow_dictionary=bool(args.allow_dictionary),
                allow_whole_word=bool(args.allow_whole_word),
                speculative=bool(args.speculative),
                speculative_profile=str(args.speculative_profile),
                translation_profile=str(args.translation_profile),
                required_segments=required_segments,
            )
            if args.compose_unknown:
                options["compose_unknown"] = True
            if args.leaf or args.session or args.resume or (agentic_phrase and len(words) > 32):
                dossier = translate_passage(
                    service,
                    text,
                    leaf=args.leaf,
                    block=args.block,
                    session=args.session,
                    resume=args.resume,
                    full=args.detail == "full",
                    **options,
                )
            else:
                dossier = service.build_dossier(text, **options)
            if args.format == "json":
                payload = dossier if args.detail == "full" else service.compact_dossier(dossier)
                rendered = _render_json(payload, pretty=args.pretty)
            else:
                rendered = service.render_markdown(dossier)
    except FileNotFoundError as exc:
        _emit_error(str(exc))
        return 2
    except ValueError as exc:
        _emit_error(str(exc))
        return 2

    _emit_output(rendered, output_path=args.output, newline=True)
    if args.output:
        print(f"Done. Wrote dossier to {args.output}")
    recommendation = dossier.get("final_recommendation")
    if isinstance(recommendation, dict) and recommendation.get("translation"):
        return 0
    return 1


def translate_word_from_args(args: argparse.Namespace) -> int:
    """Translate a single word based on parsed CLI arguments.

    The translation entry point is used both by the dedicated translation CLI
    and by the main ``enlm`` CLI. This helper keeps the pipeline composable and
    ensures both entry points behave identically.
    """
    try:
        word = _normalize_word(args.word)
        required_segments = resolve_required_segment_specs(
            word,
            _flatten_required_segment_args(getattr(args, "require_segment", [])),
            phrase=False,
        )
    except ValueError as exc:
        _emit_error(str(exc))
        return 2

    variants = _resolve_variants(args.variant)
    missing = _missing_db_paths(variants)
    if missing:
        _emit_error(
            "Missing insights database file(s): "
            + ", ".join(str(path) for path in missing)
        )
        return 2

    try:
        _preflight_required_segments_from_config(
            required_segments,
            variants=variants,
            allow_dictionary=bool(args.allow_dictionary),
        )
    except (FileNotFoundError, ValueError) as exc:
        _emit_error(str(exc))
        return 2

    llm_enabled = bool(args.llm) if args.llm or args.no_llm else False
    llm_use_remote = args.llm_mode == "remote"
    if llm_enabled:
        try:
            _configure_llm_env(args.llm_mode)
        except FileNotFoundError as exc:
            _emit_error(str(exc))
            return 2
    top_k = max(1, int(args.top_k)) if args.top_k is not None else 5
    fallback_top_n = (
        max(1, int(args.fallback_top_n))
        if args.fallback_top_n is not None
        else 5
    )

    progress_renderer = TranslationCLIProgressRenderer()

    try:
        with SingleWordTranslationService.from_config(
            variants=variants,
            llm_enabled=llm_enabled,
            llm_use_remote=llm_use_remote,
        ) as service:
            outputs: list[dict[str, object]] = []
            if len(variants) > 1:
                progress_renderer.stage(
                    f"Running {len(variants)} translation variants: "
                    + ", ".join(str(variant) for variant in variants),
                    stage_id="variant_plan",
                )
            for index, variant in enumerate(variants, start=1):
                progress_renderer.stage(
                    f"Starting variant {variant} ({index}/{len(variants)})...",
                    stage_id="variant_start",
                    variant=variant,
                    variant_index=index,
                    variant_total=len(variants),
                )
                progress_renderer.start_heartbeat(
                    f"Translating word {word.upper()} for variant {variant}...",
                    stage_id="word_translation",
                    variant=variant,
                    variant_index=index,
                    variant_total=len(variants),
                )
                try:
                    result = service.translate_word(
                        word,
                        variants=[variant],
                        strategy=args.strategy,
                        top_k=top_k,
                        llm=llm_enabled,
                        llm_context=args.llm_context,
                        fallback_top_n=fallback_top_n,
                        evidence_mode=_resolve_evidence_mode(args.evidence_mode),
                        weight_enabled=bool(args.weight),
                        allow_whole_word=bool(args.allow_whole_word),
                        allow_dictionary=bool(args.allow_dictionary),
                        with_root_groups=bool(args.with_root_groups)
                        or bool(args.use_root_groups_for_ranking),
                        use_root_groups_for_ranking=bool(
                            args.use_root_groups_for_ranking
                        ),
                        speculative=bool(args.speculative),
                        speculative_compete=False,
                        speculative_profile=str(args.speculative_profile),
                        translation_profile=str(args.translation_profile),
                        progress_reporter=progress_renderer if llm_enabled else None,
                        required_segments=required_segments,
                    )
                finally:
                    progress_renderer.stop_heartbeat()
                outputs.append(
                    _build_output_payload(result, variant=variant, verbose=args.verbose)
                )
                progress_renderer.stage(
                    f"Completed variant {variant} ({index}/{len(variants)}).",
                    stage_id="variant_complete",
                    variant=variant,
                    variant_index=index,
                    variant_total=len(variants),
                )
    except FileNotFoundError as exc:
        _emit_error(str(exc))
        return 2
    except ValueError as exc:
        _emit_error(str(exc))
        return 2

    if not llm_enabled:
        progress_renderer.done()

    payload: dict[str, object] | list[dict[str, object]]
    if args.variant == "both":
        payload = outputs
    else:
        payload = outputs[0] if outputs else {}

    exit_code = _determine_exit_code(outputs)

    if args.format == "json":
        rendered = _render_json(payload, pretty=args.pretty)
        _emit_output(rendered, output_path=args.output)
    else:
        rendered = _format_text_report(
            payload,
            verbose=args.verbose,
            trace_filters=args.trace_filters,
        )
        _emit_output(rendered, output_path=args.output)

    return exit_code


def translate_phrase_from_args(args: argparse.Namespace) -> int:
    """Translate a phrase based on parsed CLI arguments."""
    phrase = (args.phrase or "").strip()
    if not phrase:
        _emit_error("Phrase must be a non-empty string.")
        return 2

    variants = _resolve_variants(args.variant)
    missing = _missing_db_paths(variants)
    if missing:
        _emit_error(
            "Missing insights database file(s): "
            + ", ".join(str(path) for path in missing)
        )
        return 2

    llm_enabled = bool(args.llm) if args.llm or args.no_llm else False
    llm_use_remote = args.llm_mode == "remote"
    if llm_enabled:
        try:
            _configure_llm_env(args.llm_mode)
        except FileNotFoundError as exc:
            _emit_error(str(exc))
            return 2

    top_k = max(1, int(args.top_k)) if args.top_k is not None else 3
    progress_renderer = TranslationCLIProgressRenderer()

    try:
        with PhraseTranslationService.from_config(
            variants=variants,
            llm_enabled=llm_enabled,
            llm_use_remote=llm_use_remote,
            memory_db=args.memory_db,
            use_memory=bool(args.use_memory),
            update_memory=bool(args.update_memory),
        ) as service:
            outputs: list[dict[str, object]] = []
            if len(variants) > 1:
                progress_renderer.stage(
                    f"Running {len(variants)} translation variants: "
                    + ", ".join(str(variant) for variant in variants),
                    stage_id="variant_plan",
                )
            for index, variant in enumerate(variants, start=1):
                progress_renderer.stage(
                    f"Starting variant {variant} ({index}/{len(variants)})...",
                    stage_id="variant_start",
                    variant=variant,
                    variant_index=index,
                    variant_total=len(variants),
                )
                progress_renderer.start_heartbeat(
                    f"Translating phrase for variant {variant}...",
                    stage_id="phrase_translation",
                    variant=variant,
                    variant_index=index,
                    variant_total=len(variants),
                )
                try:
                    result = service.translate_phrase(
                        phrase,
                        variants=[variant],
                        strategy=args.strategy,
                        top_k=top_k,
                        llm=llm_enabled,
                        llm_context=args.llm_context,
                        llm_unknown_context=bool(args.llm_unknown_context),
                        use_memory=bool(args.use_memory),
                        memory_update=bool(args.update_memory),
                        evidence_mode=_resolve_evidence_mode(args.evidence_mode),
                        weight_enabled=bool(args.weight),
                        allow_whole_word=bool(args.allow_whole_word),
                        allow_dictionary=bool(args.allow_dictionary),
                        with_root_groups=bool(args.with_root_groups)
                        or bool(args.use_root_groups_for_ranking),
                        use_root_groups_for_ranking=bool(
                            args.use_root_groups_for_ranking
                        ),
                        speculative=bool(args.speculative),
                        speculative_profile=str(args.speculative_profile),
                        translation_profile=str(args.translation_profile),
                        progress_reporter=progress_renderer,
                    )
                finally:
                    progress_renderer.stop_heartbeat()
                outputs.append(
                    _build_phrase_output_payload(
                        result,
                        variant=variant,
                        verbose=args.verbose,
                    )
                )
                progress_renderer.stage(
                    f"Completed variant {variant} ({index}/{len(variants)}).",
                    stage_id="variant_complete",
                    variant=variant,
                    variant_index=index,
                    variant_total=len(variants),
                )
    except FileNotFoundError as exc:
        _emit_error(str(exc))
        return 2
    except ValueError as exc:
        _emit_error(str(exc))
        return 2

    progress_renderer.done()

    payload: dict[str, object] | list[dict[str, object]]
    if args.variant == "both":
        payload = outputs
    else:
        payload = outputs[0] if outputs else {}

    exit_code = 0 if any(
        isinstance(output.get("chosen_parse"), dict) for output in outputs
    ) else 1

    if args.format == "json":
        rendered = _render_json(payload, pretty=args.pretty)
        _emit_output(rendered, output_path=args.output)
    else:
        rendered = _format_text_report(payload, verbose=args.verbose)
        _emit_output(rendered, output_path=args.output)

    return exit_code


def _normalize_word(word: str) -> str:
    """Normalize and validate the input word for translation.

    The translation pipeline expects uppercase alphabetic morphemes. Normalizing
    here ensures the rest of the pipeline can assume consistent casing and
    reject malformed inputs early, avoiding confusing downstream errors.
    """
    normalized = (word or "").strip().upper()
    if not normalized:
        raise ValueError("Word must be a non-empty string.")
    if not normalized.isalpha():
        raise ValueError("Word must contain only alphabetic characters (A-Z).")
    return normalized


def _flatten_required_segment_args(raw_values: object) -> list[str]:
    """Flatten repeatable argparse groups while tolerating direct test calls."""

    if not isinstance(raw_values, Sequence) or isinstance(raw_values, (str, bytes)):
        return []
    flattened: list[str] = []
    for value in raw_values:
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            flattened.extend(str(item) for item in value)
        else:
            flattened.append(str(value))
    return flattened


def _preflight_required_segments_from_config(
    constraints: Sequence[RequiredSegment],
    *,
    variants: Sequence[str],
    allow_dictionary: bool,
) -> dict[str, object]:
    """Run the required-root check without constructing heavy translation services."""

    if not constraints:
        return {
            "enabled": False,
            "constraints": [],
            "roots": {},
        }

    paths = get_config_paths()
    repository = InsightsRepository(
        solo_path=Path(paths["solo"]),
        debate_path=Path(paths["debate"]),
    )
    try:
        dictionary_entries = (
            load_dictionary(str(paths["dictionary"])) if allow_dictionary else []
        )
        return preflight_required_root_support(
            repository,
            constraints,
            variants=list(variants),
            dictionary_enabled=allow_dictionary,
            dictionary_entries=dictionary_entries,
        )
    finally:
        repository.close()


def _resolve_evidence_mode(
    raw_mode: str,
) -> SingleWordTranslationService.EvidenceMode:
    try:
        return SingleWordTranslationService.EvidenceMode(raw_mode)
    except ValueError as exc:
        raise ValueError(f"Unsupported evidence mode: {raw_mode}") from exc


def _parse_bool(value: str) -> bool:
    raw = value.strip().lower()
    if raw in {"1", "true", "yes", "y", "on"}:
        return True
    if raw in {"0", "false", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError("Expected a boolean value (true/false).")


def _sync_local_model_name_with_lm_studio(env_local: str) -> None:
    """Best-effort sync of LOCAL_MODEL_NAME with LM Studio's loaded model set.

    Translation startup should auto-heal stale local model identifiers without
    becoming fragile when LM Studio is unavailable. This helper keeps that
    behavior centralized so local and remote fallback flows remain consistent.
    """
    result = sync_local_model_name(env_path=env_local)
    if result.get("ok"):
        return
    reason = result.get("reason", "unknown")
    _emit_error(
        "Warning: could not auto-sync LOCAL_MODEL_NAME from LM Studio "
        f"({reason}); continuing with existing .env_local values."
    )


def _configure_llm_env(llm_mode: str) -> None:
    """Load environment variables required for LLM synthesis.

    Single-word translation supports optional LLM synthesis. We load the
    relevant environment file(s) here so the rest of the pipeline can remain
    model-agnostic and focus purely on the translation logic.
    """
    if llm_mode == "local":
        env_local = find_dotenv(".env_local")
        if not env_local:
            raise FileNotFoundError("Missing .env_local for local LLM configuration.")
        load_dotenv(env_local, override=True)
        _sync_local_model_name_with_lm_studio(env_local)
        load_dotenv(env_local, override=True)
        return

    env_remote = find_dotenv(".env_remote")
    if not env_remote:
        raise FileNotFoundError("Missing .env_remote for remote LLM configuration.")
    load_dotenv(env_remote, override=True)
    env_local = find_dotenv(".env_local")
    if env_local:
        load_dotenv(env_local, override=True)
        _sync_local_model_name_with_lm_studio(env_local)
        load_dotenv(env_local, override=True)
    else:
        _emit_error(
            "Warning: .env_local not found; remote fallback to a local LLM is disabled."
        )


def _resolve_variants(variant: str) -> list[str]:
    """Expand a variant selector into the concrete variant list.

    The ``both`` option is expanded to ``["solo", "debate"]`` to keep downstream
    code simple and consistent.
    """
    if variant == "both":
        return ["solo", "debate"]
    return [variant]


def _missing_db_paths(variants: Sequence[str]) -> list[Path]:
    """Return any insight database paths that are missing on disk.

    Missing databases are a hard failure for translation, so we preflight them
    up front to provide immediate, clear feedback.
    """
    paths = get_config_paths()
    missing: list[Path] = []
    for variant in variants:
        path = paths.get(variant)
        if path and not path.exists():
            missing.append(path)
    return missing


def _determine_exit_code(outputs: Sequence[dict[str, object]]) -> int:
    """Return exit codes for word translation.

    We intentionally mirror the task definitions:
    - ``0`` when evidence is found,
    - ``1`` when only FastText fallback evidence exists,
    - ``2`` for hard failures (handled earlier in the flow).
    """
    if not outputs:
        return 1

    def has_evidence(report: dict[str, object]) -> bool:
        evidence = report.get("evidence")
        if not isinstance(evidence, dict):
            return False
        keys = (
            "direct_clusters",
            "residual_semantics",
            "morph_hypotheses",
            "attested_definitions",
        )
        return any(evidence.get(key, 0) for key in keys)

    if all(not has_evidence(report) for report in outputs):
        return 1
    return 0


def _build_output_payload(
    result: dict[str, object], *, variant: str, verbose: bool = False
) -> dict[str, object]:
    """Normalize translation results into a CLI-friendly output payload.

    This step intentionally reshapes internal service output into a stable,
    documented schema so downstream consumers (text renderer, JSON output, tests)
    can rely on consistent keys.
    """
    evidence_raw = result.get("evidence")
    evidence: dict[str, object] = evidence_raw if isinstance(evidence_raw, dict) else {}
    senses: list[dict[str, object]] = []
    payload: dict[str, object] = {
        "word": result.get("word"),
        "variant": variant,
        "variants_queried": result.get("variants_queried", []),
        "strategy": result.get("strategy"),
        "evidence_mode": result.get("evidence_mode"),
        "weighting_enabled": result.get("weighting_enabled"),
        "dictionary_enabled": result.get("dictionary_enabled"),
        "translation_profile": result.get("translation_profile"),
        "timestamp": result.get("timestamp"),
        "llm_enabled": result.get("llm_enabled"),
        "llm_mode": result.get("llm_mode"),
        "llm_context": result.get("llm_context"),
        "required_segments": result.get("required_segments", []),
        "senses": senses,
        "evidence": evidence,
        "fallback_morphs": result.get("fallback_morphs", []),
        "consensus_synthesis": result.get("consensus_synthesis"),
        "speculative_hypotheses": result.get("speculative_hypotheses", []),
    }

    candidates_raw = result.get("candidates")
    candidates = candidates_raw if isinstance(candidates_raw, list) else []
    for candidate in candidates:
        if not isinstance(candidate, dict):
            continue
        morphs_raw = candidate.get("morphs")
        meanings_raw = candidate.get("meanings")
        warnings_raw = candidate.get("warnings")
        senses.append(
            {
                "rank": candidate.get("rank"),
                "variant": variant,
                "analysis_type": candidate.get("analysis_type"),
                "morphs": list(morphs_raw) if isinstance(morphs_raw, (list, tuple)) else [],
                "score": candidate.get("score"),
                "breakdown": candidate.get("breakdown"),
                "score_breakdown": candidate.get("score_breakdown"),
                "decision_trace": candidate.get("decision_trace"),
                "meanings": list(meanings_raw) if isinstance(meanings_raw, (list, tuple)) else [],
                "root_fnp_profiles": candidate.get("root_fnp_profiles"),
                "candidate_fnp_profile": candidate.get("candidate_fnp_profile"),
                "candidate_function_hypotheses": candidate.get("candidate_function_hypotheses"),
                "inferred_word_function": candidate.get("inferred_word_function"),
                "fnp_confidence": candidate.get("fnp_confidence"),
                "head_analysis": candidate.get("head_analysis"),
                "fnp_evidence": candidate.get("fnp_evidence"),
                "fnp_warnings": candidate.get("fnp_warnings"),
                "root_group_alignments": candidate.get("root_group_alignments", []),
                "synthesized_definition": candidate.get("synthesized_definition"),
                "concatenated_meanings": candidate.get("concatenated_meanings"),
                "best_estimations": candidate.get("best_estimations"),
                "confidence": candidate.get("confidence"),
                "warnings": list(warnings_raw) if isinstance(warnings_raw, (list, tuple)) else [],
            }
        )

    consensus_inputs = _build_consensus_inputs(senses)
    if consensus_inputs:
        payload["consensus_inputs"] = consensus_inputs

    _apply_residual_only_adjustment(payload)
    if _no_direct_evidence(evidence):
        payload[
            "message"
        ] = "No direct evidence found. Showing FastText neighbors as heuristic."

    diagnostics_raw = result.get("diagnostics")
    if isinstance(diagnostics_raw, dict):
        root_groups = diagnostics_raw.get("root_groups")
        if isinstance(root_groups, dict) and root_groups.get("enabled"):
            payload["root_groups"] = root_groups

    if verbose:
        payload["diagnostics"] = diagnostics_raw or {}

    return payload


def _build_phrase_output_payload(
    result: dict[str, object],
    *,
    variant: str,
    verbose: bool = False,
) -> dict[str, object]:
    """Normalize phrase translation results into a CLI-friendly payload."""
    payload: dict[str, object] = {
        "phrase": result.get("phrase"),
        "variant": variant,
        "variants_queried": result.get("variants_queried", []),
        "strategy": result.get("strategy"),
        "evidence_mode": result.get("evidence_mode"),
        "weighting_enabled": result.get("weighting_enabled"),
        "dictionary_enabled": result.get("dictionary_enabled"),
        "translation_profile": result.get("translation_profile"),
        "timestamp": result.get("timestamp"),
        "llm_enabled": result.get("llm_enabled"),
        "llm_mode": result.get("llm_mode"),
        "llm_context": result.get("llm_context"),
        "llm_unknown_context_enabled": result.get("llm_unknown_context_enabled"),
        "llm_unknown_context_applied": result.get("llm_unknown_context_applied"),
        "translation_memory_enabled": result.get("translation_memory_enabled"),
        "translation_memory_update_enabled": result.get(
            "translation_memory_update_enabled"
        ),
        "token_analyses": result.get("token_analyses", []),
        "parse_candidates": result.get("parse_candidates", []),
        "chosen_parse": result.get("chosen_parse"),
        "rendered_translation": result.get("rendered_translation"),
        "render_reasoning": result.get("render_reasoning"),
        "render_confidence": result.get("render_confidence"),
        "render_warnings": result.get("render_warnings", []),
        "lay_translation": result.get("lay_translation"),
        "lay_reasoning": result.get("lay_reasoning"),
        "lay_confidence": result.get("lay_confidence"),
        "poetic_translation": result.get("poetic_translation"),
        "poetic_reasoning": result.get("poetic_reasoning"),
        "poetic_confidence": result.get("poetic_confidence"),
        "contextual_lay_translation": result.get("contextual_lay_translation"),
        "contextual_lay_reasoning": result.get("contextual_lay_reasoning"),
        "contextual_lay_confidence": result.get("contextual_lay_confidence"),
        "contextual_poetic_translation": result.get("contextual_poetic_translation"),
        "contextual_poetic_reasoning": result.get("contextual_poetic_reasoning"),
        "contextual_poetic_confidence": result.get("contextual_poetic_confidence"),
        "contextual_selected_parse_rank": result.get("contextual_selected_parse_rank"),
        "interpretive_translation": result.get("interpretive_translation"),
        "interpretive_reasoning": result.get("interpretive_reasoning"),
        "interpretive_confidence": result.get("interpretive_confidence"),
        "lay_warnings": result.get("lay_warnings", []),
        "footnoted_translation": result.get("footnoted_translation"),
        "translation_footnotes": result.get("translation_footnotes", []),
        "lay_translation_mode": result.get("lay_translation_mode"),
        "memory_updates": result.get("memory_updates", []),
    }
    if verbose:
        payload["diagnostics"] = {
            "token_count": len(result.get("tokens", [])),
            "parse_candidate_count": len(result.get("parse_candidates", [])),
        }
    return payload


def _apply_residual_only_adjustment(payload: dict[str, object]) -> None:
    """Annotate residual-only matches with a caution note and lower confidence.

    Residual-only evidence indicates a weak link to established roots. We label
    these cases explicitly and reduce confidence to discourage over-interpretation.
    """
    evidence = payload.get("evidence")
    if not isinstance(evidence, dict):
        return
    if evidence.get("direct_clusters", 0) != 0:
        return
    if evidence.get("morph_hypotheses", 0) != 0:
        return
    if evidence.get("residual_semantics", 0) <= 0:
        return

    senses = payload.get("senses")
    if not isinstance(senses, list):
        return

    for sense in senses:
        if not isinstance(sense, dict):
            continue
        if sense.get("analysis_type") == "whole_word_anchor":
            continue
        meanings = sense.get("meanings") if isinstance(sense, dict) else None
        if not isinstance(meanings, list) or not meanings:
            continue
        if not all(
            isinstance(entry, dict) and entry.get("provenance") == "residual"
            for entry in meanings
        ):
            continue
        sense["provenance_note"] = "residual-only (observed as remainder)"
        confidence = sense.get("confidence")
        if isinstance(confidence, (int, float)):
            sense["confidence"] = max(0.0, min(1.0, float(confidence) - 0.2))


def _build_consensus_inputs(senses: list[dict[str, object]]) -> dict[str, object] | None:
    synthesized_definitions: list[dict[str, object]] = []
    concatenated_meanings: list[dict[str, object]] = []
    best_estimations: list[dict[str, object]] = []

    for sense in senses:
        if not isinstance(sense, dict):
            continue
        rank = sense.get("rank")
        synthesized = sense.get("synthesized_definition")
        concatenated = sense.get("concatenated_meanings")
        estimations = sense.get("best_estimations")

        if isinstance(synthesized, str) and synthesized:
            synthesized_definitions.append(
                {"rank": rank, "synthesized_definition": synthesized}
            )
        if isinstance(concatenated, str) and concatenated:
            concatenated_meanings.append(
                {"rank": rank, "concatenated_meanings": concatenated}
            )
        if isinstance(estimations, list) and estimations:
            best_estimations.append(
                {
                    "rank": rank,
                    "best_estimations": [
                        item for item in estimations if isinstance(item, str) and item
                    ],
                }
            )

    if not synthesized_definitions and not concatenated_meanings and not best_estimations:
        return None

    return {
        "synthesized_definitions": synthesized_definitions,
        "concatenated_meanings": concatenated_meanings,
        "best_estimations": best_estimations,
    }


def _no_direct_evidence(evidence: dict[str, object]) -> bool:
    """Return True when no direct evidence exists.

    Direct evidence includes clusters, residual semantics, accepted morph
    hypotheses, or attested glossary definitions. Without them we fall back to
    FastText neighbors.
    """
    keys = (
        "direct_clusters",
        "residual_semantics",
        "morph_hypotheses",
        "attested_definitions",
        "dictionary_morphs",
    )
    return not any(evidence.get(key, 0) for key in keys)


def _render_json(
    payload: dict[str, object] | list[dict[str, object]], *, pretty: bool
) -> str:
    """Render output payloads as JSON, optionally pretty-printed.

    JSON output is the canonical machine-readable format for this CLI, so we
    keep serialization centralized to avoid formatting drift.
    """
    if pretty:
        return json.dumps(payload, ensure_ascii=False, indent=2)
    return json.dumps(payload, ensure_ascii=False)


def _format_text_report(
    payload: dict[str, object] | list[dict[str, object]],
    *,
    verbose: bool = False,
    trace_filters: bool = False,
) -> str:
    """Render translation output in a human-readable, wrapped text format.

    This format is designed for terminal inspection: short labels, 80-column
    wrapping, and clear grouping by candidate rank.
    """
    if isinstance(payload, list):
        blocks = [
            _format_phrase_report(item, verbose=verbose)
            if isinstance(item, dict) and "phrase" in item
            else _format_variant_report(
                item,
                verbose=verbose,
                trace_filters=trace_filters,
            )
            for item in payload
        ]
        return "\n\n".join(blocks)
    if isinstance(payload, dict) and "phrase" in payload:
        return _format_phrase_report(payload, verbose=verbose)
    return _format_variant_report(payload, verbose=verbose, trace_filters=trace_filters)


def _source_detail_parts(payload: object) -> list[str]:
    """Normalize source identifiers for compact verbose provenance labels.

    Word and phrase reports both consume nested translation payloads. This
    helper lets them render the same cluster/run/root IDs without duplicating
    brittle dictionary-key checks in each report loop.
    """

    if not isinstance(payload, dict):
        return []

    parts: list[str] = []
    cluster_id = payload.get("source_cluster_id")
    if cluster_id is None:
        cluster_id = payload.get("cluster_id")
    if cluster_id is not None:
        parts.append(f"cluster #{cluster_id}")

    variant = payload.get("source_variant")
    if isinstance(variant, str) and variant.strip():
        parts.append(f"variant={variant.strip()}")

    run_id = payload.get("source_run_id")
    if isinstance(run_id, str) and run_id.strip():
        parts.append(f"run={run_id.strip()}")

    cluster_index = payload.get("source_cluster_index")
    if cluster_index is not None:
        parts.append(f"cluster_index={cluster_index}")

    root_ngram = payload.get("source_root_ngram")
    if isinstance(root_ngram, str) and root_ngram.strip():
        parts.append(f"root={root_ngram.strip()}")

    parent_word = payload.get("source_parent_word")
    if isinstance(parent_word, str) and parent_word.strip():
        parts.append(f"parent={parent_word.strip()}")

    group_index = payload.get("source_group_index")
    if group_index is not None:
        parts.append(f"group={group_index}")

    hypothesis_id = payload.get("source_hypothesis_id")
    if hypothesis_id is not None:
        parts.append(f"hypothesis #{hypothesis_id}")

    anchor = payload.get("source_anchor")
    if isinstance(anchor, str) and anchor.strip():
        parts.append(f"anchor={anchor.strip()}")

    return parts


def _source_detail_label(payload: object) -> str:
    """Render a stable one-line source provenance suffix for verbose reports."""

    return "; ".join(_source_detail_parts(payload))


def _format_variant_report(
    payload: dict[str, object],
    *,
    verbose: bool = False,
    trace_filters: bool = False,
) -> str:
    """Render a single-variant translation payload into a text report.

    The output emphasizes the evidence hierarchy: first the high-level summary,
    then candidate senses, then any FastText fallback neighbors.
    """
    lines: list[str] = []
    word = payload.get("word", "")
    variant = payload.get("variant", "")
    strategy = payload.get("strategy", "")
    llm_enabled = payload.get("llm_enabled", False)
    llm_mode = payload.get("llm_mode")
    llm_context = payload.get("llm_context")
    evidence_mode = payload.get("evidence_mode")
    weighting_enabled = payload.get("weighting_enabled")
    dictionary_enabled = payload.get("dictionary_enabled")
    llm_mode_label = llm_mode if llm_mode else "n/a"

    lines.append(f"Word: {word}")
    lines.append(f"Variant: {variant}")
    lines.append(f"Strategy: {strategy}")
    required_segments = payload.get("required_segments")
    if isinstance(required_segments, list) and required_segments:
        labels = []
        for raw_constraint in required_segments:
            if not isinstance(raw_constraint, dict):
                continue
            labels.append(
                f"{raw_constraint.get('segment', '?')}@"
                f"{raw_constraint.get('start', '?')}"
            )
        if labels:
            lines.append("Required segments: " + ", ".join(labels))
    if isinstance(evidence_mode, str) and evidence_mode:
        lines.append(f"Evidence mode: {evidence_mode}")
    if isinstance(weighting_enabled, bool):
        lines.append(f"Weighted scoring: {weighting_enabled}")
    if isinstance(dictionary_enabled, bool):
        lines.append(f"Dictionary exact matches: {dictionary_enabled}")
    lines.append(f"LLM enabled: {llm_enabled}")
    lines.append(f"LLM mode: {llm_mode_label}")
    if isinstance(llm_context, str) and llm_context:
        lines.append(f"LLM context: {llm_context}")

    message = payload.get("message")
    if isinstance(message, str) and message:
        lines.append(_wrap_text(message, indent=0))

    evidence = payload.get("evidence")
    if isinstance(evidence, dict):
        clusters = evidence.get("direct_clusters", 0)
        residuals = evidence.get("residual_semantics", 0)
        hypotheses = evidence.get("morph_hypotheses", 0)
        attestations = evidence.get("attested_definitions", 0)
        dictionary_morphs = evidence.get("dictionary_morphs", 0)
        lines.append(
            "Evidence: "
            f"clusters={clusters}, residuals={residuals}, hypotheses={hypotheses}, "
            f"attested={attestations}, dictionary={dictionary_morphs}"
        )

    senses = payload.get("senses")
    if isinstance(senses, list) and senses:
        for sense in senses:
            if not isinstance(sense, dict):
                continue
            rank = sense.get("rank")
            morphs_raw = sense.get("morphs")
            morphs_list = morphs_raw if isinstance(morphs_raw, list) else []
            morphs_str = " + ".join(str(m) for m in morphs_list)
            lines.append(f"\nRank {rank}: {morphs_str}")
            analysis_type = sense.get("analysis_type")
            if isinstance(analysis_type, str) and analysis_type:
                lines.append(f"Analysis type: {analysis_type}")
            score = sense.get("score")
            if isinstance(score, (int, float)):
                lines.append(f"Score: {score:.2f}")

            provenance_note = sense.get("provenance_note")
            if isinstance(provenance_note, str) and provenance_note:
                lines.append(_wrap_text(f"Note: {provenance_note}", indent=0))

            breakdown_raw = sense.get("breakdown")
            breakdown: dict[str, object] = (
                breakdown_raw if isinstance(breakdown_raw, dict) else {}
            )
            coverage = breakdown.get("coverage_ratio")
            residual = breakdown.get("residual_ratio")
            if isinstance(coverage, (int, float)) and isinstance(residual, (int, float)):
                lines.append(f"Coverage: {coverage:.2f} (residual {residual:.2f})")

            meanings = sense.get("meanings")
            if isinstance(meanings, list) and meanings:
                lines.append("Meanings:")
                for meaning in meanings:
                    if not isinstance(meaning, dict):
                        continue
                    morph = meaning.get("morph", "")
                    provenance = meaning.get("provenance", "unknown")
                    definition = meaning.get("definition") or "unknown"
                    provenance_label = str(provenance)
                    if verbose:
                        source_detail = _source_detail_label(meaning)
                        if source_detail:
                            provenance_label = f"{provenance_label}; {source_detail}"
                    line = f"{morph} ({provenance_label}): {definition}"
                    lines.append(_wrap_text(line, indent=2, bullet=True))
                    if verbose:
                        definition_trace = meaning.get("definition_trace")
                        if not isinstance(definition_trace, dict):
                            continue
                        selected_quality = definition_trace.get("selected_quality")
                        trace_bits = []
                        selected_source = definition_trace.get("selected_source")
                        if isinstance(selected_source, str) and selected_source.strip():
                            trace_bits.append(f"source={selected_source.strip()}")
                        trace_detail = _source_detail_label(
                            definition_trace.get("selected_source_detail")
                        )
                        if trace_detail:
                            trace_bits.append(trace_detail)
                        if isinstance(selected_quality, (int, float)):
                            trace_bits.append(f"q={float(selected_quality):.2f}")
                        if trace_bits:
                            lines.append(
                                _wrap_text(
                                    "Selected definition: " + "; ".join(trace_bits),
                                    indent=4,
                                )
                            )
                        semantic_core = definition_trace.get("selected_semantic_core")
                        if isinstance(semantic_core, list) and semantic_core:
                            lines.append(
                                _wrap_text(
                                    "Semantic core: "
                                    + "; ".join(str(item) for item in semantic_core),
                                    indent=4,
                                )
                            )
                        negative_contrast = definition_trace.get(
                            "selected_negative_contrast"
                        )
                        if isinstance(negative_contrast, list) and negative_contrast:
                            lines.append(
                                _wrap_text(
                                    "Negative contrast: "
                                    + "; ".join(str(item) for item in negative_contrast),
                                    indent=4,
                                )
                            )
                        runner_ups = definition_trace.get("runner_ups")
                        if isinstance(runner_ups, list) and runner_ups:
                            rendered_runner_ups: list[str] = []
                            for runner_up in runner_ups:
                                if not isinstance(runner_up, dict):
                                    continue
                                runner_definition = runner_up.get("definition")
                                if (
                                    not isinstance(runner_definition, str)
                                    or not runner_definition.strip()
                                ):
                                    continue
                                source_label = str(
                                    runner_up.get("source") or "unknown"
                                ).strip()
                                source_detail = _source_detail_label(runner_up)
                                quality = runner_up.get("quality")
                                details = [item for item in (source_label, source_detail) if item]
                                if isinstance(quality, (int, float)):
                                    details.append(f"q={float(quality):.2f}")
                                suffix = (
                                    " (" + ", ".join(details) + ")"
                                    if details
                                    else ""
                                )
                                rendered_runner_ups.append(
                                    runner_definition.strip() + suffix
                                )
                            if rendered_runner_ups:
                                lines.append(
                                    _wrap_text(
                                        "Definition runner-ups: "
                                        + "; ".join(rendered_runner_ups),
                                        indent=4,
                                    )
                                )

            synthesized = sense.get("synthesized_definition")
            concatenated = sense.get("concatenated_meanings")
            best_estimations = sense.get("best_estimations")
            if synthesized:
                lines.append(_wrap_text(f"Synthesized: {synthesized}", indent=0))
                if concatenated:
                    lines.append(_wrap_text(f"Concatenated: {concatenated}", indent=0))
            elif concatenated:
                lines.append(
                    _wrap_text(f"Concatenated meanings: {concatenated}", indent=0)
                )
            if isinstance(best_estimations, list) and best_estimations:
                lines.append("Best Estimations:")
                for estimation in best_estimations:
                    if not isinstance(estimation, str) or not estimation:
                        continue
                    lines.append(_wrap_text(estimation, indent=2, bullet=True))

            confidence = sense.get("confidence")
            if isinstance(confidence, (int, float)):
                lines.append(f"Confidence: {float(confidence):.2f}")

            if verbose:
                inferred_fnp = sense.get("inferred_word_function")
                fnp_confidence = sense.get("fnp_confidence")
                if isinstance(inferred_fnp, str) and inferred_fnp.strip():
                    label = f"FNP function: {inferred_fnp.strip()}"
                    if isinstance(fnp_confidence, (int, float)):
                        label += f" ({float(fnp_confidence):.2f})"
                    lines.append(_wrap_text(label, indent=0))
                fnp_warnings = sense.get("fnp_warnings")
                if isinstance(fnp_warnings, list) and fnp_warnings:
                    lines.append(
                        _wrap_text(
                            "FNP warnings: "
                            + "; ".join(str(item) for item in fnp_warnings),
                            indent=0,
                        )
                    )
                fnp_evidence = sense.get("fnp_evidence")
                if isinstance(fnp_evidence, list) and fnp_evidence:
                    lines.append("FNP evidence:")
                    for note in fnp_evidence[:4]:
                        if isinstance(note, str) and note.strip():
                            lines.append(_wrap_text(note.strip(), indent=2, bullet=True))

            warnings = sense.get("warnings")
            if isinstance(warnings, list) and warnings:
                lines.append(_wrap_text("Warnings: " + "; ".join(warnings), indent=0))
            if verbose:
                reasoning = sense.get("reasoning")
                if isinstance(reasoning, str) and reasoning:
                    lines.append(_wrap_text(f"Reasoning: {reasoning}", indent=0))
                score_breakdown = sense.get("score_breakdown")
                if isinstance(score_breakdown, dict):
                    components = score_breakdown.get("components")
                    if isinstance(components, dict) and components:
                        lines.append("Score breakdown:")
                        for key, payload in components.items():
                            if not isinstance(payload, dict):
                                continue
                            raw = payload.get("raw")
                            weighted = payload.get("weighted")
                            if isinstance(raw, (int, float)) and isinstance(
                                weighted, (int, float)
                            ):
                                line = f"{key}: raw={raw:.3f}, weighted={weighted:.3f}"
                                lines.append(_wrap_text(line, indent=2, bullet=True))
                    total = score_breakdown.get("total")
                    if isinstance(total, (int, float)):
                        lines.append(f"Score total: {total:.3f}")
    else:
        lines.append("No candidate decompositions found.")
        fallback = payload.get("fallback_morphs")
        if isinstance(fallback, list) and fallback:
            lines.append("Fallback morph hints:")
            for hint in fallback:
                if not isinstance(hint, dict):
                    continue
                morph = hint.get("morph")
                if not morph:
                    continue
                definition = hint.get("definition") or "unknown"
                coverage = hint.get("coverage_ratio")
                similarity = hint.get("fasttext_similarity")
                label = f"{morph}: {definition}"
                details: list[str] = []
                if isinstance(coverage, (int, float)):
                    details.append(f"coverage {float(coverage):.2f}")
                if isinstance(similarity, (int, float)):
                    details.append(f"fasttext {float(similarity):.2f}")
                if details:
                    label += f" ({', '.join(details)})"
                lines.append(_wrap_text(label, indent=2, bullet=True))

    if isinstance(evidence, dict):
        neighbors = evidence.get("fasttext_neighbors")
        if isinstance(neighbors, list) and neighbors:
            lines.append("FastText neighbors:")
            for neighbor in neighbors:
                if not isinstance(neighbor, dict):
                    continue
                word = neighbor.get("word")
                similarity = neighbor.get("similarity")
                if word is None:
                    continue
                label = f"{word}"
                if isinstance(similarity, (int, float)):
                    label += f" ({float(similarity):.2f})"
                lines.append(_wrap_text(label, indent=2, bullet=True))

    if verbose:
        diagnostics = payload.get("diagnostics")
        if isinstance(diagnostics, dict) and diagnostics:
            lines.append("Diagnostics:")
            fasttext = diagnostics.get("fasttext")
            if isinstance(fasttext, dict):
                model_path = fasttext.get("model_path")
                loaded = fasttext.get("loaded")
                vocab_size = fasttext.get("vocab_size")
                if model_path:
                    lines.append(_wrap_text(f"FastText model path: {model_path}", indent=2))
                if isinstance(loaded, bool):
                    lines.append(_wrap_text(f"FastText loaded: {loaded}", indent=2))
                if isinstance(vocab_size, int):
                    lines.append(_wrap_text(f"FastText vocab size: {vocab_size}", indent=2))
                vocab_sample = fasttext.get("vocab_sample")
                if isinstance(vocab_sample, list) and vocab_sample:
                    sample = ", ".join(str(item) for item in vocab_sample)
                    lines.append(
                        _wrap_text(f"FastText vocab sample: {sample}", indent=2)
                    )
            repository = diagnostics.get("repository")
            if isinstance(repository, dict):
                variants_available = repository.get("variants_available")
                if isinstance(variants_available, list) and variants_available:
                    available = ", ".join(str(item) for item in variants_available)
                    lines.append(
                        _wrap_text(f"Available variants: {available}", indent=2)
                    )

                variant_paths = repository.get("variant_paths")
                if isinstance(variant_paths, dict) and variant_paths:
                    lines.append(_wrap_text("Variant paths:", indent=2))
                    for variant_key, info in variant_paths.items():
                        if not isinstance(info, dict):
                            continue
                        path = info.get("path")
                        exists = info.get("exists")
                        path_info = f"{variant_key}: {path}"
                        if isinstance(exists, bool):
                            path_info += f" (exists={exists})"
                        lines.append(_wrap_text(path_info, indent=4))
            word_lookup = diagnostics.get("word_lookup")
            if isinstance(word_lookup, dict):
                lookup_word = word_lookup.get("word")
                lookup_variants = word_lookup.get("variants")
                counts = word_lookup.get("counts")
                if lookup_word:
                    lines.append(
                        _wrap_text(f"Evidence lookup word: {lookup_word}", indent=2)
                    )
                if isinstance(lookup_variants, list) and lookup_variants:
                    variant_list = ", ".join(str(item) for item in lookup_variants)
                    lines.append(
                        _wrap_text(
                            f"Evidence lookup variants: {variant_list}", indent=2
                        )
                    )
                if isinstance(counts, dict):
                    lines.append(_wrap_text("Evidence lookup counts:", indent=2))
                    for label, per_variant in counts.items():
                        if not isinstance(per_variant, dict):
                            continue
                        parts: list[str] = []
                        for variant_key, count in per_variant.items():
                            if count is None:
                                parts.append(f"{variant_key}=n/a")
                            else:
                                parts.append(f"{variant_key}={count}")
                        if parts:
                            lines.append(
                                _wrap_text(
                                    f"{label}: " + ", ".join(parts), indent=4
                                )
                            )
            parse_count = diagnostics.get("parse_count")
            if isinstance(parse_count, int):
                lines.append(
                    _wrap_text(f"Segmentation parses: {parse_count}", indent=2)
                )
            decomp_count = diagnostics.get("decomposition_count")
            if isinstance(decomp_count, int):
                lines.append(
                    _wrap_text(f"Decompositions built: {decomp_count}", indent=2)
                )
            extra_keys = diagnostics.get("extra_ngram_keys")
            extra_entries = diagnostics.get("extra_ngram_entries")
            if isinstance(extra_keys, int) and isinstance(extra_entries, int):
                lines.append(
                    _wrap_text(
                        f"Evidence ngrams: {extra_keys} keys ({extra_entries} entries)",
                        indent=2,
                    )
                )
            dict_keys = diagnostics.get("dictionary_ngram_keys")
            dict_entries = diagnostics.get("dictionary_ngram_entries")
            if isinstance(dict_keys, int) and isinstance(dict_entries, int):
                lines.append(
                    _wrap_text(
                        f"Dictionary ngrams: {dict_keys} keys ({dict_entries} entries)",
                        indent=2,
                    )
                )
            fallback_used = diagnostics.get("fallback_used")
            if isinstance(fallback_used, bool):
                lines.append(
                    _wrap_text(f"Dictionary fallback used: {fallback_used}", indent=2)
                )
            fallback_morphs = diagnostics.get("fallback_morphs")
            if isinstance(fallback_morphs, list) and fallback_morphs:
                sample = ", ".join(str(item) for item in fallback_morphs)
                lines.append(_wrap_text(f"Fallback morphs: {sample}", indent=2))
            blind_retranslation = diagnostics.get("blind_retranslation")
            if isinstance(blind_retranslation, dict):
                enabled = blind_retranslation.get("enabled")
                short_root_max_len = blind_retranslation.get("short_root_max_len")
                if isinstance(enabled, bool):
                    label = f"Blind retranslation: {enabled}"
                    if isinstance(short_root_max_len, int):
                        label += f" (short roots <= {short_root_max_len})"
                    lines.append(_wrap_text(label, indent=2))
                suppressed = blind_retranslation.get("suppressed")
                if isinstance(suppressed, list) and suppressed:
                    lines.append(_wrap_text("Blind-mode suppressions:", indent=2))
                    for item in suppressed:
                        if not isinstance(item, str) or not item:
                            continue
                        lines.append(_wrap_text(item, indent=4, bullet=True))
            substring_support = diagnostics.get("substring_support")
            if isinstance(substring_support, list) and substring_support:
                sample = ", ".join(str(item) for item in substring_support)
                lines.append(
                    _wrap_text(f"Substring support: {sample}", indent=2)
                )
            decomposition = diagnostics.get("decomposition")
            filtered_count = None
            if isinstance(decomposition, dict):
                generated = decomposition.get("generated")
                filtered = decomposition.get("filtered")
                selected = decomposition.get("selected")
                parts: list[str] = []
                if isinstance(generated, int):
                    parts.append(f"generated={generated}")
                if isinstance(filtered, int):
                    parts.append(f"filtered={filtered}")
                if isinstance(selected, int):
                    parts.append(f"selected={selected}")
                if parts:
                    lines.append(
                        _wrap_text(
                            "Decomposition pipeline: " + ", ".join(parts),
                            indent=2,
                        )
                    )
                if isinstance(filtered, int):
                    filtered_count = filtered
            hard_filters = diagnostics.get("hard_filters")
            if isinstance(hard_filters, dict):
                stage1 = hard_filters.get("stage1_dropped")
                stage2 = hard_filters.get("stage2_dropped")
                stage3 = hard_filters.get("stage3_dropped")
                dropped_parts: list[str] = []
                if isinstance(stage1, int):
                    dropped_parts.append(f"filter1={stage1}")
                if isinstance(stage2, int):
                    dropped_parts.append(f"filter2={stage2}")
                if isinstance(stage3, int):
                    dropped_parts.append(f"filter3={stage3}")
                if dropped_parts:
                    lines.append(
                        _wrap_text(
                            "Hard filter drops: " + ", ".join(dropped_parts),
                            indent=2,
                        )
                    )
                min_residual = hard_filters.get("min_residual_ratio")
                if isinstance(min_residual, (int, float)):
                    lines.append(
                        _wrap_text(
                            f"Hard filter min residual ratio: {float(min_residual):.3f}",
                            indent=2,
                        )
                    )
                max_attestation = hard_filters.get("max_attestation_score")
                if isinstance(max_attestation, int):
                    lines.append(
                        _wrap_text(
                            f"Hard filter max attestation score: {max_attestation}",
                            indent=2,
                        )
                    )
                unsupported = hard_filters.get("unsupported_morphs")
                if isinstance(unsupported, list) and unsupported:
                    sample = ", ".join(
                        f"{item.get('morph')} ({item.get('count')})"
                        for item in unsupported
                        if isinstance(item, dict)
                        and item.get("morph") is not None
                        and item.get("count") is not None
                    )
                    if sample:
                        lines.append(
                            _wrap_text(
                                f"Unsupported morphs (top): {sample}",
                                indent=2,
                            )
                        )
                dictionary_supported = hard_filters.get("dictionary_supported_morphs")
                if isinstance(dictionary_supported, list) and dictionary_supported:
                    sample = ", ".join(
                        f"{item.get('morph')} ({item.get('count')})"
                        for item in dictionary_supported
                        if isinstance(item, dict)
                        and item.get("morph") is not None
                        and item.get("count") is not None
                    )
                    if sample:
                        lines.append(
                            _wrap_text(
                                f"Dictionary-supported morphs: {sample}",
                                indent=2,
                            )
                        )
                attested_supported = hard_filters.get("attested_supported_morphs")
                if isinstance(attested_supported, list) and attested_supported:
                    sample = ", ".join(
                        f"{item.get('morph')} ({item.get('count')})"
                        for item in attested_supported
                        if isinstance(item, dict)
                        and item.get("morph") is not None
                        and item.get("count") is not None
                    )
                    if sample:
                        lines.append(
                            _wrap_text(
                                f"Attested-supported morphs: {sample}",
                                indent=2,
                            )
                        )
                traces = hard_filters.get("filter_traces")
                should_trace = trace_filters or (
                    isinstance(filtered_count, int) and filtered_count == 0
                )
                if (
                    should_trace
                    and isinstance(traces, list)
                    and traces
                ):
                    lines.append(_wrap_text("Filter traces:", indent=2))
                    for trace in traces:
                        if not isinstance(trace, dict):
                            continue
                        morphs_raw = trace.get("morphs")
                        morphs = (
                            " + ".join(str(m) for m in morphs_raw)
                            if isinstance(morphs_raw, list)
                            else ""
                        )
                        if morphs:
                            lines.append(_wrap_text(f"Decomposition: {morphs}", indent=4))
                        missing = trace.get("missing_morphs")
                        if isinstance(missing, list):
                            missing_label = ", ".join(str(m) for m in missing) or "none"
                            lines.append(
                                _wrap_text(f"Missing morphs: {missing_label}", indent=6)
                            )
                        support = trace.get("morph_support")
                        if isinstance(support, dict) and support:
                            pairs = ", ".join(
                                f"{key}={value}"
                                for key, value in support.items()
                            )
                            if pairs:
                                lines.append(
                                    _wrap_text(f"Support: {pairs}", indent=6)
                                )
                        residual = trace.get("residual_ratio")
                        if isinstance(residual, (int, float)):
                            lines.append(
                                _wrap_text(
                                    f"Residual ratio: {float(residual):.3f}",
                                    indent=6,
                                )
                            )
                        attestation = trace.get("attestation_score")
                        if isinstance(attestation, (int, float)):
                            lines.append(
                                _wrap_text(
                                    f"Attestation score: {float(attestation):.3f}",
                                    indent=6,
                                )
                            )
                        segments = trace.get("segments")
                        if isinstance(segments, list) and segments:
                            lines.append(_wrap_text("Segments:", indent=6))
                            for segment in segments:
                                if not isinstance(segment, dict):
                                    continue
                                ngram = segment.get("ngram")
                                canonical = segment.get("canonical")
                                label = " / ".join(
                                    part
                                    for part in [
                                        str(ngram) if ngram else "",
                                        str(canonical) if canonical else "",
                                    ]
                                    if part
                                )
                                if label:
                                    lines.append(
                                        _wrap_text(label, indent=8, bullet=True)
                                    )

    consensus = payload.get("consensus_synthesis")
    if isinstance(consensus, dict) and consensus:
        lines.append("\nConsensus synthesis:")
        definition = consensus.get("synthesized_definition")
        if isinstance(definition, str) and definition:
            lines.append(_wrap_text(f"Synthesized: {definition}", indent=0))
        consensus_inputs = payload.get("consensus_inputs")
        if isinstance(consensus_inputs, dict) and consensus_inputs:
            synthesized_inputs = consensus_inputs.get("synthesized_definitions")
            if isinstance(synthesized_inputs, list) and synthesized_inputs:
                lines.append("Consensus inputs (synthesized definitions):")
                for entry in synthesized_inputs:
                    if not isinstance(entry, dict):
                        continue
                    rank = entry.get("rank")
                    value = entry.get("synthesized_definition")
                    if isinstance(value, str) and value:
                        label = f"Rank {rank}: {value}" if rank else value
                        lines.append(_wrap_text(label, indent=2, bullet=True))
            concatenated_inputs = consensus_inputs.get("concatenated_meanings")
            if isinstance(concatenated_inputs, list) and concatenated_inputs:
                lines.append("Consensus inputs (concatenated meanings):")
                for entry in concatenated_inputs:
                    if not isinstance(entry, dict):
                        continue
                    rank = entry.get("rank")
                    value = entry.get("concatenated_meanings")
                    if isinstance(value, str) and value:
                        label = f"Rank {rank}: {value}" if rank else value
                        lines.append(_wrap_text(label, indent=2, bullet=True))
            best_inputs = consensus_inputs.get("best_estimations")
            if isinstance(best_inputs, list) and best_inputs:
                lines.append("Consensus inputs (best estimations):")
                for entry in best_inputs:
                    if not isinstance(entry, dict):
                        continue
                    rank = entry.get("rank")
                    values = entry.get("best_estimations")
                    if isinstance(values, list) and values:
                        label = f"Rank {rank}: " if rank else ""
                        label += ", ".join(
                            item for item in values if isinstance(item, str) and item
                        )
                        if label.strip():
                            lines.append(_wrap_text(label, indent=2, bullet=True))
        best_estimations = consensus.get("best_estimations")
        if isinstance(best_estimations, list) and best_estimations:
            lines.append("Best Estimations:")
            for estimation in best_estimations:
                if not isinstance(estimation, str) or not estimation:
                    continue
                lines.append(_wrap_text(estimation, indent=2, bullet=True))
        confidence = consensus.get("confidence")
        if isinstance(confidence, (int, float)):
            lines.append(f"Confidence: {float(confidence):.2f}")
        warnings = consensus.get("warnings")
        if isinstance(warnings, list) and warnings:
            lines.append(_wrap_text("Warnings: " + "; ".join(warnings), indent=0))

    return "\n".join(lines)


def _format_phrase_report(
    payload: dict[str, object],
    *,
    verbose: bool = False,
) -> str:
    """Render a phrase translation payload in a readable terminal format."""
    lines: list[str] = []
    lines.append(f"Phrase: {payload.get('phrase', '')}")
    lines.append(f"Variant: {payload.get('variant', '')}")
    lines.append(f"Strategy: {payload.get('strategy', '')}")
    dictionary_enabled = payload.get("dictionary_enabled")
    if isinstance(dictionary_enabled, bool):
        lines.append(f"Dictionary exact matches: {dictionary_enabled}")
    lines.append(f"Constrained render enabled: {payload.get('llm_enabled', False)}")
    lay_mode = payload.get("lay_translation_mode")
    if isinstance(lay_mode, str) and lay_mode:
        lines.append(f"Lay translation mode: {lay_mode}")

    rendered_translation = payload.get("rendered_translation")
    if isinstance(rendered_translation, str) and rendered_translation:
        lines.append(_wrap_text(f"Technical translation: {rendered_translation}", indent=0))

    render_confidence = payload.get("render_confidence")
    if isinstance(render_confidence, (int, float)):
        lines.append(f"Technical confidence: {float(render_confidence):.2f}")

    render_reasoning = payload.get("render_reasoning")
    if isinstance(render_reasoning, str) and render_reasoning:
        lines.append(_wrap_text(f"Technical reasoning: {render_reasoning}", indent=0))

    lay_translation = payload.get("lay_translation")
    if isinstance(lay_translation, str) and lay_translation:
        lines.append(_wrap_text(f"Lay translation: {lay_translation}", indent=0))

    lay_confidence = payload.get("lay_confidence")
    if isinstance(lay_confidence, (int, float)):
        lines.append(f"Lay confidence: {float(lay_confidence):.2f}")

    lay_reasoning = payload.get("lay_reasoning")
    if isinstance(lay_reasoning, str) and lay_reasoning:
        lines.append(_wrap_text(f"Lay reasoning: {lay_reasoning}", indent=0))

    poetic_translation = payload.get("poetic_translation")
    if not isinstance(poetic_translation, str) or not poetic_translation:
        poetic_translation = payload.get("interpretive_translation")
    if isinstance(poetic_translation, str) and poetic_translation:
        lines.append(
            _wrap_text(
                f"Poetic translation: {poetic_translation}",
                indent=0,
            )
        )

    poetic_confidence = payload.get("poetic_confidence")
    if not isinstance(poetic_confidence, (int, float)):
        poetic_confidence = payload.get("interpretive_confidence")
    if isinstance(poetic_confidence, (int, float)):
        lines.append(f"Poetic confidence: {float(poetic_confidence):.2f}")

    poetic_reasoning = payload.get("poetic_reasoning")
    if not isinstance(poetic_reasoning, str) or not poetic_reasoning:
        poetic_reasoning = payload.get("interpretive_reasoning")
    if isinstance(poetic_reasoning, str) and poetic_reasoning:
        lines.append(
            _wrap_text(f"Poetic reasoning: {poetic_reasoning}", indent=0)
        )

    contextual_selected_parse_rank = payload.get("contextual_selected_parse_rank")
    contextual_lay = payload.get("contextual_lay_translation")
    contextual_poetic = payload.get("contextual_poetic_translation")
    if isinstance(contextual_lay, str) and contextual_lay:
        if isinstance(contextual_selected_parse_rank, int) and contextual_selected_parse_rank > 0:
            lines.append(
                f"Contextual parse selection (rank 1..3): {contextual_selected_parse_rank}"
            )
        lines.append(
            _wrap_text(
                f"Contextual lay translation: {contextual_lay}",
                indent=0,
            )
        )
    contextual_lay_confidence = payload.get("contextual_lay_confidence")
    if isinstance(contextual_lay_confidence, (int, float)):
        lines.append(f"Contextual lay confidence: {float(contextual_lay_confidence):.2f}")
    contextual_lay_reasoning = payload.get("contextual_lay_reasoning")
    if isinstance(contextual_lay_reasoning, str) and contextual_lay_reasoning:
        lines.append(
            _wrap_text(
                f"Contextual lay reasoning: {contextual_lay_reasoning}",
                indent=0,
            )
        )
    if isinstance(contextual_poetic, str) and contextual_poetic:
        lines.append(
            _wrap_text(
                f"Contextual poetic translation: {contextual_poetic}",
                indent=0,
            )
        )
    contextual_poetic_confidence = payload.get("contextual_poetic_confidence")
    if isinstance(contextual_poetic_confidence, (int, float)):
        lines.append(
            f"Contextual poetic confidence: {float(contextual_poetic_confidence):.2f}"
        )
    contextual_poetic_reasoning = payload.get("contextual_poetic_reasoning")
    if isinstance(contextual_poetic_reasoning, str) and contextual_poetic_reasoning:
        lines.append(
            _wrap_text(
                f"Contextual poetic reasoning: {contextual_poetic_reasoning}",
                indent=0,
            )
        )

    chosen_parse = payload.get("chosen_parse")
    if isinstance(chosen_parse, dict):
        lines.append("Chosen parse:")
        score = chosen_parse.get("score")
        if isinstance(score, (int, float)):
            lines.append(_wrap_text(f"Score: {float(score):.2f}", indent=2))
        skeleton = chosen_parse.get("translation_skeleton")
        if isinstance(skeleton, str) and skeleton:
            lines.append(_wrap_text(f"Skeleton: {skeleton}", indent=2))
        relations = chosen_parse.get("relations")
        if isinstance(relations, list) and relations:
            lines.append(_wrap_text("Relations:", indent=2))
            for relation in relations:
                if not isinstance(relation, dict):
                    continue
                label = (
                    f"{relation.get('left_index')}->{relation.get('right_index')}: "
                    f"{relation.get('relation')} ({relation.get('direction')})"
                )
                lines.append(_wrap_text(label, indent=4, bullet=True))
        grammar_score = chosen_parse.get("grammar_score")
        if isinstance(grammar_score, (int, float)):
            lines.append(_wrap_text(f"FNP grammar score: {float(grammar_score):.2f}", indent=2))
        grammar_evidence = chosen_parse.get("grammar_evidence")
        if isinstance(grammar_evidence, list) and grammar_evidence:
            lines.append(_wrap_text("FNP grammar evidence:", indent=2))
            for note in grammar_evidence[:4]:
                if isinstance(note, str) and note.strip():
                    lines.append(_wrap_text(note.strip(), indent=4, bullet=True))
        grammar_warnings = chosen_parse.get("grammar_warnings")
        if isinstance(grammar_warnings, list) and grammar_warnings:
            lines.append(
                _wrap_text(
                    "FNP grammar warnings: "
                    + "; ".join(str(item) for item in grammar_warnings[:4]),
                    indent=2,
                )
            )

    if verbose:
        token_analyses = payload.get("token_analyses")
        if isinstance(token_analyses, list) and token_analyses:
            lines.append("Token analyses:")
            for token_payload in token_analyses:
                if not isinstance(token_payload, dict):
                    continue
                token = token_payload.get("token", "")
                lines.append(_wrap_text(f"{token}:", indent=2))
                for candidate in token_payload.get("candidates", []):
                    if not isinstance(candidate, dict):
                        continue
                    chosen_suffix = " [chosen parse]" if candidate.get("chosen_in_parse") else ""
                    label = (
                        f"rank={candidate.get('rank')} "
                        f"type={candidate.get('analysis_type')} "
                        f"role={candidate.get('role_hint')} "
                        f"definition={candidate.get('definition') or '[' + str(token) + ']'}"
                        f"{chosen_suffix}"
                    )
                    lines.append(_wrap_text(label, indent=4, bullet=True))
                    fnp_function = candidate.get("fnp_function")
                    fnp_confidence = candidate.get("fnp_confidence")
                    if isinstance(fnp_function, str) and fnp_function.strip():
                        fnp_line = f"FNP: {fnp_function.strip()}"
                        if isinstance(fnp_confidence, (int, float)):
                            fnp_line += f" ({float(fnp_confidence):.2f})"
                        lines.append(_wrap_text(fnp_line, indent=6))
                    fnp_warnings = candidate.get("fnp_warnings")
                    if isinstance(fnp_warnings, list) and fnp_warnings:
                        lines.append(
                            _wrap_text(
                                "FNP warnings: "
                                + "; ".join(str(item) for item in fnp_warnings[:3]),
                                indent=6,
                            )
                        )
                    morphs_raw = candidate.get("morphs")
                    if isinstance(morphs_raw, list):
                        morphs = [
                            str(morph).strip()
                            for morph in morphs_raw
                            if isinstance(morph, str) and str(morph).strip()
                        ]
                        if morphs:
                            lines.append(
                                _wrap_text(
                                    "Decomposition: " + " + ".join(morphs),
                                    indent=6,
                                )
                            )
                    morph_sources = candidate.get("morph_sources")
                    if isinstance(morph_sources, list) and morph_sources:
                        rendered_sources: list[str] = []
                        for source in morph_sources:
                            if not isinstance(source, dict):
                                continue
                            morph = str(source.get("morph") or "").strip()
                            if not morph:
                                continue
                            provenance = str(source.get("provenance") or "unknown").strip()
                            source_detail = _source_detail_label(source)
                            definition = source.get("definition")
                            quality = source.get("selected_quality")
                            label = morph
                            details = [item for item in (provenance, source_detail) if item]
                            if isinstance(quality, (int, float)):
                                details.append(f"q={float(quality):.2f}")
                            if details:
                                label += " (" + "; ".join(details) + ")"
                            if isinstance(definition, str) and definition.strip():
                                label += f": {definition.strip()}"
                            rendered_sources.append(label)
                        if rendered_sources:
                            lines.append(_wrap_text("Morph sources:", indent=6))
                            for source_line in rendered_sources:
                                lines.append(
                                    _wrap_text(source_line, indent=8, bullet=True)
                                )
                    definition_trace = candidate.get("definition_trace")
                    if isinstance(definition_trace, dict):
                        selected_source = definition_trace.get("selected_source")
                        if isinstance(selected_source, str) and selected_source.strip():
                            source_detail = _source_detail_label(
                                definition_trace.get("selected_source_detail")
                            )
                            selected_label = selected_source.strip()
                            if source_detail:
                                selected_label = f"{selected_label} ({source_detail})"
                            lines.append(
                                _wrap_text(
                                    f"Selected source: {selected_label}",
                                    indent=6,
                                )
                            )
                        surface_gloss = definition_trace.get("surface_gloss")
                        if isinstance(surface_gloss, str) and surface_gloss.strip():
                            gloss_strategy = str(
                                definition_trace.get("surface_gloss_strategy") or "unknown"
                            ).strip()
                            lines.append(
                                _wrap_text(
                                    f"Surface gloss: {surface_gloss.strip()} ({gloss_strategy})",
                                    indent=6,
                                )
                            )
                        raw_selected_definition = definition_trace.get("raw_selected_definition")
                        if (
                            isinstance(raw_selected_definition, str)
                            and raw_selected_definition.strip()
                            and raw_selected_definition.strip()
                            != str(definition_trace.get("surface_gloss") or "").strip()
                        ):
                            lines.append(
                                _wrap_text(
                                    f"Raw selected definition: {raw_selected_definition.strip()}",
                                    indent=6,
                                )
                            )
                        semantic_core = definition_trace.get("selected_semantic_core")
                        if isinstance(semantic_core, list) and semantic_core:
                            lines.append(
                                _wrap_text(
                                    "Semantic core: " + "; ".join(str(item) for item in semantic_core),
                                    indent=6,
                                )
                            )
                        bundle_surface_candidates = definition_trace.get("bundle_surface_candidates")
                        if isinstance(bundle_surface_candidates, list) and bundle_surface_candidates:
                            lines.append(
                                _wrap_text(
                                    "Bundle surface candidates: "
                                    + "; ".join(str(item) for item in bundle_surface_candidates),
                                    indent=6,
                                )
                            )
                        bundle_selection_reason = definition_trace.get("bundle_selection_reason")
                        if isinstance(bundle_selection_reason, str) and bundle_selection_reason.strip():
                            lines.append(
                                _wrap_text(
                                    "Bundle selection: " + bundle_selection_reason.strip(),
                                    indent=6,
                                )
                            )
                        negative_contrast = definition_trace.get("selected_negative_contrast")
                        if isinstance(negative_contrast, list) and negative_contrast:
                            lines.append(
                                _wrap_text(
                                    "Negative contrast: "
                                    + "; ".join(str(item) for item in negative_contrast),
                                    indent=6,
                                )
                            )
                        runner_ups = definition_trace.get("runner_ups")
                        if isinstance(runner_ups, list) and runner_ups:
                            rendered_runner_ups: list[str] = []
                            for runner_up in runner_ups:
                                if not isinstance(runner_up, dict):
                                    continue
                                definition = runner_up.get("definition")
                                source = runner_up.get("source")
                                quality = runner_up.get("quality")
                                if not isinstance(definition, str) or not definition.strip():
                                    continue
                                label_bits = [definition.strip()]
                                if isinstance(source, str) and source.strip():
                                    source_label = source.strip()
                                    source_detail = _source_detail_label(runner_up)
                                    if source_detail:
                                        source_label = f"{source_label}; {source_detail}"
                                    label_bits.append(source_label)
                                if isinstance(quality, (int, float)):
                                    label_bits.append(f"q={float(quality):.2f}")
                                rendered_runner_ups.append(" (" + ", ".join(label_bits[1:]) + ")" if len(label_bits) > 1 else "")
                                rendered_runner_ups[-1] = label_bits[0] + rendered_runner_ups[-1]
                            if rendered_runner_ups:
                                lines.append(
                                    _wrap_text(
                                        "Runner-ups: " + "; ".join(rendered_runner_ups),
                                        indent=6,
                                    )
                                )
                        suppressed = definition_trace.get("suppressed")
                        if isinstance(suppressed, list) and suppressed:
                            lines.append(
                                _wrap_text(
                                    "Suppressed: " + "; ".join(str(item) for item in suppressed),
                                    indent=6,
                                )
                            )
                        negative_contrast_penalties = definition_trace.get("negative_contrast_penalties")
                        if (
                            isinstance(negative_contrast_penalties, list)
                            and negative_contrast_penalties
                        ):
                            lines.append(
                                _wrap_text(
                                    "Negative-contrast penalties: "
                                    + "; ".join(str(item) for item in negative_contrast_penalties),
                                    indent=6,
                                )
                            )
                        meta_rejections = definition_trace.get("meta_linguistic_rejections")
                        if isinstance(meta_rejections, list) and meta_rejections:
                            lines.append(
                                _wrap_text(
                                    "Meta-linguistic rejections: "
                                    + "; ".join(str(item) for item in meta_rejections),
                                    indent=6,
                                )
                            )
                        blind_mode_rescue_note = definition_trace.get("blind_mode_rescue_note")
                        if isinstance(blind_mode_rescue_note, str) and blind_mode_rescue_note.strip():
                            lines.append(
                                _wrap_text(
                                    "Blind-mode rescue: " + blind_mode_rescue_note.strip(),
                                    indent=6,
                                )
                            )
                        selection_reason = definition_trace.get("selection_reason")
                        if isinstance(selection_reason, str) and selection_reason.strip():
                            lines.append(
                                _wrap_text(
                                    "Why this won: " + selection_reason.strip(),
                                    indent=6,
                                )
                            )
                    warnings = candidate.get("warnings")
                    if isinstance(warnings, list) and warnings:
                        lines.append(
                            _wrap_text(
                                "Warnings: " + "; ".join(str(item) for item in warnings),
                                indent=6,
                            )
                        )
            lines.append("Token decision table:")
            for token_payload in token_analyses:
                if not isinstance(token_payload, dict):
                    continue
                token_label = str(token_payload.get("token") or "").upper()
                phrase_candidates_raw = token_payload.get("candidates")
                phrase_candidates = (
                    phrase_candidates_raw
                    if isinstance(phrase_candidates_raw, list)
                    else []
                )
                if not phrase_candidates:
                    continue
                chosen_candidate = next(
                    (
                        candidate
                        for candidate in phrase_candidates
                        if isinstance(candidate, dict)
                        and candidate.get("chosen_in_parse")
                    ),
                    None,
                )
                if chosen_candidate is None:
                    chosen_candidate = next(
                        (
                            candidate
                            for candidate in phrase_candidates
                            if isinstance(candidate, dict)
                        ),
                        None,
                    )
                if not isinstance(chosen_candidate, dict):
                    continue
                runner_up_candidate = next(
                    (
                        candidate
                        for candidate in phrase_candidates
                        if isinstance(candidate, dict)
                        and candidate is not chosen_candidate
                    ),
                    None,
                )
                chosen_word_candidate = _match_word_candidate_for_phrase_candidate(
                    token_payload,
                    chosen_candidate,
                )
                runner_word_candidate = (
                    _match_word_candidate_for_phrase_candidate(
                        token_payload,
                        runner_up_candidate,
                    )
                    if isinstance(runner_up_candidate, dict)
                    else None
                )
                chosen_trace = (
                    chosen_word_candidate.get("decision_trace")
                    if isinstance(chosen_word_candidate, dict)
                    else None
                )
                chosen_trace = chosen_trace if isinstance(chosen_trace, dict) else {}
                runner_trace = (
                    runner_word_candidate.get("decision_trace")
                    if isinstance(runner_word_candidate, dict)
                    else None
                )
                runner_trace = runner_trace if isinstance(runner_trace, dict) else {}

                summary = (
                    f"{token_label}: win "
                    f"{_candidate_morph_label(chosen_candidate)}"
                )
                decision_score = chosen_trace.get("decision_score")
                if isinstance(decision_score, (int, float)):
                    summary += f" ({float(decision_score):.3f})"
                if isinstance(runner_up_candidate, dict):
                    summary += f" over {_candidate_morph_label(runner_up_candidate)}"
                    runner_score = runner_trace.get("decision_score")
                    if isinstance(runner_score, (int, float)):
                        summary += f" ({float(runner_score):.3f})"
                runner_delta = chosen_trace.get("runner_up_score_delta")
                if isinstance(runner_delta, (int, float)):
                    summary += f" | delta {float(runner_delta):.3f}"
                lines.append(_wrap_text(summary, indent=2, bullet=True))

                selection_reason = chosen_trace.get("selection_reason")
                if isinstance(selection_reason, str) and selection_reason.strip():
                    lines.append(
                        _wrap_text(
                            "Winner rationale: " + selection_reason.strip(),
                            indent=6,
                        )
                    )
                rejection_reason = runner_trace.get("rejection_reason")
                if isinstance(rejection_reason, str) and rejection_reason.strip():
                    lines.append(
                        _wrap_text(
                            "Runner-up rejection: " + rejection_reason.strip(),
                            indent=6,
                        )
                    )

    memory_updates = payload.get("memory_updates")
    if isinstance(memory_updates, list) and memory_updates:
        lines.append("Memory updates:")
        for update in memory_updates:
            if not isinstance(update, dict):
                continue
            display_gloss = (
                update.get("best_gloss")
                or update.get("display_gloss")
                or "[unresolved]"
            )
            label = (
                f"{update.get('word')}: {display_gloss} "
                f"(confidence {float(update.get('confidence') or 0.0):.2f}, "
                f"evidence {int(update.get('evidence_count') or 0)})"
            )
            display_note = str(update.get("display_note") or "").strip()
            if display_note:
                label += f" [{display_note}]"
            lines.append(_wrap_text(label, indent=2, bullet=True))

    warnings = payload.get("render_warnings")
    if isinstance(warnings, list) and warnings:
        lines.append(_wrap_text("Technical warnings: " + "; ".join(str(item) for item in warnings), indent=0))

    lay_warnings = payload.get("lay_warnings")
    if isinstance(lay_warnings, list) and lay_warnings:
        lines.append(_wrap_text("Lay warnings: " + "; ".join(str(item) for item in lay_warnings), indent=0))

    footnoted_translation = payload.get("footnoted_translation")
    translation_footnotes = payload.get("translation_footnotes")
    if (
        isinstance(footnoted_translation, str)
        and footnoted_translation.strip()
        and isinstance(translation_footnotes, list)
        and translation_footnotes
    ):
        lines.append(_wrap_text(f"Final translation: {footnoted_translation.strip()}", indent=0))
        for footnote in translation_footnotes:
            if not isinstance(footnote, dict):
                continue
            index = footnote.get("index")
            source_token = footnote.get("source_token")
            rendered_text = footnote.get("rendered_text")
            explanation = footnote.get("explanation")
            if not isinstance(index, int) or not isinstance(explanation, str):
                continue
            prefix = f"[^{index}]: "
            if isinstance(source_token, str) and source_token.strip():
                prefix += f'"{source_token.strip()}"'
                if isinstance(rendered_text, str) and rendered_text.strip():
                    prefix += f' rendered as "{rendered_text.strip()}". '
                else:
                    prefix += ". "
            lines.append(_wrap_text(prefix + explanation.strip(), indent=0))

    return "\n".join(lines)


def _candidate_morph_label(candidate: dict[str, object]) -> str:
    """Render a candidate's morph decomposition in compact `A + B + C` form."""

    morphs = candidate.get("morphs")
    if not isinstance(morphs, list) or not morphs:
        return "[unknown]"
    parts = [str(morph).upper() for morph in morphs if str(morph).strip()]
    return " + ".join(parts) if parts else "[unknown]"


def _match_word_candidate_for_phrase_candidate(
    token_payload: dict[str, object],
    phrase_candidate: dict[str, object] | None,
) -> dict[str, object] | None:
    """Map a phrase-level candidate back to the source word-level candidate.

    The phrase payload keeps two representations for each token:
    - phrase candidates that include parse-level annotations (`chosen_in_parse`)
    - the underlying single-word result (`word_result.candidates`) that carries
      decomposition decision traces.

    Matching these records keeps the verbose token decision table grounded in
    the same ranking math that selected the candidate.
    """

    if not isinstance(phrase_candidate, dict):
        return None
    word_result = token_payload.get("word_result")
    if not isinstance(word_result, dict):
        return None
    word_candidates_raw = word_result.get("candidates")
    word_candidates = word_candidates_raw if isinstance(word_candidates_raw, list) else []
    phrase_rank = phrase_candidate.get("rank")
    phrase_type = str(phrase_candidate.get("analysis_type") or "")
    phrase_morphs_raw = phrase_candidate.get("morphs")
    phrase_morphs = (
        tuple(str(morph) for morph in phrase_morphs_raw)
        if isinstance(phrase_morphs_raw, list)
        else tuple()
    )
    for word_candidate in word_candidates:
        if not isinstance(word_candidate, dict):
            continue
        word_rank = word_candidate.get("rank")
        word_type = str(word_candidate.get("analysis_type") or "")
        word_morphs_raw = word_candidate.get("morphs")
        word_morphs = (
            tuple(str(morph) for morph in word_morphs_raw)
            if isinstance(word_morphs_raw, list)
            else tuple()
        )
        if (
            isinstance(phrase_rank, int)
            and isinstance(word_rank, int)
            and phrase_rank != word_rank
        ):
            continue
        if phrase_type and word_type and phrase_type != word_type:
            continue
        if phrase_morphs and word_morphs and phrase_morphs != word_morphs:
            continue
        return word_candidate
    return None


def _wrap_text(text: str, *, indent: int, bullet: bool = False) -> str:
    """Wrap long strings to ~80 columns with optional bullet formatting.

    Consistent wrapping keeps terminal output readable and avoids jagged lines
    when definitions or warnings are verbose.
    """
    prefix = " " * indent
    if bullet:
        prefix = " " * indent + "- "
        subsequent = " " * (indent + 2)
    else:
        subsequent = prefix
    return textwrap.fill(
        text,
        width=80,
        initial_indent=prefix,
        subsequent_indent=subsequent,
    )


def _emit_output(content: str, *, output_path: Path | None, newline: bool = True) -> None:
    """Write output to a file or stdout, ensuring a trailing newline.

    Output files intentionally include a trailing newline for POSIX friendliness.
    """
    if output_path:
        suffix = "\n" if newline else ""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(content + suffix, encoding="utf-8")
    else:
        print(content)


def _emit_error(message: str) -> None:
    """Send an error message to stderr without raising an exception.

    Error output is kept simple so shell users can redirect or capture it
    without parsing structured payloads.
    """
    print(message, file=sys.stderr)


def _resolve_text(args: argparse.Namespace) -> str:
    """Resolve interpret-text input from --text, --input-file, or stdin.

    Interpretation supports both short command-line strings and longer input
    files. If neither is provided, stdin is used as a fallback for piped input.
    """
    if args.text:
        return args.text
    if args.input_file:
        if str(args.input_file) == "-":
            return sys.stdin.read()
        try:
            return args.input_file.read_text(encoding="utf-8")
        except FileNotFoundError as exc:
            raise SystemExit(f"Input file not found: {exc.filename}") from exc
    if not sys.stdin.isatty():
        return sys.stdin.read()
    raise SystemExit("Provide --text, --input-file, or pipe text via stdin.")


def _dedupe_variants(variants: list[str] | None) -> list[str] | None:
    """Return an ordered, deduplicated list of variants.

    Deduplication prevents repeated DB hits when the user supplies the same
    ``--variant`` flag more than once.
    """
    if not variants:
        return None
    seen = set()
    deduped: list[str] = []
    for variant in variants:
        if variant not in seen:
            seen.add(variant)
            deduped.append(variant)
    return deduped


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
