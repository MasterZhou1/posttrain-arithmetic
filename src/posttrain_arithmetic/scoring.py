"""Strict math and code verification scorers (Section 3.1, Section 6.3, Appendix A).

* Math: strict ``math-verify`` boxed/expression verification with ``no_fallback``
  and a POSIX deadline guard (used identically in RLVR training and evaluation).
* Code: binary unit-test verification built on ``verl``'s ``prime_code`` sandbox
  pinned to ``fork`` multiprocessing (Section 6.3 cross-domain code RLVR).
"""

from __future__ import annotations

import json
import multiprocessing
import os
import re
import signal
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

_BOXED_RE = re.compile(r"\\(?:boxed|fbox)\s*\{")
CODE_DATA_SOURCES = frozenset(("apps", "taco", "codecontests", "codeforces"))
CODE_TEST_TIMEOUT_SECONDS = 5


@dataclass(frozen=True)
class MathScore:
    """Result from strict math verification."""

    score: float
    status: str
    boxed_present: bool


class _DeadlineExceeded(BaseException):
    pass


@contextmanager
def _posix_deadline(seconds: float) -> Iterator[None]:
    if os.name != "posix" or not hasattr(signal, "setitimer"):
        yield
        return

    def _raise(_signum: int, _frame: object) -> None:
        raise _DeadlineExceeded()

    prev_handler = signal.getsignal(signal.SIGALRM)
    signal.signal(signal.SIGALRM, _raise)
    signal.setitimer(signal.ITIMER_REAL, seconds, 0.0)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0, 0.0)
        signal.signal(signal.SIGALRM, prev_handler)


def score_math_response(
    solution: str,
    ground_truth: str,
    *,
    deadline_seconds: float = 2.0,
) -> MathScore:
    """Verify a model math response against ``ground_truth`` with strict ``math-verify``."""
    from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse, verify

    boxed_present = bool(_BOXED_RE.search(solution))
    try:
        with _posix_deadline(deadline_seconds):
            gold = parse(
                f"\\boxed{{{ground_truth.strip()}}}",
                [LatexExtractionConfig()],
                fallback_mode="no_fallback",
                extraction_mode="first_match",
                parsing_timeout=None,
                raise_on_error=True,
            )
            if not gold:
                return MathScore(0.0, "gold_parse", boxed_present)
            pred = parse(
                solution,
                [ExprExtractionConfig(), LatexExtractionConfig()],
                fallback_mode="no_fallback",
                extraction_mode="first_match",
                parsing_timeout=None,
                raise_on_error=True,
            )
            if not pred:
                return MathScore(0.0, "prediction_parse", boxed_present)
            ok = bool(verify(gold, pred, timeout_seconds=None, raise_on_error=True))
            return MathScore(1.0 if ok else 0.0, "correct" if ok else "wrong", boxed_present)
    except _DeadlineExceeded:
        return MathScore(0.0, "deadline", boxed_present)
    except Exception:
        return MathScore(0.0, "verifier_error", boxed_present)


def extract_python_code(completion: str) -> str:
    """Extract the code block after the final `` ```python `` fence."""
    return completion.split("```python")[-1].split("```")[0]


def score_code_response(
    solution: str,
    ground_truth: str | dict[str, Any],
    *,
    timeout_seconds: int = CODE_TEST_TIMEOUT_SECONDS,
) -> dict[str, float]:
    """Binary unit-test code reward using ``verl``'s ``prime_code`` sandbox (Section 6.3)."""
    from verl.utils.reward_score.prime_code.utils import _temp_run

    tests = ground_truth if isinstance(ground_truth, dict) else json.loads(ground_truth)
    generation = extract_python_code(solution)
    try:
        ctx = multiprocessing.get_context("fork")
        with ctx.Manager() as manager:
            result = manager.list()
            metadata_list = manager.list()
            proc = ctx.Process(
                target=_temp_run,
                args=(tests, generation, False, result, metadata_list, timeout_seconds),
            )
            proc.start()
            proc.join(timeout=timeout_seconds + 1)
            if proc.is_alive():
                proc.kill()
                proc.join()
            outcomes = list(result[0]) if result else []
        passed = bool(outcomes) and all(v is True for v in outcomes)
    except Exception:
        passed = False
    return {"score": 1.0 if passed else 0.0, "acc": float(passed)}


def verl_code_reward(
    data_source: str,
    solution_str: str,
    ground_truth: str,
    extra_info: dict[str, Any] | None = None,
    **_: Any,
) -> dict[str, float]:
    """``verl`` custom reward entry point for binary code RLVR."""
    del extra_info
    if data_source not in CODE_DATA_SOURCES:
        raise ValueError(f"Expected code data_source in {sorted(CODE_DATA_SOURCES)}, got {data_source!r}")
    return score_code_response(solution_str, ground_truth)
