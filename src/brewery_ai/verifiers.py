"""Reward verifiers for the RL objectives (worker side): score a completion in [0, 1].

A verifier turns ``(prompt, completion)`` into the reward that GRPO (and any RL stage)
optimises against. Verifiers are declared in a job's YAML (``verifier:`` block) and run on
the worker, never the control plane. Three built-ins cover the common verifiable cases:

* ``exact``  - the completion equals a reference answer (closed-form math, facts, short answers).
* ``format`` - the completion matches a regex and/or parses as the expected JSON shape.
* ``code``   - the completion's program passes hidden input/output tests (fraction correct).

A custom verifier is any object with ``verify(prompt, completion) -> float``; the ``callable``
type loads a dotted path (``module.fn``) so a recipe can bring its own scorer.

.. warning::
   ``code`` execution is a convenience for *verifiable* tasks, **not a security sandbox**: it runs
   the model's program in a timeout-limited subprocess with a scrubbed environment and (on POSIX)
   best-effort ``rlimit`` caps on CPU time, bytes written and open descriptors, plus an RSS watchdog
   (``max_memory_mb``, via psutil when installed) and a cap on captured output (``max_stdout_mb``).
   Those limits blunt runaway loops, disk-filling, fd-exhaustion and memory blowups, but they do NOT
   confine the program - it can still read your files, reach the network or fork. On Windows the
   ``rlimit`` caps are unavailable (no ``resource`` module), so the timeout, the output cap and the
   RSS watchdog are what apply. Use a container/VM for untrusted input; only point this at code you
   would otherwise run yourself.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from dataclasses import dataclass, field
from typing import Any, Protocol

log = logging.getLogger("brewery.verifiers")

_FENCE_RE = re.compile(r"^\s*```[a-zA-Z0-9_+-]*\s*\n|\n?\s*```\s*$")
_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")
_NUMBER_ONLY_RE = re.compile(r"^-?\d+(?:\.\d+)?$")


class Verifier(Protocol):
    """Anything that scores a completion against its prompt in [0, 1]."""

    name: str

    def verify(self, prompt: str, completion: str) -> float: ...


def _norm(text: str) -> str:
    return " ".join(str(text or "").split()).strip()


def _strip_fences(text: str) -> str:
    return _FENCE_RE.sub("", str(text or "").strip()).strip()


def _outputs_match(got: str, expected: str, *, strict: bool = False) -> float:
    """1.0 on an exact (whitespace-normalised) match, else on a numeric match, else 0.0.

    ``strict`` requires the whole output to *be* the number: without it, any completion that merely
    contains the expected number ("not 42") scores 1.0, which is wrong for explain-style tasks.
    """
    g, e = _norm(got), _norm(expected)
    if g == e:
        return 1.0
    if strict and not _NUMBER_ONLY_RE.match(g):
        return 0.0
    gn, en = _NUMBER_RE.findall(g), _NUMBER_RE.findall(e)
    if gn and gn == en:
        return 1.0
    try:
        if gn and en and abs(float(gn[0]) - float(en[0])) < 1e-6:
            return 1.0
    except ValueError:
        pass
    return 0.0


@dataclass
class ExactMatchVerifier:
    """Score 1.0 when the completion equals the reference answer, else 0.0.

    ``numeric`` compares the first number instead of the whole string (handy for math where
    the model wraps the answer in prose). ``case_sensitive`` defaults to False.
    """

    expected: str = ""
    numeric: bool = False
    case_sensitive: bool = False
    name: str = "exact"

    def verify(self, prompt: str, completion: str) -> float:
        got, want = _strip_fences(completion), _norm(self.expected)
        if not want:
            return 0.0
        if self.numeric:
            return _outputs_match(got, want)
        if not self.case_sensitive:
            got, want = got.lower(), want.lower()
        return 1.0 if _norm(got) == want else 0.0


@dataclass
class FormatVerifier:
    """Score 1.0 when the completion satisfies a regex and/or JSON-shape expectation.

    ``regex`` must match (DOTALL); ``json_type`` (``"object"`` / ``"array"``) requires the
    completion to parse as that JSON shape (code fences are stripped first). With neither set
    it scores 0.0 (nothing to check).
    """

    regex: str | None = None
    json_type: str | None = None
    name: str = "format"

    def verify(self, prompt: str, completion: str) -> float:
        if not self.regex and not self.json_type:
            return 0.0
        if self.regex:
            try:
                if not re.search(self.regex, completion, re.DOTALL):
                    return 0.0
            except re.error:
                return 0.0
        if self.json_type:
            try:
                obj = json.loads(_strip_fences(completion))
            except ValueError:
                return 0.0
            expected = {"object": dict, "array": list}.get(self.json_type)
            if expected is not None and not isinstance(obj, expected):
                return 0.0
        return 1.0


# A quarter of RAM, clamped: a fixed cap tuned to one laptop is too tight on a small VM
# and needlessly loose on a big workstation. The floor keeps CPython comfortable; the
# ceiling stops one runaway program from taking the whole machine.
_AUTO_MEMORY_FLOOR_MB = 2048
_AUTO_MEMORY_CEILING_MB = 8192


def _auto_memory_cap_mb() -> int:
    try:
        import psutil

        total_mb = psutil.virtual_memory().total / (1024 * 1024)
    except Exception:  # noqa: BLE001 - psutil is a declared dep, but never fail a verifier over it
        return _AUTO_MEMORY_FLOOR_MB
    return int(min(_AUTO_MEMORY_CEILING_MB, max(_AUTO_MEMORY_FLOOR_MB, total_mb / 4)))


@dataclass
class CodeExecutionVerifier:
    """Run the completion as a Python program against hidden tests; score = fraction passing.

    Each test is ``{"stdin": str, "expected": str}`` (output compared with :func:`_outputs_match`,
    so numeric answers tolerate formatting).

    The program runs in a subprocess with a wall-clock ``timeout``, a scrubbed environment and - on
    POSIX - ``rlimit`` caps set in the child via ``preexec_fn``: CPU seconds (from the timeout), bytes
    written (``max_output_mb``) and open descriptors, plus address space (``max_memory_mb``) when you
    ask for it. See the module warning: **this is not a security sandbox.** The rlimits are
    best-effort and unavailable on Windows (no ``resource`` module), where only the timeout applies.
    """

    tests: list[dict[str, str]] = field(default_factory=list)
    timeout: float = 5.0
    max_output_mb: int = 32  # RLIMIT_FSIZE: cap what the program can write to disk
    max_stdout_mb: int = 8  # cap on captured stdout/stderr (memory, not disk)
    max_memory_mb: int | None | str = "auto"  # RSS watchdog. "auto" = a quarter of system RAM, clamped; None disables it.
    max_tests: int = 50  # score at most this many tests per completion
    strict_numbers: bool = False  # require the whole output to be the number, not merely contain it
    name: str = "code"

    def __post_init__(self) -> None:
        if self.max_memory_mb == "auto":
            self.max_memory_mb = _auto_memory_cap_mb()

    def verify(self, prompt: str, completion: str) -> float:
        if not self.tests or not _strip_fences(completion):
            return 0.0
        code = _strip_fences(completion)
        tests = self.tests[: max(1, self.max_tests)]  # unbounded tests x timeout would stall the RL loop
        passed = sum(self._run_one(code, t) for t in tests)
        return passed / len(tests)

    def _preexec(self) -> None:
        """Best-effort POSIX resource limits for the child. A no-op on Windows / where ``resource`` is absent."""
        if sys.platform == "win32":
            return
        try:
            import resource
        except ImportError:
            return
        limits: list[tuple[Any, Any]] = [
            (resource.RLIMIT_CPU, max(1, int(self.timeout) + 1)),  # CPU-seconds -> SIGXCPU then kill
            (resource.RLIMIT_FSIZE, self.max_output_mb * 1024 * 1024),  # cap files written
            (resource.RLIMIT_NOFILE, 256),  # cap open descriptors
        ]
        if self.max_memory_mb:
            # Address space, not RSS, so leave headroom: CPython reserves far more VA than it
            # touches and a tight RLIMIT_AS breaks its arenas. The RSS watchdog is the real cap.
            limits.append((resource.RLIMIT_AS, self.max_memory_mb * 2 * 1024 * 1024))
        for res, value in limits:
            try:
                resource.setrlimit(res, (value, value))
            except (ValueError, OSError):
                pass  # a limit this kernel refuses must not break scoring

    def _watch_memory(self, proc: subprocess.Popen) -> threading.Event | None:
        """Kill the child when its RSS exceeds ``max_memory_mb`` (works on Windows too, unlike RLIMIT_AS)."""
        if not self.max_memory_mb:
            return None
        try:
            import psutil
        except ImportError:
            return None
        stop = threading.Event()
        limit = self.max_memory_mb * 1024 * 1024

        def loop() -> None:
            try:
                handle = psutil.Process(proc.pid)
            except Exception:  # noqa: BLE001 - the child may already be gone
                return
            while not stop.wait(0.1):
                try:
                    if handle.memory_info().rss > limit:
                        handle.kill()
                        return
                except Exception:  # noqa: BLE001 - process exited under us
                    return

        threading.Thread(target=loop, daemon=True).start()
        return stop

    def _run_one(self, code: str, test: dict[str, str]) -> float:
        env = {k: v for k, v in os.environ.items() if k.upper() in ("PATH", "SYSTEMROOT", "TEMP", "TMP", "HOME", "LANG")}
        kwargs: dict[str, Any] = {}
        if sys.platform != "win32":
            kwargs["preexec_fn"] = self._preexec  # preexec_fn is POSIX-only; passing it on Windows raises
        cap = max(1024, self.max_stdout_mb * 1024 * 1024)
        # A scratch cwd: Windows has no RLIMIT_FSIZE, so without this a program that writes
        # files drops them into whatever directory brewery was started from.
        workdir = tempfile.mkdtemp(prefix="brewery-verify-")
        try:
            proc = subprocess.Popen(
                [sys.executable, "-I", "-c", code],  # -I: isolated (ignore env/site), still not a sandbox
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, cwd=workdir, **kwargs,
            )
        except OSError:
            shutil.rmtree(workdir, ignore_errors=True)
            return 0.0
        out, err = bytearray(), bytearray()

        def drain(stream: Any, buf: bytearray) -> None:
            # capture_output would buffer without limit: a printing loop fills RAM until the timeout
            while True:
                chunk = stream.read(8192)
                if not chunk:
                    return
                if len(buf) < cap:
                    buf.extend(chunk[: cap - len(buf)])

        readers = [
            threading.Thread(target=drain, args=(proc.stdout, out), daemon=True),
            threading.Thread(target=drain, args=(proc.stderr, err), daemon=True),
        ]
        for reader in readers:
            reader.start()
        watchdog = self._watch_memory(proc)
        try:
            try:
                if proc.stdin is not None:
                    if test.get("stdin"):
                        proc.stdin.write(test["stdin"].encode())
                    proc.stdin.close()
            except (BrokenPipeError, OSError):
                pass
            try:
                proc.wait(timeout=self.timeout)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
                return 0.0
        finally:
            if watchdog is not None:
                watchdog.set()
            # join the readers so the captured output is complete (a full pipe could lose the tail
            # and fail a correct program), then remove the scratch dir: it used to leak per test
            for reader in readers:
                reader.join(timeout=5.0)
            for stream in (proc.stdout, proc.stderr):
                if stream is None:
                    continue
                try:
                    stream.close()
                except OSError:
                    pass
            shutil.rmtree(workdir, ignore_errors=True)
        if proc.returncode != 0:
            return 0.0
        return _outputs_match(out.decode("utf-8", "replace"), test.get("expected", ""), strict=self.strict_numbers)



class VerifierError(RuntimeError):
    """The verifier itself is broken - the score would be meaningless."""


@dataclass

class CallableVerifier:
    """Adapter for a user-supplied ``fn(prompt, completion) -> float`` loaded from a dotted path."""

    path: str
    name: str = "callable"
    _fn: Any = field(default=None, repr=False)
    _calls: int = field(default=0, repr=False)
    _failures: int = field(default=0, repr=False)

    def _resolve(self) -> Any:
        module, _, attr = self.path.rpartition(":") if ":" in self.path else self.path.rpartition(".")
        if not module:
            raise ValueError(f"{self.path!r} needs a dotted or colon path, e.g. 'pkg.mod:fn'")
        return getattr(__import__(module, fromlist=[attr]), attr)

    def ensure_loadable(self) -> None:
        """Resolve the callable now, so a broken path stops the run before it starts."""
        if self._fn is None:
            try:
                self._fn = self._resolve()
            except Exception as exc:  # noqa: BLE001 - a missing module is a configuration error
                raise VerifierError(
                    f"the verifier {self.path!r} could not be loaded: {type(exc).__name__}: {exc}. "
                    "Put the module where the worker can import it (the run folder or PYTHONPATH) "
                    "and check the path in the job YAML."
                ) from exc

    def verify(self, prompt: str, completion: str) -> float:
        """Score one completion.

        A verifier that cannot even be loaded is a *configuration* error and must stop
        the run: scoring 0.0 makes a broken verifier look like a model that always
        fails, and every reward then being 0.0 makes GRPO's group-relative advantage
        identically zero - a run that reports "completed" without having learned
        anything. (That is exactly what happened on this box: the verifier module was
        not importable, so every reward was 0.0.)

        A verifier that loads but raises on one sample is scored 0.0 for that sample,
        because one bad sample should not kill a run - but if every sample fails, the
        verifier is broken and the run stops.
        """
        self._calls += 1
        self.ensure_loadable()
        try:
            score = float(self._fn(prompt, completion))
        except Exception as exc:  # noqa: BLE001 - one bad sample must not kill the run
            self._failures += 1
            log.warning("callable verifier %s failed with %s: %s (scoring 0.0)", self.path, type(exc).__name__, exc)
            if self._failures >= 3 and self._failures >= self._calls:
                raise VerifierError(
                    f"the verifier {self.path!r} failed on every one of its {self._calls} calls "
                    f"({type(exc).__name__}: {exc}); the rewards would be meaningless."
                ) from exc
            return 0.0
        return score


@dataclass
class DenseTokenF1Verifier:
    """Dense token-level F1 against a reference answer (partial credit for small models)."""

    expected: str = ""
    name: str = "token_f1"

    def verify(self, prompt: str, completion: str) -> float:
        want = _f1_tokens(self.expected)
        if not want:
            return 0.0
        got = _f1_tokens(_strip_fences(completion))
        if not got:
            return 0.0
        common = sum((got & want).values())
        if not common:
            return 0.0
        precision = common / sum(got.values())
        recall = common / sum(want.values())
        return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def _f1_tokens(text: str) -> Any:
    from collections import Counter

    return Counter(re.findall(r"[a-z0-9]+", str(text or "").lower()))


@dataclass
class FormatFloorVerifier:
    """Give a small partial reward when a completion satisfies a format regex."""

    base: Verifier
    regex: str | None = None
    floor: float = 0.1
    name: str = "format_floor"

    def verify(self, prompt: str, completion: str) -> float:
        score = float(self.base.verify(prompt, completion))
        if self.regex:
            try:
                if re.search(self.regex, completion, re.DOTALL):
                    score = max(score, self.floor)
            except re.error:
                pass
        return max(0.0, min(1.0, score))


def apply_reward_preset(
    verifier: Verifier,
    preset: str,
    *,
    format_regex: str | None = None,
    format_floor: float = 0.1,
) -> Verifier:
    """Wrap a verifier with a reward-shaping preset."""
    preset = (preset or "binary").lower()
    if preset in ("binary", "exact", "auto"):
        return verifier
    if preset == "token_f1":
        expected = getattr(verifier, "expected", None)
        if expected is None:
            raise ValueError("reward_preset 'token_f1' needs a verifier with an expected reference answer")
        return DenseTokenF1Verifier(expected=str(expected))
    if preset == "format_floor":
        return FormatFloorVerifier(base=verifier, regex=format_regex, floor=format_floor)
    raise ValueError(f"unknown reward_preset {preset!r} (binary|token_f1|format_floor)")


def audit_verifier(verifier: Verifier, cases: list[dict[str, Any]], *, format_variants: bool = True) -> dict[str, Any]:
    """Audit a verifier on labelled/unlabelled cases and report failure modes."""
    rows: list[dict[str, Any]] = []
    scores: list[float] = []
    format_diffs: list[float] = []
    domains: dict[str, list[dict[str, Any]]] = {}
    for case in cases:
        prompt = str(case.get("prompt", ""))
        completion = str(case.get("completion", ""))
        score = float(verifier.verify(prompt, completion))
        scores.append(score)
        row: dict[str, Any] = {"score": round(score, 6)}
        if "label" in case:
            row["label"] = bool(case["label"])
        if "domain" in case:
            row["domain"] = str(case["domain"])
        if format_variants:
            fenced = f"```\n{completion}\n```"
            fscore = float(verifier.verify(prompt, fenced))
            row["format_score"] = round(fscore, 6)
            format_diffs.append(abs(fscore - score))
        rows.append(row)
        domains.setdefault(str(case.get("domain", "default")), []).append(row)
    empty_scores = {variant: float(verifier.verify("", variant)) for variant in ("", "?", ".")}
    labelled = [row for row in rows if "label" in row]
    accuracy = precision = recall = None
    if labelled:
        tp = sum(1 for row in labelled if row["label"] and row["score"] > 0)
        fp = sum(1 for row in labelled if not row["label"] and row["score"] > 0)
        fn = sum(1 for row in labelled if row["label"] and row["score"] <= 0)
        accuracy = round((tp + sum(1 for row in labelled if not row["label"] and row["score"] <= 0)) / len(labelled), 6)
        precision = round(tp / (tp + fp), 6) if tp + fp else None
        recall = round(tp / (tp + fn), 6) if tp + fn else None
    domain_report: dict[str, Any] = {}
    for name, group in sorted(domains.items()):
        group_scores = [row["score"] for row in group]
        domain_report[name] = {
            "cases": len(group),
            "mean_score": round(sum(group_scores) / len(group_scores), 6) if group_scores else None,
            "labelled": sum(1 for row in group if "label" in row),
        }
    mean = sum(scores) / len(scores) if scores else 0.0
    variance = sum((score - mean) ** 2 for score in scores) / len(scores) if scores else 0.0
    warnings: list[str] = []
    if any(score > 0 for score in empty_scores.values()):
        warnings.append("empty/minimal completions receive positive reward")
    if format_diffs and max(format_diffs) > 0.1:
        warnings.append("verifier is sensitive to code-fence/format variants")
    if scores and variance < 1e-9:
        warnings.append("reward is constant across cases; GRPO will have no group signal")
    if labelled and recall is not None and recall < 0.5:
        warnings.append("recall below 0.5 on labelled cases")
    return {
        "cases": len(cases),
        "mean_score": round(mean, 6),
        "reward_variance": round(variance, 6),
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "empty_scores": {key or "empty": round(value, 6) for key, value in empty_scores.items()},
        "format_sensitivity": round(sum(format_diffs) / len(format_diffs), 6) if format_diffs else 0.0,
        "domains": domain_report,
        "warnings": warnings,
        "ok": not warnings,
        "results": rows,
    }


def verifier_from_spec(spec: dict[str, Any] | None) -> Verifier | None:
    """Build a verifier from a job-YAML ``verifier:`` block. ``None`` when unspecified.

    ``{"type": "exact"|"format"|"code"|"callable"|"token_f1"|"format_floor", ...}``;
    unknown types raise ``ValueError``.
    """
    if not spec:
        return None
    spec = dict(spec)
    kind = str(spec.pop("type", "")).lower()
    if kind == "exact":
        shape = spec.pop("shape", None)
        verifier = ExactMatchVerifier(**spec)
        return apply_reward_preset(verifier, str(shape)) if shape else verifier
    if kind == "format":
        return FormatVerifier(**spec)
    if kind == "code":
        return CodeExecutionVerifier(**spec)
    if kind == "callable":
        return CallableVerifier(**spec)
    if kind == "token_f1":
        return DenseTokenF1Verifier(**spec)
    if kind == "format_floor":
        base_spec = spec.pop("base", None)
        base = verifier_from_spec(base_spec)
        if base is None:
            raise ValueError("format_floor needs a base verifier spec")
        return FormatFloorVerifier(base=base, **spec)
    if kind:
        raise ValueError(f"unknown verifier type {kind!r} (exact|format|code|callable|token_f1|format_floor)")
    raise ValueError("a verifier spec needs a 'type'")