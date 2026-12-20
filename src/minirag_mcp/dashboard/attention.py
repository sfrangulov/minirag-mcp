"""What the owner has to do about an index, worked out from its view: the problems, each
with its cause, and one next step. In one place, so the overview and the index page cannot
disagree."""

from __future__ import annotations

from dataclasses import dataclass

from minirag_mcp.dashboard.data import IndexView
from minirag_mcp.identity import IndexState

FILES_NAMED = 2
FIXED = "Once that is fixed, run:"
# What macOS answers a process that may not download an online-only file (the README's
# troubleshooting has the case); on its own it tells the owner nothing to do.
ONLINE_ONLY = "Resource deadlock avoided"


@dataclass(frozen=True)
class Problem:
    title: str
    cause: str = ""
    at: str | None = None  # when, as the report stamps it
    listed: bool = False  # the index page has the whole list


@dataclass(frozen=True)
class Attention:
    level: str  # "bad": the index does not answer; "warn": it does, not from all it should
    problems: tuple[Problem, ...]
    step: str = ""  # empty when the cause is all there is to say
    command: str | None = None


def failed_count(report: dict | None) -> int:
    """What a sync, the report's `latest` or `coverage`, counted as failed."""
    failed = ((report or {}).get("counts") or {}).get("failed", 0)
    return failed if isinstance(failed, int) else 0


def ran_later(view: IndexView) -> bool:
    """Whether the latest sync is another one than the last full sync that finished."""
    return view.latest is not None and (
        view.coverage is None or view.latest.get("startedAt") != view.coverage.get("startedAt")
    )


def attention(view: IndexView) -> Attention | None:
    """None while nothing is asked of the owner; a running sync is not a problem."""
    sync = f"{view.cli} --index {view.name} sync"
    if view.state == IndexState.UNAVAILABLE:
        title = "Does not answer searches"
        if view.legacy:
            # Not `why`: its advice is for the one index the environment configures.
            cause = "it was built by minirag 1.x, which minirag 2 does not read"
            step = f"Point db of [index.{view.name}] in indexes.toml at an empty folder, then run:"
            return Attention("bad", (Problem(title, cause),), step, sync)
        return Attention("bad", (Problem(title, view.why or "no reason recorded"),))
    if view.state == IndexState.SYNCING:
        return None
    if view.stats_error is not None:
        problem = Problem("Statistics could not be computed", view.stats_error)
        return Attention("warn", (problem,), "Read the server's log; the index still answers.")

    latest, coverage = view.latest or {}, view.coverage or {}
    found: list[tuple[Problem, str]] = []
    if latest.get("outcome") == "failed":
        cause = latest.get("error") or "no reason recorded"
        found.append((Problem("The last sync failed", cause, latest.get("finishedAt")), FIXED))
    elif ran_later(view) and failed_count(latest):
        title = f"{_failures(failed_count(latest))} at the last sync, of one folder"
        found.append(
            (
                Problem(title, latest.get("scope") or "", latest.get("finishedAt")),
                "A full sync tries them again and lists what fails:",
            )
        )
    if view.state == IndexState.REBUILD_PENDING:
        found.append(
            (
                Problem("Settings changed since it was built", view.why),
                "Rebuild it; searches use the old index until the new one is ready:",
            )
        )
    if failed_count(coverage):
        found.append(_full_sync(coverage))
    if view.report_problem:
        problem = Problem("The record of the last sync cannot be read", view.report_problem)
        found.append((problem, "A sync writes a new one:"))
    elif not latest and not view.documents and not found:
        found.append((Problem("Never synced", "the index is empty"), "Fill it:"))
    if found:
        problems = [problem for problem, _ in found]
        if view.labels_error:
            problems.append(_labels(view.labels_error))
        return Attention("warn", tuple(problems), found[0][1], sync)
    if view.labels_error:
        step = "Correct the file; the page reads it again when reloaded."
        return Attention("warn", (_labels(view.labels_error),), step)
    return None


def _labels(error: str) -> Problem:
    return Problem("The labels file did not load", error)


def grouped(n: int) -> str:
    return f"{n:,}".replace(",", "\u00a0")


def _failures(n: int) -> str:
    return f"{grouped(n)} {'failure' if n == 1 else 'failures'}"


def _full_sync(coverage: dict) -> tuple[Problem, str]:
    """Names the files only while the list holds no more than the sync counted: past that it
    holds notices too, which nothing marks as such."""
    failed, errors = failed_count(coverage), coverage.get("errors", [])
    cause = ""
    if errors and int(coverage.get("errorsTotal", len(errors))) <= failed:
        named = errors[:FILES_NAMED]
        cause = "; ".join(f"{e['source'].rsplit('/', 1)[-1]}: {e['error']}" for e in named)
        if failed > len(named):
            cause += f"; and {grouped(failed - len(named))} more"
    step = FIXED
    if any(ONLINE_ONLY in e["error"] for e in errors):
        step = (
            "Make the online-only files available offline (Always keep on this device), then run:"
        )
    title = f"{_failures(failed)} at the last full sync"
    return Problem(title, cause, coverage.get("finishedAt"), listed=True), step
