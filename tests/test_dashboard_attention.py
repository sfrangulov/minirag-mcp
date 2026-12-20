"""What the dashboard asks of an index's owner: which problems it names, and the one step."""

import pytest

from minirag_mcp.dashboard.attention import attention
from test_dashboard_render import make_view, report

SYNC = "minirag-mcp --index alpha sync"
LATER = "2026-11-25T14:00:00+00:00"


def cov(failed, *errors, error="boom"):
    errors = [{"source": f"/d/{n}", "error": error} for n in errors]
    return {
        "startedAt": "2026-11-20T10:00:00+00:00",
        "finishedAt": "2026-11-20T10:05:00+00:00",
        "counts": {"failed": failed},
        "errors": errors,
        "errorsTotal": len(errors),
        "largeTables": [],
    }


@pytest.mark.parametrize(
    "over",
    [
        {"latest": report(), "coverage": cov(0)},
        {"latest": report(), "coverage": cov(0, "only-a-notice")},
        {"state": "syncing", "latest": report("failed")},
        {"latest": report(scope="/d/sub", startedAt=LATER), "coverage": cov(0)},
    ],
)
def test_nothing_is_asked_of_a_healthy_or_syncing_index(over):
    assert attention(make_view(**over)) is None


@pytest.mark.parametrize(
    "over, level, titles, command",
    [
        ({"state": "unavailable", "why": "w"}, "bad", ["Does not answer"], None),
        ({"state": "unavailable", "why": "w", "legacy": True}, "bad", ["Does not answer"], SYNC),
        ({"stats_error": "KeyError", "documents": None}, "warn", ["Statistics"], None),
        ({"labels_error": "bad toml"}, "warn", ["The labels file"], None),
        ({"state": "rebuild pending", "why": "w"}, "warn", ["Settings changed"], SYNC),
        ({"latest": report("failed")}, "warn", ["The last sync failed"], SYNC),
        (
            {"latest": report("failed"), "coverage": cov(2, "a", "b")},
            "warn",
            ["The last sync failed", "2 failures at the last full sync"],
            SYNC,
        ),
        ({"report_problem": "bad json"}, "warn", ["The record of the last sync"], SYNC),
        ({"documents": 0}, "warn", ["Never synced"], SYNC),
    ],
)
def test_each_problem_is_named_with_at_most_one_command(over, level, titles, command):
    got = attention(make_view(**over))
    assert got.level == level and got.command == command
    assert len(got.problems) == len(titles)
    assert all(p.title.startswith(t) for p, t in zip(got.problems, titles, strict=True))


def test_failures_of_a_later_sync_of_one_folder_are_a_problem():
    latest = report(scope="/d/sub", startedAt=LATER, finishedAt=LATER, counts={"failed": 5})
    got = attention(make_view(latest=latest, coverage=cov(0)))
    [problem] = got.problems
    assert problem.title == "5 failures at the last sync, of one folder"
    assert problem.at == LATER and "/d/sub" in problem.cause
    # Only a full sync's failures are listed, so it is the full one that names the files.
    assert got.step == "A full sync tries them again and lists what fails:" and got.command == SYNC


def test_the_full_syncs_own_failures_are_named_once():
    coverage = cov(1, "a")
    latest = report(startedAt=coverage["startedAt"], counts={"failed": 1})
    [problem] = attention(make_view(latest=latest, coverage=coverage)).problems
    assert problem.title == "1 failure at the last full sync" and problem.cause == "a: boom"


def test_notices_are_not_named_as_failures():
    assert attention(make_view(coverage=cov(1, "a", "b"))).problems[0].cause == ""
    many = attention(make_view(coverage=cov(5, "a", "b", "c"))).problems[0]
    assert many.cause == "a: boom; b: boom; and 3 more"


def test_a_file_the_cloud_drive_keeps_online_gets_the_step_that_helps():
    coverage = cov(1, "a", error="could not be read: [Errno 11] Resource deadlock avoided")
    got = attention(make_view(coverage=coverage))
    assert "Always keep on this device" in got.step and got.command == SYNC


def test_a_1x_index_is_told_one_thing_to_do():
    # The core's own text names DB_PATH, which configures the one index of the environment.
    why = "/i holds a minirag 1.x index. Leave DB_PATH unset, or point it at an empty folder."
    got = attention(make_view(state="unavailable", why=why, legacy=True))
    assert "DB_PATH" not in got.problems[0].cause + got.step
    assert "1.x" in got.problems[0].cause and "[index.alpha]" in got.step


def test_an_unavailable_index_gets_no_empty_advice():
    assert attention(make_view(state="unavailable", why="index.json is unreadable")).step == ""


def test_the_command_reaches_the_file_the_server_reads():
    got = attention(make_view(documents=0, cli="minirag-mcp --config '/my dir/i.toml'"))
    assert got.command == "minirag-mcp --config '/my dir/i.toml' --index alpha sync"


def test_large_numbers_are_grouped_as_everywhere_on_the_page():
    many = attention(make_view(coverage=cov(1500, "a", "b", "c"))).problems[0]
    assert many.title == "1\u00a0500 failures at the last full sync"
    assert many.cause.endswith("and 1\u00a0498 more")


def test_a_statistics_error_says_what_to_look_at():
    got = attention(make_view(stats_error="KeyError: 'type'", documents=None))
    assert got.step.startswith("Read the server's log")
