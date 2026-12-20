from __future__ import annotations

import logging
import os
import unicodedata
from pathlib import Path

import pytest

from index_helpers import file_registry
from minirag_mcp.dashboard.data import DashboardData
from minirag_mcp.dashboard.render import render_index, render_overview
from minirag_mcp.identity import IndexState
from minirag_mcp.store import Store
from minirag_mcp.sync_report import REPORT_FILE, SyncRecord, record_sync

ROOT_FILES = "(files at the root)"
FOLDER_FILES = "(files in this folder)"
KW = {"version": "2.0.0a2", "generated": "22.11.2026 14:20"}


def _write(root: Path, rel: str, words: int = 3) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"# {path.stem}\n\n" + " ".join(["word"] * words) + "\n", encoding="utf-8")
    return path


def _ingest(registry, name: str, *paths: Path) -> None:
    pipeline = next(e for e in registry.entries if e.name == name).runtime().pipeline
    for path in paths:
        pipeline.ingest_file(path)


@pytest.fixture
def registry(indexes_file, fake_embedder):
    return file_registry(indexes_file, lambda c, s: fake_embedder)


def _folder(root, name):
    return next(f for f in root.folders if f.name == name)


def test_documents_and_chunks_add_up_per_root_and_folder(indexes_file, registry):
    root = indexes_file.roots["alpha"]
    other = root.parent / "second"
    other.mkdir()
    paths = [
        _write(root, "a/x.md"),
        _write(root, "a/b/y.md"),
        _write(root, "a/b/c/z.md"),
        _write(root, "d/w.md"),
        _write(other, "e/v.md"),
    ]
    text = indexes_file.text.replace(
        'roots = ["~/corpora/alpha"]', f'roots = ["~/corpora/alpha", "{other}"]'
    )
    indexes_file.write(text)
    registry.reload()
    _ingest(registry, "alpha", *paths, root / "alpha.md")
    store = registry.entries[0].runtime().store
    per = {i.source: i.chunk_count for i in store.list_sources()}

    view = DashboardData(registry).index("alpha")

    assert view.documents == 6 and view.chunks == sum(per.values())
    by_path = {r.path: r for r in view.roots}
    first = by_path[str(root.resolve())]
    assert first.documents == 5
    assert first.chunks == sum(v for k, v in per.items() if k.startswith(str(root.resolve())))
    a = _folder(first, "a")
    assert a.documents == 3
    assert (
        a.chunks
        == per[str(paths[0].resolve())]
        + per[str(paths[1].resolve())]
        + per[str(paths[2].resolve())]
    )
    assert a.path == str(root.resolve() / "a")
    assert {c.name: c.documents for c in a.children} == {FOLDER_FILES: 1, "b": 2}
    assert _folder(first, "d").children[0].name == FOLDER_FILES
    second = by_path[str(other.resolve())]
    assert second.documents == 1 and _folder(second, "e").documents == 1


def test_folders_are_ranked_by_chunks(indexes_file, registry):
    root = indexes_file.roots["alpha"]
    _ingest(
        registry,
        "alpha",
        _write(root, "small/s.md", words=2),
        _write(root, "big/b.md", words=400),
        _write(root, "big/sub1/p.md", words=2),
        _write(root, "big/sub2/q.md", words=300),
    )
    view = DashboardData(registry).index("alpha")
    folders = view.roots[0].folders
    assert [f.name for f in folders][0] == "big"
    assert [f.chunks for f in folders] == sorted((f.chunks for f in folders), reverse=True)
    children = folders[0].children
    assert [c.chunks for c in children] == sorted((c.chunks for c in children), reverse=True)
    assert len(children) == 3


def test_nfd_and_nfc_spellings_of_a_folder_are_one_folder(indexes_file, registry):
    root = indexes_file.roots["alpha"]
    nfc = unicodedata.normalize("NFC", "Отчёт")
    nfd = unicodedata.normalize("NFD", "Отчёт")
    assert nfc != nfd
    _ingest(registry, "alpha", _write(root, f"{nfc}/one.md"))
    # A cloud drive hands the same folder back decomposed; the store keeps whatever it saw.
    entry = registry.entries[0]
    pipeline = entry.runtime().pipeline
    pipeline.ingest_data("# Two\n\nbody text", f"{root.resolve()}/{nfd}/two.md", "text")
    view = DashboardData(registry).index("alpha")
    names = [f.name for f in view.roots[0].folders]
    assert names == [nfc]
    assert view.roots[0].folders[0].documents == 2


def test_files_at_a_root_get_their_own_row(indexes_file, registry):
    root = indexes_file.roots["alpha"]
    _ingest(registry, "alpha", root / "alpha.md", _write(root, "sub/s.md"))
    view = DashboardData(registry).index("alpha")
    folders = {f.name: f for f in view.roots[0].folders}
    assert folders[ROOT_FILES].documents == 1
    assert folders[ROOT_FILES].path == str(root.resolve())
    assert folders["sub"].children[0].name == FOLDER_FILES


def test_an_unavailable_index_gets_its_reason_and_no_statistics(
    indexes_file, registry, index_states
):
    _ingest(registry, "alpha", indexes_file.roots["alpha"] / "alpha.md")
    index_states["beta"] = (IndexState.UNAVAILABLE, "index.json is unreadable")
    views = {v.name: v for v in DashboardData(registry).overview()}
    assert list(views) == ["alpha", "beta", "gamma"]
    beta = views["beta"]
    assert beta.state == "unavailable" and beta.why == "index.json is unreadable"
    # Unknown, not none: the folder is configured, and what it holds cannot be read.
    assert beta.documents is None and beta.chunks is None
    assert [(r.path, r.documents) for r in beta.roots] == [
        (str(indexes_file.roots["beta"].resolve()), None)
    ]
    assert views["alpha"].documents == 1 and views["alpha"].state == "ready"
    assert DashboardData(registry).folder("beta", str(indexes_file.roots["beta"])) is None


def test_folder_lists_the_files_under_a_path(indexes_file, registry):
    root = indexes_file.roots["alpha"]
    _ingest(registry, "alpha", _write(root, "a/x.md"), _write(root, "a/b/y.md"))
    data = DashboardData(registry)
    rows = data.folder("alpha", str(root.resolve() / "a"))
    assert sorted(Path(r.source).name for r in rows) == ["x.md", "y.md"]
    assert all(r.chunks >= 1 and r.ingested for r in rows)
    assert len(data.folder("alpha", str(root.resolve()))) == 2
    assert data.folder("alpha", str(root.resolve() / "a" / "b"))[0].title == "y"
    assert data.folder("alpha", str(root.resolve() / "nothing")) is None
    assert data.folder("nope", str(root)) is None


def test_folder_outside_every_root_or_with_dotdot_gives_none(indexes_file, registry, monkeypatch):
    root = indexes_file.roots["alpha"]
    _ingest(registry, "alpha", _write(root, "a/x.md"))
    data = DashboardData(registry)
    data.overview()

    corpus = str(root.parent.resolve())
    real_stat, real_scandir = Path.stat, os.scandir

    # The index's own files are read to tell whether it changed; the documents never are.
    def guarded(real):
        def call(path, *a, **k):
            if str(path).startswith((corpus, str(root.parent))) and ".minirag" not in str(path):
                raise AssertionError(f"the disk was touched: {path}")
            return real(path, *a, **k)

        return call

    resolved = root.resolve()
    with monkeypatch.context() as patched:
        patched.setattr(Path, "stat", guarded(real_stat))
        patched.setattr(os, "scandir", guarded(real_scandir))
        for bad in (
            "../x",
            "/etc",
            str(resolved.parent),
            f"{resolved}/../beta",
            f"{resolved}/a/..",
        ):
            assert data.folder("alpha", bad) is None
        assert data.folder("alpha", str(resolved / "a")) is not None


def test_statistics_are_cached_until_the_index_changes(indexes_file, registry, monkeypatch):
    root = indexes_file.roots["alpha"]
    _ingest(registry, "alpha", root / "alpha.md")
    calls = []
    real = Store.list_sources

    def spy(self, *a, **k):
        calls.append(1)
        return real(self, *a, **k)

    monkeypatch.setattr(Store, "list_sources", spy)
    data = DashboardData(registry)
    data.overview()
    first = len(calls)
    data.overview()
    data.folder("alpha", str(root.resolve()))
    assert len(calls) == first
    _ingest(registry, "alpha", _write(root, "n.md"))
    assert data.index("alpha").documents == 2
    assert len(calls) > first


def test_the_report_is_attached_to_its_index(indexes_file, registry):
    db = registry.entries[0].config.db_path
    data = DashboardData(registry)
    assert data.index("alpha").latest is None and data.index("alpha").report_problem is None
    record = SyncRecord(
        started_at="2026-01-01T00:00:00+00:00",
        finished_at="2026-01-01T00:00:05+00:00",
        ran_by="cli",
        scope=None,
        outcome="succeeded",
        error=None,
        counts={"ingested": 1},
        errors=[{"source": "a.pdf", "error": "boom"}],
        rebuild=None,
    )
    assert record_sync(db, record) is None
    view = data.index("alpha")
    assert view.latest["outcome"] == "succeeded"
    assert view.coverage["errors"] == [{"source": "a.pdf", "error": "boom"}]
    assert view.report_problem is None
    path = db / REPORT_FILE
    path.write_text("{truncated", encoding="utf-8")
    os.utime(path, ns=(1, 1))
    view = data.index("alpha")
    assert "last-sync.json" in view.report_problem
    assert view.latest is None and view.coverage is None
    assert data.index("beta").report_problem is None


def test_one_index_computing_never_blocks_the_others(indexes_file, registry, monkeypatch):
    import threading

    _ingest(registry, "alpha", indexes_file.roots["alpha"] / "alpha.md")
    _ingest(registry, "beta", indexes_file.roots["beta"] / "beta.md")
    data = DashboardData(registry)
    data.index("alpha")  # cached
    entered, release = threading.Event(), threading.Event()
    beta_store = next(e for e in registry.entries if e.name == "beta").runtime().store
    real = Store.list_sources

    def stub(self, *a, **k):
        if self is beta_store:
            entered.set()
            assert release.wait(30)
        return real(self, *a, **k)

    monkeypatch.setattr(Store, "list_sources", stub)
    slow = threading.Thread(target=data.index, args=("beta",))
    slow.start()
    try:
        assert entered.wait(30)
        done: dict = {}

        def others():
            done["hit"] = data.index("alpha")
            done["fresh"] = data.index("gamma")

        t = threading.Thread(target=others)
        t.start()
        t.join(10)
        finished = not t.is_alive()
    finally:
        release.set()
        slow.join(30)
    assert finished and done["hit"].documents == 1 and done["fresh"].name == "gamma"


def test_a_folder_the_sync_could_not_see_into_is_listed_but_not_counted_failed(
    indexes_file, registry
):
    root = indexes_file.roots["alpha"]
    locked = root / "locked"
    _write(locked, "hidden.md")
    entry = registry.entries[0]
    locked.chmod(0)
    try:
        counts, errors, _ = entry.handle.run_sync(None)
    finally:
        locked.chmod(0o700)
    assert counts["failed"] == 0 and [e["source"] for e in errors] == [str(locked.resolve())]

    view = DashboardData(registry).index("alpha")

    assert view.coverage["counts"]["failed"] == 0
    overview, page = render_overview([view], **KW), render_index(view, **KW)
    assert '<td class="num">0</td>' in overview and '<span class="bad">1</span>' not in overview
    assert '<div class="fig">0</div><div class="cap">failed</div>' in page
    assert "Did not get in at the last full sync" in page and str(locked.resolve()) in page


def test_a_defect_computing_statistics_keeps_the_state_and_is_logged(
    indexes_file, registry, monkeypatch, caplog
):
    _ingest(registry, "alpha", indexes_file.roots["alpha"] / "alpha.md")
    alpha_store = registry.entries[0].runtime().store
    real = Store.list_sources

    def broken(self, *a, **k):
        if self is alpha_store:
            raise KeyError("type")
        return real(self, *a, **k)

    monkeypatch.setattr(Store, "list_sources", broken)
    caplog.set_level(logging.ERROR)

    views = {v.name: v for v in DashboardData(registry).overview()}

    alpha = views["alpha"]
    assert alpha.state == "ready" and alpha.why == ""
    assert alpha.stats_error == "KeyError: 'type'"
    assert views["beta"].stats_error is None and views["beta"].state == "ready"
    [record] = [r for r in caplog.records if r.exc_info]
    assert record.exc_info[0] is KeyError and "alpha" in record.getMessage()
    for page in (render_overview(list(views.values()), **KW), render_index(alpha, **KW)):
        assert "Statistics could not be computed:</b> KeyError: &#x27;type&#x27;" in page
        assert '<span class="state ok">ready</span>' in page
    assert alpha.documents is None and alpha.roots[0].documents is None


def _report(db, **over) -> None:
    fields = dict(
        started_at="2026-01-01T00:00:00+00:00",
        finished_at="2026-01-01T00:00:05+00:00",
        ran_by="cli",
        scope=None,
        outcome="succeeded",
        error=None,
        counts={"ingested": 1, "failed": 1},
        errors=[{"source": "a.pdf", "error": "boom"}],
        rebuild=None,
    )
    assert record_sync(db, SyncRecord(**{**fields, **over})) is None


def test_an_index_that_cannot_be_read_keeps_its_sync_report(indexes_file, registry, index_states):
    _ingest(registry, "alpha", indexes_file.roots["alpha"] / "alpha.md")
    _report(registry.entries[0].config.db_path)
    index_states["alpha"] = (IndexState.UNAVAILABLE, "index.json is unreadable")
    view = DashboardData(registry).index("alpha")
    assert view.documents is None and view.latest["outcome"] == "succeeded"
    assert view.coverage["errors"] == [{"source": "a.pdf", "error": "boom"}]


def test_the_files_directly_in_a_folder_open_as_counted(indexes_file, registry):
    root = indexes_file.roots["alpha"]
    _ingest(registry, "alpha", root / "alpha.md", _write(root, "a/x.md"), _write(root, "a/b/y.md"))
    data = DashboardData(registry)
    [top] = [r for r in data.index("alpha").roots]
    at_root, a = _folder(top, ROOT_FILES), _folder(top, "a")
    here = next(c for c in a.children if c.name == FOLDER_FILES)
    assert at_root.direct and here.direct and not a.direct
    assert [Path(r.source).name for r in data.folder("alpha", at_root.path, direct=True)] == [
        "alpha.md"
    ]
    assert [Path(r.source).name for r in data.folder("alpha", here.path, direct=True)] == ["x.md"]
    assert len(data.folder("alpha", a.path)) == a.documents == 2


def _nest(indexes_file, registry) -> tuple[Path, Path]:
    """alpha over its corpus and, as a root of its own, the folder `inner` inside it."""
    root = indexes_file.roots["alpha"]
    inner = root / "inner"
    inner.mkdir()
    text = indexes_file.text.replace(
        'roots = ["~/corpora/alpha"]', f'roots = ["~/corpora/alpha", "{inner}"]'
    )
    indexes_file.write(text)
    registry.reload()
    return root.resolve(), inner.resolve()


def test_a_root_inside_a_root_opens_as_counted(indexes_file, registry):
    root, inner = _nest(indexes_file, registry)
    _ingest(registry, "alpha", root / "alpha.md", _write(inner, "i.md"), _write(inner, "s/j.md"))
    data = DashboardData(registry)
    for stats in data.index("alpha").roots:
        assert len(data.folder("alpha", stats.path)) == stats.documents
    assert {r.path: r.documents for r in data.index("alpha").roots} == {str(root): 1, str(inner): 2}


def test_documents_outside_every_folder_are_counted_and_listed(indexes_file, registry):
    root = indexes_file.roots["alpha"]
    _ingest(registry, "alpha", root / "alpha.md")
    data = DashboardData(registry)
    assert data.index("alpha").outside is None and data.outside("alpha") is None
    registry.entries[0].runtime().pipeline.ingest_data("# P\n\nbody", "https://e.org/p", "text")
    view = data.index("alpha")
    assert view.documents == 2 and view.outside.documents == 1
    assert view.chunks == view.outside.chunks + view.roots[0].chunks
    assert [r.source for r in data.outside("alpha")] == ["https://e.org/p"]
    assert data.outside("nope") is None


def test_the_whole_disk_can_be_a_root(indexes_file, registry):
    _ingest(registry, "alpha", indexes_file.roots["alpha"] / "alpha.md")
    source = registry.entries[0].runtime().store.list_sources()[0].source
    indexes_file.write(
        indexes_file.text.replace('["~/corpora/alpha"]', '["/"]').replace(
            'description = "Alpha documents"',
            f'description = "Alpha documents"\ndb = "{registry.entries[0].config.db_path}"',
        )
    )
    registry.reload()
    data = DashboardData(registry)
    [root] = data.index("alpha").roots
    assert (root.path, root.documents) == ("/", 1)
    assert root.folders[0].path == "/" + source.split("/")[1]
    assert [r.source for r in data.folder("alpha", "/")] == [source]
    assert '">/</a>' in render_index(data.index("alpha"), **KW)


def test_files_are_listed_in_the_order_of_the_alphabet(indexes_file, registry):
    root = indexes_file.roots["alpha"]
    names = [
        "Архив",
        "Әкімшілік",
        "Договор 2",
        "договор 10",
        "Ёмкость",
        "Ключи",
        "Қазақстан",
        "Отчёт",
        "Яблоко",
    ]
    _ingest(registry, "alpha", *[_write(root, f"a/{n}.md") for n in reversed(names)])
    rows = DashboardData(registry).folder("alpha", str(root.resolve() / "a"))
    assert [unicodedata.normalize("NFC", Path(r.source).stem) for r in rows] == names


def test_a_labels_file_that_does_not_load_is_told_until_it_is_mended(indexes_file, registry):
    root = indexes_file.roots["alpha"]
    _ingest(registry, "alpha", root / "alpha.md")
    data = DashboardData(registry)
    assert data.index("alpha").labels_error is None
    labels = root / ".minirag" / "classify.toml"
    labels.parent.mkdir(exist_ok=True)
    labels.write_text("nonsense = 1\n", encoding="utf-8")
    error = data.index("alpha").labels_error
    assert "classify.toml" in error and "nonsense" in error
    labels.unlink()
    assert data.index("alpha").labels_error is None


def test_a_1x_index_is_known_as_one(indexes_file, registry):
    # Before the first look: opening a missing index makes it one of this version.
    (registry.entries[0].config.db_path / "chunks.lance").mkdir(parents=True)
    data = DashboardData(registry)
    view = data.index("alpha")
    assert view.state == "unavailable" and view.legacy
    assert not data.index("beta").legacy


def test_the_command_names_the_indexes_file_a_terminal_would_not_find(indexes_file, registry):
    assert DashboardData(registry).index("alpha").cli == f"minirag-mcp --config {indexes_file.path}"
