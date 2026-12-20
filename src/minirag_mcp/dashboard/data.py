"""What the dashboard shows of each index, computed from the store's source metadata.

Never from the disk: a folder is a prefix of indexed source paths, so a path the page is
handed is compared with strings and never opened. The statistics of an index are computed
once per version of its table and kept until the table, its last-sync report, its labels
file or its configuration changes.
"""

from __future__ import annotations

import logging
import os
import re
import shlex
import threading
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from minirag_mcp.identity import IndexState, is_legacy_index
from minirag_mcp.indexes import default_config_path
from minirag_mcp.labels.resolve import decode_labels
from minirag_mcp.registry import IndexEntry, IndexRegistry, IndexUnavailable
from minirag_mcp.results import labels_status
from minirag_mcp.scope import SEP, is_under
from minirag_mcp.store import SourceInfo
from minirag_mcp.sync_report import REPORT_FILE, read_report

ROOT_FILES = "(files at the root)"
FOLDER_FILES = "(files in this folder)"

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class FolderStats:
    name: str
    path: str
    documents: int
    chunks: int
    children: tuple[FolderStats, ...] = ()
    # Only the files directly in `path`, not those of its subfolders.
    direct: bool = False


@dataclass(frozen=True)
class RootStats:
    path: str
    # None while the index, or its statistics, cannot be read: unknown, which is not none.
    documents: int | None
    chunks: int | None
    folders: tuple[FolderStats, ...]


@dataclass(frozen=True)
class IndexView:
    name: str
    description: str
    state: str
    why: str
    # None, as in RootStats, while they are unknown.
    documents: int | None
    chunks: int | None
    roots: tuple[RootStats, ...]
    facets: dict
    latest: dict | None
    coverage: dict | None
    report_problem: str | None
    exclude: tuple[str, ...]
    max_table_rows: int | None
    model: str
    fts_language: str | None
    reranker: str | None
    # Why the dashboard could not compute the statistics of an index it can open: a defect
    # of its own, which leaves the index's state as it is.
    stats_error: str | None = None
    # Why the labels file did not load; the index has no facets to show then.
    labels_error: str | None = None
    # The documents under no root, such as one added by URL; None when there are none.
    outside: RootStats | None = None
    # How a terminal reaches the indexes file this server reads, up to `--index`.
    cli: str = "minirag-mcp"
    # The index folder holds a minirag 1.x index, which is never synced in place.
    legacy: bool = False


@dataclass(frozen=True)
class Unloaded:
    """An edit of the indexes file that did not load: the file's name, and why."""

    file: str
    error: str


@dataclass(frozen=True)
class FileRow:
    source: str
    title: str
    chunks: int
    labels: dict
    ingested: str | None


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def _folder_path(path: object) -> str:
    """`path` composed and without a trailing separator, except for the root of the disk."""
    return _nfc(str(path)).rstrip(SEP) or SEP


def _owner(source: str, roots: Iterable[str]) -> str | None:
    """The root `source` is counted under: the innermost of those that hold it."""
    return max((r for r in roots if is_under(_nfc(source), r)), key=len, default=None)


# By code point these stand after я, or before а, where nobody looks for them.
_LETTERS = str.maketrans(
    {
        "ё": "е",
        "ә": "а\uffff",
        "ғ": "г\uffff",
        "қ": "к\uffff",
        "ң": "н\uffff",
        "ө": "о\uffff",
        "ұ": "у\uffff",
        "ү": "у\uffff\uffff",
        "һ": "х\uffff",
        "і": "ы\uffff",
    }
)


def _order(name: str) -> tuple:
    """Sorts names as a reader looks for them: case aside, numbers by value, Russian and
    Kazakh letters in alphabetical order."""
    parts = re.split(r"([0-9]+)", _nfc(name).casefold().translate(_LETTERS))
    numbered = [(len(d := p.lstrip("0")), d) if i % 2 else p for i, p in enumerate(parts)]
    return (numbered, name)


@dataclass
class _Tally:
    documents: int = 0
    chunks: int = 0
    children: dict[str, _Tally] = field(default_factory=dict)

    def add(self, chunks: int) -> None:
        self.documents += 1
        self.chunks += chunks


def _ranked(folders: list[FolderStats]) -> tuple[FolderStats, ...]:
    return tuple(sorted(folders, key=lambda f: (-f.chunks, _order(f.name))))


def _folders(root: str, sources: list[SourceInfo]) -> tuple[FolderStats, ...]:
    """The two folder levels under `root` that hold `sources`, largest first."""
    base = root.rstrip(SEP)
    top: dict[str, _Tally] = {}
    for info in sources:
        parts = _nfc(info.source)[len(base) :].strip(SEP).split(SEP)[:-1]
        tally = top.setdefault(parts[0] if parts else ROOT_FILES, _Tally())
        tally.add(info.chunk_count)
        if parts:
            child = tally.children.setdefault(
                parts[1] if len(parts) > 1 else FOLDER_FILES, _Tally()
            )
            child.add(info.chunk_count)
    out = []
    for name, tally in top.items():
        path = root if name == ROOT_FILES else f"{base}{SEP}{name}"
        children = _ranked(
            [
                FolderStats(
                    n,
                    path if n == FOLDER_FILES else f"{path}{SEP}{n}",
                    t.documents,
                    t.chunks,
                    direct=n == FOLDER_FILES,
                )
                for n, t in tally.children.items()
            ]
        )
        out.append(
            FolderStats(
                name, path, tally.documents, tally.chunks, children, direct=name == ROOT_FILES
            )
        )
    return _ranked(out)


def _root_stats(path: str, infos: list[SourceInfo]) -> RootStats:
    folders = _folders(path, infos) if path else ()
    return RootStats(path, len(infos), sum(i.chunk_count for i in infos), folders)


@dataclass(frozen=True)
class _Report:
    """The last-sync report of an index, or why it cannot be read."""

    latest: dict | None = None
    coverage: dict | None = None
    problem: str | None = None

    @classmethod
    def read(cls, db_path: Path) -> _Report:
        report = read_report(db_path) or {}
        if "unreadable" in report:
            return cls(problem=report["unreadable"])
        return cls(report.get("latest"), report.get("coverage"))


@dataclass(frozen=True)
class _Stats:
    """Everything of an index that depends only on its table, report, labels file and
    configuration."""

    key: tuple
    # The sources by the root that counts them; under None, those outside every root.
    under: dict[str | None, list[SourceInfo]]
    documents: int
    chunks: int
    roots: tuple[RootStats, ...]
    facets: dict
    labels_error: str | None
    report: _Report
    # Keeps the configuration the key's identity names alive, so its id cannot be reused.
    config: object


def _mtime(path: Path) -> int | None:
    try:
        return os.stat(path).st_mtime_ns
    except OSError:
        return None


def _file_row(info: SourceInfo) -> FileRow:
    return FileRow(
        source=info.source,
        title=info.title,
        chunks=info.chunk_count,
        labels={k: v.value for k, v in decode_labels(info.labels_json).items()},
        ingested=info.ingested_at or None,
    )


def _file_rows(infos: Iterable[SourceInfo]) -> list[FileRow]:
    return sorted(map(_file_row, infos), key=lambda r: _order(r.source))


class DashboardData:
    def __init__(self, registry: IndexRegistry) -> None:
        self._registry = registry
        # Guards the two dicts only; a computation holds its own index's lock, never this.
        self._lock = threading.Lock()
        self._stats: dict[str, _Stats] = {}
        self._compute_locks: dict[str, threading.Lock] = {}

    def overview(self) -> list[IndexView]:
        return [self._view(entry) for entry in self._registry.entries]

    def unloaded(self) -> Unloaded | None:
        """The last edit of the indexes file when it did not load, while the indexes it
        listed before keep serving."""
        error, path = self._registry.config_error, self._registry.path
        return None if error is None or path is None else Unloaded(path.name, error)

    def index(self, name: str) -> IndexView | None:
        entry = self._entry(name)
        return None if entry is None else self._view(entry)

    def folder(self, name: str, path: str, *, direct: bool = False) -> list[FileRow] | None:
        """The indexed files under `path`, or only those `direct`ly in it; None unless `path`
        is a root of the index or a folder under one that holds at least one of its sources.
        The files of a root inside `path` are that root's, as they are in the counts."""
        stats = self._stats_by_name(name)
        if stats is None or not path:
            return None
        wanted = _folder_path(path)
        owner = _owner(wanted, [r.path for r in stats.roots])
        if owner is None or ".." in wanted.split(SEP):
            return None

        def holds(source: str) -> bool:
            if direct:
                return (source.rpartition(SEP)[0] or SEP) == wanted
            return is_under(source, wanted)

        rows = _file_rows(i for i in stats.under[owner] if holds(_nfc(i.source)))
        return None if not rows and wanted != owner else rows

    def outside(self, name: str) -> list[FileRow] | None:
        """The indexed documents under no root of the index; None when there are none."""
        stats = self._stats_by_name(name)
        return None if stats is None else _file_rows(stats.under[None]) or None

    def _stats_by_name(self, name: str) -> _Stats | None:
        entry = self._entry(name)
        return None if entry is None else self._stats_of(entry)[0]

    def _entry(self, name: str) -> IndexEntry | None:
        return next((e for e in self._registry.entries if e.name == name), None)

    def _view(self, entry: IndexEntry) -> IndexView:
        stats, problem, failure = self._stats_of(entry)
        state, why = entry.state()
        if stats is None and failure is None:
            state, why = IndexState.UNAVAILABLE, problem or why
        config = entry.config
        endpoint = config.rerank_endpoint
        # An index that cannot be opened may still have its report beside it.
        report = _Report.read(config.db_path) if stats is None else stats.report
        unknown = tuple(RootStats(_folder_path(r), None, None, ()) for r in config.roots)
        outside = stats.under[None] if stats is not None else []
        return IndexView(
            name=entry.name,
            description=entry.description,
            state=state.value,
            why=why,
            documents=None if stats is None else stats.documents,
            chunks=None if stats is None else stats.chunks,
            roots=unknown if stats is None else stats.roots,
            facets={} if stats is None else stats.facets,
            latest=report.latest,
            coverage=report.coverage,
            report_problem=report.problem,
            exclude=tuple(config.exclude),
            max_table_rows=config.max_table_rows,
            model=config.model_name,
            fts_language=config.fts_language,
            reranker=None if endpoint is None else endpoint.name,
            stats_error=failure,
            labels_error=None if stats is None else stats.labels_error,
            outside=_root_stats("", outside) if outside else None,
            cli=self._cli(),
            legacy=state is IndexState.UNAVAILABLE and is_legacy_index(config.db_path),
        )

    def _cli(self) -> str:
        """`--config` only when a terminal would not find this server's indexes file itself."""
        path = self._registry.path
        if path is None or path == default_config_path({}):
            return "minirag-mcp"
        return f"minirag-mcp --config {shlex.quote(str(path))}"

    def _stats_of(self, entry: IndexEntry) -> tuple[_Stats | None, str, str | None]:
        """The statistics of `entry`; else None, and why the index is unavailable or, when it
        is not, the error that stopped the computation, logged with its traceback."""
        state, why = entry.state()
        if state is IndexState.UNAVAILABLE:
            return None, why, None
        try:
            opened = entry.runtime()
            key = (
                opened.store.table_version(),
                _mtime(Path(entry.config.db_path) / REPORT_FILE),
                None if opened.labels is None else _mtime(opened.labels.path),
                id(entry.config),
            )
            with self._lock:
                cached = self._stats.get(entry.name)
                lock = self._compute_locks.setdefault(entry.name, threading.Lock())
            if cached is not None and cached.key == key:
                return cached, "", None
            with lock:
                with self._lock:
                    cached = self._stats.get(entry.name)
                if cached is not None and cached.key == key:
                    return cached, "", None
                stats = self._compute(entry, key)
                with self._lock:
                    self._stats[entry.name] = stats
                return stats, "", None
        except IndexUnavailable as e:
            return None, str(e), None
        except Exception as e:
            logger.exception(
                "minirag dashboard: the statistics of index %r could not be computed", entry.name
            )
            return None, "", f"{type(e).__name__}: {e}"

    @staticmethod
    def _compute(entry: IndexEntry, key: tuple) -> _Stats:
        opened = entry.runtime()
        sources = opened.store.list_sources()
        roots = [_folder_path(r) for r in entry.config.roots]
        under: dict[str | None, list[SourceInfo]] = {root: [] for root in (*roots, None)}
        for info in sources:
            under[_owner(info.source, roots)].append(info)
        labels = labels_status(opened.labels, opened.store).get("labels", {})
        error, file = labels.get("error"), labels.get("file", "")
        return _Stats(
            key=key,
            under=under,
            documents=len(sources),
            chunks=sum(i.chunk_count for i in sources),
            roots=tuple(_root_stats(root, under[root]) for root in dict.fromkeys(roots)),
            facets=labels.get("facets", {}),
            labels_error=error if error is None or file in error else f"{file}: {error}",
            report=_Report.read(entry.config.db_path),
            config=entry.config,
        )
