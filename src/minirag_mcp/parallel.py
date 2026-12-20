"""Sync workers: how many, how many threads each may use, and the processes they run in."""

from __future__ import annotations

import contextlib
import itertools
import multiprocessing
import os
import pickle
import re
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from collections.abc import Callable, Container, Generator, Iterator, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple, Protocol

from minirag_mcp import endpoints, progress
from minirag_mcp.endpoints import EndpointError

# Nothing heavier at the top: every worker process imports this module first, so fastembed
# and the pipeline are imported where they are used.
if TYPE_CHECKING:
    from multiprocessing.context import SpawnContext
    from multiprocessing.synchronize import Lock

    from minirag_mcp.config import Config
    from minirag_mcp.ingest.pipeline import Pipeline, PreparedDocument
    from minirag_mcp.store import ChunkRecord, Store

FILES_PER_WORKER = 4
# Interpreter and libraries per worker process, measured.
WORKER_BASE_BYTES = 3 * 2**29
# ~65 MB of 1024-dim vectors held as Python floats; ~200 commits per 400k rows.
BATCH_ROWS = 2000
# Workers that each load the model, on a machine whose memory cannot be read.
UNKNOWN_MEMORY_WORKERS = 2

# (source, error); error is None when the source was stored.
Written = tuple[str, str | None]


def _logical_cpus() -> int:
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except AttributeError:
        return max(1, os.cpu_count() or 1)


def _linux_physical_cores(cpuinfo: str) -> int | None:
    cores: set[tuple[str, str]] = set()
    for block in re.split(r"\n\s*\n", cpuinfo):
        phys = re.search(r"^physical id\s*:\s*(\S+)", block, re.MULTILINE)
        core = re.search(r"^core id\s*:\s*(\S+)", block, re.MULTILINE)
        if phys and core:
            cores.add((phys.group(1), core.group(1)))
    return len(cores) or None


def physical_cores() -> int:
    logical = _logical_cpus()
    found: int | None = None
    try:
        if sys.platform == "darwin":
            out = subprocess.run(
                ["sysctl", "-n", "hw.physicalcpu"],
                capture_output=True,
                text=True,
                timeout=5,
                check=True,
            ).stdout
            found = int(out.strip())
        elif sys.platform.startswith("linux"):
            found = _linux_physical_cores(Path("/proc/cpuinfo").read_text())
    except (OSError, ValueError, subprocess.SubprocessError):
        found = None
    return max(1, min(found or logical, logical))


def _windows_memory() -> int | None:
    import ctypes

    class MemoryStatusEx(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_uint32),
            ("dwMemoryLoad", ctypes.c_uint32),
            ("ullTotalPhys", ctypes.c_uint64),
            ("ullAvailPhys", ctypes.c_uint64),
            ("ullTotalPageFile", ctypes.c_uint64),
            ("ullAvailPageFile", ctypes.c_uint64),
            ("ullTotalVirtual", ctypes.c_uint64),
            ("ullAvailVirtual", ctypes.c_uint64),
            ("ullAvailExtendedVirtual", ctypes.c_uint64),
        ]

    status = MemoryStatusEx()
    status.dwLength = ctypes.sizeof(status)
    try:
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return None
    except (OSError, AttributeError):
        return None
    return status.ullTotalPhys or None


def total_memory() -> int | None:
    if sys.platform == "win32":
        return _windows_memory()
    try:
        return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (ValueError, OSError, AttributeError):
        return None


def worker_footprint(embedder) -> int:
    from fastembed import TextEmbedding

    if getattr(embedder, "backend", "") == "endpoint":
        return WORKER_BASE_BYTES
    for entry in TextEmbedding.list_supported_models():
        if entry["model"] == getattr(embedder, "model_name", None):
            return WORKER_BASE_BYTES + int(entry["size_in_GB"] * 10**9)
    return WORKER_BASE_BYTES


def default_workers(cores: int, memory: int | None, footprint: int) -> int:
    workers = max(1, cores - 1)
    if memory is not None:
        workers = min(workers, max(1, memory // 2 // footprint))
    elif footprint > WORKER_BASE_BYTES:
        # Above the base, the footprint holds a model every worker loads its own copy of.
        workers = min(workers, UNKNOWN_MEMORY_WORKERS)
    return workers


def worker_count(configured: int | None, files: int, *, default: int) -> int:
    return max(1, min(configured or default, files // FILES_PER_WORKER))


def worker_threads(workers: int) -> int:
    return max(1, physical_cores() // workers)


WORKER_DIED = (
    "the worker process reading this file stopped abruptly (a crash in a native "
    "library, or killed for memory); it was not indexed"
)


WORKER_STALLED = (
    "no progress on this file for {limit:g} s, so its worker process was stopped; it was "
    "not indexed. RAG_FILE_TIMEOUT sets the limit"
)


class Preparer(Protocol):
    def prepare_file(
        self, path: Path, *, rules_checked: bool, rows_checked: bool
    ) -> PreparedDocument: ...


class Prepared(NamedTuple):
    path: Path
    document: PreparedDocument | None
    error: str | None
    # Failed by the embedding endpoint (unreachable, timed out, or a bad reply): a failure
    # every file after it is likely to meet too.
    endpoint_failed: bool = False


def worker_pipeline(config: Config, embedder, threads: int | None) -> Pipeline:
    """The worker half of a sync's pipeline: no store, no labels, no store hook.

    `embedder` is the parent pipeline's, unpickled in the worker as its own copy.
    """
    from minirag_mcp.ingest.pipeline import Pipeline

    embedder.threads = threads
    # Every worker would load its own copy of the model in-process, and the worker count
    # is sized for an endpoint: with e5, N workers falling back need N x 3.3 GB.
    embedder.allow_fallback = False
    return Pipeline(None, embedder, config)


def prepare_one(preparer: Preparer, path: Path) -> Prepared:
    """`path` prepared as a sync's worker prepares it; a failure is its error."""
    try:
        document = preparer.prepare_file(path, rules_checked=True, rows_checked=True)
        return Prepared(path, document, None)
    except EndpointError as e:
        return Prepared(path, None, str(e), endpoint_failed=True)
    except Exception as e:
        return Prepared(path, None, str(e))


class _Marks:
    """What each worker of a pool is reading, written by the worker and read by the pool's
    `_StallWatch`. Entries are plain shared memory, one writer each: a lock would stay
    held by a worker stopped at the wrong moment."""

    def __init__(self, context: SpawnContext, workers: int) -> None:
        self.taken = context.Value("i", 0)
        self.pids = context.RawArray("q", workers)
        self.files = context.RawArray("q", workers)  # the file's number; 0 between files
        self.counts = context.RawArray("q", workers)  # grows as the file makes progress

    def take_slot(self) -> int:
        with self.taken.get_lock():
            slot = self.taken.value
            self.taken.value += 1
        self.pids[slot] = os.getpid()
        return slot


class _StallWatch:
    """Stops each worker whose file makes no mark for `limit` seconds, which breaks its
    pool; `stopped` holds the numbers of those files. Watches from a thread, so also while
    the pool is being shut down, which waits for the files in hand. Does nothing without
    a limit."""

    def __init__(self, marks: _Marks, limit: float | None) -> None:
        self.stopped: set[int] = set()
        self._marks = marks
        self._limit = limit
        self._done = threading.Event()
        self._thread = threading.Thread(target=self._watch, name="minirag-stalls", daemon=True)

    def __enter__(self) -> _StallWatch:
        if self._limit:
            self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._done.set()
        if self._limit:
            self._thread.join()

    def _watch(self) -> None:
        tick = min(1.0, self._limit / 4)
        workers = len(self._marks.pids)
        seen = [(0, 0)] * workers
        still = [0.0] * workers
        looked = time.monotonic()
        while not self._done.wait(tick):
            now = time.monotonic()
            # Held to twice the tick: while the whole machine slept or stalled, no worker
            # could make progress either.
            passed, looked = min(now - looked, 2 * tick), now
            for slot in range(workers):
                at = (self._marks.files[slot], self._marks.counts[slot])
                if at[0] == 0 or at != seen[slot]:
                    seen[slot], still[slot] = at, 0.0
                    continue
                still[slot] += passed
                if still[slot] >= self._limit and at[0] not in self.stopped:
                    self.stopped.add(at[0])
                    with contextlib.suppress(OSError):  # it ended by itself meanwhile
                        os.kill(self._marks.pids[slot], _KILL)


# Windows has no SIGKILL; there os.kill ends the process at once whatever the signal.
_KILL = getattr(signal, "SIGKILL", signal.SIGTERM)

# One worker's own: what it prepares with, or why it has nothing to prepare with, and where
# it marks its progress.
_preparer: Preparer | None = None
_unbuilt: str | None = None
_marks: _Marks | None = None
_slot = 0


def _mark() -> None:
    _marks.counts[_slot] += 1


def _init_worker(make_preparer: bytes, embed_turn: Lock, marks: _Marks) -> None:
    global _preparer, _unbuilt, _marks, _slot
    _marks, _slot = marks, marks.take_slot()
    progress.watch(_mark)
    endpoints.take_turns(embed_turn)
    # A stdio MCP server's stdout is its protocol channel, and this process inherited it.
    os.dup2(2, 1)
    # Tesseract's OpenMP threads would otherwise multiply with the workers.
    os.environ.setdefault("OMP_THREAD_LIMIT", "1")
    # Kept, never raised: an initializer that raises breaks the pool, and every file would
    # read as a crash. Unpickled here, inside the try, for the same reason.
    try:
        _preparer = pickle.loads(make_preparer)()
    except Exception as e:
        _unbuilt = str(e)


def _prepare(path: Path, number: int) -> Prepared:
    if _unbuilt is not None:
        return Prepared(path, None, _unbuilt)
    _marks.files[_slot] = number
    try:
        return prepare_one(_preparer, path)
    finally:
        _marks.files[_slot] = 0


def _run(
    make_preparer: bytes,
    waiting: deque[Path],
    workers: int,
    in_flight: int,
    file_timeout: float | None,
) -> Generator[Prepared, None, list[Path]]:
    """Prepare paths from the left of `waiting` in one pool, each yielded as it finishes.
    Returns the paths the pool had in flight when a worker died, else [].

    When a worker is stopped for making no progress, its file fails with WORKER_STALLED,
    and the others in flight go back to the left of `waiting`: none of them broke the pool.
    """
    # Spawn, never fork: the parent may be the MCP server with LanceDB and sync threads
    # running, and a forked child inherits their locks in whatever state they are in.
    context = multiprocessing.get_context("spawn")
    marks = _Marks(context, workers)
    pool = ProcessPoolExecutor(
        workers,
        mp_context=context,
        initializer=_init_worker,
        # A lock per pool: a worker that dies holding it takes the pool down, not the next.
        initargs=(make_preparer, context.Lock(), marks),
    )
    running: dict[Future[Prepared], tuple[Path, int]] = {}
    numbers = itertools.count(1)
    with _StallWatch(marks, file_timeout) as watch:
        try:
            while waiting or running:
                while waiting and len(running) < in_flight:
                    path, number = waiting[0], next(numbers)
                    running[pool.submit(_prepare, path, number)] = (path, number)
                    waiting.popleft()
                done, _ = wait(running, return_when=FIRST_COMPLETED)
                for future in done:
                    result = future.result()
                    del running[future]
                    yield result
        except BrokenProcessPool:
            stalled = [path for path, number in running.values() if number in watch.stopped]
            others = [path for path, number in running.values() if number not in watch.stopped]
            if not stalled:
                return others
            waiting.extendleft(reversed(others))
            for path in stalled:
                yield Prepared(path, None, WORKER_STALLED.format(limit=file_timeout))
        finally:
            pool.shutdown(wait=True, cancel_futures=True)
    return []


# Every pool sizes itself against the whole machine, so in one process, which may serve
# several indexes, only one runs at a time; the sync of another index waits for it.
_POOL_GATE = threading.Lock()
POOL_WAIT = (
    "waiting for another index's sync in this process to finish its workers; this sync's "
    "workers start then"
)
POOL_WAITED = "the workers this sync waited for have finished; its own start now"


def prepare_files(
    make_preparer: Callable[[], Preparer],
    paths: Sequence[Path],
    *,
    workers: int,
    file_timeout: float | None = None,
    on_event: Callable[[str], None] | None = None,
) -> Iterator[Prepared]:
    """Each of `paths` prepared in one of `workers` processes, yielded as it finishes.

    At most twice `workers` files are handed to the pool and not yet yielded. A worker that
    dies takes its pool down with those files. They are prepared again one at a time in a
    one-worker pool, replaced whenever a file breaks it, so only a file that kills its
    worker fails, with WORKER_DIED; a fresh pool then takes the rest.

    With a `file_timeout`, a file that makes no progress (`progress.mark`) for that many
    seconds has its worker stopped and fails with WORKER_STALLED.

    While one call's pools run in this process, another call starts none until that call
    has ended, and tells `on_event` when it starts and stops waiting; closing an iterator
    ends its call.
    """
    factory = pickle.dumps(make_preparer)
    waiting = deque(paths)
    waited = not _POOL_GATE.acquire(blocking=False)
    if waited:
        if on_event is not None:
            on_event(POOL_WAIT)
        _POOL_GATE.acquire()
    try:
        if waited and on_event is not None:
            on_event(POOL_WAITED)
        while waiting:
            suspects = deque(
                (yield from _run(factory, waiting, workers, 2 * workers, file_timeout))
            )
            while suspects:
                for path in (yield from _run(factory, suspects, 1, 1, file_timeout)):
                    yield Prepared(path, None, WORKER_DIED)
    finally:
        _POOL_GATE.release()


class BatchWriter:
    """Prepared documents held until `batch_rows` chunks are waiting, then written in one
    `Store.replace_sources` call.

    A batch the store refuses is written one source at a time with `replace_source`, so one
    source's failure is that source's alone. The records keep their stamps, which makes the
    retry safe over a batch that failed half-way: a source whose merge had committed is
    matched row for row and updated, and its document row and signature are written again.
    An IndexBusyError is never a file's failure and propagates.
    """

    def __init__(self, store: Store, *, indexed: Container[str], batch_rows: int | None = None):
        self._store = store
        self._indexed = indexed
        self._batch_rows = BATCH_ROWS if batch_rows is None else batch_rows
        self._batch: list[tuple[str, Sequence[ChunkRecord]]] = []
        self._rows = 0

    def add(self, source: str, records: Sequence[ChunkRecord]) -> list[Written]:
        self._batch.append((source, records))
        self._rows += len(records)
        return self.flush() if self._rows >= self._batch_rows else []

    def flush(self) -> list[Written]:
        batch, self._batch, self._rows = self._batch, [], 0
        if not batch:
            return []
        from minirag_mcp.store import IndexBusyError

        try:
            self._store.replace_sources(batch, indexed=self._indexed)
        except IndexBusyError:
            raise
        except Exception:
            return [self._write_one(source, records) for source, records in batch]
        return [(source, None) for source, _ in batch]

    def _write_one(self, source: str, records: Sequence[ChunkRecord]) -> Written:
        from minirag_mcp.store import IndexBusyError

        try:
            self._store.replace_source(source, records)
        except IndexBusyError:
            raise
        except Exception as e:
            return source, str(e)
        return source, None
