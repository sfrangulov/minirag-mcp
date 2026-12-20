"""Preparers and embedders for spawned sync workers, which import this module by name."""

from __future__ import annotations

import multiprocessing
import os
import time
from pathlib import Path

from conftest import FakeEmbedder
from minirag_mcp import progress
from minirag_mcp.endpoints import EmbeddingEndpoint, Endpoint, EndpointError

SLOW_ROUTER = "http://router.test/v1/embeddings did not answer within 120 s"
CRASH_MARK = "KILLS-ITS-WORKER"
NEVER_RELEASED = "held until its limit: nothing released it"
# Far past any limit a test sets: a hung file that was not stopped shows as a slow failure.
HANG_SECONDS = 60


class Preparer:
    """Reads a file as its own document; told to, writes to stdout, dies, raises, fails as
    an embedding endpoint that timed out, or holds one file until the file `release` names
    exists."""

    def __init__(
        self,
        *,
        crash_on: str = "",
        fail_on: str = "",
        endpoint_down_on: str = "",
        shout: bool = False,
        hold_on: str = "",
        release: str = "",
    ) -> None:
        self.crash_on = crash_on
        self.fail_on = fail_on
        self.endpoint_down_on = endpoint_down_on
        self.shout = shout
        self.hold_on = hold_on
        self.release = release

    def prepare_file(self, path: Path, *, rules_checked: bool, rows_checked: bool) -> str:
        if self.shout:
            print("LEAK-print")
            os.write(1, b"LEAK-fd\n")
        if path.name == self.crash_on:
            os._exit(3)
        if path.name == self.fail_on:
            raise ValueError(f"cannot read {path.name}")
        if path.name == self.endpoint_down_on:
            raise EndpointError(SLOW_ROUTER, timed_out=True)
        if path.name == self.hold_on:
            deadline = time.monotonic() + 30
            while not Path(self.release).exists():
                if time.monotonic() > deadline:
                    return NEVER_RELEASED
                time.sleep(0.01)
        return path.read_text()


class StallingPreparer:
    """Notes each file it starts in `started`; hangs on `hang_on`, and on `slow_on` takes
    1.5 s in short steps, marking its progress after each."""

    def __init__(self, started: str, *, hang_on: str = "", slow_on: str = "") -> None:
        self.started = started
        self.hang_on = hang_on
        self.slow_on = slow_on

    def prepare_file(self, path: Path, *, rules_checked: bool, rows_checked: bool) -> str:
        with open(self.started, "a") as fh:
            fh.write(path.name + "\n")
        if path.name == self.hang_on:
            time.sleep(HANG_SECONDS)
        if path.name == self.slow_on:
            for _ in range(15):
                time.sleep(0.1)
                progress.mark()
        return path.read_text()


class EndpointPreparer:
    """Embeds every file as 40 texts, two requests, through the endpoint at `url`."""

    def __init__(self, url: str) -> None:
        self._endpoint = EmbeddingEndpoint(Endpoint(url, "e5"))

    def prepare_file(self, path: Path, *, rules_checked: bool, rows_checked: bool) -> str:
        return str(len(self._endpoint.embed([path.read_text()] * 40)))


def broken_factory():
    raise RuntimeError("no model here")


class Unloadable:
    """Pickles in the parent; unpickling it, in a worker, raises as `broken_factory` does."""

    def __reduce__(self):
        return broken_factory, ()


class CrashingEmbedder(FakeEmbedder):
    """Kills the worker process embedding a text that holds `CRASH_MARK`, as a native abort
    would. In the process that runs the tests it raises instead."""

    def embed_documents(self, texts):
        if any(CRASH_MARK in t for t in texts):
            if multiprocessing.parent_process() is None:
                raise RuntimeError(f"{CRASH_MARK} embedded outside a worker")
            os._exit(3)
        return super().embed_documents(texts)
