"""Lets work on one file say that it is still moving, to whoever watches this process.

A sync stops a worker whose file has made no mark for `RAG_FILE_TIMEOUT` seconds. Work
whose length grows with the file therefore marks each step: an OCR page, a batch of
vectors. Outside a sync's worker nothing watches, and a mark does nothing.
"""

from __future__ import annotations

from collections.abc import Callable


def _unwatched() -> None:
    pass


_on_mark: Callable[[], None] = _unwatched


def watch(on_mark: Callable[[], None]) -> None:
    global _on_mark
    _on_mark = on_mark


def mark() -> None:
    _on_mark()
