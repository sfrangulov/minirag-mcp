"""The dashboard's pages as self-contained HTML: one inlined stylesheet, no script, no
request off the machine. Every value that comes from an index is escaped here, once."""

from __future__ import annotations

import re
from datetime import datetime
from functools import cache
from html import escape
from importlib import resources
from pathlib import Path
from urllib.parse import quote

from minirag_mcp.dashboard.attention import Attention, attention, failed_count, grouped, ran_later
from minirag_mcp.dashboard.data import FileRow, FolderStats, IndexView, RootStats, Unloaded

KIND_FACET = "type"
KIND_COLORS = ("#002B49", "#5E8AB4", "#0085CA", "#8CC8E7", "#B2DAEF")
OTHER_COLOR = "#D9D9D9"
SUB_FOLDERS_SHOWN = 12
NO_REPORT = '<span class="dim">no sync recorded</span>'
UNKNOWN = '<span class="dim">&ndash;</span>'

# A sync "succeeded" once it ran to its end, whatever files it failed on.
_OUTCOME = {"succeeded": "finished", "failed": '<span class="bad">failed</span>'}
_RAN_BY = {"cli": "the command line", "server": "the server"}
# What a sync counted, in the words of whoever reads it. Left out: `scanned`, the sum of the
# others; `ignored`, told beside the patterns; `signed`, upkeep that changes no document.
_COUNTS = (
    ("ingested", "new or changed"),
    ("moved", "moved"),
    ("deleted", "deleted"),
    ("skipped", "unchanged"),
    ("relabelled", "labelled again"),
    ("largeTables", "tables left out"),
    ("unreadable", "kept but unreadable here"),
    ("failed", "failed"),
)
_STATE_CLASS = {"ready": "ok", "rebuild pending": "warn", "syncing": "warn", "unavailable": "bad"}


@cache
def _css() -> str:
    return resources.files("minirag_mcp.dashboard").joinpath("style.css").read_text("utf-8")


def _e(value: object) -> str:
    # A file name that is not UTF-8 reaches a report with lone surrogates in place of its
    # bytes (os.fsdecode), and a page holding one cannot be encoded.
    return escape(re.sub("[\ud800-\udfff]", "\ufffd", str(value)), quote=True)


def _tilde(path: str) -> str:
    """`path` with the home folder shown as `~`, for display only: a link keeps the path."""
    home = str(Path.home()).rstrip("/")
    if home and (path == home or path.startswith(home + "/")):
        return "~" + path[len(home) :]
    return path


def _prose(value: object) -> str:
    """A sentence, escaped: paths under the home folder from `~`, `commands` set as code."""
    text, home = str(value), str(Path.home()).rstrip("/")
    if home:
        text = re.sub(rf"(?<![\w/.-]){re.escape(home)}(?![\w.-])", "~", text)
    return re.sub(r"`([^`]+)`", r"<code>\1</code>", _e(text))


def _n(value: int | None) -> str:
    return UNKNOWN if value is None else grouped(value)


def _failed(value: int | None) -> str:
    return f'<span class="bad">{_n(value)}</span>' if value else _n(value)


def _when(stamp: object) -> str:
    """`stamp` as escaped text: a report value that is not a timestamp is shown as it is."""
    if not stamp:
        return ""
    try:
        moment = datetime.fromisoformat(str(stamp)).astimezone()
    except (ValueError, OverflowError, OSError):
        return _e(stamp)
    return moment.strftime("%d.%m.%Y %H:%M")


def _sync_summary(view: IndexView) -> str:
    latest = view.latest
    if view.report_problem:
        return '<span class="dim">unknown: its record cannot be read</span>'
    if latest is None:
        return NO_REPORT
    text = _when(latest.get("finishedAt"))
    if latest.get("scope"):
        text += ", one folder only"
    if latest.get("outcome") == "failed":
        text += ', <span class="bad">failed</span>'
    return text


def _index_href(name: str) -> str:
    return f"/dashboard/index/{quote(name, safe='')}"


def _folder_href(name: str, path: str, *, direct: bool = False) -> str:
    only = "&direct=1" if direct else ""
    return f"{_index_href(name)}/folder?path={quote(path, safe='')}{only}"


def _pct(part: int, whole: int) -> str:
    pct = round(100 * part / whole) if whole else 0
    return "&lt;1%" if part and not pct else f"{pct}%"


def _page(title: str, head: str, body: str) -> str:
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        # An icon of its own, or the browser asks for /favicon.ico and is refused.
        '<link rel="icon" href="data:,">'
        f"<title>{_e(title)}</title><style>{_css()}</style></head><body>"
        f'<header class="top"><div class="wrap">{head}</div></header>'
        f'<main class="wrap">{body}</main></body></html>'
    )


def _brand_head(version: str, generated: str, crumbs: str = "") -> str:
    return (
        f'<a class="brand" href="/dashboard">minirag</a>{crumbs}'
        f'<span class="meta" style="margin-left:auto"><span class="ver">{_e(version)}</span>'
        f" &middot; generated {_e(generated)}</span>"
    )


def _state_cell(view: IndexView) -> str:
    cls = _STATE_CLASS.get(view.state, "warn")
    return f'<span class="state {cls}">{_e(view.state)}</span>'


def _failures(view: IndexView) -> int | None:
    """What the last full sync counted as failed, or a later one of a folder when that is
    more: the two may name the same files, so they do not add up. The report's list holds
    notices too, which no sync counts: a folder it could not see into that holds nothing
    indexed, say."""
    later = failed_count(view.latest) if ran_later(view) else 0
    if view.coverage is None:
        return later or None
    return max(failed_count(view.coverage), later)


def _large(view: IndexView) -> int | None:
    return None if view.coverage is None else len(view.coverage.get("largeTables", []))


def _bar(parts: list[tuple[int, str]], whole: int) -> str:
    spans = "".join(
        f'<span style="width:{100 * n / whole:.2f}%;background:{color}"></span>'
        for n, color in parts
        if n > 0 and whole
    )
    return f'<div class="bar">{spans}</div>'


def _share(part: int, whole: int) -> str:
    return (
        f'<div class="share">{_bar([(part, "#0085CA")], whole)}'
        f'<span class="num">{_pct(part, whole)}</span></div>'
    )


def _tile(figure: str, caption: str) -> str:
    return (
        f'<div class="tile"><div class="fig">{figure}</div>'
        f'<div class="cap">{_e(caption)}</div></div>'
    )


def _tiles(view: IndexView) -> str:
    tiles = [_tile(_n(view.documents), "documents"), _tile(_n(view.chunks), "chunks")]
    failed, large = _failures(view), _large(view)
    if failed is not None:
        tiles.append(_tile(_failed(failed), "failed"))
    if large is not None:
        tiles.append(_tile(_n(large), "tables left out"))
    return f'<div class="tiles">{"".join(tiles)}</div>'


def _last_sync_line(view: IndexView) -> str:
    return f'<p class="read"><b>Last sync:</b> {_sync_summary(view)}</p>'


def _outside_link(view: IndexView) -> str:
    return f'<a href="{_e(_index_href(view.name))}/folder?outside=1">Not from these folders</a>'


def _root_label(view: IndexView, root: RootStats) -> str:
    """The root's path, a link unless what the root holds is unknown."""
    path = _e(_tilde(root.path))
    if root.documents is None:
        return path
    return f'<a href="{_e(_folder_href(view.name, root.path))}">{path}</a>'


def _roots_table(view: IndexView) -> str:
    rows = []
    for root in (*view.roots, *([view.outside] if view.outside else [])):
        label = _outside_link(view) if root is view.outside else _root_label(view, root)
        share = UNKNOWN if root.chunks is None else _share(root.chunks, view.chunks or 0)
        rows.append(
            f'<tr><td class="path">{label}</td><td class="num">{_n(root.documents)}</td>'
            f'<td class="num">{_n(root.chunks)}</td><td>{share}</td></tr>'
        )
    return (
        '<div class="scroll"><table><thead><tr><th>Where it comes from</th>'
        '<th class="num">Documents</th><th class="num">Chunks</th><th>Share of chunks</th>'
        f"</tr></thead><tbody>{''.join(rows)}</tbody></table></div>"
    )


def _kinds(view: IndexView) -> str:
    facet = view.facets.get(KIND_FACET)
    if not facet:
        return ""
    counts = sorted(
        ((vid, int(v.get("count", 0))) for vid, v in facet.get("values", {}).items()),
        key=lambda item: (-item[1], item[0]),
    )
    counts = [c for c in counts if c[1] > 0]
    total = sum(n for _, n in counts)
    if not total:
        return ""
    top, rest = counts[: len(KIND_COLORS)], counts[len(KIND_COLORS) :]
    parts = [(n, KIND_COLORS[i]) for i, (_, n) in enumerate(top)]
    legend = [(vid, n, KIND_COLORS[i]) for i, (vid, n) in enumerate(top)]
    if rest:
        other = sum(n for _, n in rest)
        parts.append((other, OTHER_COLOR))
        legend.append(("other kinds", other, OTHER_COLOR))
    items = "".join(
        f'<span><i style="background:{color}"></i>{_e(name)} {_n(n)}</span>'
        for name, n, color in legend
    )
    uncertain, doubt = int(facet.get("uncertain", 0)), ""
    if uncertain:
        have = "has" if uncertain == 1 else "have"
        doubt = (
            f'<p class="read">{_n(uncertain)} of {_plural(total, "document")} {have} an '
            "uncertain kind.</p>"
        )
    return (
        f'<h3>Kinds of documents</h3>{_bar(parts, total)}<div class="legend">{items}</div>{doubt}'
    )


def _unloaded(unloaded: Unloaded | None, *, commands: bool) -> str:
    if unloaded is None:
        return ""
    refused = " Until it loads, the commands below are refused." if commands else ""
    return (
        f'<div class="note"><b>{_e(unloaded.file)} did not load:</b> '
        f"{_prose(unloaded.error.rstrip('.'))}; the indexes it listed before are still served."
        f"{refused}</div>"
    )


def _attention(view: IndexView, found: Attention) -> str:
    listed = f' <a href="{_e(_index_href(view.name))}#failed">All failures</a>'
    problems = "".join(
        f"<p><b>{_e(p.title)}{f', {_when(p.at)}' if p.at else ''}{':' if p.cause else '.'}</b>"
        f"{f' {_prose(p.cause)}' if p.cause else ''}{listed if p.listed else ''}</p>"
        for p in found.problems
    )
    command = f" <code>{_e(found.command)}</code>" if found.command else ""
    step = (
        f'<p class="next"><b>Next:</b> <span>{_e(found.step)}</span>{command}</p>'
        if found.step
        else ""
    )
    return f'<div class="att {found.level}">{problems}{step}</div>'


def _overview_row(view: IndexView) -> str:
    found = attention(view)
    why = f'<tr class="why"><td colspan="7">{_attention(view, found)}</td></tr>' if found else ""
    return (
        f"<tbody{' class=has-why' if found else ''}>"
        f'<tr><td><a class="idx-name" href="{_e(_index_href(view.name))}">{_e(view.name)}</a></td>'
        f"<td>{_state_cell(view)}</td>"
        f'<td class="num">{_n(view.documents)}</td><td class="num">{_n(view.chunks)}</td>'
        f'<td>{_sync_summary(view)}</td><td class="num">{_failed(_failures(view))}</td>'
        f'<td class="num">{_n(_large(view))}</td></tr>{why}</tbody>'
    )


def _plural(n: int, word: str) -> str:
    return f"{_n(n)} {word}{'' if n == 1 else 's'}"


def _indexes(n: int) -> str:
    return f"{_n(n)} {'index' if n == 1 else 'indexes'}"


def _lead(views: list[IndexView], documents: int, chunks: int) -> str:
    """Whether anything is asked of the owner, then what the indexes hold together."""
    need, total = sum(attention(v) is not None for v in views), _indexes(len(views))
    if need:
        text = f"<b>{_n(need)} of {total} {'needs' if need == 1 else 'need'} your attention.</b> "
    else:
        text = f"Nothing needs your attention. {total}, "
    text += f"{_plural(documents, 'document')} in {_plural(chunks, 'chunk')}"
    unknown = [v.name for v in views if v.documents is None]
    return text + (f", not counting {_e(', '.join(unknown))}." if unknown else ".")


def render_overview(
    views: list[IndexView], *, version: str, generated: str, unloaded: Unloaded | None = None
) -> str:
    documents = sum(v.documents or 0 for v in views)
    chunks = sum(v.chunks or 0 for v in views)
    failed = sum(_failures(v) or 0 for v in views)
    large = sum(_large(v) or 0 for v in views)
    asked = [found for v in views if (found := attention(v))]
    summary = (
        f"{_unloaded(unloaded, commands=any(a.command for a in asked))}"
        f'<h1>What the indexes hold</h1><p class="lead">{_lead(views, documents, chunks)}</p>'
        '<div class="scroll"><table class="overview"><thead><tr><th>Index</th><th>State</th>'
        '<th class="num">Documents</th><th class="num">Chunks</th><th>Last sync</th>'
        '<th class="num">Failed</th><th class="num">Tables left out</th></tr></thead>'
        f"{''.join(_overview_row(v) for v in views)}"
        f'<tfoot><tr><td>Total</td><td></td><td class="num">{_n(documents)}</td>'
        f'<td class="num">{_n(chunks)}</td><td></td><td class="num">{_n(failed)}</td>'
        f'<td class="num">{_n(large)}</td></tr></tfoot></table></div>'
    )
    sections = []
    for v in views:
        desc = f'<p class="idx-desc">{_e(v.description)}</p>' if v.description else ""
        # Ready is the normal state, and the table above has said it.
        state = "" if v.state == "ready" else _state_cell(v)
        sections.append(
            '<section class="idx"><div class="idx-head">'
            f'<h2><a href="{_e(_index_href(v.name))}">{_e(v.name)}</a></h2>{state}</div>'
            f'{desc}<div class="grid"><div>{_roots_table(v)}{_kinds(v)}</div>'
            f"<div>{_tiles(v)}{_last_sync_line(v)}</div></div></section>"
        )
    return _page("minirag dashboard", _brand_head(version, generated), summary + "".join(sections))


def _folder_rows(view: IndexView, root: RootStats) -> str:
    out = []
    for folder in root.folders:
        out.append(_folder_row(view, folder))
    return "".join(out)


def _folder_link(view: IndexView, folder: FolderStats) -> str:
    href = _folder_href(view.name, folder.path, direct=folder.direct)
    return f'<a href="{_e(href)}">{_e(folder.name)}</a>'


def _folder_row(view: IndexView, folder: FolderStats) -> str:
    shown = folder.children[:SUB_FOLDERS_SHOWN]
    subs = "".join(
        f'<div class="sub"><span></span><span class="name">{_folder_link(view, c)}</span>'
        f'<span class="num">{_n(c.documents)}</span><span class="num">{_n(c.chunks)}</span>'
        f"<span>{_share(c.chunks, view.chunks or 0)}</span></div>"
        for c in shown
    )
    more = len(folder.children) - len(shown)
    if more > 0:
        subs += (
            '<div class="sub"><span></span><span class="dim">'
            f"&hellip; {_plural(more, 'more folder')}</span>"
            "<span></span><span></span><span></span></div>"
        )
    return (
        '<details><summary><span class="tw"></span>'
        f'<span class="name">{_folder_link(view, folder)}</span>'
        f'<span class="num">{_n(folder.documents)}</span>'
        f'<span class="num">{_n(folder.chunks)}</span>'
        f"<span>{_share(folder.chunks, view.chunks or 0)}</span></summary>{subs}</details>"
    )


def _folders(view: IndexView) -> str:
    blocks = []
    for root in view.roots:
        label = _root_label(view, root)
        if root.documents is None:
            blocks.append(f'<div class="root">{label}</div>')
            continue
        held = (
            '<div class="thead"><span></span><span>Folder</span><span class="num">Documents</span>'
            '<span class="num">Chunks</span><span>Share of chunks</span></div>'
            f"{_folder_rows(view, root)}"
            if root.documents
            else '<p class="dim">No document is indexed from here.</p>'
        )
        blocks.append(
            f'<div class="root">{label} <span class="dim">{_holds(root)}</span></div>{held}'
        )
    if not blocks:
        return '<p class="dim">No document root is configured.</p>'
    if view.documents is None:
        blocks.append('<p class="dim">What they hold is not known now.</p>')
    if view.outside:
        blocks.append(
            f'<div class="root">{_outside_link(view)} '
            f'<span class="dim">{_holds(view.outside)}</span></div>'
        )
    return "".join(blocks)


def _holds(root: RootStats) -> str:
    return (
        f"&middot; {_plural(root.documents or 0, 'document')}"
        f" &middot; {_plural(root.chunks or 0, 'chunk')}"
    )


def _counts_text(counts: dict) -> str:
    told = [(counts.get(key), words) for key, words in _COUNTS]
    parts = [f"{_n(n)}&nbsp;{words}" for n, words in told if isinstance(n, int) and n]
    return ", ".join(parts) or "nothing to do"


def _last_sync_panel(view: IndexView) -> str:
    latest = view.latest
    if latest is None:
        return f"<h3>Last sync</h3><p>{_sync_summary(view)}</p>"
    outcome, ran_by = latest.get("outcome", ""), latest.get("ranBy", "")
    scope = latest.get("scope")
    rows = [
        ("Finished", _when(latest.get("finishedAt"))),
        ("Started from", _e(_RAN_BY.get(ran_by, ran_by))),
        ("Covered", _e(_tilde(scope)) if scope else "the whole index"),
        ("Result", _OUTCOME.get(outcome, _e(outcome))),
    ]
    if outcome != "failed":
        rows.append(("Files", _counts_text(latest.get("counts") or {})))
    dl = "".join(f"<dt>{_e(k)}</dt><dd>{v}</dd>" for k, v in rows)
    return f'<h3>Last sync</h3><div class="panel"><dl>{dl}</dl></div>'


def _ran_later(latest: dict) -> str:
    """What became of a sync that ran after the one the lists are from."""
    scope, failed = latest.get("scope"), failed_count(latest)
    result = ""
    if latest.get("outcome") == "failed":
        result = " and failed"
    elif failed:
        result = f" and failed on {_plural(failed, 'file')}"
    return (
        f'<div class="note">A sync{f" of {_e(_tilde(scope))}" if scope else ""} ran later, at '
        f"{_when(latest.get('finishedAt'))},{result}; the lists below are from the last full "
        "sync.</div>"
    ).replace(",;", ";")


def _noted(failed: int, total: int) -> str:
    """How many of the `total` entries listed are failures; nothing when all of them are."""
    if failed == total:
        return ""
    if not failed:
        text = "These are notes, not failures."
    elif failed < total:
        text = f"{_n(failed)} of these {_n(total)} are failures, the others notes."
    else:
        text = f"The sync counted {_plural(failed, 'failure')} in all."
    return f'<p class="read">{text}</p>'


def _coverage(view: IndexView) -> str:
    cov, latest = view.coverage, view.latest
    if cov is None:
        if latest is None:
            return ""
        return (
            "<h3>Did not get in</h3>"
            '<p class="dim">Not known: no full sync has finished, and only one lists them.</p>'
        )
    later = _ran_later(latest) if latest is not None and ran_later(view) else ""
    errors, failed = cov.get("errors", []), failed_count(cov)
    total = int(cov.get("errorsTotal", len(errors)))
    when = _when(cov.get("finishedAt"))
    out = [f"<h3>Did not get in at the last full sync &middot; {when}</h3>{later}"]
    if errors:
        rows = "".join(
            f'<tr><td class="path">{_e(_tilde(e.get("source", "")))}</td>'
            f'<td class="path">{_prose(e.get("error", ""))}</td></tr>'
            for e in errors
        )
        if total > len(errors):
            out.append(f'<p class="read">Showing {_n(len(errors))} of {_n(total)} entries.</p>')
        out.append(
            '<div class="scroll"><table class="halves"><thead><tr><th>File</th>'
            f"<th>What the sync said</th></tr></thead><tbody>{rows}</tbody></table></div>"
            f"{_noted(failed, total)}"
        )
    elif failed:
        out.append(_noted(failed, 0))
    elif _failures(view) or (latest or {}).get("outcome") == "failed":
        out.append('<p class="dim">Nothing failed in that sync.</p>')
    else:
        out.append('<p class="good">Nothing failed.</p>')
    large = cov.get("largeTables", [])
    out.append(f"<h3>Tables left out for their size ({_n(len(large))})</h3>")
    if large:
        rows = "".join(f'<tr><td class="path">{_e(_tilde(s))}</td></tr>' for s in large)
        limit = (
            ""
            if view.max_table_rows is None
            else f"A table with more than {_n(view.max_table_rows)} data rows is left out; "
        )
        out.append(
            '<div class="scroll"><table><thead><tr><th>File</th></tr></thead>'
            f"<tbody>{rows}</tbody></table></div>"
            f'<p class="read">{limit}<code>max_table_rows</code> in indexes.toml sets the '
            "limit.</p>"
        )
    else:
        out.append('<p class="dim">None.</p>')
    return f'<div id="failed">{"".join(out)}</div>'


def _index_panel(view: IndexView) -> str:
    limit = "no limit" if view.max_table_rows is None else f"{_n(view.max_table_rows)} data rows"
    rows = [
        ("Model", view.model),
        ("Word forms", view.fts_language or "default"),
        ("Reranker", view.reranker or "none"),
        ("Largest table", limit),
    ]
    dl = "".join(f"<dt>{k}</dt><dd>{_e(v)}</dd>" for k, v in rows)
    return f'<div class="panelbar">Settings</div><div class="panel"><dl>{dl}</dl></div>'


def _exclusions(view: IndexView) -> str:
    items = "".join(f"<li><code>{_e(p)}</code></li>" for p in view.exclude)
    body = f'<ul class="pat">{items}</ul>' if items else '<p class="dim">None.</p>'
    kept_out = ((view.coverage or {}).get("counts") or {}).get("ignored")
    told = ""
    if isinstance(kept_out, int) and kept_out:
        by = "these patterns and any .miniragignore" if items else ".miniragignore"
        files = "file or folder was" if kept_out == 1 else "files and folders were"
        told = (
            f'<p class="read">{_n(kept_out)} {files} kept out at the last full sync, by {by}. '
            "A folder counts once.</p>"
        )
    return f"<h3>Exclusion patterns ({_n(len(view.exclude))})</h3>{told}{body}"


def render_index(view: IndexView, *, version: str, generated: str) -> str:
    head = _brand_head(
        version,
        generated,
        f'<span class="crumbs"><a href="/dashboard">All indexes</a> / {_e(view.name)}</span>',
    )
    desc = f'<p class="idx-desc">{_e(view.description)}</p>' if view.description else ""
    found = attention(view)
    body = (
        f'<div class="idx-head"><h1>{_e(view.name)}</h1>{_state_cell(view)}</div>{desc}'
        f"{_attention(view, found) if found else ''}"
        f'<div class="grid"><div><h3>Folders</h3>{_folders(view)}{_kinds(view)}'
        f"{_coverage(view)}{_exclusions(view)}</div>"
        f"<div>{_tiles(view)}{_last_sync_panel(view)}{_index_panel(view)}</div></div>"
    )
    return _page(f"{view.name} - minirag dashboard", head, body)


def render_folder(
    view: IndexView,
    path: str | None,
    files: list[FileRow],
    *,
    version: str,
    generated: str,
    direct: bool = False,
) -> str:
    """The files under `path`, or only those `direct`ly in it; with no path, the documents
    outside every folder of the index."""
    head = _brand_head(
        version,
        generated,
        '<span class="crumbs"><a href="/dashboard">All indexes</a> / '
        f'<a href="{_e(_index_href(view.name))}">{_e(view.name)}</a></span>',
    )
    if files:
        rows = "".join(
            f'<tr><td class="path">{_e(f.title)}<br>'
            f'<span class="dim">{_e(_tilde(f.source))}</span></td>'
            f'<td class="num">{_n(f.chunks)}</td><td>{_e(f.labels.get(KIND_FACET, ""))}</td>'
            f'<td class="when">{_when(f.ingested)}</td></tr>'
            for f in files
        )
        table = (
            '<div class="scroll"><table><thead><tr><th>Title</th><th class="num">Chunks</th>'
            f"<th>Kind</th><th>Indexed</th></tr></thead><tbody>{rows}</tbody></table></div>"
        )
    else:
        table = '<p class="dim">No indexed files in this folder.</p>'
    if path is None:
        title, what = "Not from the folders of this index", "Not from the folders of this index"
    else:
        title, what = _tilde(path), f"<code>{_e(_tilde(path))}</code>"
        if direct:
            what += ", without its subfolders"
    body = (
        f"<h1>{_e(view.name)}</h1>"
        f'<p class="lead">{what} &middot; {_plural(len(files), "document")}</p>{table}'
    )
    return _page(f"{title} - minirag dashboard", head, body)


def render_message(title: str, text: str) -> str:
    head = '<a class="brand" href="/dashboard">minirag</a>'
    return _page(title, head, f'<h1>{_e(title)}</h1><p class="lead">{_prose(text)}</p>')
