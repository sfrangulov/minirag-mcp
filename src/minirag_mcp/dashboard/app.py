"""The dashboard's routes, all under `/dashboard`. Which request may reach them is
`LoopbackGuard`'s decision (http_server.py); every page is built off the event loop, so
an MCP client never waits on the statistics of an index, and after the registry has
followed an edit of the indexes file, as every MCP call does first."""

from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import datetime

from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import MutableHeaders
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, RedirectResponse, Response
from starlette.routing import Route
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from minirag_mcp import __version__
from minirag_mcp.dashboard.data import DashboardData
from minirag_mcp.dashboard.render import (
    render_folder,
    render_index,
    render_message,
    render_overview,
)
from minirag_mcp.dashboard.sessions import COOKIE, COOKIE_PATH, SESSION_TTL, Sessions
from minirag_mcp.registry import IndexRegistry

DASHBOARD_PATH = COOKIE_PATH
LOGIN_PATH = f"{DASHBOARD_PATH}/login"
CODE_PATH = f"{DASHBOARD_PATH}/code"
NOT_SIGNED_IN = "Not signed in"
SIGN_IN = "Run `minirag-mcp dashboard` in a terminal to open this page."
CODE_REFUSED = f"This sign-in link was used already or has expired. {SIGN_IN}"
PAGE_FAILED = "This page could not be built"
SEE_LOG = (
    "The reason is in the server's log: ~/Library/Logs/minirag-mcp.log when the LaunchAgent "
    "runs it, else the terminal where `minirag-mcp serve` runs."
)
NOT_FOUND = "Not found"
UNREADABLE = "This index cannot be read now"
CONTENT_SECURITY_POLICY = (
    "default-src 'none'; style-src 'unsafe-inline'; img-src data:; form-action 'none'; "
    "frame-ancestors 'none'; base-uri 'none'"
)

logger = logging.getLogger(__name__)


def is_dashboard_path(path: str) -> bool:
    """Whether `path` is one a browser sends the session cookie to (RFC 6265 path-match
    of COOKIE_PATH)."""
    return path == DASHBOARD_PATH or path.startswith(DASHBOARD_PATH + "/")


def dashboard_headers(app: ASGIApp) -> ASGIApp:
    """`app` with each response kept out of every cache, which would copy the client file
    names a page lists to disk and show them after the session ended, and allowed to load,
    frame or post nothing."""

    async def answer(scope: Scope, receive: Receive, send: Send) -> None:
        async def sending(message: Message) -> None:
            if message["type"] == "http.response.start":
                message.setdefault("headers", [])
                headers = MutableHeaders(scope=message)
                headers["Cache-Control"] = "no-store"
                headers["Content-Security-Policy"] = CONTENT_SECURITY_POLICY
            await send(message)

        await app(scope, receive, sending)

    return answer


def not_signed_in() -> HTMLResponse:
    return HTMLResponse(render_message(NOT_SIGNED_IN, SIGN_IN), status_code=401)


def _generated() -> str:
    return datetime.now().strftime("%d.%m.%Y %H:%M")


def _not_found(text: str) -> tuple[int, str]:
    return 404, render_message(NOT_FOUND, text)


async def _page(registry: IndexRegistry, build: Callable[[], tuple[int, str]]) -> HTMLResponse:
    def fresh() -> tuple[int, str]:
        registry.refresh()
        return build()

    try:
        status, page = await run_in_threadpool(fresh)
        # Inside the try: it encodes the page, which may fail too.
        return HTMLResponse(page, status_code=status)
    except Exception:
        logger.exception("minirag dashboard: a page could not be built")
        return HTMLResponse(render_message(PAGE_FAILED, SEE_LOG), status_code=500)


def dashboard_app(registry: IndexRegistry, sessions: Sessions) -> Starlette:
    data = DashboardData(registry)

    async def overview(request: Request) -> Response:
        def build() -> tuple[int, str]:
            views = data.overview()
            page = render_overview(
                views, unloaded=data.unloaded(), version=__version__, generated=_generated()
            )
            return 200, page

        return await _page(registry, build)

    async def index(request: Request) -> Response:
        name = request.path_params["name"]

        def build() -> tuple[int, str]:
            view = data.index(name)
            if view is None:
                return _not_found(f"No index is named {name} here.")
            return 200, render_index(view, version=__version__, generated=_generated())

        return await _page(registry, build)

    async def folder(request: Request) -> Response:
        name = request.path_params["name"]
        path = request.query_params.get("path", "")
        direct, outside = "direct" in request.query_params, "outside" in request.query_params

        def build() -> tuple[int, str]:
            view = data.index(name)
            if view is None:
                return _not_found(f"No index is named {name} here.")
            if view.documents is None:
                return 503, render_message(UNREADABLE, f"{name}: {view.why or view.stats_error}")
            files = data.outside(name) if outside else data.folder(name, path, direct=direct)
            if files is None:
                return _not_found(
                    f"Every document of {name} is in its folders."
                    if outside
                    else f"{name} holds no indexed folder {path}."
                )
            page = render_folder(
                view,
                None if outside else path,
                files,
                direct=direct,
                version=__version__,
                generated=_generated(),
            )
            return 200, page

        return await _page(registry, build)

    async def login(request: Request) -> Response:
        session_id = sessions.redeem(request.query_params.get("code", ""))
        if session_id is None:
            return HTMLResponse(render_message(NOT_SIGNED_IN, CODE_REFUSED), status_code=401)
        response = RedirectResponse(DASHBOARD_PATH, status_code=303)
        response.set_cookie(
            COOKIE,
            session_id,
            max_age=int(SESSION_TTL),
            path=COOKIE_PATH,
            httponly=True,
            samesite="Strict",
        )
        return response

    async def code(request: Request) -> Response:
        return JSONResponse({"code": sessions.new_code()})

    return Starlette(
        routes=[
            Route(DASHBOARD_PATH, overview, methods=["GET"]),
            Route(f"{DASHBOARD_PATH}/index/{{name}}", index, methods=["GET"]),
            Route(f"{DASHBOARD_PATH}/index/{{name}}/folder", folder, methods=["GET"]),
            Route(LOGIN_PATH, login, methods=["GET"]),
            Route(CODE_PATH, code, methods=["POST"]),
        ]
    )
