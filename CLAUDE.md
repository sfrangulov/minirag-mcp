# Project Instructions for AI Agents

This file provides instructions and context for AI coding agents working on this project.

<!-- BEGIN BEADS INTEGRATION v:1 profile:minimal hash:7510c1e2 -->
## Beads Issue Tracker

This project uses **bd (beads)** for issue tracking. Run `bd prime` to see full workflow context and commands.

### Quick Reference

```bash
bd ready              # Find available work
bd show <id>          # View issue details
bd update <id> --claim  # Claim work
bd close <id>         # Complete work
```

### Rules

- Use `bd` for ALL task tracking — do NOT use TodoWrite, TaskCreate, or markdown TODO lists
- Run `bd prime` for detailed command reference and session close protocol
- Use `bd remember` for persistent knowledge — do NOT use MEMORY.md files

**Architecture in one line:** issues live in a local Dolt DB; sync uses `refs/dolt/data` on your git remote; `.beads/issues.jsonl` is a passive export. See https://github.com/gastownhall/beads/blob/main/docs/SYNC_CONCEPTS.md for details and anti-patterns.

## Session Completion

**When ending a work session**, you MUST complete ALL steps below. Work is NOT complete until `git push` succeeds.

**MANDATORY WORKFLOW:**

1. **File issues for remaining work** - Create issues for anything that needs follow-up
2. **Run quality gates** (if code changed) - Tests, linters, builds
3. **Update issue status** - Close finished work, update in-progress items
4. **PUSH TO REMOTE** - This is MANDATORY:
   ```bash
   git pull --rebase
   git push
   git status  # MUST show "up to date with origin"
   ```
5. **Clean up** - Clear stashes, prune remote branches
6. **Verify** - All changes committed AND pushed
7. **Hand off** - Provide context for next session

**CRITICAL RULES:**
- Work is NOT complete until `git push` succeeds
- NEVER stop before pushing - that leaves work stranded locally
- NEVER say "ready to push when you are" - YOU must push
- If push fails, resolve and retry until it succeeds
<!-- END BEADS INTEGRATION -->


## Build & Test

Everything runs through `uv`. There is no other supported invocation.

```bash
uv sync                                   # install, including dev dependencies
uv run pytest -q                          # fast suite; the gate for every change
uv run pytest -m slow -q                  # real embedding models, ~2.5 GB download
uv run --extra classify env MINIRAG_TEST_GGUF=<gguf> pytest -m classify -q  # real choice model
uv run ruff check src tests               # lint
uv run ruff format --check src tests      # formatting (src and tests only, see below)
uv run minirag-mcp status --base-dir .    # smoke the CLI
uv build                                  # sdist + wheel into dist/
```

`ruff format --check .` fails on `docs/superpowers/plans/*.md` — those hold Python
in fenced blocks and are frozen historical records. Scope formatting to `src tests`,
which is what CI does.

The slow test downloads the model on first run and caches it; it is excluded by
default via `addopts = "-m 'not slow'"`. Do not remove that marker to "make CI
faster" — the point is that ordinary runs stay offline.

`uv run --extra ocr ...` leaves the extra installed in `.venv`, and a later plain
`uv run` does not remove it. "The suite is green without the extra" is therefore
unverified until `uv sync --exact` has run — that is the command that takes the
extra back out.

## Architecture Overview

An MCP server and a CLI over the same indexes: the one the environment variables
configure, or the named ones of `indexes.toml`, each call answered by one of them. Both
are thin shells around the same core and hold no business logic of their own — a
behavior change belongs in the core, and anything user-visible must appear identically
through both.

```
src/minirag_mcp/
  server.py      FastMCP app, 13 tools          cli/          14 subcommands
                          \                    /
                           pipeline / store / embedder        <- the core
  ingest/parser.py    markitdown: file, HTML, URL -> Markdown + title
  ingest/vtt.py       WebVTT -> transcript turns, bypassing markitdown
  ingest/pipeline.py  parse -> chunk -> embed -> store (replace by source)
  ingest/scanner.py   recursive walk, extension whitelist, sha256 sync diff
  ingest/ignore.py    .miniragignore: gitignore rules per root, loud when unreadable
  chunker/            structural split (code fences atomic) then semantic merge
  embedder.py         fastembed, lazy model load, unit-normalized vectors
  store.py            LanceDB: vectors + BM25 FTS over text and title, hybrid search
  scope.py            the single definition of "is this path inside that prefix"
  literal.py          the single definition of "does this text mention that term"
  abandon.py          a call its client cancelled stops at the next checkpoint
  security.py         document-root containment, URL host rules
  sync.py             one background job, per-file failures never abort it
  sync_report.py      last-sync.json in the index folder: written atomically, read tolerantly
  dashboard/          read-only pages under /dashboard, session cookie, one-time login codes
  labels/             taxonomy, dates, facet resolution, in-process choice model, filters
  indexes.py          indexes.toml -> one Config per index
  registry.py         index registry over IndexHandles, connection rules, refusals, reload
  http_server.py      serve: token, Host/Origin guard, /mcp/<index>
  handle.py           opens one index by its recorded scheme; the one place embedders are built
  identity.py         index.json, 1.x detection, index state, atomic swap
  rebuild.py          re-embed or re-ingest into <db>.next, then swap
  endpoints.py        llama.cpp embeddings and rerank clients
  parallel.py         sync's worker processes and batched writes
  progress.py         the marks a file leaves while it is read, for RAG_FILE_TIMEOUT
```

Two ways to run the server, both over the registry. `minirag-mcp serve` is streamable
HTTP for every index in `indexes.toml` (`/mcp/<index>`), what the LaunchAgent template
in `docs/launchd/` runs. `minirag-mcp --index NAME` with no command is a stdio server
for that one index, which is how Claude Desktop uses v2: one entry per index. A reload
happens when `indexes.toml` is edited (its content hash changes) or on SIGHUP; a
`touch` alone does not reload. Host, port and token are read once and apply only after
a restart. A process runs one sync worker pool at a time.

Retrieval is hybrid: a vector query and an FTS query run separately and are fused by
weighted Reciprocal Rank Fusion in `store.search`. `RAG_HYBRID_WEIGHT` is the keyword
side's share. LanceDB's own `LinearCombinationReranker` was tried and rejected — it
mixes `1 - L2_distance` with raw BM25, whose scales are incomparable, so an exact-term
hit can never outrank a strong vector match at any weight. Do not reintroduce it.
Fusion also adds a whole-document BM25 bonus (`RAG_DOCUMENT_WEIGHT`) and, when an
endpoint is configured, a cross-encoder reranks the top `RAG_RERANK_TOP` fused chunks.

## Conventions & Patterns

- **English everywhere** — code, identifiers, comments, docs, commit messages.
- Comments state constraints the code cannot show. Never narrate what the next line
  does, and never explain why a change is correct — that is a note to a reviewer that
  becomes noise the moment the PR merges.
- Vectors are unit length. LanceDB ranks by L2, and for unit vectors L2 order equals
  cosine order; unnormalized vectors let magnitude compete with direction.
- `pyproject.toml` holds the only version number. `__version__` is read from installed
  metadata, so it cannot drift from what was packaged.

## Traps this project has already fallen into

Each of these shipped, survived review, and was caught later by something more
expensive. They are here so the next round is cheaper.

- **A test that cannot fail is not coverage.** Four shipped, in two separate rounds. A
  sync-scope test passed identically with and without its fix, because pytest's
  `tmp_path` is already canonical and so never exercised the path resolution the fix
  added — a symlink-based test replaced it (`0b93f4b`). Then two CLI assertions, one
  satisfied by a counter label that is always printed and one by a stray digit in a temp
  path, and an FTS-degradation test whose input turned out never to raise (`a115b76`).
  When adding a test for a fix, run it against the unfixed code and confirm it goes red.
  If it cannot, the test is wrong.
- **A fake that behaves better than reality hides bugs.** `FakeEmbedder` normalizes its
  vectors; the real embedder did not. 138 tests passed over a live ranking defect.
- **"No difference on the interpreters I have" is not "no difference on the versions we
  support."** An `ipaddress` behavior varies by *patch* release. Two independent
  measurements agreed and were both wrong, because both machines had recent patches.
  `requires-python = ">=3.11"` is a claim about a range; install the old patch.
- **Silent success is the worst failure mode.** `sync` once reported `ingested: 0,
  failed: 0` and exit 0 while doing nothing, because a scope path was compared
  unresolved against resolved roots. Prefer a loud error to a clean-looking no-op.
- **Guards must be verified, not assumed.** `twine check` validates reStructuredText
  only, so for this markdown-README project it catches nothing about the README — the
  comment claiming otherwise was worse than no guard. The first SSRF guard checked only
  the URL it was handed while `requests` followed redirects behind it.
- **Test on real documents before believing a retrieval change.** Filenames being
  unsearchable, and titles collapsing to boilerplate headings like "Общие положения",
  were both invisible on synthetic fixtures and obvious on a real 558-document corpus.

## Releasing

See [Releasing](README.md#releasing). Two constraints worth repeating: a published
PyPI version can never be reused or overwritten, and `release.yml` must already exist
on `main` before a tag is cut or publishing the release is a silent no-op.
