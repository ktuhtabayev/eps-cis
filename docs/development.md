# Development

## Set-up (Windows PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e ".[dev,docs,release]"
.\.venv\Scripts\pre-commit.exe install
```

## Quality gates

Every change passes them before it is committed (ADR-014):

```powershell
.\.venv\Scripts\ruff.exe check .
.\.venv\Scripts\ruff.exe format --check .
.\.venv\Scripts\mypy.exe
.\.venv\Scripts\python.exe -m pytest --cov
.\.venv\Scripts\eps-cis.exe validate
.\.venv\Scripts\mkdocs.exe build --strict
```

| Marker | Tests |
|---|---|
| `golden` | the six-object example (every computed sheet, the full dataset run) and the step-by-step guide's worked example |
| `slow` | all 333 objects, the article's material |
| `gui` | the desktop application, offscreen, with its own settings file |

Unmarked tests are unit tests and property-based tests (hypothesis) of the invariants. Coverage
must stay at or above 90 %.

## Independence

`tests/test_independence.py` searches the project's files, the generated outputs and every commit
message for the names and numbers that must never appear (ADR-016); the terms are kept encoded in
the test itself. It runs with the other tests and before every release.

## The article's material

`eps-cis article` (or `scripts/article_assets.py`) regenerates `exports/article/`; never edit the
generated files. A change that would alter a number the article quotes is asked of the author
first (CLAUDE.md).

## Releases

Semantic Versioning; the version lives in `pyproject.toml`. A release moves the `Unreleased`
entries of `CHANGELOG.md` under the new version and date, merges into `main` and tags
`v<version>` (annotated). `scripts/build_exe.py` builds the portable executable and runs its
self-test; `scripts/doc_figures.py` and `scripts/gui_screenshots.py` redraw the documentation's
images (ADR-027).
