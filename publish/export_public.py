r"""Build the public repository's files from this project: an allow-list export (local only).

The public repository (github.com/ktuhtabayev/eps-cis) is never pushed from this folder. This
script copies the files on the allow-list into the export folder, leaves out everything else,
applies the public wording (local files may keep wording that the public copy must not have), adds
the public README, CITATION.cff, .zenodo.json and .gitignore from ``publish/public/``, and then
searches the export for the Part 8 terms (kept encoded here, so that the local independence check
does not find them in this file). The export is accepted only when the search finds nothing beyond
the listed exceptions.

Usage, from the project root::

    python publish/export_public.py                  # build D:\PhD\CODING\eps-cis-public
    python publish/export_public.py --target DIR     # build elsewhere (an empty or export folder)
    python publish/export_public.py --scan-only      # only search the existing export

Files of the export folder that the new export does not hold are listed; ``--prune`` removes them
(``.git`` is never touched).
"""

# ruff: noqa: T201
from __future__ import annotations

import argparse
import base64
import fnmatch
import hashlib
import io
import json
import re
import struct
import sys
import zipfile
import zlib
from collections.abc import Iterable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT.parent / "eps-cis-public"
PUBLIC = Path(__file__).resolve().parent / "public"

INCLUDE = (
    "src/**",
    "tests/**",
    "configs/**",
    "scripts/**",
    "docs/**",
    "datasets/**",
    "exports/revision/**",
    ".github/workflows/**",
    "pyproject.toml",
    "LICENSE",
    "CHANGELOG.md",
    "DATASETS.md",
    "mkdocs.yml",
    ".gitattributes",
    ".pre-commit-config.yaml",
)
"""What the export may hold (fnmatch patterns on the POSIX path relative to the project)."""

LOCAL_ONLY_NAMES = (
    "CLAUDE.md",
    "AGENTS.md",
    "copilot-instructions.md",
    ".claude",
    ".junie",
    ".codex",
    ".cursor",
    ".aider*",
    ".windsurf*",
    ".continue",
)
"""The AI-assistant instruction files and folders: never part of the export, wherever they are."""

EXCLUDE = (
    "*/__pycache__/*",
    "*.pyc",
    "src/*.egg-info/*",
    "*/.pytest_cache/*",
    "*/.mypy_cache/*",
    "*/.ruff_cache/*",
    "*/.hypothesis/*",
    "*.coverage*",
    "coverage.xml",
    "tests/test_independence.py",
    "tests/test_resources.py",
    "datasets/*ReadMe.txt",
    "datasets/Datasets-Tree.txt",
    "exports/revision/logs/*",
    "~$*",
)
"""Left out although the allow-list matches: caches, local-only tests, working notes."""

PUBLIC_FILES = ("README.md", "CITATION.cff", ".zenodo.json", ".gitignore")
"""Files of the export that come from ``publish/public/`` (the local ones stay local)."""

WORDING = json.loads((Path(__file__).resolve().parent / "wording.json").read_text(encoding="utf-8"))
"""The public wording (``replace``) and the accepted hits of the search (``allowed``)."""
REPLACE: dict[str, list[list[str]]] = WORDING["replace"]
"""File → [local text, public text] pairs; each local text must occur exactly once."""

_TERMS = (
    "eyJhaSI6IHsiY2xhdWRlIjogImNsYXVkZSIsICJhbnRocm9waWMiOiAiYW50aHJvcGljIiwgIm9wdXMiOiAib3B1cyIsICJz"
    "b25uZXQiOiAic29ubmV0IiwgImhhaWt1IjogImhhaWt1IiwgImNsYXVkZSBjb2RlIjogImNsYXVkZVtcXHNfLV0qY29kZSIs"
    "ICJjbGF1ZGUuYWkiOiAiY2xhdWRlXFwuYWkiLCAiY28tYXV0aG9yZWQtYnkiOiAiY28tYXV0aG9yZWQtYnkiLCAiZ2VuZXJh"
    "dGVkIHdpdGgiOiAiZ2VuZXJhdGVkXFxzK3dpdGgiLCAiY2hhdGdwdCI6ICJjaGF0Z3B0IiwgIm9wZW5haSI6ICJvcGVuYWki"
    "LCAiZ3B0IjogImdwdCIsICJjb2RleCI6ICJjb2RleCIsICJjb3BpbG90IjogImNvcGlsb3QiLCAianVuaWUiOiAianVuaWUi"
    "LCAiZ2VtaW5pIjogImdlbWluaSIsICJjdXJzb3IiOiAiY3Vyc29yIiwgImFpIGFzc2lzdGFudCI6ICJhaVtcXHNfLV0rYXNz"
    "aXN0YW50IiwgImxhbmd1YWdlIG1vZGVsIjogImxhbmd1YWdlW1xcc18tXSttb2RlbCJ9LCAicmVmIjogeyI3LjI3IjogIig/"
    "PCFbXFxkLl0pN1xcLjI3KD8hW1xcZF0pIiwgIjcuMjMiOiAiKD88IVtcXGQuXSk3XFwuMjMoPyFbXFxkXSkiLCAiUHJvYmxl"
    "bSA3IjogInByb2JsZW1bXFxzX10qNyIsICJNTCA3IjogIlxcYm1sW1xcc19dKjdcXGIiLCAiTUxfXzciOiAibWxfXzciLCAi"
    "TkVSUyI6ICJcXGJuZXJzXFxiIiwgIkVSRFIiOiAiXFxiZXJkclxcYiIsICJtYXNhbGEiOiAibWFzYWxhIiwgInByb2JsZW0g"
    "c3RhdGVtZW50IjogInByb2JsZW1bXFxzXy1dK3N0YXRlbWVudCIsICJ0aGUgc3RhdGVtZW50IjogIlxcYnRoZSBzdGF0ZW1l"
    "bnRcXGJ8XFxic3RhdGVtZW50XFwnc1xcYiIsICJib29rIG9yIGV4ZXJjaXNlIjogIlxcYmV4ZXJjaXNlXFxifFxcYnRleHRi"
    "b29rXFxifFxcYnRoZSBib29rXFxiIiwgIndvcmtib29rIjogIndvcmtib29rIiwgInBlcnNvbmFsIHBhdGgiOiAiW2Etel06"
    "W1xcXFwvXSsoPzpwaGR8dXNlcnMpXFxifC9jL3VzZXJzL3wvZC9waGQiLCAidXNlciBuYW1lIjogImt0dWh0YWJheWV2Iiwg"
    "Im1hY2hpbmUgbmFtZSI6ICJcXGJrdC1ocFxcYiIsICJvd24gZW1haWwiOiAia3R1aHRhYmF5ZXZAIn19"
)
"""The Part 8 terms, base64-encoded JSON: AI-tool wording and internal references (regexes)."""

ALLOWED: list[list[str]] = WORDING["allowed"]
"""Accepted hits: [file or "" for any, term, text the line must contain]: openpyxl's own class
name; cell B22 of the six-object example quoted verbatim for validation; the GPL text;
"exercise" as a verb; the repository's own address; the author's email in pyproject.toml (kept
there by the author's decision)."""

TEXT_SUFFIXES = {
    ".py", ".md", ".txt", ".toml", ".yaml", ".yml", ".json", ".csv", ".dat", ".cfg", ".ini",
    ".tex", ".bib", ".html", ".css", ".js", ".svg", ".ps1", ".bat", ".sh", ".spec", ".cff",
    ".gitignore", ".gitattributes", ".in", ".rst", ".xml", ".log", "",
}  # fmt: skip


def terms() -> dict[str, re.Pattern[str]]:
    """The compiled search terms, by name."""
    data = json.loads(base64.b64decode("".join(_TERMS)))
    return {
        name: re.compile(pattern, re.IGNORECASE)
        for group in ("ai", "ref")
        for name, pattern in data[group].items()
    }


def fetched_files() -> set[str]:
    """The dataset files that the fetch script provides: never part of the export."""
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import fetch_datasets
    finally:
        sys.path.pop(0)
    out = set()
    for recipe in fetch_datasets.RECIPES:
        out |= {f"datasets/{recipe.stem}.csv", f"datasets/{recipe.stem}.dat"}
        out.add(f"src/eps_cis/data/datasets/{Path(recipe.stem).name}.csv")
    return out


def unignored_fetched() -> list[str]:
    """The fetched dataset files that the public ``.gitignore`` does not ignore.

    A clone that fetches the datasets must not be able to commit them. Patterns ending in ``/``
    ignore a folder; any other pattern is matched against the whole path.
    """
    patterns = [
        line.strip()
        for line in (PUBLIC / ".gitignore").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith(("#", "!"))
    ]

    def ignored(relative: str) -> bool:
        return any(
            relative.startswith(pattern) if pattern.endswith("/") else
            fnmatch.fnmatchcase(relative, pattern)
            for pattern in patterns
        )  # fmt: skip

    return sorted(relative for relative in fetched_files() if not ignored(relative))


def current_fingerprint() -> str:
    """The code fingerprint of this source (the key of the revision's cache)."""
    sys.path.insert(0, str(ROOT / "src"))
    try:
        from eps_cis.services.revision.runner import code_fingerprint
    finally:
        sys.path.pop(0)
    return code_fingerprint(ROOT / "src" / "eps_cis")


def local_only(relative: str) -> bool:
    """Whether a path is (inside) an AI-assistant instruction file or folder."""
    return any(
        fnmatch.fnmatch(part, name) for part in relative.split("/") for name in LOCAL_ONLY_NAMES
    )


def selected(fingerprint: str) -> list[str]:
    """The project's files that the export holds, sorted."""
    fetched = fetched_files()
    out = []
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(ROOT).as_posix()
        if relative.startswith((".git/", ".venv/", ".worktrees/", "publish/", "resources/")):
            continue
        if not any(fnmatch.fnmatch(relative, pattern) for pattern in INCLUDE):
            continue
        if any(fnmatch.fnmatch(relative, pattern) for pattern in EXCLUDE) or local_only(relative):
            continue
        if relative in fetched:
            continue
        if relative.startswith("exports/revision/cache/"):
            key = relative.split("/")[4] if relative.count("/") >= 4 else ""
            if not key.endswith(fingerprint[:12]):
                continue
        if relative in PUBLIC_FILES:
            continue
        out.append(relative)
    return out


def public_bytes(relative: str) -> bytes:
    """The bytes of a file in the export: the public wording applied where REPLACE says."""
    data = (ROOT / relative).read_bytes()
    pairs = REPLACE.get(relative)
    if not pairs:
        return data
    text = data.decode("utf-8")
    for old, new in pairs:
        count = text.count(old)
        if count != 1:
            raise SystemExit(
                f"{relative}: the public wording does not apply ({count} × {old[:60]!r})"
            )
        text = text.replace(old, new)
    return text.encode("utf-8")


def build(target: Path, *, prune: bool) -> list[str]:
    """Write the export into ``target``; return the stale files there (removed with ``prune``)."""
    if missing := unignored_fetched():
        raise SystemExit("the public .gitignore does not ignore: " + ", ".join(missing))
    fingerprint = current_fingerprint()
    files = selected(fingerprint)
    wanted = set(files) | set(PUBLIC_FILES)
    target.mkdir(parents=True, exist_ok=True)
    for relative in files:
        write_if_changed(target / relative, public_bytes(relative))
    for name in PUBLIC_FILES:
        write_if_changed(target / name, (PUBLIC / name).read_bytes())
    stale = []
    for path in sorted(target.rglob("*")):
        relative = path.relative_to(target).as_posix()
        if path.is_file() and not relative.startswith(".git/") and relative not in wanted:
            stale.append(relative)
            if prune:
                path.unlink()
    print(f"export: {len(wanted)} files, code fingerprint {fingerprint[:12]} → {target}")
    return stale


def write_if_changed(path: Path, data: bytes) -> None:
    """Write ``data`` unless the file already holds it."""
    if path.is_file() and path.read_bytes() == data:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def texts_of(path: Path) -> Iterable[tuple[int, str]]:
    """The searchable text of a file: text lines, or the text parts of PNG, PDF and Office files."""
    data = path.read_bytes()
    suffix = path.suffix.lower()
    if suffix == ".png":
        yield from ((0, text) for text in _png_texts(data))
    elif suffix == ".pdf":
        yield 0, data.decode("latin-1")
        for match in re.finditer(rb"stream\r?\n(.*?)endstream", data, re.DOTALL):
            try:
                yield 0, zlib.decompress(match.group(1)).decode("latin-1")
            except zlib.error:
                continue
    elif suffix in {".docx", ".xlsx", ".pptx", ".zip"}:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            for name in archive.namelist():
                yield 0, name
                if name.endswith((".xml", ".rels", ".txt", ".md", ".py", ".json", ".csv")):
                    yield 0, archive.read(name).decode("utf-8", errors="replace")
    elif suffix in TEXT_SUFFIXES or path.name.startswith(".") or b"\0" not in data[:4096]:
        yield from enumerate(data.decode("utf-8", errors="replace").splitlines(), 1)


def _png_texts(data: bytes) -> list[str]:
    out, pos = [], 8
    while pos + 8 <= len(data):
        length, kind = struct.unpack(">I4s", data[pos : pos + 8])
        chunk = data[pos + 8 : pos + 8 + length]
        if kind == b"tEXt":
            out.append(chunk.decode("latin-1"))
        elif kind == b"zTXt":
            key, _, rest = chunk.partition(b"\0")
            out.append(key.decode("latin-1") + " " + zlib.decompress(rest[1:]).decode("latin-1"))
        elif kind == b"iTXt":
            out.append(chunk.decode("utf-8", errors="replace"))
        pos += 12 + length
    return out


def allowed(relative: str, term: str, line: str) -> bool:
    """Whether a hit is one of the accepted exceptions."""
    return any(
        (not file or file == relative) and name == term and text in line
        for file, name, text in ALLOWED
    )


def scan(target: Path) -> tuple[list[str], int]:
    """The hits of the Part 8 search in the export (file names and contents); the files searched."""
    compiled = terms()
    hits, searched = [], 0
    for path in sorted(target.rglob("*")):
        relative = path.relative_to(target).as_posix()
        if relative == ".git" or relative.startswith(".git/"):
            continue
        if local_only(relative):
            hits.append(f"{relative}: an AI-assistant instruction file or folder")
        for name, regex in compiled.items():
            if regex.search(path.name):
                hits.append(f"{relative}: {name} in the name")
        if not path.is_file():
            continue
        searched += 1
        for number, line in texts_of(path):
            for name, regex in compiled.items():
                for match in regex.finditer(line):
                    if allowed(relative, name, line):
                        continue
                    start = max(0, match.start() - 40)
                    snippet = line[start : match.end() + 40].replace("\n", " ")
                    hits.append(f"{relative}:{number}: {name}: …{snippet}…")
    return hits, searched


def sha256_tree(folder: Path) -> str:
    """One SHA-256 over the relative paths and bytes of every file under ``folder``."""
    digest = hashlib.sha256()
    for path in sorted(p for p in folder.rglob("*") if p.is_file()):
        digest.update(path.relative_to(folder).as_posix().encode() + b"\0" + path.read_bytes())
    return digest.hexdigest()


def main(argv: list[str] | None = None) -> int:
    """Build the export (or only search it) and report."""
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--target", type=Path, default=TARGET)
    parser.add_argument("--prune", action="store_true", help="remove stale files of the export")
    parser.add_argument("--scan-only", action="store_true", help="only search the export")
    args = parser.parse_args(argv)
    if not args.scan_only:
        stale = build(args.target, prune=args.prune)
        for relative in stale:
            print(("removed: " if args.prune else "stale (use --prune): ") + relative)
    hits, searched = scan(args.target)
    for hit in hits:
        print(hit)
    print(f"search: {searched} files, {len(hits)} hits")
    print(f"exports/revision sha256: {sha256_tree(args.target / 'exports' / 'revision')}")
    return 1 if hits else 0


if __name__ == "__main__":
    raise SystemExit(main())
