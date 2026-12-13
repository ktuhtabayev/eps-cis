r"""Build the portable Windows executable of the desktop application with PyInstaller.

Run from the repository root::

    .\.venv\Scripts\python.exe -m pip install -e ".[gui,release,docs]"
    .\.venv\Scripts\python.exe scripts\build_exe.py

The result is ``dist\eps-cis-gui\`` — ``eps-cis-gui.exe``, everything it needs and the
documentation built for reading offline (``documentation\index.html``, opened by Help →
Documentation), a folder to copy as a whole (nothing is installed) — and
``dist\eps-cis-gui-<version>-windows.zip``, the same folder packed. The executable's Windows
version resource (Properties → Details) carries the package's version. The script then runs
``eps-cis-gui.exe --self-test`` in an empty folder: the frozen application opens its built-in
default dataset, runs ε-CIS (it must give the R = {S₁, S₃, S₄} of the six-object example), shows
a table, a figure and the hypersphere explorer, compares the readings, runs a short evaluation,
exports every format
and finds its documentation; the report is ``dist\self-test.txt`` (``--no-test`` skips it;
ADR-026, ADR-027).
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "dist"
WORK = ROOT / "build" / "pyinstaller"
NAME = "eps-cis-gui"
PACKAGE = "eps_cis"
DISTRIBUTION = "eps-cis"
EXCLUDED = (
    # optional extras and the tools of the development environment
    "pyarrow",
    "sklearn",
    "scipy",
    "pandas",
    "pytest",
    "hypothesis",
    "IPython",
    "tkinter",
    "mypy",
    "PyInstaller",
)
HIDDEN = (
    # figures are saved through the backends matplotlib picks by file type at run time
    "matplotlib.backends.backend_agg",
    "matplotlib.backends.backend_svg",
    "matplotlib.backends.backend_pdf",
)
LANGUAGES = ("en",)
"""Qt's own translations are kept for these languages only."""
DOCUMENTATION = "documentation"
"""The folder of the documentation beside the executable (``eps_cis.gui.DOCUMENTATION_FOLDER``)."""
PRODUCT = "ε-CIS"
DESCRIPTION = "ε-CIS — ε-Compactness Instance Selection"
"""The executable's description: the application's title (``eps_cis.gui.window.APP_TITLE``)."""


def say(text: str) -> None:
    """Print a line."""
    print(text, flush=True)


def version_resource() -> Path:
    """Write the executable's Windows version resource and return its file.

    File and product version are the package's version, the description the application's title,
    the copyright the line of ``LICENSE`` (Properties → Details of the executable).
    """
    from packaging.version import Version
    from PyInstaller.utils.win32 import versioninfo as info

    release = version(DISTRIBUTION)
    numbers = (*Version(release).release, 0, 0, 0)[:4]
    licence = (ROOT / "LICENSE").read_text(encoding="utf-8").splitlines()
    strings = {
        "FileDescription": DESCRIPTION,
        "FileVersion": release,
        "InternalName": NAME,
        "LegalCopyright": next(line for line in licence if line.startswith("Copyright")),
        "OriginalFilename": f"{NAME}.exe",
        "ProductName": PRODUCT,
        "ProductVersion": release,
    }
    table = info.StringTable("040904B0", [info.StringStruct(k, v) for k, v in strings.items()])
    resource = info.VSVersionInfo(
        ffi=info.FixedFileInfo(filevers=numbers, prodvers=numbers),
        kids=[
            info.StringFileInfo([table]),
            info.VarFileInfo([info.VarStruct("Translation", [0x0409, 1200])]),
        ],
    )
    WORK.mkdir(parents=True, exist_ok=True)
    path = WORK / "version-info.txt"
    path.write_text(str(resource), encoding="utf-8")
    return path


def build() -> Path:
    """Freeze the application; returns the folder with the executable."""
    import PyInstaller.__main__

    arguments = [
        str(ROOT / "scripts" / "eps_cis_gui_launcher.py"),
        "--name",
        NAME,
        "--windowed",
        "--noconfirm",
        "--clean",
        "--paths",
        str(ROOT / "src"),
        "--collect-data",
        PACKAGE,
        "--copy-metadata",
        DISTRIBUTION,
        "--version-file",
        str(version_resource()),
        "--distpath",
        str(DIST),
        "--workpath",
        str(WORK),
        "--specpath",
        str(WORK),
    ]
    for module in EXCLUDED:
        arguments += ["--exclude-module", module]
    for module in HIDDEN:
        arguments += ["--hidden-import", module]
    PyInstaller.__main__.run(arguments)
    return DIST / NAME


def prune(folder: Path) -> int:
    """Remove what the application never loads; returns the bytes freed.

    Qt's software OpenGL renderer (the interface is drawn without OpenGL) and Qt's translations
    of other languages.
    """
    qt = folder / "_internal" / "PySide6"
    kept = tuple(f"_{code}.qm" for code in LANGUAGES)
    unused = [qt / "opengl32sw.dll"]
    unused += [f for f in (qt / "translations").glob("*.qm") if not f.name.endswith(kept)]
    freed = 0
    for path in unused:
        if path.is_file():
            freed += path.stat().st_size
            path.unlink()
    return freed


def documentation(folder: Path) -> Path:
    """Build the documentation site into ``folder/documentation`` for reading offline.

    The site of ``mkdocs.yml`` (strict: every link must resolve) with plain ``.html`` links, the
    search index as a script and the system fonts, so that it opens from disk with no network and
    no access to the repository (ADR-027). Needs the extra ``docs``.
    """
    try:
        from mkdocs.commands.build import build as build_site
        from mkdocs.config import load_config
    except ImportError as error:
        raise SystemExit(
            'the documentation needs MkDocs: pip install -e ".[gui,release,docs]"'
        ) from error

    target = folder / DOCUMENTATION
    shutil.rmtree(target, ignore_errors=True)
    config = load_config(
        str(ROOT / "mkdocs.yml"),
        site_dir=str(target),
        use_directory_urls=False,
        plugins=["search", "offline"],
        strict=True,
    )
    config["theme"]["font"] = False  # no web fonts: the system's
    build_site(config)
    return target / "index.html"


def self_test(folder: Path) -> bool:
    """Run the frozen application's self-test in an empty folder; the report is dist/self-test.txt.

    The empty folder keeps it away from the project's ``datasets``, as on a machine that has only
    the executable.
    """
    report = DIST / "self-test.txt"
    report.unlink(missing_ok=True)
    with tempfile.TemporaryDirectory() as elsewhere:
        result = subprocess.run(
            [str(folder / f"{NAME}.exe"), "--self-test", str(report)],
            check=False,
            timeout=1800,
            cwd=elsewhere,
        )
    if report.is_file():
        say(report.read_text(encoding="utf-8").rstrip())
    return result.returncode == 0 and report.is_file()


def pack(folder: Path) -> Path:
    """Pack the folder as ``eps-cis-gui-<version>-windows.zip`` beside it."""
    archive = shutil.make_archive(
        str(DIST / f"{NAME}-{version(DISTRIBUTION)}-windows"), "zip", root_dir=DIST, base_dir=NAME
    )
    return Path(archive)


def main(argv: list[str] | None = None) -> int:
    """Build, test and pack the executable."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--no-test", action="store_true", help="do not run the self-test")
    arguments = parser.parse_args(argv)
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if reconfigure is not None:  # the report holds characters a Windows code page cannot encode
        reconfigure(encoding="utf-8", errors="replace")
    folder = build()
    say(f"removed {prune(folder) / 1e6:.0f} MB the application never loads")
    say(f"documentation for reading offline: {documentation(folder)}")
    if not arguments.no_test and not self_test(folder):
        say("the self-test of the frozen application FAILED")
        return 1
    archive = pack(folder)
    size = sum(f.stat().st_size for f in folder.rglob("*") if f.is_file()) / 1e6
    say(f"{folder}  ({size:.0f} MB)")
    say(f"{archive}  ({archive.stat().st_size / 1e6:.0f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
