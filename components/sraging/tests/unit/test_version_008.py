"""`sraging.__version__` read from installed metadata (spec 008 FR-014, research R3; tasks T006, T011).

The one claims-closure edit: `__init__.py` reads the installed version, with an explicit "unknown (not installed)"
fallback, so later version bumps change pyproject only (Di). `sraging --version` prints it.
"""
import importlib.metadata
import io
import os
import re
import subprocess
import sys

import pytest

from sraging import cli
from sraging.result import FitResult

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
STORED = os.path.join(REPO, "examples", "results", "itp_c2016_het3_control_female_jax2.json")


def test_version_is_the_installed_metadata():
    import sraging
    assert sraging.__version__ == importlib.metadata.version("sraging")


def test_not_installed_gives_the_named_fallback():
    """A fresh interpreter whose metadata lookup raises PackageNotFoundError imports sraging with the fallback."""
    code = ("import importlib.metadata as m\n"
            "def missing(name):\n"
            "    raise m.PackageNotFoundError(name)\n"
            "m.version = missing\n"
            "import sraging\n"
            "print(sraging.__version__)\n")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=REPO)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "unknown (not installed)"


def test_cli_version_flag(capsys):
    with pytest.raises(SystemExit) as ex:
        cli.main(["--version"])
    assert ex.value.code == 0
    assert capsys.readouterr().out.strip() == f"sraging {importlib.metadata.version('sraging')}"


def test_the_fit_header_names_the_installed_version():
    r = FitResult.from_json(STORED)
    buf = io.StringIO()
    cli._print_result(r, None, buf)
    assert buf.getvalue().splitlines()[0].startswith(f"sraging {importlib.metadata.version('sraging')} · ")


#: sraging's own version (bare or as sraging.__version__) against a literal; matplotlib.__version__ etc. are not it
_LITERAL_CMP = re.compile(r"""(?<![\w.])(sraging\.)?__version__\s*==\s*["']\d|["']\d+\.\d+[^"']*["']\s*==\s*"""
                          r"""(sraging\.)?__version__\b""")


def test_no_test_compares_the_version_with_a_literal():
    """R3's check: a literal version compared with sraging's __version__ would break at every pyproject bump. The
    pattern's own twins: sraging's comparison is caught, another package's is not."""
    assert _LITERAL_CMP.search('assert sraging.__version__ == "0.1.0"')
    assert _LITERAL_CMP.search("assert '0.2.0' == __version__")
    assert not _LITERAL_CMP.search('assert matplotlib.__version__ == "3.10.8"')
    hits = []
    for root, _dirs, files in os.walk(os.path.join(REPO, "tests")):
        if "oracle" in root.split(os.sep):
            continue
        for f in files:
            if f.endswith(".py") and f != os.path.basename(__file__):
                for i, line in enumerate(open(os.path.join(root, f), errors="replace"), 1):
                    if _LITERAL_CMP.search(line):
                        hits.append(f"{os.path.relpath(os.path.join(root, f), REPO)}:{i}")
    assert hits == []
