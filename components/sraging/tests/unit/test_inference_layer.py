"""Spec 006b T004 (research R1): `sraging.inference` is layer L3, above the engine and below the calibrators, and spec
001's claims closure does not reach it (a closure file importing it would be an unlisted closure edit)."""
import ast
import glob
import os

import acceptance_003 as A3

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PKG = os.path.join(REPO, "src", "sraging", "inference")


def imported_modules(path) -> set:
    """Every absolute module name `path` imports by statement (function-level imports included)."""
    out = set()
    for node in ast.walk(ast.parse(open(path).read(), path)):
        if isinstance(node, ast.Import):
            out |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            out |= {node.module} | {f"{node.module}.{a.name}" for a in node.names}
    return out


def test_the_package_exists():
    assert os.path.isfile(os.path.join(PKG, "__init__.py"))


def test_inference_imports_no_calibrator():
    """L3 imports only from layers below it: never sraging.calibrators (the calibrators import inference, not the
    reverse). Planted twin: a module importing a calibrator is named."""
    bad = {p: sorted(m for m in imported_modules(p) if m.startswith("sraging.calibrators"))
           for p in glob.glob(os.path.join(PKG, "*.py"))}
    assert {p: m for p, m in bad.items() if m} == {}
    assert any(m.startswith("sraging.calibrators") for m in imported_modules(
        os.path.join(REPO, "src", "sraging", "leverage.py")))       # the walker sees function-level imports


def test_no_closure_file_reaches_inference():
    """Spec 001's claims closure (acceptance_003.import_closure, walked on the working tree) holds no inference file."""
    closure = A3.import_closure()
    assert [f for f in closure if f.startswith("src/sraging/inference/")] == []
    assert "src/sraging/engine/evaluator.py" in closure
