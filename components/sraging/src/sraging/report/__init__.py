"""`sraging report`: one self-contained HTML file and its numbers file from a stored result and its CSV, with a verify
step (spec 008 FR-003 to FR-007; research R5, R6; contracts/report.md, contracts/cli.md "sraging report";
data-model "Report", "Numbers file", "The verify step").

    sraging report RESULT.json --csv DATA.csv [--out DIR] [--figures DIR]
    sraging report RESULT.json --csv DATA.csv --verify DIR

    write_report(result, [csv], out_dir, figures_dir=None)   # {html, numbers, figures, n_numbers, n_figures}
    verify(report_dir, result, [csv])                         # VerifyResult(ok, failures, n_numbers, n_figures)

A ComparisonResult takes two CSVs, control then arm. The report never refits. Exit codes (contracts/cli.md): 0 ok or
PASS; 1 a failed --verify; 2 a usage error; 3 a CSV refused (unreadable, or not the result's data); 4 refused by name
(no plots extra, unknown schema); 5 a failed self-verify (the files are kept) or another failure.

This module imports nothing heavy at import time (cli.py imports it to build its parser): content, figures and
render are loaded when called. Internal, not stable API (FR-012): the CLI is the interface.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass

PLOTS_MESSAGE = "report needs the plots extra: uv sync --extra plots"


@dataclass(frozen=True)
class VerifyResult:
    ok: bool
    failures: list
    n_numbers: int
    n_figures: int


def _paths(report_dir, result_path):
    from sraging.report.content import default_stem
    stem = default_stem(result_path)
    return (os.path.join(str(report_dir), f"{stem}.report.html"),
            os.path.join(str(report_dir), f"{stem}.numbers.json"), stem)


def _require_plots():
    import importlib
    from sraging.errors import UnsupportedOptionError
    try:
        importlib.import_module("matplotlib")
    except ImportError:
        raise UnsupportedOptionError("plots", PLOTS_MESSAGE) from None


def _now() -> str:
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_report(result_path, csv_paths, out_dir, figures_dir=None, *, created_at=None) -> dict:
    """Write `<stem>.report.html` and `<stem>.numbers.json` into `out_dir` (and `<stem>_<figure>.png` into
    `figures_dir`). The CSV check runs before anything is drawn or written."""
    import json

    import sraging
    from sraging.report import content as C
    from sraging.report import figures as F
    from sraging.report import render as R
    _require_plots()
    prep = C.prepare(result_path, list(csv_paths))
    made_by = sraging.__version__
    content = C.build(prep, created_at=created_at or _now(), report_sraging=made_by)
    arrs = F.arrays(prep)
    pngs = F.draw(prep, arrs)
    html = R.render(content, pngs)
    numbers = {"schema": C.NUMBERS_SCHEMA, "inputs": prep.inputs, "kind": prep.kind, "sraging": made_by,
               "numbers": content["numbers"], "figures": F.digest(arrs),
               "markers": {"not_available": list(content["markers"])}}
    html_p, num_p, stem = _paths(out_dir, result_path)
    os.makedirs(str(out_dir), exist_ok=True)
    with open(html_p, "w", encoding="utf-8") as fh:
        fh.write(html)
    with open(num_p, "w", encoding="utf-8") as fh:
        json.dump(numbers, fh, indent=1, allow_nan=False, ensure_ascii=False)
        fh.write("\n")
    figs = []
    if figures_dir is not None:
        os.makedirs(str(figures_dir), exist_ok=True)
        for name, png in pngs.items():
            p = os.path.join(str(figures_dir), f"{stem}_{name}.png")
            with open(p, "wb") as fh:
                fh.write(png)
            figs.append(p)
    return {"html": html_p, "numbers": num_p, "figures": figs, "n_numbers": len(content["numbers"]),
            "n_figures": len(pngs)}


def _same(a, b) -> bool:
    return type(a) is type(b) and a == b


def verify(report_dir, result_path, csv_paths) -> VerifyResult:
    """data-model "The verify step": PASS iff (1) the content rebuilt from the result and CSV equals the numbers file,
    key by key (value and text); (2) every span's text equals its key's text, and every key has a span; (3) no digit of
    the HTML's visible text sits outside a span, except the contract's fixed strings; (4) each figure's arrays
    recompute to its arrays_sha256; (5) both inputs' sha256 match. Each failure names its key or location. Writes
    nothing; the creation time and the version that made the report are read from the numbers file."""
    import json

    from sraging.report import content as C
    from sraging.report import figures as F
    from sraging.report import render as R
    html_p, num_p, _ = _paths(report_dir, result_path)
    fails: list = []
    try:
        with open(num_p, encoding="utf-8") as fh:
            numbers = json.load(fh)
        with open(html_p, encoding="utf-8") as fh:
            html = fh.read()
    except (OSError, ValueError) as ex:
        return VerifyResult(False, [f"cannot read the report: {ex}"], 0, 0)
    if not isinstance(numbers, dict) or numbers.get("schema") != C.NUMBERS_SCHEMA:
        got = numbers.get("schema") if isinstance(numbers, dict) else type(numbers).__name__
        return VerifyResult(False, [f"numbers file {num_p}: schema {got!r} is not {C.NUMBERS_SCHEMA!r}"], 0, 0)
    nums = numbers.get("numbers") or {}
    figs = numbers.get("figures") or {}
    try:
        prep = C.prepare(result_path, list(csv_paths))
    except C.ReportDataError as ex:                       # not the result's data: nothing can be rebuilt
        return VerifyResult(False, [f"CSV refused: {ex}"], len(nums), len(figs))
    # (1) the numbers, rebuilt
    created = (nums.get("report.created_at") or {}).get("text")
    if not created:
        fails.append("numbers file: report.created_at is missing (the report's creation time)")
        created = "missing"
    rebuilt = C.build(prep, created_at=created, report_sraging=numbers.get("sraging"))
    if numbers.get("kind") != rebuilt["kind"]:
        fails.append(f"numbers file: kind {numbers.get('kind')!r} != the result's {rebuilt['kind']!r}")
    new = rebuilt["numbers"]
    for k in sorted(set(new) - set(nums)):
        fails.append(f"numbers file: {k} is missing (rebuilt: {new[k]['text']!r})")
    for k in sorted(set(nums) - set(new)):
        fails.append(f"numbers file: {k} is not in the rebuilt content")
    for k in sorted(set(nums) & set(new)):
        a, b = nums[k], new[k]
        if not isinstance(a, dict) or not _same(a.get("value"), b["value"]):
            fails.append(f"numbers file: {k}: value {a.get('value') if isinstance(a, dict) else a!r} != rebuilt "
                         f"{b['value']!r}")
        elif a.get("text") != b["text"]:
            fails.append(f"numbers file: {k}: text {a.get('text')!r} != rebuilt {b['text']!r}")
    got_markers = (numbers.get("markers") or {}).get("not_available")
    if got_markers != rebuilt["markers"]:
        fails.append(f"numbers file: markers.not_available {got_markers!r} != rebuilt {rebuilt['markers']!r}")
    # (2) the spans; (3) digits outside them
    spans, unmarked = R.scan(html)
    seen = set()
    for k, t in spans:
        seen.add(k)
        if k not in nums:
            fails.append(f"HTML: span {k!r} ({t!r}) has no entry in the numbers file")
        elif t != (nums[k] or {}).get("text"):
            fails.append(f"HTML: span {k}: text {t!r} != the numbers file's {nums[k].get('text')!r}")
    for k in sorted(set(nums) - seen):
        fails.append(f"HTML: {k} has no span")
    fails += [f"HTML: {u}" for u in unmarked]
    # (4) the figures' arrays
    dig = F.digest(F.arrays(prep))
    for name in sorted(set(dig) | set(figs)):
        a, b = figs.get(name), dig.get(name)
        if a is None or b is None:
            fails.append(f"figure {name}: {'missing from the numbers file' if a is None else 'not in the report'}")
        elif a.get("arrays_sha256") != b["arrays_sha256"] or a.get("n_arrays") != b["n_arrays"]:
            fails.append(f"figure {name}: arrays_sha256 {a.get('arrays_sha256')} ({a.get('n_arrays')} arrays) != "
                         f"recomputed {b['arrays_sha256']} ({b['n_arrays']} arrays)")
    # (5) the inputs
    inp = numbers.get("inputs") or {}
    pairs = [("inputs.result.sha256", (inp.get("result") or {}).get("sha256"), prep.inputs["result"]["sha256"])]
    if prep.kind == "fit":
        pairs.append(("inputs.csv.sha256", (inp.get("csv") or {}).get("sha256"), prep.inputs["csv"]["sha256"]))
    else:
        for role in ("control", "arm"):
            pairs.append((f"inputs.csv.{role}.sha256", ((inp.get("csv") or {}).get(role) or {}).get("sha256"),
                          prep.inputs["csv"][role]["sha256"]))
    fails += [f"{k}: the numbers file holds {a}, the file given is {b}" for k, a, b in pairs if a != b]
    return VerifyResult(not fails, fails, len(nums), len(figs))


# ============================================================================================ the CLI plug-in
def add_parser(subparsers):
    """`sraging report` (contracts/cli.md), added to cli.py's subparsers."""
    q = subparsers.add_parser(
        "report", help="one self-contained HTML report and its numbers file from a stored result (spec 008)",
        description="Write one HTML file (figures embedded, no script) and a numbers file from a stored FitResult or "
                    "ComparisonResult and its CSV, then verify them. It never refits. A ComparisonResult takes --csv "
                    "twice: --csv control.csv --csv arm.csv. See specs/008-interface-release/contracts/cli.md.")
    q.add_argument("result", metavar="RESULT.json", help="a FitResult (schema /1 to /4) or a ComparisonResult (/1)")
    q.add_argument("--csv", action="append", required=True, metavar="DATA.csv",
                   help="the data the result was fitted on (age, event); re-read with the result's own delta or "
                        "continuous flag; twice for a comparison, control then arm")
    q.add_argument("--out", metavar="DIR", help="write <stem>.report.html and <stem>.numbers.json here (default: "
                                                "beside RESULT)")
    q.add_argument("--figures", metavar="DIR", help="also write each figure as <stem>_<figure>.png here")
    q.add_argument("--verify", metavar="DIR",
                   help="verify the report in DIR against RESULT and the CSV; writes nothing")
    return q


def _print_failures(res, out):
    for f in res.failures:
        print(f"  {f}", file=out)


def main(args) -> int:
    """Run `sraging report` from parsed arguments; the exit code (module docstring)."""
    from sraging.errors import UnsupportedOptionError
    from sraging.report.content import ReportDataError, ReportUsageError
    try:
        if args.verify is not None:
            bad = [opt for opt, v in (("--out", args.out), ("--figures", args.figures)) if v is not None]
            if bad:
                print(f"sraging report: {' and '.join(bad)} refused with --verify, which writes nothing",
                      file=sys.stderr)
                return 2
            res = verify(args.verify, args.result, args.csv)
            if res.ok:
                print(f"verify: PASS ({res.n_numbers} numbers, {res.n_figures} figures)")
                return 0
            print(f"verify: FAIL ({len(res.failures)} failure(s))")
            _print_failures(res, sys.stdout)
            return 1
        out = args.out if args.out is not None else os.path.dirname(os.path.abspath(args.result))
        w = write_report(args.result, args.csv, out, args.figures)
        for p in (w["html"], w["numbers"], *w["figures"]):
            print(f"-> {p}")
        res = verify(out, args.result, args.csv)
        if res.ok:
            print(f"verify: PASS ({res.n_numbers} numbers, {res.n_figures} figures)")
            return 0
        print(f"verify: FAIL ({len(res.failures)} failure(s)); the files are kept for inspection")
        print("sraging report: the self-verify failed:", file=sys.stderr)
        _print_failures(res, sys.stderr)
        return 5
    except ReportUsageError as ex:
        print(f"sraging report: --csv: {ex}", file=sys.stderr)
        return 2
    except ReportDataError as ex:
        print(f"sraging report: CSV refused: {ex}", file=sys.stderr)
        return 3
    except UnsupportedOptionError as ex:
        print(str(ex) if ex.option == "plots" else f"sraging report: refused: {ex}", file=sys.stderr)
        return 4
    except Exception as ex:  # noqa: BLE001 -- any other failure is code 5, named
        print(f"sraging report: failed: {type(ex).__name__}: {ex}", file=sys.stderr)
        return 5
