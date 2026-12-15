"""Every code block in the user docs and in README's spec-005 sections runs (spec 008 FR-015, FR-016, SC-009; research
R13; [T-README-EXAMPLES-005]; tasks T044).

- **Fit-free commands run for real** in a scratch copy of the files they name: `sraging check`, `report`, `clean`,
  `--version`, `--help`, and README's Python blocks (data layer, units, presets, KM, cleaning, plots).
- **Heavy commands map to stand-ins** through STANDINS: the documented arguments are parsed by the real CLI parser (a
  changed option fails the test), then a stored result stands in for the fit. A heavy command with no entry fails the
  test: nothing is skipped silently. Install commands (network, the release) are listed in NOT_RUN with why.
- **The pages' own claims**: every fit command passes --time-unit; the tutorial states the time before each fit; the
  install page names the unsupported computers; every verify marker in docs/user recomputes and points inside the
  shipped tree.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import re
import shlex
import shutil
import sys

import numpy as np
import pytest

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(REPO, "tools"))
import verify_readme as V  # noqa: E402

DOCS = os.path.join(REPO, "docs", "user")
PAGES = ("install.md", "tutorial.md", "prepare-data.md", "reading-the-report.md", "troubleshooting.md")
README_SECTIONS = ("## Fit many cohorts at once: `fit-set` (spec 005)",
                   "## Data: cohort sets, units, survival and cleaning (spec 005)")
PUBLIC_CSV = "examples/data/itp_c2016_het3_control_female.csv"
STORED_J = os.path.join(REPO, "examples", "results", "itp_c2016_het3_control_female_jax2.json")
STORED_CMP = os.path.join(REPO, "tests", "data", "comparison_fixture_008.json")      # synthetic (007's e2e row is held back)
#: the shipped install-check reference (P2, T057); until it exists, the stored J result stands in for it
REF_NOCOMB = "examples/results/itp_c2016_het3_control_female_ref_nocomb.json"
#: the tutorial's full-fit reference (P2, T057): the fit-cohort stand-in writes the P2 reference of the command's mode
REF_LEAD = "examples/results/itp_c2016_het3_control_female_ref_lead.json"

#: command prefixes that need the network or the published release: present in the docs, never run here
NOT_RUN = {
    "curl ": "installs uv from the network",
    "git clone ": "clones the public release (network)",
    "cd ": "moves into the clone; the runner works in a scratch copy",
    "uv sync": "installs the pinned environment (network); this test runs in that environment",
}
#: heavy sraging subcommands: parsed by the real parser, then a stand-in replaces the fit (no silent skip)
STANDINS = {"fit-cohort": "write the stored result (with this CSV's fingerprint) to --json",
            "fit-set": "parse only: its per-cohort fits are tested in test_cli_005 with the fit patched",
            "compare": "write the stored ComparisonResult (e2e_007's) to --json"}
#: run for real (fit-free)
REAL = ("check", "report", "clean", "--version", "--help")


# ------------------------------------------------------------------------------------------------ the blocks
def fenced(text):
    """[(lang, code, line)] for every ```bash / ```python block."""
    out = []
    for m in re.finditer(r"^```(bash|python)\n(.*?)^```", text, re.S | re.M):
        out.append((m.group(1), m.group(2), text[:m.start()].count("\n") + 1))
    return out


def readme_section(text, heading):
    i = text.index(heading)
    j = text.find("\n## ", i + len(heading))
    return text[i: j if j >= 0 else len(text)]


def page_blocks():
    out = []
    for p in PAGES:
        for lang, code, line in fenced(open(os.path.join(DOCS, p)).read()):
            out.append((f"docs/user/{p}:{line}", lang, code))
    return out


def readme_blocks():
    text = open(os.path.join(REPO, "README.md")).read()
    out = []
    for h in README_SECTIONS:
        sec = readme_section(text, h)
        for lang, code, line in fenced(sec):
            out.append((f"README.md[{h[3:40]}]:{line}", lang, code))
    return out


def commands(code):
    """Shell lines with backslash continuations joined, comments and blanks dropped."""
    joined = re.sub(r"\\\n\s*", " ", code)
    return [ln.strip() for ln in joined.splitlines() if ln.strip() and not ln.strip().startswith("#")]


# -------------------------------------------------------------------------------------------- the workspace
def synthetic_cages(path):
    """Two conditions x 12 cages x 15 animals, Weibull ages in days, a few censored (deterministic); cleaning pools its
    floors from cohorts with at least 10 cages."""
    rng = np.random.default_rng(20261209)
    rows = ["age,event,condition,cage,diet"]
    for cond, scale in (("LVP_M", 60.0), ("LVP_F", 75.0)):
        for c in range(1, 13):
            ages = np.ceil(scale * rng.weibull(3.0, 15)) + 1
            for a, e in zip(ages, (rng.random(15) > 0.1).astype(int)):
                rows.append(f"{a:.0f},{e},{cond},cage_{c},{'AL' if c <= 6 else 'DR'}")
    open(path, "w").write("\n".join(rows) + "\n")


def synthetic_long(path):
    rng = np.random.default_rng(7)
    rows = ["age,event,cohort"]
    for name, scale in (("A", 600.0), ("B", 800.0)):
        for a in np.ceil(scale * rng.weibull(3.0, 40)) + 1:
            rows.append(f"{a:.0f},1,{name}")
    open(path, "w").write("\n".join(rows) + "\n")


@pytest.fixture(scope="module")
def workspace(tmp_path_factory):
    """A scratch directory with the files the documented commands name; the reference stand-in has its tau sidecar."""
    from sraging.check import tau_sidecar_path
    w = tmp_path_factory.mktemp("docs")
    os.makedirs(w / "examples" / "data")
    os.makedirs(w / "examples" / "results")
    shutil.copy2(os.path.join(REPO, PUBLIC_CSV), w / PUBLIC_CSV)
    ref_src = os.path.join(REPO, REF_NOCOMB) if os.path.exists(os.path.join(REPO, REF_NOCOMB)) else None
    if ref_src is None:
        (w / REF_NOCOMB).write_text(json.dumps(fitted_json(os.path.join(REPO, PUBLIC_CSV), "days",
                                                           no_combinations=True), indent=1))
    else:                                  # its bytes: the sidecar names the reference by sha256 (T065)
        shutil.copy2(ref_src, w / REF_NOCOMB)
    side = os.path.join(REPO, os.path.splitext(REF_NOCOMB)[0] + ".tau.json")
    if ref_src is not None and os.path.exists(side):
        shutil.copy2(side, tau_sidecar_path(w / REF_NOCOMB))
    else:
        import hashlib
        sha = hashlib.sha256((w / REF_NOCOMB).read_bytes()).hexdigest()
        open(tau_sidecar_path(w / REF_NOCOMB), "w").write(json.dumps(
            {"schema": "sraging.tau/1", "reference_sha256": sha, "tau_dex": 1e-3, "tau_loglik": 1e-4,
             "d_dex": 0.0, "d_loglik": 0.0, "hosts": [], "rule": "stand-in for the docs test",
             "record": "tests/unit/test_docs_008.py"}))
    shutil.copy2(os.path.join(REPO, PUBLIC_CSV), w / "my_cohort.csv")
    synthetic_cages(w / "cages.csv")
    synthetic_long(w / "all_cohorts.csv")
    return w


def fitted_json(csv, unit, *, no_combinations=False) -> dict:
    """A stored result as a fit of `csv` would write it (theta-hat's unit and the CSV's fingerprint): the P2 reference of
    the command's mode (T057; --no-combinations or the lead default), or the stored J result before P2 existed."""
    from sraging.cohort import Cohort
    from sraging.fingerprint import data_sha256
    ref = os.path.join(REPO, REF_NOCOMB if no_combinations else REF_LEAD)
    d = json.load(open(ref if os.path.exists(ref) else STORED_J))
    c = Cohort.from_csv(csv, delta=1.0)
    sha, du = data_sha256(c.ages, c.events, unit)
    d["cohort"] = {**d["cohort"], "data_sha256": sha, "data_unit": du}
    if d.get("theta_hat"):
        d["theta_hat"]["time_unit"] = unit
    if "kappa_ends" not in d["diagnostics"]:          # the stored result predates spec 006; P2's reference has them
        th = d["theta_hat"]
        base = [th["eta"], th["beta"], th["epsilon"]]
        d["diagnostics"]["kappa_ends"] = {"definition": "stand-in (tests/unit/test_docs_008.py)", "kappa_lo": 0.001,
                                          "kappa_hi": 300.0, "theta_lo": base + [0.001, 1.0],
                                          "theta_hi": base + [300.0, 1.0], "box_limited_lo": True,
                                          "box_limited_hi": True}
    return d


# ---------------------------------------------------------------------------------------------- the runner
def run_sraging(argv, cwd):
    """One sraging command in `cwd`: real, or parsed and stood in. Returns (exit code, stdout)."""
    from sraging import cli
    sub = argv[0] if argv else ""
    if sub not in STANDINS and sub not in REAL:
        raise AssertionError(f"sraging {sub}: no entry in STANDINS or REAL (add one; nothing is skipped silently)")
    out = io.StringIO()
    old = os.getcwd()
    os.chdir(cwd)
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            if sub in STANDINS:
                args = cli.build_parser().parse_args(argv)          # the documented signature, checked
                if sub == "fit-cohort" and args.json:
                    open(args.json, "w").write(json.dumps(fitted_json(args.csv, args.time_unit,
                                                                      no_combinations=args.no_combinations), indent=1))
                if sub == "compare" and args.json:
                    open(args.json, "w").write(json.dumps(json.load(open(STORED_CMP))["result"], indent=1))
                return 0, out.getvalue()
            try:
                code = cli.main(argv)
            except SystemExit as ex:
                code = ex.code
            return code, out.getvalue()
    finally:
        os.chdir(old)


def run_bash(code, cwd, where):
    for line in commands(code):
        if any(line.startswith(p) for p in NOT_RUN):
            continue
        tokens = shlex.split(re.sub(r"\s\[[^\]]*\]", "", line))       # drop optional "[--flag x]" parts
        if tokens[:2] == ["uv", "run"]:
            tokens = tokens[2:]
        elif tokens and tokens[0].startswith(".venv/bin/"):
            tokens[0] = os.path.basename(tokens[0])
        if not tokens or tokens[0] != "sraging":
            raise AssertionError(f"{where}: {line!r} is neither a sraging command nor listed in NOT_RUN")
        code_, out = run_sraging(tokens[1:], cwd)
        assert code_ in (0, None), f"{where}: `{line}` exited {code_}:\n{out[-2000:]}"


def run_python(code, cwd, where, ns):
    old = os.getcwd()
    os.chdir(cwd)
    try:
        import matplotlib
        matplotlib.use("Agg")
        exec(compile(code, where, "exec"), ns)
    finally:
        os.chdir(old)


# ------------------------------------------------------------------------------------------------- the tests
@pytest.mark.parametrize("where,lang,code", page_blocks(), ids=[b[0] for b in page_blocks()])
def test_every_user_docs_block_runs(where, lang, code, workspace):
    assert lang == "bash", f"{where}: only shell blocks are expected in docs/user"
    run_bash(code, workspace, where)


def test_readme_spec005_blocks_run(workspace):
    """[T-README-EXAMPLES-005]: README's fit-set and data-layer blocks, in order, sharing one namespace."""
    from sraging import fit_cohort  # noqa: F401
    from sraging.cohort import Cohort
    from sraging.result import FitResult
    ns = {"__name__": "readme", "result": FitResult.from_dict(fitted_json(os.path.join(REPO, PUBLIC_CSV), "days")),
          "cohort": Cohort.from_csv(os.path.join(REPO, PUBLIC_CSV), delta=1.0, time_unit="days")}
    blocks = readme_blocks()
    assert len(blocks) >= 7, [b[0] for b in blocks]
    for where, lang, code in blocks:
        if lang == "bash":
            run_bash(code, workspace, where)
        else:
            run_python(code, workspace, where, ns)


def test_a_heavy_command_without_an_entry_fails(workspace):
    with pytest.raises(AssertionError, match="no entry"):
        run_sraging(["simulate", "--n", "10"], workspace)
    with pytest.raises(AssertionError, match="neither a sraging command"):
        run_bash("rm -rf something\n", workspace, "plant")


def test_every_fit_command_passes_a_time_unit():
    for where, lang, code in page_blocks() + readme_blocks():
        if lang != "bash":
            continue
        for line in commands(code):
            if re.search(r"sraging (fit-cohort|fit-set|compare)\b", line):
                assert "--time-unit" in line, f"{where}: {line}"


def test_the_tutorial_states_the_time_before_each_fit():
    text = open(os.path.join(DOCS, "tutorial.md")).read()
    quick = text.index("--no-combinations --json mine.json")
    full = text.index("--time-unit days --json full.json")
    e = json.load(open(os.path.join(REPO, "src", "sraging", "data", "costs_008.json")))["entries"]   # P2's measured costs
    mins, hours = 5 * round(e[0]["cpu_s"] / 300), round(e[1]["cpu_s"] / 3600, 1)
    assert text.rfind(f"about {mins} minutes", 0, quick) >= 0, mins
    assert text.rfind(f"about {hours:g} hours", 0, full) > quick, hours


def test_the_install_page_names_the_unsupported_computers():
    text = open(os.path.join(DOCS, "install.md")).read()
    assert "Intel Macs" in text and "no package for Intel Macs" in text
    assert "Windows and Linux on ARM" in text and "never been run or tested" in text


def test_every_marker_in_the_user_docs_recomputes_and_ships():
    """Every marker recomputes (everywhere); every marked file ships (read from sr-calibration's manifest, so only where
    SRAGING_CODE5 names the lab folder; in a release copy that part skips, as the release's other lab-folder tests do)."""
    texts = {p: open(os.path.join(DOCS, p)).read() for p in PAGES}
    for p, text in texts.items():
        assert V.verify(text, require_markers=False) == [], p
    if not os.environ.get("SRAGING_CODE5"):
        pytest.skip("SRAGING_CODE5 is unset: the markers recompute; whether each marked file ships is read from "
                    "sr-calibration's VERSIONS.toml in the lab folder")
    comp = V.shipped_component()
    for p, text in texts.items():
        assert V.shipped_problems(text, comp) == [], p
    assert V.shipped_problems("<!-- verify:specs/x/y.json:n:d -->1<!-- /verify -->", comp)      # the plant


def test_the_runner_parses_documented_options_with_the_real_parser(workspace):
    """The plant: an option the CLI does not have fails the stand-in (a changed signature cannot pass silently)."""
    with pytest.raises(SystemExit):
        run_sraging(["fit-cohort", "--csv", "my_cohort.csv", "--delta", "1", "--time-unit", "days",
                     "--no-such-option"], workspace)
