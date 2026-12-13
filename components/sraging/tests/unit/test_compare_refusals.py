"""Spec 007 T008 (FR-009, FR-019, K5; contracts/python-api.md's refusals).

`compare()` refuses, each by name (`UnsupportedOptionError.option`) and with its task or spec in the message:
- chronic A (t0 = 0; A is eta's direction there);
- xc and h_ext effects ([T-ENGINE-XC-PROGRAM-CACHE], [T-ENGINE-XC-WINDOWS-DT], 007b);
- entry ages and fit windows ([T-ENGINE-WINDOW]);
- several windows ([T-INTERV-INTERMITTENT]);
- t1 <= t0;
- more than one arm ([T-INTERV-MULTIARM]);
- heterogeneity (007b);
- per-row delta;
- mismatched units;
- an arm with no deaths at or after t0.
Each cohort keeps its own delta. A valid design passes every check and builds its maps and the arm's segments
(`sraging.compare.effects.design`). Static (FR-019): no module under src/sraging/compare/ imports or calls `curves()`.

Fit-free: every refusal fires before any Evaluator is built.
"""
import ast
import math
import os

import numpy as np
import pytest

from sraging import Cohort
from sraging.compare import compare
from sraging.compare import effects as EF
from sraging.engine.inputs import Heterogeneity
from sraging.errors import UnsupportedOptionError
from sraging.inference.coords import SLOTS, SR_NAMES

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
COMPARE_DIR = os.path.join(REPO, "src", "sraging", "compare")
RNG = np.random.default_rng(11)
TC = np.sort(np.floor(RNG.gamma(9.0, 14.0, 150)) + 1.0)
EC = (RNG.random(150) < 0.9).astype(int)
TT = np.sort(np.floor(RNG.gamma(9.0, 16.0, 100)) + 1.0)
ET = (RNG.random(100) < 0.9).astype(int)
CONTROL = Cohort.from_arrays(TC, EC, delta=1.0, name="control")
ARM = Cohort.from_arrays(TT, ET, delta=1.0, name="arm")
OPEN = (60.0, None)
XC_TASKS = ("[T-ENGINE-XC-PROGRAM-CACHE]", "[T-ENGINE-XC-WINDOWS-DT]", "007b")


def refused(option, *needles, **kw):
    """compare(**kw) is refused naming `option`, its message carrying every needle."""
    args = kw.pop("args", (CONTROL, ARM))
    kw.setdefault("window", OPEN)
    with pytest.raises(UnsupportedOptionError) as ex:
        compare(*args, **kw)
    assert ex.value.option == option, (ex.value.option, str(ex.value))
    for n in needles:
        assert n in str(ex.value), (n, str(ex.value))
    return str(ex.value)


# ---- directions --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("window", [(0.0, None), (0, math.inf), (0.0, 200.0)])
def test_chronic_a_is_refused(window):
    refused("A", "chronic A", "FR-009", window=window, directions=("eta", "A"))
    refused("A", "chronic A", window=window, intervals=["A"])


def test_a_chronic_comparison_without_a_is_built_and_its_default_family_leaves_a_out():
    d = EF.design(CONTROL, ARM, window=(0.0, None))
    assert d.window == (0.0, math.inf) and d.directions == ("eta", "beta", "epsilon", "kappa")
    assert EF.design(CONTROL, ARM, window=OPEN).directions == ("eta", "beta", "epsilon", "kappa", "A")


@pytest.mark.parametrize("p", ["xc", "h_ext"])
def test_xc_and_h_ext_effects_are_refused_naming_their_tasks(p):
    refused(p, *XC_TASKS, directions=(p,))
    refused(p, *XC_TASKS, directions=("beta", p))
    refused(p, *XC_TASKS, intervals=[p])


def test_unknown_or_repeated_directions_are_refused():
    refused("gamma", "directions", directions=("gamma",))
    refused("directions", "twice", directions=("beta", "beta"))
    refused("positional", directions="beta")
    refused("intervals", intervals="all")
    refused("directions", "FR-010", directions=("eta", "beta"))           # a subset family changes the hypotheses
    refused("directions", "FR-010", directions=("eta", "beta"), intervals=["kappa"])


# ---- cohort features ---------------------------------------------------------------------------------------------
def test_entry_ages_are_refused_naming_t_engine_window():
    entry = Cohort.from_arrays(TT, ET, delta=1.0, entry=np.zeros(TT.size), name="entry")
    refused("entry", "[T-ENGINE-WINDOW]", args=(CONTROL, entry))
    refused("entry", "[T-ENGINE-WINDOW]", args=(entry, ARM))


def test_fit_windows_are_refused_naming_t_engine_window():
    win = Cohort.from_arrays(TT, ET, delta=1.0, window=(20.0, 400.0), name="windowed")
    refused("fit window", "[T-ENGINE-WINDOW]", args=(win, ARM))
    refused("fit window", "[T-ENGINE-WINDOW]", args=(CONTROL, win))


def test_per_row_delta_is_refused():
    per_row = Cohort.from_arrays(TT, ET, delta=np.ones(TT.size), name="per-row")
    refused("delta", "per-row delta", args=(CONTROL, per_row))
    refused("delta", "per-row delta", args=(per_row, ARM))


def test_heterogeneity_is_refused_naming_007b():
    refused("heterogeneity", "007b", heterogeneity=Heterogeneity(parameter="xc", sd=0.2))


def test_mismatched_units_are_refused():
    months = Cohort.from_arrays(TT, ET, delta=1.0, time_unit="months", name="months")
    refused("time_unit", "units", "months", args=(CONTROL, months))


def test_each_cohort_keeps_its_own_delta():
    weekly = Cohort.from_arrays(np.ceil(TT / 7.0) * 7.0, ET, delta=7.0, name="weekly")
    d = EF.design(CONTROL, weekly, window=(63.0, None))
    assert d.control.delta == 1.0 and d.arm.delta == 7.0


# ---- windows -----------------------------------------------------------------------------------------------------
def test_several_windows_are_refused_naming_t_interv_intermittent():
    refused("windows", "[T-INTERV-INTERMITTENT]", window=[(60.0, 100.0), (150.0, 200.0)])
    refused("windows", "[T-INTERV-INTERMITTENT]", window=((60.0, 74.0), (88.0, 102.0), (116.0, None)))


@pytest.mark.parametrize("window", [(100.0, 100.0), (100.0, 50.0), (100.0, 0.0)])
def test_t1_at_or_before_t0_is_refused(window):
    refused("window", "t1", window=window)


@pytest.mark.parametrize("window", [(-5.0, None), (math.nan, None), (math.inf, None), (60.0,), "60", 60.0, None])
def test_malformed_windows_are_refused(window):
    refused("window", window=window)


# ---- arms --------------------------------------------------------------------------------------------------------
def test_more_than_one_arm_is_refused_naming_t_interv_multiarm():
    other = Cohort.from_arrays(TT[::-1].copy(), ET, delta=1.0, name="arm2")
    refused("arms", "[T-INTERV-MULTIARM]", args=(CONTROL, ARM, other))
    refused("arms", "[T-INTERV-MULTIARM]", args=(CONTROL, [ARM, other]))
    refused("arms", "[T-INTERV-MULTIARM]", args=(CONTROL, {"a": ARM, "b": other}))
    refused("control", args=([CONTROL, CONTROL], ARM))


def test_an_arm_with_no_deaths_at_or_after_t0_is_refused():
    t = np.array([10.0, 20.0, 30.0, 40.0, 80.0, 90.0])
    e = np.array([1, 1, 1, 1, 0, 0])
    late_censored = Cohort.from_arrays(t, e, delta=1.0, name="no late deaths")
    refused("arm", "no deaths at or after t0", args=(CONTROL, late_censored), window=(60.0, None))
    refused("arm", "no deaths at or after t0", args=(CONTROL, late_censored), window=(41.0, 200.0))
    assert EF.design(CONTROL, late_censored, window=(40.0, None)).window == (40.0, math.inf)   # a death at 40 counts


def test_cohorts_must_be_cohorts():
    refused("control", args=(TC, ARM))
    refused("arm", args=(CONTROL, TT))


# ---- the rest of the call ----------------------------------------------------------------------------------------
def test_mode_comparator_and_intervals_are_checked():
    refused("mode", "joint", mode="pooled")
    refused("comparator", "compare_engine@1.0.0", comparator="profile_jax2@1.0.1")
    refused("intervals", intervals=7)


def test_a_valid_design_builds_its_maps_and_the_arms_five_segments_on_the_window():
    d = EF.design(CONTROL, ARM, window=(60.0, 110.0), intervals=["eta"])
    assert (d.mode, d.intervals, d.comparator) == ("joint", ("eta",), "compare_engine@1.0.0")
    ceiling = d.map(d.directions)
    assert ceiling.names == SR_NAMES + tuple(f"delta_{p}" for p in d.directions)
    assert ceiling.slots == ((), SLOTS) and ceiling.window == (60.0, 110.0)
    null = d.map(())
    assert null.names == SR_NAMES and null.slots == ((), SLOTS)                 # one mesh: the null carries them
    segs = d.segments()
    assert [(s.id, s.parameter, s.value, s.window) for s in segs] == [
        (p, p, 1.0, (60.0, 110.0)) for p in ("eta", "beta", "epsilon", "kappa", "A")]
    with pytest.raises(UnsupportedOptionError, match="family"):
        EF.design(CONTROL, ARM, window=OPEN, directions=("eta", "beta")).map(("kappa",))
    with pytest.raises(UnsupportedOptionError, match=r"\[T-ENGINE-XC-PROGRAM-CACHE\]"):
        d.map(("xc",))
    fixed = EF.design(CONTROL, ARM, window=OPEN, mode="fixed")
    theta = {"eta": 6e-4, "beta": 0.08, "epsilon": 8e-3, "kappa": 0.1}
    assert [c.role for c in fixed.map(("beta",), theta_C=theta).coords] == ["fixed"] * 4 + ["effect"]
    assert EF.design(CONTROL, CONTROL, window=OPEN).arm is CONTROL               # K1's duplicate is a design


def test_compare_hands_a_checked_design_to_run_comparison(monkeypatch):
    """T022: past validation, compare() runs sraging.compare.run.run_comparison on the checked design (patched here:
    no fit runs in a unit test)."""
    import sraging.compare.run as RUN
    seen = []
    monkeypatch.setattr(RUN, "run_comparison", lambda d: seen.append(d) or "sentinel")
    assert compare(CONTROL, ARM, window=OPEN) == "sentinel"
    assert seen[0].window == (60.0, math.inf) and seen[0].mode == "joint" and len(seen[0].directions) == 5


# ---- FR-019: no curves() under segments ------------------------------------------------------------------------
def curves_uses(source: str, path: str = "<src>") -> list:
    """Every import of a `curves` name or module, and every call or attribute read of `curves`, in the source."""
    out = []
    for node in ast.walk(ast.parse(source, path)):
        if isinstance(node, ast.Import):
            out += [f"{path}:{node.lineno} import {a.name}" for a in node.names if "curves" in a.name.split(".")]
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")
            if "curves" in mod or any(a.name == "curves" for a in node.names):
                out.append(f"{path}:{node.lineno} from {node.module} import ...")
        elif isinstance(node, ast.Name) and node.id == "curves":
            out.append(f"{path}:{node.lineno} name curves")
        elif isinstance(node, ast.Attribute) and node.attr == "curves":
            out.append(f"{path}:{node.lineno} attribute .curves")
    return out


def test_the_static_check_catches_its_plants():
    for plant in ("from sraging.engine.curves import curves\n", "import sraging.engine.curves\n",
                  "from sraging.plots import curves\n", "import sraging.engine as E\nE.curves(p, a)\n",
                  "x = curves(p, a)\n"):
        assert curves_uses(plant), plant


def test_nothing_under_compare_imports_or_calls_curves():
    files = sorted(f for f in os.listdir(COMPARE_DIR) if f.endswith(".py"))
    assert "__init__.py" in files and "effects.py" in files
    hits = []
    for f in files:
        path = os.path.join(COMPARE_DIR, f)
        with open(path, encoding="utf-8") as fh:
            hits += curves_uses(fh.read(), path)
    assert hits == [], hits
