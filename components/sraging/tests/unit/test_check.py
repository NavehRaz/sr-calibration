"""`sraging check` and its shared box-limited reader (spec 008 FR-005, FR-008, FR-009; research R6, R7;
contracts/check.md; tasks T009, T016)."""
import hashlib
import json
import os

import pytest

from sraging.check import box_flags

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
STORED_J = os.path.join(REPO, "examples", "results", "itp_c2016_het3_control_female_jax2.json")
G3_ROW = os.path.join(REPO, "tests", "acceptance", "results", "gate_006b", "g3", "pure-k0.0316-p01-c1-s1.json")
#: [T-ENGINE-LABELINFO]'s stored row, pinned (FR-005)
G3_ROW_SHA256 = "00dbea35cc80a8221e0f6c631f2f89d5f9646980d7ebe470674a2ea94040b6c3"


def file_sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


# ================================================================================ box flags (R6; FR-005; T009)
def test_label_info_box_limited_is_read_with_its_side_and_edge():
    c = {"shape": "closed", "lower": 1e-5, "upper": 2e-4,
         "label_info": {"kind": "box_limited", "edge": "kappa<=300", "side": "upper"}, "label": "anything"}
    assert box_flags(c) == {"lo": {"box_limited": False, "edge": None}, "hi": {"box_limited": True, "edge": "kappa<=300"}}


def test_empty_label_info_reads_the_label_text():
    for text, edge in (("open above: box-limited (kappa<=300): the upper end is set by the box, not by the data",
                        "kappa<=300"),
                       ("its upper end is set by the kappa box (kappa_max = 300), not by the data", "kappa<=300"),
                       ("the upper end is set by the box, not by the data", "unknown edge")):
        for info in (None, {}):
            f = box_flags({"shape": "upper_bound", "lower": None, "upper": 14.6, "label_info": info, "label": text})
            assert f["hi"] == {"box_limited": True, "edge": edge}, (text, info)
            assert f["lo"]["box_limited"] is False


def test_a_lower_end_set_by_the_box_is_read_as_the_lower_end():
    f = box_flags({"shape": "lower_bound", "lower": 0.2, "upper": None, "label_info": None,
                   "label": "the lower end is set by the box (kappa<=300), not by the data"})
    assert f["lo"] == {"box_limited": True, "edge": "kappa<=300"} and f["hi"]["box_limited"] is False


def test_widened_and_plain_labels_are_not_box_limited():
    widened = {"shape": "closed", "lower": 1.9e-4, "upper": 5.7e-4,
               "label_info": {"edge": None, "kind": "widened", "log10_cap_over_floor": None, "regime": None},
               "label": "two-sided 95% profile-likelihood interval · at least 0.0005718; edge not found (widened ...)"}
    plain = {"shape": "closed", "lower": 8e-4, "upper": 1.6e-2, "label_info": None,
             "label": "two-sided 95% profile-likelihood interval"}
    none_side = {"shape": "upper_bound", "lower": None, "upper": 14.6, "label_info": None,
                 "label": "only an upper bound is supported by the data; the lower side is not constrained inside the "
                          "prior box"}
    for c in (widened, plain, none_side):
        f = box_flags(c)
        assert not f["lo"]["box_limited"] and not f["hi"]["box_limited"], c["label"]


def test_the_fr005_row_marks_betas_upper_end():
    """[T-ENGINE-LABELINFO]: the stored G3 row's beta has label_info null and box-limited text; it is still marked."""
    assert file_sha(G3_ROW) == G3_ROW_SHA256
    beta = json.load(open(G3_ROW))["claims"]["beta"]
    assert beta["label_info"] is None and "set by the kappa box (kappa_max = 300)" in beta["label"]
    assert box_flags(beta)["hi"] == {"box_limited": True, "edge": "kappa<=300"}


def test_the_public_example_eta_is_closed_with_a_box_limited_upper_end():
    claims = json.load(open(STORED_J))["claims"]
    assert claims["eta"]["shape"] == "closed"
    assert box_flags(claims["eta"])["hi"] == {"box_limited": True, "edge": "kappa<=300"}
    assert box_flags(claims["epsilon"]) == {"lo": {"box_limited": False, "edge": None},
                                            "hi": {"box_limited": False, "edge": None}}


def test_a_claim_without_label_fields_is_not_box_limited():
    assert box_flags({"shape": "none", "lower": None, "upper": None}) == {
        "lo": {"box_limited": False, "edge": None}, "hi": {"box_limited": False, "edge": None}}


# ================================================================================ check (FR-008, FR-009; R7; T016)
# `check` is reached through the module so that the box-flag tests above still run before it exists (V: these fail
# first by AttributeError, one by one).
import copy  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402

from sraging import check as checkmod  # noqa: E402
from sraging.errors import UnsupportedOptionError  # noqa: E402

STORED_V033 = os.path.join(REPO, "examples", "results", "itp_c2016_het3_control_female.json")
E2E_COMPARISON = os.path.join(REPO, "tests", "data", "comparison_fixture_008.json")      # synthetic (007's e2e row is held back)
TAU, TAU_L = 1e-3, 1e-4
#: the stored J result's data-determined ends (R6): eta's and eta_over_eps's upper ends are box-limited (kappa<=300)
J_NUMERIC = ["eta.lo", "epsilon.lo", "epsilon.hi", "eta_over_eps.lo", "rbar_over_eta.lo", "rbar_over_eta.hi", "loglik"]
#: time power of each quantity (value x L^p is dimensionless): written out here, independent of sraging's table
POWER = {"eta": 2, "beta": 1, "epsilon": 1, "kappa": 0, "eta_over_eps": 1, "rbar_over_eta": -1}
SHA_A, SHA_B = "a" * 64, "b" * 64


def J():
    return json.load(open(STORED_J))


def run(mine, ref=None, **kw):
    if not kw.get("protocol"):
        kw.setdefault("tau", TAU)
        kw.setdefault("tau_loglik", TAU_L)
    return checkmod.check(mine, J() if ref is None else ref, **kw)


def fields(res):
    return [d["field"] for d in res.differences]


def layers(res):
    return {d["layer"] for d in res.differences}


def excluded(res):
    return {e["field"]: e["why"] for e in res.compared["excluded"]}


def scale_end(d, q, side, dex):
    key = "lower" if side == "lo" else "upper"
    d["claims"][q][key] = d["claims"][q][key] * 10 ** dex
    return d


def fp(d, sha=SHA_A, unit="days"):
    d["cohort"]["data_sha256"], d["cohort"]["data_unit"] = sha, unit
    return d


def to_weeks(d):
    """The same fit written in weeks (rates x 7, eta x 49, delta / 7), as a tester holding weekly ages would get it."""
    d = copy.deepcopy(d)
    for q, c in d["claims"].items():
        for k in ("lower", "upper", "point"):
            if c.get(k) is not None:
                c[k] = c[k] * 7.0 ** POWER[q]
    th = d["theta_hat"]
    th["eta"], th["beta"], th["epsilon"], th["h_ext"] = th["eta"] * 49, th["beta"] * 7, th["epsilon"] * 7, th["h_ext"] * 7
    th["time_unit"] = "weeks"
    d["cohort"]["delta"] = d["cohort"]["delta"] / 7.0
    return d


# ---------------------------------------------------------------------------------------- the categorical layer
def _set(path, value):
    def f(d):
        node = d
        for k in path[:-1]:
            node = node[k]
        node[path[-1]] = value
    return f


def _del(path):
    def f(d):
        node = d
        for k in path[:-1]:
            node = node[k]
        del node[path[-1]]
    return f


def _unbox(q):
    def f(d):
        d["claims"][q]["label_info"] = None
        d["claims"][q]["label"] = "two-sided 95% profile-likelihood interval"
    return f


def _check_flag(code, key, value):
    def f(d):
        next(c for c in d["checks"] if c["code"] == code)[key] = value
    return f


CATEGORICAL = [
    ("schema", _set(["schema"], "sraging.fitresult/3")),
    ("status", _set(["status"], "error:RuntimeError")),
    ("calibrator", _set(["provenance", "calibrator", "version"], "1.0.0")),
    ("runtime.x64", _set(["provenance", "runtime", "x64"], False)),
    ("n", _set(["cohort", "n"], 305)),
    ("n_deaths", _set(["cohort", "n_deaths"], 302)),
    ("n_censored", _set(["cohort", "n_censored"], 2)),
    ("delta", _set(["cohort", "delta"], 7.0)),
    ("delta", _set(["cohort", "continuous"], True)),
    ("window", _set(["cohort", "window"], [10.0, 1000.0])),
    ("window", _set(["diagnostics", "window"], {"window_given": [10.0, "inf"], "window_eff": [10.0, 1200.0]})),
    ("time_unit", _set(["theta_hat", "time_unit"], "weeks")),
    ("combinations", _set(["combinations", "mode"], "all")),
    ("combinations", _set(["combinations", "on"], False)),
    ("claims", _del(["claims", "rbar_over_eta"])),
    ("epsilon.shape", _set(["claims", "epsilon", "shape"], "upper_bound")),
    ("eta_over_eps.shape", _set(["claims", "eta_over_eps", "shape"], "lower_bound")),
    ("kappa.shape", _set(["claims", "kappa", "shape"], "upper_bound")),
    ("eta.hi.box_limited", _unbox("eta")),
    ("epsilon.lo.box_limited", _set(["claims", "epsilon", "label_info"],
                                    {"kind": "box_limited", "edge": "kappa<=300", "side": "lower"})),
    ("eta.hi.edge", _set(["claims", "eta", "label_info", "edge"], "kappa<=3000")),
    ("beta.hi.edge", _set(["claims", "beta", "label_info", "edge"], "kappa<=3000")),
    ("checks.BOX_EDGE.fired", _check_flag("BOX_EDGE", "fired", True)),
    ("checks.CENSOR_TIE.ran", _check_flag("CENSOR_TIE", "ran", False)),
    ("checks.AGE0_DEATHS", lambda d: d.__setitem__("checks", [c for c in d["checks"] if c["code"] != "AGE0_DEATHS"])),
    ("warnings", lambda d: d["warnings"].append({"code": "BOX_EDGE", "message": "planted", "data": None})),
    ("leverage.label", _set(["diagnostics", "leverage", "label"], "flag")),
    ("leverage.label", _del(["diagnostics", "leverage"])),
    ("libraries.numpy", _set(["provenance", "libraries", "numpy"], "2.4.2")),
    ("libraries.scipy", _set(["provenance", "libraries", "scipy"], "1.17.0")),
    ("libraries.jax", _set(["provenance", "libraries", "jax"], "0.11.0")),
    ("libraries.jaxlib", _set(["provenance", "libraries", "jaxlib"], "0.11.0")),
    ("libraries.python", _set(["provenance", "libraries", "python"], "3.13.6")),
]


@pytest.mark.parametrize("field,mutate", CATEGORICAL, ids=[f"{f}-{i}" for i, (f, _) in enumerate(CATEGORICAL)])
def test_each_categorical_field_changed_alone_fails_on_that_field_only(field, mutate):
    mine = J()
    mutate(mine)
    res = run(mine)
    assert res.verdict == "FAIL"
    assert fields(res) == [field], res.differences
    assert layers(res) == {"categorical"}
    assert field in res.compared["categorical"] or field.endswith(".edge") or field.startswith("checks.")


@pytest.mark.parametrize("field,mutate", CATEGORICAL[:4], ids=[f for f, _ in CATEGORICAL[:4]])
def test_the_categorical_fields_fail_in_either_direction(field, mutate):
    ref = J()
    mutate(ref)
    res = run(J(), ref)
    assert res.verdict == "FAIL" and fields(res) == [field]


def test_the_reference_against_itself_passes_with_every_field_named():
    res = run(J())
    assert res.verdict == "PASS" and res.differences == []
    cat = res.compared["categorical"]
    for f in ("schema", "status", "calibrator", "runtime.x64", "n", "n_deaths", "n_censored", "delta", "window",
              "time_unit", "combinations", "claims", "eta.shape", "eta.hi.box_limited", "eta.hi.edge",
              "beta.hi.box_limited", "beta.hi.edge", "epsilon.lo.box_limited", "kappa.shape",
              "checks.BASIN_GAIN.ran", "checks.AGE0_DEATHS.fired", "warnings", "leverage.label", "libraries.numpy",
              "libraries.scipy", "libraries.jax", "libraries.jaxlib", "libraries.python"):
        assert f in cat, f
    assert len(cat) == len(set(cat))


def test_a_python_patch_difference_passes_and_is_reported():
    mine = J()
    mine["provenance"]["libraries"]["python"] = "3.14.2"
    res = run(mine)
    assert res.verdict == "PASS" and res.differences == []
    assert {"field": "python.patch", "mine": "3.14.2", "reference": "3.14.6"} in res.reported
    same = run(J())
    assert {"field": "python.patch", "mine": "3.14.6", "reference": "3.14.6"} in same.reported


@pytest.mark.parametrize("who", ["mine", "reference"])
def test_an_end_present_in_one_and_missing_in_the_other_is_categorical_never_a_numeric_skip(who):
    a, b = J(), J()
    (a if who == "mine" else b)["claims"]["epsilon"]["lower"] = None
    res = run(a, b)
    assert res.verdict == "FAIL"
    assert res.differences == [{"layer": "categorical", "field": "epsilon.lo",
                                "mine": a["claims"]["epsilon"]["lower"], "reference": b["claims"]["epsilon"]["lower"],
                                "dex": None}]
    assert "epsilon.lo" not in res.compared["numeric"]


def test_a_shape_change_that_drops_an_end_is_the_shape_difference_alone():
    mine = J()
    mine["claims"]["epsilon"].update(shape="upper_bound", lower=None)
    res = run(mine)
    assert fields(res) == ["epsilon.shape"] and layers(res) == {"categorical"}
    assert "epsilon.lo" not in res.compared["numeric"] and "epsilon.hi" not in res.compared["numeric"]


# ---------------------------------------------------------------------------------------- the numeric layer
def test_the_numeric_layer_compares_exactly_the_data_determined_ends_and_the_loglik():
    res = run(J())
    assert res.compared["numeric"] == J_NUMERIC


@pytest.mark.parametrize("end", J_NUMERIC[:-1])
@pytest.mark.parametrize("sign", [1, -1])
def test_a_data_determined_end_beyond_tau_fails_and_within_tau_passes(end, sign):
    q, side = end.rsplit(".", 1)
    res = run(scale_end(J(), q, side, sign * 2 * TAU))
    assert res.verdict == "FAIL" and fields(res) == [end] and layers(res) == {"numeric"}
    assert res.differences[0]["dex"] == pytest.approx(sign * 2 * TAU, rel=1e-6)
    assert run(scale_end(J(), q, side, sign * TAU / 2)).verdict == "PASS"


@pytest.mark.parametrize("sign", [1, -1])
def test_the_loglik_beyond_tau_loglik_fails_and_within_passes(sign):
    mine = J()
    mine["loglik"] += sign * 2 * TAU_L
    res = run(mine)
    assert res.verdict == "FAIL" and fields(res) == ["loglik"] and layers(res) == {"numeric"}
    assert res.differences[0]["dex"] is None
    mine = J()
    mine["loglik"] += sign * TAU_L / 2
    assert run(mine).verdict == "PASS"


def test_box_limited_ends_raw_beta_kappa_and_points_are_never_compared_and_are_listed():
    mine = J()
    scale_end(mine, "eta", "hi", 1.0)                       # box-limited (kappa<=300)
    scale_end(mine, "eta_over_eps", "hi", -1.0)             # box-limited (kappa<=300)
    for k in ("lower", "upper", "point"):
        mine["claims"]["beta"][k] *= 10.0                   # raw beta: X
    mine["diagnostics"]["kappa_ends"] = {"kappa_lo": 0.001, "kappa_hi": 300.0, "box_limited_lo": True,
                                         "box_limited_hi": True}
    for k in ("eta", "beta", "epsilon", "kappa"):
        mine["theta_hat"][k] *= 3.0                         # theta-hat points
    for q in ("eta", "epsilon", "eta_over_eps", "rbar_over_eta"):
        mine["claims"][q]["point"] *= 3.0                   # every claim's point
    res = run(mine)
    assert res.verdict == "PASS", res.differences
    ex = excluded(res)
    assert ex["eta.hi"] == "box-limited, kappa<=300" and ex["eta_over_eps.hi"] == "box-limited, kappa<=300"
    assert "raw" in ex["beta"] and "raw" in ex["kappa"] and "kappa_ends" in ex["kappa"]
    assert "theta-hat" in ex["points"]
    for f in ("eta.hi", "eta_over_eps.hi", "beta.lo", "beta.hi", "kappa.lo", "kappa.hi"):
        assert f not in res.compared["numeric"]


def test_a_combination_present_in_one_result_only_is_the_claim_set_difference_not_numeric():
    ref = J()
    del ref["claims"]["rbar_over_eta"]
    res = run(J(), ref)
    assert fields(res) == ["claims"] and layers(res) == {"categorical"}
    assert not any(f.startswith("rbar_over_eta") for f in res.compared["numeric"])


def test_ends_absent_in_both_are_listed_not_compared():
    a, b = J(), J()
    for d in (a, b):
        d["claims"]["epsilon"].update(shape="upper_bound", lower=None)
    res = run(a, b)
    assert res.verdict == "PASS"
    assert "epsilon.lo" in excluded(res) and "epsilon.hi" in res.compared["numeric"]


# ---------------------------------------------------------------------------------------- tau's source (R7)
def write_ref(tmp_path, d=None, name="ref.json"):
    p = tmp_path / name
    p.write_text(json.dumps(J() if d is None else d))
    return str(p)


def write_sidecar(ref_path, tau=5e-3, tau_loglik=2e-4, sha=None, schema="sraging.tau/1"):
    side = {"schema": schema, "reference_sha256": sha or file_sha(ref_path), "tau_dex": tau,
            "tau_loglik": tau_loglik, "d_dex": tau / 5, "d_loglik": tau_loglik / 5, "hosts": [],
            "rule": "tau = max(1e-3, 5 d); tau_l = max(1e-4, 5 d_l)", "record": "tests/acceptance/results/tau_008.json"}
    path = checkmod.tau_sidecar_path(ref_path)
    with open(path, "w") as fh:
        json.dump(side, fh)
    return path


def test_the_sidecar_path_is_the_reference_stem_dot_tau_json(tmp_path):
    assert checkmod.tau_sidecar_path(str(tmp_path / "x_ref_nocomb.json")) == str(tmp_path / "x_ref_nocomb.tau.json")


def test_a_matching_sidecar_is_used(tmp_path):
    ref_path = write_ref(tmp_path)
    write_sidecar(ref_path, tau=5e-3, tau_loglik=2e-4)
    mine = scale_end(J(), "epsilon", "lo", 2e-3)            # beyond 1e-3, within the sidecar's 5e-3
    res = checkmod.check(mine, J(), ref_path=ref_path)
    assert res.verdict == "PASS"
    assert res.tolerance == {"tau_dex": 5e-3, "tau_loglik": 2e-4, "source": "sidecar"}
    assert res.reference == {"path": ref_path, "sha256": file_sha(ref_path)}


def test_a_mismatched_sidecar_is_ignored_and_then_tau_is_needed(tmp_path):
    ref_path = write_ref(tmp_path)
    write_sidecar(ref_path, sha="0" * 64)
    res = checkmod.check(J(), J(), ref_path=ref_path, tau=TAU, tau_loglik=TAU_L)
    assert res.tolerance == {"tau_dex": TAU, "tau_loglik": TAU_L, "source": "option"}
    with pytest.raises(UnsupportedOptionError) as ei:
        checkmod.check(J(), J(), ref_path=ref_path)
    msg = str(ei.value)
    assert "--tau" in msg and "--tau-loglik" in msg and "sha256" in msg


def test_no_sidecar_and_no_tau_is_refused_naming_both_options(tmp_path):
    for kw in ({"ref_path": write_ref(tmp_path)}, {}):
        with pytest.raises(UnsupportedOptionError) as ei:
            checkmod.check(J(), J(), **kw)
        assert "--tau" in str(ei.value) and "--tau-loglik" in str(ei.value)


def test_a_matching_sidecar_and_an_explicit_tau_is_refused_one_source_per_call(tmp_path):
    ref_path = write_ref(tmp_path)
    write_sidecar(ref_path)
    with pytest.raises(checkmod.TauSourceError) as ei:
        checkmod.check(J(), J(), ref_path=ref_path, tau=TAU, tau_loglik=TAU_L)
    assert "one tau source" in str(ei.value)
    assert issubclass(checkmod.TauSourceError, UnsupportedOptionError)


def test_half_a_tau_pair_is_refused_naming_the_missing_half():
    with pytest.raises(checkmod.TauSourceError, match="--tau-loglik"):
        checkmod.check(J(), J(), tau=TAU)
    with pytest.raises(checkmod.TauSourceError, match="--tau"):
        checkmod.check(J(), J(), tau_loglik=TAU_L)


@pytest.mark.parametrize("bad", [-1e-3, float("nan"), float("inf")])
def test_a_tau_that_is_not_a_finite_nonnegative_number_is_refused(bad):
    with pytest.raises(UnsupportedOptionError, match="tau"):
        checkmod.check(J(), J(), tau=bad, tau_loglik=TAU_L)


def test_a_sidecar_of_unknown_schema_is_refused_by_name(tmp_path):
    ref_path = write_ref(tmp_path)
    write_sidecar(ref_path, schema="sraging.tau/9")
    with pytest.raises(UnsupportedOptionError, match="sraging.tau/9"):
        checkmod.check(J(), J(), ref_path=ref_path, tau=TAU, tau_loglik=TAU_L)


# ---------------------------------------------------------------------------------------- refusals by name
@pytest.mark.parametrize("who", ["mine", "reference"])
def test_a_comparison_result_is_refused(who):
    comp = json.load(open(E2E_COMPARISON))["result"]
    assert comp["schema"] == "sraging.comparisonresult/1"
    a, b = (comp, J()) if who == "mine" else (J(), comp)
    with pytest.raises(UnsupportedOptionError, match="check compares fits, not comparisons"):
        run(a, b)


def test_an_unknown_schema_is_refused_by_name():
    mine = J()
    mine["schema"] = "sraging.fitresult/9"
    with pytest.raises(UnsupportedOptionError, match="sraging.fitresult/9"):
        run(mine)


@pytest.mark.parametrize("missing", ["data_unit", "data_sha256"])
def test_half_a_fingerprint_is_refused(missing):
    mine = fp(J())
    del mine["cohort"][missing]
    with pytest.raises(UnsupportedOptionError, match=missing):
        run(mine)


def test_an_unknown_claim_quantity_is_refused_by_name():
    mine, ref = J(), J()
    for d in (mine, ref):
        d["claims"]["h_ext"] = dict(d["claims"]["epsilon"], parameter="h_ext")
    with pytest.raises(UnsupportedOptionError, match="h_ext"):
        run(mine, ref)


def test_a_fitresult_object_is_accepted():
    from sraging.result import FitResult
    res = checkmod.check(FitResult.from_json(STORED_J), FitResult.from_json(STORED_J), tau=TAU, tau_loglik=TAU_L)
    assert res.verdict == "PASS"


# ---------------------------------------------------------------------------------------- protocol mode (B1)
def test_protocol_mode_passes_two_equal_preparations_with_the_fixed_tolerance():
    res = run(fp(J()), fp(J()), protocol=True)
    assert res.verdict == "PASS" and res.mode == "protocol"
    assert res.tolerance == {"tau_dex": 0.03, "tau_loglik": None, "source": "protocol 0.03"}
    assert "loglik" not in res.compared["numeric"] and "loglik" in excluded(res)
    assert res.compared["numeric"] == J_NUMERIC[:-1]


@pytest.mark.parametrize("who", ["mine", "reference"])
@pytest.mark.parametrize("what", ["input units", "no data_sha256"])
def test_protocol_mode_refuses_input_units_or_a_missing_fingerprint(who, what):
    a, b = fp(J()), fp(J())
    bad = a if who == "mine" else b
    if what == "input units":
        bad["theta_hat"]["time_unit"] = "input units"
    else:
        del bad["cohort"]["data_sha256"], bad["cohort"]["data_unit"]
    with pytest.raises(UnsupportedOptionError) as ei:
        run(a, b, protocol=True)
    assert ("input units" if what == "input units" else "data_sha256") in str(ei.value)


PREPARATION = [
    ("data_sha256", lambda d: fp(d, SHA_B)),
    ("n", _set(["cohort", "n"], 305)),
    ("n_deaths", _set(["cohort", "n_deaths"], 302)),
    ("n_censored", _set(["cohort", "n_censored"], 2)),
    ("delta", _set(["cohort", "delta"], 7.0)),
    ("window", _set(["cohort", "window"], [10.0, 1000.0])),
    ("calibrator", _set(["provenance", "calibrator", "version"], "1.0.0")),
    ("combinations", _set(["combinations", "mode"], "all")),
]


@pytest.mark.parametrize("field,mutate", PREPARATION, ids=[f for f, _ in PREPARATION])
def test_a_preparation_difference_fails_with_layer_preparation(field, mutate):
    mine = fp(J())
    mutate(mine)
    res = run(mine, fp(J()), protocol=True)
    assert res.verdict == "FAIL" and fields(res) == [field] and layers(res) == {"preparation"}


def test_a_preparation_fail_names_every_differing_field_and_compares_no_claim():
    mine = fp(J(), SHA_B)
    mine["cohort"]["n"] = 305
    mine["theta_hat"]["time_unit"] = "weeks"
    mine["cohort"]["delta"] = 1.0 / 7.0                      # the same 1 day, in weeks
    mine["claims"]["epsilon"]["shape"] = "upper_bound"       # would be a categorical difference
    scale_end(mine, "epsilon", "hi", 1.0)                    # and a numeric one
    res = run(mine, fp(J()), protocol=True)
    assert res.verdict == "FAIL"
    assert fields(res) == ["data_sha256", "n", "time_unit"] and layers(res) == {"preparation"}
    assert res.compared["numeric"] == []
    assert "claims" in excluded(res)


def test_weeks_against_days_with_equal_fingerprints_is_converted_and_reported_not_failed():
    days = fp(J())
    weeks = to_weeks(days)
    res = run(weeks, days, protocol=True)
    assert res.verdict == "PASS", res.differences
    assert {"field": "time_unit", "mine": "weeks", "reference": "days"} in res.reported
    assert "time_unit" not in res.compared["categorical"]           # reported, so not counted among the equal
    assert "time_unit (reported: mine weeks, reference days, mine's claims converted to days)" in res.pass_line
    assert res.compared["numeric"] == J_NUMERIC[:-1]
    # unconverted, the weeks claims would sit log10(7) or log10(49) away: the conversion is what makes it pass
    bad = to_weeks(days)
    bad["theta_hat"]["time_unit"] = "days"
    bad["cohort"]["delta"] = 1.0
    assert run(bad, days, protocol=True).verdict == "FAIL"


def test_a_unit_difference_with_a_different_fingerprint_is_a_preparation_fail():
    res = run(to_weeks(fp(J(), SHA_B)), fp(J()), protocol=True)
    assert res.verdict == "FAIL" and fields(res) == ["data_sha256", "time_unit"]


PROTOCOL_CATEGORICAL = [("epsilon.shape", _set(["claims", "epsilon", "shape"], "upper_bound")),
                        ("eta.hi.box_limited", _unbox("eta")),
                        ("eta.hi.edge", _set(["claims", "eta", "label_info", "edge"], "kappa<=3000")),
                        ("checks.BOX_EDGE.fired", _check_flag("BOX_EDGE", "fired", True)),
                        ("warnings", lambda d: d["warnings"].append({"code": "BOX_EDGE", "message": "x", "data": None})),
                        ("leverage.label", _set(["diagnostics", "leverage", "label"], "flag")),
                        ("claims", _del(["claims", "rbar_over_eta"]))]


@pytest.mark.parametrize("field,mutate", PROTOCOL_CATEGORICAL, ids=[f for f, _ in PROTOCOL_CATEGORICAL])
def test_with_equal_preparations_shapes_flags_checks_warnings_and_leverage_must_be_equal(field, mutate):
    mine = fp(J())
    mutate(mine)
    res = run(mine, fp(J()), protocol=True)
    assert res.verdict == "FAIL" and fields(res) == [field] and layers(res) == {"categorical"}


def test_with_equal_preparations_the_ends_agree_within_three_hundredths_of_a_dex():
    assert run(scale_end(fp(J()), "epsilon", "lo", 0.02), fp(J()), protocol=True).verdict == "PASS"
    res = run(scale_end(fp(J()), "epsilon", "lo", 0.05), fp(J()), protocol=True)
    assert res.verdict == "FAIL" and fields(res) == ["epsilon.lo"] and layers(res) == {"numeric"}


def test_protocol_mode_reports_libraries_and_does_not_compare_the_loglik():
    mine = fp(J())
    mine["provenance"]["libraries"].update(jax="0.11.0", python="3.13.1")
    mine["provenance"]["runtime"]["x64"] = False
    mine["loglik"] += 10.0
    res = run(mine, fp(J()), protocol=True)
    assert res.verdict == "PASS", res.differences
    rep = {r["field"]: (r["mine"], r["reference"]) for r in res.reported}
    assert rep["libraries.jax"] == ("0.11.0", "0.11.1") and rep["libraries.python"] == ("3.13.1", "3.14.6")
    assert rep["runtime.x64"] == (False, True)


def test_protocol_mode_takes_no_tau():
    with pytest.raises(checkmod.TauSourceError, match="--tau"):
        checkmod.check(fp(J()), fp(J()), protocol=True, tau=TAU, tau_loglik=TAU_L)


# ---------------------------------------------------------------------------------------- the lines
PASS_FORMAT = re.compile(r"^PASS \((install|protocol), ([^)]*)\): (.+); not compared: (.+)\.$")
FAIL_FORMAT = re.compile(r"^FAIL \((install|protocol)\): (\d+) difference\(s\): (.+)$")
DIFF_FORMAT = re.compile(r"^(categorical|numeric|preparation) (\S+) \(mine (.+), reference (.+?)(, dex (\S+))?\)$")


def test_the_pass_line_names_what_was_compared_and_what_not():
    res = run(J())
    m = PASS_FORMAT.match(res.pass_line)
    assert m, res.pass_line
    assert m.group(1) == "install" and m.group(2) == "tau 0.001 dex and 0.0001 nats from --tau and --tau-loglik"
    compared, not_compared = m.group(3), m.group(4)
    assert compared == (f"categorical {len(res.compared['categorical'])} fields equal; eta lower, epsilon lower and "
                        f"upper, eta_over_eps lower, rbar_over_eta lower and upper within tau; log-likelihood within "
                        f"0.0001 nats")
    assert "eta upper and eta_over_eps upper (box-limited, kappa<=300)" in not_compared
    for word in ("beta (raw", "kappa (raw", "points (", "python.patch"):
        assert word in not_compared, word
    assert res.lines()[0] == res.pass_line


def test_the_pass_line_names_the_sidecar_and_the_protocol_tolerance(tmp_path):
    ref_path = write_ref(tmp_path)
    write_sidecar(ref_path, tau=5e-3, tau_loglik=2e-4)
    res = checkmod.check(J(), J(), ref_path=ref_path)
    assert PASS_FORMAT.match(res.pass_line).group(2) == "tau 0.005 dex and 0.0002 nats from the reference's sidecar"
    pro = run(fp(J()), fp(J()), protocol=True)
    m = PASS_FORMAT.match(pro.pass_line)
    assert m and m.group(1) == "protocol" and m.group(2) == "tau 0.03 dex, the protocol's fixed tolerance"
    assert "log-likelihood (not compared in protocol mode)" in m.group(4)
    nocomb = J()
    nocomb["combinations"] = {"on": False, "cost_s": 0.0, "order": [], "order_source": "off (combinations=False)"}
    for q in ("eta_over_eps", "rbar_over_eta"):
        del nocomb["claims"][q]
    assert "combinations (not run)" in PASS_FORMAT.match(run(nocomb, copy.deepcopy(nocomb)).pass_line).group(4)


def test_the_fail_line_names_each_difference_with_its_layer_values_and_dex():
    mine = scale_end(J(), "epsilon", "lo", 5 * TAU)
    mine["cohort"]["n"] = 305
    res = run(mine)
    m = FAIL_FORMAT.match(res.pass_line)
    assert m and m.group(1) == "install" and m.group(2) == "2"
    parts = m.group(3).split("; ")
    assert parts[0] == "categorical n (mine 305, reference 304)"
    d = DIFF_FORMAT.match(parts[1])
    assert d and d.group(1) == "numeric" and d.group(2) == "epsilon.lo" and float(d.group(6)) == pytest.approx(5 * TAU)
    lines = res.lines()
    assert lines[0] == res.pass_line and lines[1:3] == parts


def test_the_protocol_fail_line_names_the_preparation_layer():
    res = run(fp(J(), SHA_B), fp(J()), protocol=True)
    assert res.pass_line == f"FAIL (protocol): 1 difference(s): preparation data_sha256 (mine {SHA_B} in days, " \
                            f"reference {SHA_A} in days)"


# ---------------------------------------------------------------------------------------- the CheckResult JSON
def test_the_check_result_json_has_exactly_the_data_model_keys(tmp_path):
    mine = J()
    mine["cohort"]["n"] = 305
    mine_path = write_ref(tmp_path, mine, "mine.json")
    res = run(mine, mine_path=mine_path)
    d = json.loads(res.to_json(str(tmp_path / "c.json")))
    assert d == json.load(open(tmp_path / "c.json")) == res.to_dict()
    assert list(d) == ["schema", "verdict", "mode", "mine", "reference", "tolerance", "compared", "differences",
                       "reported", "pass_line"]
    assert d["schema"] == "sraging.check/1" and d["verdict"] in ("PASS", "FAIL") and d["mode"] in ("install", "protocol")
    assert set(d["mine"]) == set(d["reference"]) == {"path", "sha256"}
    assert d["mine"] == {"path": mine_path, "sha256": file_sha(mine_path)}
    assert set(d["tolerance"]) == {"tau_dex", "tau_loglik", "source"}
    assert d["tolerance"]["source"] in ("sidecar", "option", "protocol 0.03")
    assert set(d["compared"]) == {"categorical", "numeric", "excluded"}
    assert all(set(e) == {"field", "why"} for e in d["compared"]["excluded"])
    assert all(set(x) == {"layer", "field", "mine", "reference", "dex"} for x in d["differences"])
    assert all(x["layer"] in ("categorical", "numeric", "preparation") for x in d["differences"])
    assert all(set(r) == {"field", "mine", "reference"} for r in d["reported"])
    assert d["pass_line"] == res.pass_line


def test_the_check_result_is_frozen():
    res = run(J())
    with pytest.raises(Exception):
        res.verdict = "FAIL"
