"""`check`'s plants on a stand-in reference (spec 008 FR-022, research R8, constitution V; contracts/check.md "The plants";
tasks T017, T020).

The stand-in is the stored J result made to look like the P2 `--no-combinations` reference: its combination claims are
dropped and `combinations` is off, as `--no-combinations` writes it; a `kappa_ends` entry is added (the stored result was
written before spec 006 kept them); its stored leverage label (`flat_valley_slide`) stays. Each must-fail plant is first
shown passing a stub `check` that always says PASS, so the plant's test can fail (V), then failing the real `check` with
exactly its fields. The expected fields below are written from contracts/check.md's table, not read from the builder.
The P3 run on the real reference is T060. No fit runs.
"""
import copy
import json
import math
import os
import sys

import pytest

from sraging.check import check
from sraging.cohort import Cohort
from sraging.errors import UnsupportedOptionError
from sraging.fingerprint import data_sha256

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "tools"))
import plants_008 as P  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
STORED_J = os.path.join(REPO, "examples", "results", "itp_c2016_het3_control_female_jax2.json")
STORED_V033 = os.path.join(REPO, "examples", "results", "itp_c2016_het3_control_female.json")
PUBLIC = os.path.join(REPO, "examples", "data", "itp_c2016_het3_control_female.csv")
#: (tau, tau_loglik): the floor of the rule (P-a fails), and one above the stored v033 shifts (P-a is reported)
LOW, HIGH = (1e-3, 1e-4), (1e-2, 1e-3)
IDS = ["P-a", "P-a′", "P-b", "P-c", "P-d", "P-e", "P-f", "P-h", "P-i", "P-k", "self", "P-g", "P-j"]
#: contracts/check.md's table: the fields each must-fail plant breaks (P-k: each end carrying kappa<=300)
MUST_FAIL = {"P-b": {"n", "n_censored"}, "P-c": {"delta"}, "P-d": {"epsilon.shape"}, "P-e": {"warnings"},
             "P-f": {"libraries.jax"}, "P-h": {"epsilon.lo"}, "P-i": {"loglik"}, "P-k": {"eta.hi.edge", "beta.hi.edge"}}
PA_PRIME = {"eta.hi.box_limited", "beta.hi.box_limited", "leverage.label"}
MUST_PASS = ("self", "P-g", "P-j")


def stand_in():
    d = json.load(open(STORED_J))
    for q in ("eta_over_eps", "rbar_over_eta"):
        del d["claims"][q]
    d["combinations"] = {"on": False, "cost_s": 0.0, "order": [], "order_source": "off (combinations=False)"}
    d["diagnostics"]["kappa_ends"] = {"definition": "stand-in (tests/unit/test_check_plants.py)", "kappa_lo": 0.001,
                                      "kappa_hi": 300.0, "theta_lo": [3.6e-5, 0.0317, 0.00237, 0.001, 1.0],
                                      "theta_hi": [3.6e-5, 132.0, 0.00237, 300.0, 1.0], "box_limited_lo": True,
                                      "box_limited_hi": True}
    assert d["diagnostics"]["leverage"]["label"] == "flat_valley_slide"
    return d


def v033():
    return json.load(open(STORED_V033))


class Stub:
    """A check that always says PASS: every must-fail plant must fail its test under it (V)."""
    verdict = "PASS"
    differences = []
    compared = {"categorical": [], "numeric": [], "excluded": []}
    reported = []


def stub_check(mine, ref, **kw):
    return Stub()


def real(plant, ref, taus):
    return check(plant["json"], ref, tau=taus[0], tau_loglik=taus[1])


def by_id(plants):
    return {p["id"]: p for p in plants}


def test_the_builder_returns_every_row_of_the_table_in_order():
    plants = P.build(stand_in(), v033(), *LOW)
    assert [p["id"] for p in plants] == IDS
    for p in plants:
        assert set(p) >= {"id", "change", "json", "expected", "fields"}
        assert p["expected"] in ("FAIL", "PASS", "reported")


def test_the_builder_copies_and_leaves_its_inputs_unchanged():
    ref, v = stand_in(), v033()
    plants = P.build(ref, v, *LOW)
    assert ref == stand_in() and v == v033()
    assert len({id(p["json"]) for p in plants}) == len(plants)


@pytest.mark.parametrize("taus", [LOW, HIGH], ids=["low", "high"])
def test_each_must_fail_plant_passes_the_stub_first_then_fails_the_real_check_on_exactly_its_fields(taus):
    ref = stand_in()
    for p in P.build(ref, v033(), *taus):
        if p["expected"] != "FAIL":
            continue
        assert not P.judge(p, stub_check(p["json"], ref)), f"{p['id']} cannot fail its test (V)"
        res = real(p, ref, taus)
        assert P.judge(p, res), (p["id"], p["fields"], res.differences)


@pytest.mark.parametrize("taus", [LOW, HIGH], ids=["low", "high"])
def test_the_must_fail_fields_are_the_tables(taus):
    ref = stand_in()
    plants = by_id(P.build(ref, v033(), *taus))
    for pid, want in MUST_FAIL.items():
        res = real(plants[pid], ref, taus)
        assert res.verdict == "FAIL" and {d["field"] for d in res.differences} == want, pid
        assert set(plants[pid]["fields"]) == want, pid


def test_p_a_prime_fails_on_the_two_box_flags_and_the_leverage_label():
    ref = stand_in()
    p = by_id(P.build(ref, v033(), *HIGH))["P-a′"]
    assert p["json"]["provenance"]["calibrator"] == ref["provenance"]["calibrator"]
    assert p["json"]["provenance"]["numerics"] == "v033"          # otherwise the stored v033 result
    res = real(p, ref, HIGH)
    assert res.verdict == "FAIL" and {d["field"] for d in res.differences} == PA_PRIME
    assert set(p["fields"]) == PA_PRIME


def test_p_a_prime_at_the_floor_also_names_the_v033_shifts_above_tau():
    """P-a′ is the whole v033 result: at tau 1e-3 its epsilon upper end (7.1e-3 dex away) and its loglik (2.3e-4 nats
    away) differ too, so the plant names them beside the table's three."""
    ref = stand_in()
    p = by_id(P.build(ref, v033(), *LOW))["P-a′"]
    want = PA_PRIME | {"epsilon.hi", "loglik"}
    assert set(p["fields"]) == want
    res = real(p, ref, LOW)
    assert {d["field"] for d in res.differences} == want


def test_the_stored_v033_shifts_are_measured_not_assumed():
    """The 7.1e-3 in the table is epsilon's upper end, v033 against J; the loglik shift is 2.3e-4 nats."""
    ref, v = stand_in(), v033()
    dex = abs(math.log10(v["claims"]["epsilon"]["upper"] / ref["claims"]["epsilon"]["upper"]))
    assert 7.0e-3 < dex < 7.2e-3
    assert 2.2e-4 < abs(v["loglik"] - ref["loglik"]) < 2.4e-4
    for q, side in (("eta", "lower"), ("epsilon", "lower")):
        assert abs(math.log10(v["claims"][q][side] / ref["claims"][q][side])) < 1e-3


def test_p_a_fails_below_7_1e_3_and_is_reported_above():
    ref = stand_in()
    low = by_id(P.build(ref, v033(), *LOW))["P-a"]
    assert low["expected"] == "FAIL" and set(low["fields"]) == {"epsilon.hi", "loglik"}
    assert {d["field"] for d in real(low, ref, LOW).differences} == {"epsilon.hi", "loglik"}
    high = by_id(P.build(ref, v033(), *HIGH))["P-a"]
    assert high["expected"] == "reported" and high["fields"] == []
    res = real(high, ref, HIGH)
    assert res.verdict == "PASS" and P.judge(high, res)


def test_p_a_still_fails_on_the_loglik_when_only_tau_is_above_7_1e_3():
    """The table's rule names tau only; at tau_loglik's floor (1e-4) the v033 loglik (2.3e-4 nats away) still fails."""
    ref = stand_in()
    p = by_id(P.build(ref, v033(), 1e-2, 1e-4))["P-a"]
    assert p["expected"] == "FAIL" and p["fields"] == ["loglik"]
    assert P.judge(p, check(p["json"], ref, tau=1e-2, tau_loglik=1e-4))


@pytest.mark.parametrize("taus", [LOW, HIGH], ids=["low", "high"])
def test_the_must_pass_plants_pass(taus):
    ref = stand_in()
    plants = by_id(P.build(ref, v033(), *taus))
    for pid in MUST_PASS:
        p = plants[pid]
        assert p["expected"] == "PASS" and p["fields"] == []
        res = real(p, ref, taus)
        assert res.verdict == "PASS" and P.judge(p, res), (pid, res.differences)


def test_p_g_passes_because_excluded_and_listed():
    ref = stand_in()
    p = by_id(P.build(ref, v033(), *LOW))["P-g"]
    assert p["listed"] == ["eta.hi"]
    assert math.log10(p["json"]["claims"]["eta"]["upper"] / ref["claims"]["eta"]["upper"]) == pytest.approx(0.5)
    res = real(p, ref, LOW)
    assert "eta.hi" in {e["field"] for e in res.compared["excluded"]}
    assert not P.judge(p, stub_check(p["json"], ref))          # the stub lists nothing: the listing is tested


def test_p_h_and_p_j_move_by_the_stated_multiples_of_tau():
    ref = stand_in()
    plants = by_id(P.build(ref, v033(), *LOW))
    lo = ref["claims"]["epsilon"]["lower"]
    assert math.log10(plants["P-h"]["json"]["claims"]["epsilon"]["lower"] / lo) == pytest.approx(2 * LOW[0])
    assert math.log10(plants["P-j"]["json"]["claims"]["epsilon"]["lower"] / lo) == pytest.approx(LOW[0] / 2)
    assert plants["P-i"]["json"]["loglik"] - ref["loglik"] == pytest.approx(2 * LOW[1])
    assert plants["P-j"]["json"]["loglik"] - ref["loglik"] == pytest.approx(LOW[1] / 2)


def test_each_host_fit_is_a_must_pass_plant():
    ref = stand_in()
    plants = P.build(ref, v033(), *LOW, hosts={"mac-m-series": copy.deepcopy(ref)})
    host = by_id(plants)["hosts:mac-m-series"]
    assert host["expected"] == "PASS" and P.judge(host, real(host, ref, LOW))


def test_the_builder_refuses_what_it_cannot_plant():
    ref = stand_in()
    with pytest.raises(ValueError, match="tau"):
        P.build(ref, v033(), 0.0, 1e-4)
    no_edge = stand_in()
    for q in ("eta", "beta"):
        no_edge["claims"][q]["label_info"]["edge"] = "kappa<=1000"
    with pytest.raises(ValueError, match="P-k"):
        P.build(no_edge, v033(), *LOW)
    continuous = stand_in()
    continuous["cohort"].update(continuous=True, delta=None)
    with pytest.raises(ValueError, match="P-c"):
        P.build(continuous, v033(), *LOW)


def test_run_plants_records_each_plants_verdict_and_fields():
    ref = stand_in()
    rows = P.run_plants(P.build(ref, v033(), *LOW), ref, check=check, tau=LOW[0], tau_loglik=LOW[1])
    assert [r["id"] for r in rows] == IDS and all(r["ok"] for r in rows), [r for r in rows if not r["ok"]]
    assert set(rows[0]) == {"id", "expected", "verdict", "fields", "ok"}
    stub_rows = P.run_plants(P.build(ref, v033(), *LOW), ref, check=stub_check, tau=LOW[0], tau_loglik=LOW[1])
    assert {r["id"] for r in stub_rows if not r["ok"]} == {p for p in IDS if p not in ("self", "P-j")}


# ------------------------------------------------------------------------------------------------ protocol plants
def public_rows():
    c = Cohort.from_csv(PUBLIC, delta=1.0)
    return c.ages, c.events


def outcome(p):
    try:
        return check(p["mine"], p["reference"], protocol=True)
    except UnsupportedOptionError as ex:
        return ex


def test_the_protocol_plants_are_built_on_two_copies_with_the_fingerprint_set():
    ages, events = public_rows()
    plants = by_id(P.build_protocol(stand_in(), ages, events, 1.0))
    assert list(plants) == ["Q2 shift", "weeks vs days", "input units"]
    sha, unit = data_sha256(ages, events, "days")
    for p in plants.values():
        assert p["reference"]["cohort"]["data_sha256"] == sha and p["reference"]["cohort"]["data_unit"] == unit == "days"
    q2 = plants["Q2 shift"]
    for k in ("n", "n_deaths", "n_censored"):
        assert q2["mine"]["cohort"][k] == q2["reference"]["cohort"][k]
    assert q2["mine"]["cohort"]["data_sha256"] != sha
    assert plants["weeks vs days"]["mine"]["cohort"]["data_sha256"] == sha


def test_the_q2_shift_is_a_preparation_fail_naming_data_sha256_only():
    ages, events = public_rows()
    p = by_id(P.build_protocol(stand_in(), ages, events, 1.0))["Q2 shift"]
    assert not P.judge(p, stub_check(p["mine"], p["reference"]))
    res = outcome(p)
    assert res.verdict == "FAIL" and res.differences[0]["layer"] == "preparation"
    assert [d["field"] for d in res.differences] == ["data_sha256"] and P.judge(p, res)


def test_weeks_versus_days_with_equal_fingerprints_is_reported_not_failed():
    ages, events = public_rows()
    p = by_id(P.build_protocol(stand_in(), ages, events, 1.0))["weeks vs days"]
    assert p["mine"]["theta_hat"]["time_unit"] == "weeks" and p["reference"]["theta_hat"]["time_unit"] == "days"
    res = outcome(p)
    assert res.verdict == "PASS" and P.judge(p, res)
    assert "time_unit" in {r["field"] for r in res.reported}


def test_input_units_is_refused():
    ages, events = public_rows()
    p = by_id(P.build_protocol(stand_in(), ages, events, 1.0))["input units"]
    res = outcome(p)
    assert isinstance(res, UnsupportedOptionError) and "input units" in str(res) and P.judge(p, res)
    assert not P.judge(p, stub_check(p["mine"], p["reference"]))
