"""Spec 008's reading key (tasks T032, T035; R17; data-model "Reading key"). From a FitResult JSON alone, never from
the report. Fit-free: stored results only."""
import ast
import copy
import json
import os
import sys

import pytest

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(REPO, "tools"))
import reading_key_008 as RK  # noqa: E402

J = os.path.join(REPO, "examples", "results", "itp_c2016_het3_control_female_jax2.json")
V033 = os.path.join(REPO, "examples", "results", "itp_c2016_het3_control_female.json")


@pytest.fixture
def j():
    return json.load(open(J))


@pytest.fixture
def v():
    return json.load(open(V033))


def test_q1_is_closed_with_no_box_limited_end_and_excludes_eta_on_the_public_example(j):
    k = RK.build_key(j)
    assert "eta" not in k["q1"]["quantities"]            # closed, but its upper end is the kappa box's
    assert "beta" not in k["q1"]["quantities"]
    assert k["q1"]["quantities"] == ["epsilon", "rbar_over_eta"]
    assert "kappa" not in k["q1"]["quantities"]          # shape none
    assert k["q1"]["excluded"]["eta"] == "upper end box-limited (kappa<=300)"


def test_q1_on_the_v033_result_has_no_box_flag_to_exclude(v):
    k = RK.build_key(v)
    assert k["q1"]["quantities"] == ["eta", "beta", "epsilon"]   # kappa: shape none
    assert k["q1"]["excluded"] == {"kappa": "shape none"}


def test_q2_removal_shapes_flags_and_whether_the_data_bound_any_removal_quantity(j):
    q2 = RK.build_key(j)["q2"]
    assert q2["beta"]["shape"] == "closed" and q2["beta"]["box"]["hi"]["box_limited"] is True
    assert q2["beta"]["box"]["lo"]["box_limited"] is False
    assert q2["kappa"]["shape"] == "none"
    assert set(q2["combinations"]) == {"rbar_over_eta"}          # eta_over_eps is not a removal quantity
    assert q2["combinations"]["rbar_over_eta"]["bounded_by_data"] is True
    assert q2["removal_ends_from_data"] == ["beta.lo", "rbar_over_eta.lo", "rbar_over_eta.hi"]     # r5's facts
    assert q2["removal_lower_from_data"] == ["beta.lo", "rbar_over_eta.lo"]


def test_q2_one_end_from_the_data_is_a_removal_measurement(j):
    """T062 B2: beta's lower end alone (the --no-combinations case) is from the data, so removal is present; a beta
    capped above and open toward zero has only an upper end from the data (removal capped, possibly negligible)."""
    j = copy.deepcopy(j)
    del j["claims"]["rbar_over_eta"]
    q2 = RK.build_key(j)["q2"]
    assert q2["removal_ends_from_data"] == ["beta.lo"] and q2["removal_lower_from_data"] == ["beta.lo"]
    j["claims"]["beta"].update(shape="upper_bound", lower=None, label="upper bound", label_info=None)
    q2 = RK.build_key(j)["q2"]
    assert q2["removal_ends_from_data"] == ["beta.hi"] and q2["removal_lower_from_data"] == []
    j["claims"]["beta"].update(shape="none", upper=None)
    assert RK.build_key(j)["q2"]["removal_ends_from_data"] == []


def test_the_shipped_references_removal_ends():
    for name, ends, lower in (("nocomb", ["beta.lo"], ["beta.lo"]),
                              ("lead", ["beta.lo", "rbar_over_eta.lo", "rbar_over_eta.hi"], ["beta.lo", "rbar_over_eta.lo"])):
        r = json.load(open(os.path.join(REPO, "examples", "results", f"itp_c2016_het3_control_female_ref_{name}.json")))
        q2 = RK.build_key(r)["q2"]
        assert (q2["removal_ends_from_data"], q2["removal_lower_from_data"]) == (ends, lower), name


def test_q3_warnings_leverage_label_and_checks_not_run(j, v):
    q3 = RK.build_key(j)["q3"]
    assert q3["warnings"] == [] and q3["leverage_label"] is None   # flat_valley_slide is not flag or failed
    assert q3["leverage_not_run"] is False and q3["checks_not_run"] == []
    q3v = RK.build_key(v)["q3"]
    assert q3v["leverage_not_run"] is True                          # a /4 result without leverage
    j2 = copy.deepcopy(j)
    j2["warnings"] = [{"code": "BOX_EDGE"}, "DELTA_GRID"]
    j2["checks"][0]["fired"] = True
    j2["checks"][1]["ran"] = False
    j2["diagnostics"]["leverage"]["label"] = "flag"
    q3 = RK.build_key(j2)["q3"]
    assert q3["warnings"] == ["BASIN_GAIN", "BOX_EDGE", "DELTA_GRID"] and q3["leverage_label"] == "flag"
    assert q3["checks_not_run"] == ["BASIN_OUTSIDE"]
    j2["diagnostics"]["leverage"]["label"] = "failed"
    assert RK.build_key(j2)["q3"]["leverage_label"] == "failed"


def test_q4_kappa_not_determined_or_its_shape_with_the_open_side(j):
    assert RK.build_key(j)["q4"]["answer"] == "kappa is not determined"
    for shape, side in (("lower_bound", "above"), ("upper_bound", "below")):
        j2 = copy.deepcopy(j)
        j2["claims"]["kappa"].update(shape=shape, lower=0.2 if shape == "lower_bound" else None,
                                     upper=None if shape == "lower_bound" else 3.0)
        q4 = RK.build_key(j2)["q4"]
        assert q4["kappa_shape"] == shape and q4["open_side"] == side and shape in q4["answer"] and side in q4["answer"]
    j3 = copy.deepcopy(j)
    j3["claims"]["kappa"].update(shape="closed", lower=0.1, upper=2.0)
    q4 = RK.build_key(j3)["q4"]
    assert q4["open_side"] is None and "closed" in q4["answer"]


def test_facts_r1_to_r7_carry_the_keys_values(j):
    k = RK.build_key(j)
    f = k["facts"]
    assert set(f) == {"r1", "r2", "r3", "r4", "r5", "r6", "r7"}
    assert f["r1"]["kappa_hat_is_estimate"] is False and f["r1"]["beta_hat_is_estimate"] is False
    assert f["r2"]["box_limited_ends"] == {"eta.hi": "kappa<=300", "beta.hi": "kappa<=300",
                                           "eta_over_eps.hi": "kappa<=300"}
    assert f["r3"]["must_name"] == []
    assert f["r4"]["open_above"] == ["eta", "beta", "kappa", "eta_over_eps"]          # kappa: shape none (T062 S6)
    assert f["r5"]["removal_lower_from_data"] == ["beta.lo", "rbar_over_eta.lo"] and f["r5"]["beta_upper_is_box"] is True
    assert f["r6"]["time_unit"] == "days" and f["r6"]["unitless"] == ["kappa"]
    assert f["r7"] == {"q1_must_list": ["epsilon", "rbar_over_eta"], "q4_must_give": "kappa is not determined"}


def test_r3_must_name_lists_fired_warnings_and_flag_or_failed(j):
    j2 = copy.deepcopy(j)
    j2["checks"][4]["fired"] = True
    j2["diagnostics"]["leverage"]["label"] = "failed"
    assert RK.build_key(j2)["facts"]["r3"]["must_name"] == ["BOX_EDGE", "leverage:failed"]


def test_key_sha256_is_stable_and_changes_with_the_result(j):
    a, b = RK.build_key(j), RK.build_key(copy.deepcopy(j))
    assert RK.key_sha256(a) == RK.key_sha256(b)
    assert len(RK.key_sha256(a)) == 64
    j2 = copy.deepcopy(j)
    j2["claims"]["epsilon"]["shape"] = "upper_bound"
    assert RK.key_sha256(RK.build_key(j2)) != RK.key_sha256(a)
    assert RK.key_sha256(a) == RK.key_sha256(json.loads(json.dumps(a)))      # canonical form


def test_key_is_read_from_the_result_not_the_report_a_static_check():
    tree = ast.parse(open(os.path.join(REPO, "tools", "reading_key_008.py")).read())
    names = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            names += [a.name for a in n.names]
        elif isinstance(n, ast.ImportFrom):
            names.append(n.module or "")
            names += [f"{n.module}.{a.name}" for a in n.names]
    assert not [x for x in names if x.startswith("sraging.report")], names
    assert "sraging.check" in names                                   # the shared box reader


def test_refuses_an_unknown_schema_and_a_result_without_kappa_by_name(j):
    j2 = copy.deepcopy(j)
    j2["schema"] = "sraging.fitresult/9"
    with pytest.raises(RK.ReadingKeyError, match="sraging.fitresult/9"):
        RK.build_key(j2)
    j3 = copy.deepcopy(j)
    del j3["claims"]["kappa"]
    with pytest.raises(RK.ReadingKeyError, match="kappa"):
        RK.build_key(j3)


def test_key_from_file_and_cli_write_the_key_and_its_sha(tmp_path, capsys):
    out = tmp_path / "key.json"
    assert RK.main([J, "--out", str(out)]) == 0
    k = json.load(open(out))
    assert k["key_sha256"] == RK.key_sha256({x: y for x, y in k.items() if x != "key_sha256"})
    assert k["key_sha256"] in capsys.readouterr().out
