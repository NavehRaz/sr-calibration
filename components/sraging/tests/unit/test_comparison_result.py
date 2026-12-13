"""ComparisonResult and the comparison registry (src/sraging/compare/{result,registry,engine}.py; FR-020, FR-034; research
R10; tasks T016, T022): the new schema round-trips bit for bit, FitResult stays at /4, the registry refuses a different
spec under a registered name@version, compare_engine@1.0.0 is "J minus widen", provenance names everything, and every
label line is MODEL, CODE or METHOD. Each planted case beside its twin."""
import json
import math

import pytest

from sraging import result as fit_result
from sraging.compare import decide as D
from sraging.compare import registry as REG
from sraging.compare.result import SCHEMA, ComparisonResult


def provenance():
    return {"comparator": {"name": "compare_engine", "version": "1.0.0"}, "configuration": "J minus widen",
            "numerics": "v1", "grid_policy": "jax2-1.0.1", "stages": {"refit": True, "widen": False},
            "sraging_head": "abc1234", "host": "test"}


def make(**over) -> ComparisonResult:
    hyps = {D.name(S): {"loglik": -1000.0 + 0.1 * i, "Lambda": 0.2 * i, "delta_l_C": -0.01 * i, "status": "ok",
                        "converged": True, "start_from": "null", "restarts": 0, "rt_violation": False}
            for i, S in enumerate(D.family())}
    kw = dict(status="ok", design={"control": {"n": 300}, "arm": {"n": 150}, "window": [259.0, math.inf],
                                   "mode": "joint"},
              hypotheses=hyps, control_alone={"loglik": -700.0}, decision={"verdict": "no change detected"},
              effects=[], fixed=None, leverage={"control": {"flag": False}, "arm": {"flag": False}},
              coverage="experimental",
              labels=[{"kind": "METHOD", "text": "joint mode: the control's parameters are refitted with the arm"}],
              provenance=provenance())
    kw.update(over)
    return ComparisonResult(**kw)


def test_the_schema_is_new_and_fitresult_stays_at_4():
    assert SCHEMA == "sraging.comparisonresult/1"
    assert fit_result.SCHEMA == "sraging.fitresult/4"


def test_a_result_round_trips_bit_for_bit_including_nan_and_inf():
    r = make(control_alone={"loglik": -700.0, "odd": float("nan"), "neg0": -0.0})
    back = ComparisonResult.from_dict(json.loads(r.to_json()))
    assert back.canon() == r.canon() and back.to_dict()["schema"] == SCHEMA
    assert math.isinf(back.design["window"][1])
    twin = make(control_alone={"loglik": -700.0, "odd": float("nan"), "neg0": 0.0})      # -0.0 vs 0.0 differ
    assert twin.canon() != r.canon()


def test_an_unknown_schema_is_refused():
    d = make().to_dict()
    d["schema"] = "sraging.comparisonresult/9"
    with pytest.raises(ValueError, match="comparisonresult/9"):
        ComparisonResult.from_dict(d)


def test_an_ok_result_holds_the_whole_family():
    hyps = make().hypotheses
    short = {k: v for k, v in hyps.items() if k != "kappa+A"}
    with pytest.raises(ValueError, match="kappa\\+A"):
        make(hypotheses=short)
    make(status="search_failed", hypotheses=short)                # a failed search returns what it has, named


def test_every_label_is_model_code_or_method():
    with pytest.raises(ValueError, match="MODEL, CODE or METHOD"):
        make(labels=[{"kind": "NOTE", "text": "x"}])
    make(labels=[{"kind": k, "text": "x"} for k in ("MODEL", "CODE", "METHOD")])


def test_the_coverage_label_is_measured_or_experimental():
    with pytest.raises(ValueError, match="coverage"):
        make(coverage="calibrated")
    make(coverage="coverage measured at: C2010_M n_C 300 n_arm 150 [259, inf), delta = 0")


def test_provenance_names_the_comparator_configuration_numerics_grid_and_stages():
    for k in ("comparator", "configuration", "numerics", "grid_policy", "stages"):
        p = provenance()
        del p[k]
        with pytest.raises(ValueError, match=k):
            make(provenance=p)


def test_the_registry_refuses_a_different_spec_under_a_registered_name_and_version():
    run = lambda *a, **k: None                                    # noqa: E731
    spec = REG.ComparisonSpec(name="t016_stub", version="0.0.1", configuration="J minus widen", settings={}, run=run)
    REG.register(spec)
    REG.register(spec)                                            # the same object again: fine
    other = REG.ComparisonSpec(name="t016_stub", version="0.0.1", configuration="J minus widen", settings={}, run=run)
    with pytest.raises(ValueError, match="t016_stub@0.0.1"):
        REG.register(other)
    assert REG.get("t016_stub") is spec and REG.get("t016_stub@0.0.1") is spec
    with pytest.raises(KeyError, match="nope"):
        REG.get("nope")


def test_compare_engine_is_registered_as_j_minus_widen():
    spec = REG.get("compare_engine@1.0.0")
    assert spec.configuration == "J minus widen" and REG.get("compare_engine") is spec
    cfg = spec.settings["configuration"]
    assert cfg["name"] == "J minus widen" and cfg["numerics"] == "v1"
    assert cfg["stages"]["widen"] is False and all(v for s, v in cfg["stages"].items() if s != "widen")


def test_the_registry_is_not_sragings_calibrator_registry():
    """Do: compare_engine registers outside spec 001's claims closure; sraging.registry does not know it."""
    from sraging import registry as calib
    assert "compare_engine" not in calib.CALIBRATOR_MODULES
    with pytest.raises(Exception):
        calib.get("compare_engine")
