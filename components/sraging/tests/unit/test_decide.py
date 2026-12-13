"""The decision procedure (src/sraging/compare/decide.py; FR-011, FR-014; research R6; tasks T014, T020): sec15's
omnibus test first, then closed testing over the 17-model family, the smallest change set not rejected against any
superset, and its 2-nat equivalence group. Stub log-likelihood tables only; each planted case beside its twin."""
from itertools import combinations

import pytest
from scipy.stats import chi2

from sraging.compare import decide as D

L0 = -1000.0


def table(**over) -> dict:
    """A log-likelihood per model of the family: L0 everywhere, then `over` by model name ("beta", "beta+A", ...)."""
    out = {S: L0 for S in D.family()}
    for name, v in over.items():
        out[D.from_name(name)] = v
    return out


def test_the_family_is_17_models_in_canonical_names():
    fam = D.family()
    assert len(fam) == 17 and len(set(fam)) == 17
    assert [len(S) for S in fam].count(1) == 5 and [len(S) for S in fam].count(2) == 10
    assert D.name(frozenset()) == "null" and D.name(frozenset(D.DIRECTIONS)) == "ceiling"
    assert D.name(frozenset({"A", "beta"})) == "beta+A"                      # canonical order eta, beta, epsilon, kappa, A
    assert all(D.from_name(D.name(S)) == S for S in fam)


def test_no_change_is_reported_when_the_omnibus_does_not_reject():
    """Lambda_omnibus = 2 (ceiling - null) = 10 < chi2_5's 11.07: no change detected, nothing selected."""
    ll = table(ceiling=L0 + 5.0, beta=L0 + 3.0)
    d = D.decide(ll)
    assert d.omnibus["Lambda"] == pytest.approx(10.0) and d.omnibus["df"] == 5
    assert d.omnibus["p"] == pytest.approx(chi2.sf(10.0, 5)) and d.verdict == "no change detected"
    assert d.selected == () and d.equivalence_group == ["null"]
    twin = D.decide(table(ceiling=L0 + 5.6, beta=L0 + 5.5))                   # 11.2 > 11.07: a change
    assert twin.verdict == "change"


def test_one_direction_is_selected_and_the_null_is_rejected_by_it():
    ll = table(beta=L0 + 10.0, ceiling=L0 + 10.4, **{f"beta+{q}": L0 + 10.2 for q in ("eta", "epsilon", "kappa", "A")})
    ll[D.from_name("eta+beta")] = L0 + 10.2
    d = D.decide(ll)
    assert d.verdict == "change" and d.selected == ("beta",) and d.equivalence_group == ["beta"]
    assert d.rejected["null"]["by"] in ("beta", "eta+beta", "beta+epsilon", "beta+kappa", "beta+A", "ceiling")
    assert "beta" not in d.rejected
    for q in ("eta", "epsilon", "kappa", "A"):                                # every single without beta is rejected
        assert q in d.rejected


def test_the_equivalence_group_holds_same_size_models_within_two_nats():
    base = {"beta": L0 + 10.0, "epsilon": L0 + 8.5, "eta": L0 + 7.9, "ceiling": L0 + 10.5}
    pairs = {D.name(frozenset(p)): L0 + 10.3 for p in combinations(D.DIRECTIONS, 2)}
    d = D.decide(table(**base, **pairs))
    assert d.selected == ("beta",)
    assert d.equivalence_group == ["beta", "epsilon"]                         # 1.5 nats: in; eta at 2.1 nats: out
    assert d.margin_nats == 2.0


def test_a_pair_is_selected_when_every_single_is_rejected_against_it():
    ll = table(beta=L0 + 10.0, A=L0 + 9.0, **{"beta+A": L0 + 20.0, "ceiling": L0 + 20.5})
    d = D.decide(ll)
    assert d.selected == ("beta", "A") and d.equivalence_group == ["beta+A"]
    assert d.rejected["beta"]["by"] in ("beta+A", "ceiling") and d.rejected["beta"]["Lambda"] > chi2.ppf(0.95, 1)


def test_closed_testing_uses_the_df_of_the_difference():
    """A pair against its single: df 1; the ceiling against a single: df 4. A gain of 2.0 nats (Lambda 4.0) rejects at
    df 1 (3.84) but not at df 4 (9.49)."""
    assert D.rejects(L0 + 2.0, L0, 1) and not D.rejects(L0 + 2.0, L0, 4)
    assert D.quantiles() == {k: pytest.approx(chi2.ppf(0.95, k)) for k in range(1, 6)}


def test_the_calibration_source_is_carried_and_defaults_to_not_measured():
    d = D.decide(table())
    assert d.omnibus["calibration_source"] == "not measured at this design"
    m = D.decide(table(), calibration_source="measured at C2010_M design, size 24/475")
    assert m.omnibus["calibration_source"] == "measured at C2010_M design, size 24/475"


def test_a_missing_model_is_refused_by_name():
    ll = table()
    del ll[D.from_name("kappa+A")]
    with pytest.raises(ValueError, match="kappa\\+A"):
        D.decide(ll)


def test_the_decision_serialises_to_plain_data():
    d = D.decide(table(beta=L0 + 10.0, ceiling=L0 + 10.4))
    out = d.to_dict()
    assert out["verdict"] == "change" and out["alpha"] == 0.05 and isinstance(out["rejected"], dict)
    assert set(out["quantiles"]) == {"1", "2", "3", "4", "5"}


def test_a_chronic_family_has_four_directions_twelve_models_and_a_chi2_4_omnibus():
    """A chronic comparison leaves A out (A == eta at t0 = 0; Da): 12 models, the omnibus against chi2_4."""
    four = ("eta", "beta", "epsilon", "kappa")
    fam = D.family(four)
    assert len(fam) == 12 and D.name(frozenset(four), four) == "ceiling"
    ll = {S: L0 for S in fam}
    ll[frozenset(four)] = L0 + 5.0
    ll[frozenset({"beta"})] = L0 + 4.9
    d = D.decide(ll, directions=four)
    assert d.omnibus["df"] == 4 and d.omnibus["p"] == pytest.approx(chi2.sf(10.0, 4))
    assert d.verdict == "change" and d.selected == ("beta",)
    assert set(d.quantiles) == {1, 2, 3, 4}
