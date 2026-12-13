"""Spec 006b's acceptance frame (tools/acceptance_006b.py; task T002; contracts/acceptance.md; research R12): the phase
registry and its caps, the rules file that repeats them, the dirty-tree refusal, the freeze (G3 and `stored` only), the
shared pilot/g3 cell, `capped`, and WEXAC's file rule (no `-e`; the pack step). Each planted case beside its twin."""
import os
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "tools"))

import acceptance_003 as A3  # noqa: E402
import acceptance_006b as ACC  # noqa: E402

H = 3600.0
EXTRA = ("claims", "g1-rerun", "dev")


class Clock:
    """A fake process clock: CPU seconds, advanced by hand."""

    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t



def _rules(frozen):
    return {"frozen": frozen, "caps": {**ACC.CAPS, **ACC.EXTRA_CAPS}, "rules": {}}


# --------------------------------------------------------------------------------------------- the phase registry
def test_the_phases_and_their_caps_are_the_contracts():
    assert ACC.PHASES == ("census", "ids", "shim", "g1", "pc1", "pc2", "g2a", "g2b", "stored", "pilot", "g3",
                          "unchanged")
    assert ACC.CAPS == {"census": 1.0, "ids": 1.5, "shim": 0.6, "g1": 20.0, "pc1": 2.0, "pc2": 6.0, "g2a": 10.0,
                        "g2b": 10.0, "stored": 0.4, "pilot": 82.0, "g3": 82.0, "unchanged": 1.25}
    assert ACC.EXTRA_CAPS == {"claims": 8.2, "g1-rerun": 20.0, "dev": 4.0}
    assert set(ACC.WHERE) == set(ACC.PRICE) == set(ACC.PHASES) == set(ACC.PHASE_FUNCS)
    assert {k for k, v in ACC.WHERE.items() if v == "mac"} == {"census", "ids", "shim", "stored", "unchanged"}
    assert ACC.WHERE["pc2"] == "wexac" and ACC.PRICE["pc2"].startswith("3 CPU-h, WEXAC")


def test_the_rules_file_repeats_the_caps():
    """Every cap the tool has is the rules file's, and the rules file sets no other cap. A drift fails here."""
    caps = ACC.read_rules()["caps"]
    assert {**ACC.CAPS, **ACC.EXTRA_CAPS} == caps
    assert set(caps) == set(ACC.PHASES) | set(EXTRA)


def test_the_pilot_and_g3_share_one_cap():
    assert ACC.cap_for("pilot") == ACC.cap_for("g3") == 82.0
    assert ACC.CELL_OF["pilot"] == ACC.CELL_OF["g3"]


# ---------------------------------------------------------------------------------------- the envelope (Run, XI)
def test_a_dirty_tree_is_refused_and_a_dev_run_goes_on_labelled_development(monkeypatch, tmp_path):
    monkeypatch.setattr(ACC, "read_rules", lambda: _rules(True))                       # only the dirt
    monkeypatch.setattr(A3, "tree_dirty", lambda: True)
    with pytest.raises(SystemExit) as ex:
        ACC.start("stored", dev=False)
    assert "REFUSED" in str(ex.value) and "dirty" in str(ex.value)
    monkeypatch.setattr(A3, "RESULTS", str(tmp_path))
    run = ACC.start("stored", dev=True)                                                  # the twin
    out = run.write({"status": "pass"})
    assert out["status_for_acceptance"] == "development" and out["phase"] == "stored"
    assert os.listdir(tmp_path) == ["stored_006b.json"]


def test_g3_and_stored_are_refused_non_dev_before_the_freeze_and_the_pilot_is_not(monkeypatch):
    monkeypatch.setattr(A3, "tree_dirty", lambda: False)
    monkeypatch.setattr(ACC, "read_rules", lambda: _rules(False))
    for phase in ("g3", "stored"):
        with pytest.raises(SystemExit) as ex:
            ACC.start(phase, dev=False)
        assert "REFUSED" in str(ex.value) and "frozen" in str(ex.value), phase
    for phase in ("pilot", "g1", "census"):                                              # the twins
        assert ACC.start(phase, dev=False).phase == phase
    monkeypatch.setattr(ACC, "read_rules", lambda: _rules(True))
    assert ACC.start("g3", dev=False).phase == "g3"
    monkeypatch.setattr(ACC, "read_rules", lambda: _rules(False))
    assert ACC.start("g3", dev=True).phase == "g3"                                        # dev never counts


# ------------------------------------------------------------------------------------------------ caps (FR-027)
def test_a_phase_past_its_cap_reads_capped_keeping_the_finished_cells():
    clock = Clock()
    b = ACC.Budget("stored", 0.1, clock=clock, children=False)
    ran = []

    def work(cell):
        clock.t += 0.04 * H
        ran.append(cell)
        return {"cell": cell}
    rows = ACC.run_capped(b, range(5), work)
    assert ran == [0, 1, 2] and len(rows) == 3                    # 0.12 CPU-h after the third: past 0.1
    assert b.capped and ACC.phase_status("pass", b) == "capped" and not ACC.counts_as_pass("capped")


def test_the_pilots_spend_counts_against_g3s_cell():
    b = ACC.Budget("g3", ACC.cap_for("g3"), clock=Clock(), children=False)
    b.remote_cpu_s = 40.0 * H                                     # the pilot's, G3's wave 0
    assert not b.reached()
    b.remote_cpu_s += 42.0 * H                                    # the 85's
    assert b.reached()


# ------------------------------------------------------------------------------------- WEXAC's file rule (R12)
def test_the_submit_line_logs_to_one_file_and_has_no_stderr_file():
    paths = ACC.cell_paths("abc1234", "g1")
    cmd = ACC.submit_command(paths, "abc1234", "g1", 1, 10)
    assert cmd[0] == "ssh" and ACC.WEXAC["root"] == "sraging_006b"
    line = " ".join(cmd)
    assert "-o ~/" in line and "%J_%I.out" in line
    assert " -e " not in line and ".err" not in line
    assert "-n 1" in line and "[1-10]" in line


def test_the_job_script_is_single_threaded_and_calls_gate_006b():
    s = ACC.job_script(ACC.cell_paths("abc1234", "g1"))
    assert "OMP_NUM_THREADS=1" in s and "$LSB_JOBINDEX" in s and "tools/gate_006b.py element" in s


def test_pack_runs_tarpack_with_the_lab_archive_and_zip_flags():
    cmd = ACC.pack_command("sraging_006b/abc1234", "g1 deploy", "tree")
    line = " ".join(cmd)
    assert cmd[0] == "ssh" and cmd[1] == ACC.WEXAC["host"]
    assert "tarpack.sh" in line and "-r sraging" in line and "-z" in cmd[-1].split() and "tree" in line
    logs = " ".join(ACC.pack_command("sraging_006b/abc1234/logs/g1", "g1 logs", "files sraging_006b/abc1234/logs/g1 '*.out'"))
    assert "files" in logs and "*.out" in logs and "tarpack.sh" in logs
    assert "-n logs " in logs and "-n " not in line.replace("-N", "")           # a logs archive reads logs_archive_<date>


def test_pack_goes_through_the_remote_runner(monkeypatch):
    seen = []
    monkeypatch.setattr(ACC.A5, "_remote", lambda cmd, capture=True: seen.append(cmd) or "")
    ACC.pack(["sraging_006b/abc1234"], "g1 deploy")
    assert len(seen) == 1 and seen[0][0] == "ssh" and "ConnectTimeout=20" in seen[0] and "tarpack.sh" in " ".join(seen[0])


def test_the_generic_wexac_helpers_are_006s_by_import():
    import acceptance_006 as A6
    for n in ("array_states", "bhist_elements", "array_done", "poll_array", "running_job", "lsf_cpu", "pack_waves",
              "wave_allowed", "LSF", "THREAD_ENV", "SSH_OPTS"):
        assert getattr(ACC, n) is getattr(A6, n), n


# ---------------------------------------------------------------------------------------------- the main entry
def test_every_phase_is_built_and_an_unbuilt_one_would_exit_naming_its_task():
    """T050 built the last phase (`unchanged`): every phase is its own function; the stub still names its task."""
    import types
    assert all(ACC.PHASE_FUNCS[p] is getattr(ACC, f"phase_{p}") for p in ACC.PHASES)
    with pytest.raises(SystemExit) as ex:
        ACC._todo("unchanged")(types.SimpleNamespace(dev=True))
    assert "not implemented yet" in str(ex.value) and "T050" in str(ex.value)


def test_dry_run_and_resume_are_the_wexac_phases():
    with pytest.raises(SystemExit):
        ACC.main(["census", "--dry-run"])
    with pytest.raises(SystemExit):
        ACC.main(["g1", "--resume", "1"])                      # --resume without --job-head


# ------------------------------------------------------------------------------------ census, part A (T019)
def _fake_census(plant=None, windowed_refusal=True):
    """3 rows: A equal, B whose policy nodes carry `plant` (None: equal), C windowed. The reference and the policy are
    fakes over the cohort's own `nodes`; the windowed row goes through the real policy's refusal."""
    import types
    import numpy as np
    from sraging import Cohort
    from sraging.engine.grid import GridPolicy
    nodes = (0.0, 1e-8, 2e-8, 3e-8)
    cohorts = {"A": types.SimpleNamespace(window=None), "B": types.SimpleNamespace(window=None),
               "C": Cohort.from_arrays(np.arange(1.0, 100.0), np.ones(99, int), delta=1.0, window=(10.0, 80.0))}
    ref = lambda c: {"nodes": nodes, "tau_max": 2.0, "L": 100.0, "N": 900, "dt": 0.002,
                     "early": {"dt0": 1e-8, "ratio": 1.05}}

    def pol(c):
        if c.window is not None:
            if not windowed_refusal:
                return ref(c)
            return GridPolicy("jax2-1.0.1").grid(c)                       # raises: names W and H
        out = dict(ref(c))
        if c is cohorts["B"] and plant is not None:
            out["nodes"] = tuple(x + plant if i == 2 else x for i, x in enumerate(nodes))
        return out
    rows = [["A", "J"], ["B", "J"], ["C", "H"]]
    return ACC.node_census(rows, lambda cid, view: cohorts[cid], reference_of=ref, policy_of=pol)


def test_node_census_equal_rows_pass_and_a_windowed_row_counts_as_refused():
    r = _fake_census()
    assert r["ok"] and r["compared"] == 2 and r["equal"] == 2 and not r["differences"]
    assert r["windowed_refused"] == 1 and r["refused_rows"] == [{"cid": "C", "view": "H"}]


def test_node_census_a_planted_different_node_fails_and_is_named():
    r = _fake_census(plant=1e-15)
    assert not r["ok"] and r["equal"] == 1
    assert r["differences"] == [{"cid": "B", "view": "J", "fields": ["nodes"]}]


def test_node_census_a_windowed_row_that_is_not_refused_fails():
    r = _fake_census(windowed_refusal=False)
    assert not r["ok"] and r["windowed_refused"] == 0 and r["bad_refusals"][0]["cid"] == "C"


def test_node_census_stops_at_its_cap_and_never_reads_ok_as_pass():
    class Spent:
        capped = False
        reached = staticmethod(lambda: True)
    import types
    r = ACC.node_census([["A", "J"]], lambda *a: types.SimpleNamespace(window=None), budget=Spent)
    assert r["rows_done"] == 0 and Spent.capped


def test_d214_counts_the_graded_start_against_early_schedule():
    import numpy as np
    from sraging.compat.jax2_101.fp_jax import early_schedule
    tau = tuple(float(x) for x in early_schedule(0.002, 2.0, 20, 1e-8, 1.05)[1])
    d = ACC.graded_start_difference({"nodes": tau, "tau_max": 2.0, "dt": 0.002, "early": {"dt0": 1e-8, "ratio": 1.05}})
    assert d["n_early_schedule"] == len(tau) and d["n_differ"] > 0 and d["first_diff"] is not None
    assert ACC.graded_start_difference({"nodes": None, "early": None}) is None
    blk = ACC.d214_block([d])
    assert blk["cohorts"] == 1 and blk["differing"] == 1 and blk["identical"] == 0
    same = {**d, "n_differ": 0, "same_count": True, "max_abs_diff": 0.0, "first_diff": None}
    assert ACC.d214_block([same])["identical"] == 1


def test_census_phase_is_registered_and_no_longer_a_stub():
    assert ACC.PHASE_FUNCS["census"] is ACC.phase_census


# ------------------------------------------------------------------------------------------- stored (T037)
def _fake_store(n=5):
    """n pure cohorts in 3 clusters. J: eta, beta and epsilon closed [0.5, 2] x scale around point 1 x scale, truth just
    inside the lower edge (so narrowing drops it), kappa none; every stage fired; best point 0.5 nats above J's
    theta-hat. v0.3.3: the same claims moved 0.2 dex. The null: closed 15 dex wide."""
    import json

    def rec(claims, diag=None, status="ok"):
        return {"status": status, "claim_set": {"claims": claims, "diagnostics": diag or {}}}

    def closed(p, s):
        return {"parameter": p, "shape": "closed", "lower": 0.5 * s, "upper": 2.0 * s, "point": 1.0 * s}

    specs, J, V, N = {}, {}, {}, {}
    for i in range(n):
        c, s = f"c{i}", 10.0 ** -i
        specs[c] = {"cohort_id": c, "cluster_key": f"k{i % 3}", "L_phys": 1.0, "rho_eta": 0.55 * s,
                    "rho_beta": 0.55 * s, "rho_eps": 0.55 * s, "kappa": 1.0, "group": "main", "arm": "pure", "position": i}
        base = [closed("eta", s), closed("beta", s), closed("epsilon", s)]
        diag = {"bracket_bisect": {"n_nodes": 3}, "inner_polish": {"n_improved": 1}, "self_consistency": {"n_changed": 2},
                "estimate": {"theta_hat_loglik": -10.0,
                             "best_point": {"loglik": -9.5, "theta": {"eta": s, "beta": s, "epsilon": s, "kappa": 1.0}}}}
        J[c], V[c] = rec(base, diag), rec([dict(x, lower=x["lower"] * 10 ** 0.2, upper=x["upper"] * 10 ** 0.2, point=x["point"] * 10 ** 0.2)
                                           if x["shape"] == "closed" else x for x in base])
        N[c] = rec([{"parameter": p, "shape": "closed", "lower": 1e-8, "upper": 1e7, "point": 1.0}
                    for p in ("eta", "beta", "epsilon")])
    return {"ids": list(specs), "specs": specs, "records": {"J": J, "V": V, "null": N}, "problems": []}


def test_stored_every_equal_case_passes_and_every_defect_fails():
    out = ACC.stored_summary(_fake_store(), ACC.read_rules())
    assert out["status"] == "pass", out["failures"]
    assert all(out["equal_case"][k]["passed"] for k in ("R-E", "R-S", "R-L", "R-C", "R-W", "R-K", "R-A"))
    assert out["equal_case"]["R-T"]["passed"] is None and "not demonstrable" in out["r_t"]
    gating = {k: v for k, v in out["defects"].items() if v["gating"]}
    assert set(gating) >= {"R-E", "R-C@0.8", "R-W@0.9", "R-L", "R-S/bisect", "R-S/inner_polish", "R-S/widen", "R-K", "R-A"}
    assert all(v["fails"] for v in gating.values()), {k: v["result"] for k, v in gating.items() if not v["fails"]}
    assert out["defects"]["R-W@0.9"]["result"]["params"]["eta"]["median_ratio"] == pytest.approx(0.9)
    assert out["defects"]["R-W@0.9"]["result"]["params"]["beta"]["median_ratio"] == pytest.approx(0.9)
    assert not out["defects"]["R-C@0.8"]["result"]["params"]["beta"]["passed"]          # beta's lines (Naveh 2026-11-22)
    assert not out["defects"]["R-E"]["result"]["beta"]["passed"]
    assert out["defects"]["R-L"]["result"]["n_below"] == 5


def _fake_ll(store, worst=-0.5, plant=None):
    """ll on the engine's objective: J's best point's stored loglik where theta is J's best point, that + `worst` at
    the truth (W = worst), and + `plant` at the truth of the first cohort when given."""
    def ll_of(cid, theta, *, at):
        best = store["records"]["J"][cid]["claim_set"]["diagnostics"]["estimate"]["best_point"]["loglik"]
        if at == "best":
            return best
        return best + (plant if plant is not None and cid == store["ids"][0] else worst)
    return ll_of


def test_stored_rt_is_j_against_itself_on_the_engine_objective():
    """R-T's equal case (Naveh 2026-11-22, sr-naveh T040): J's own W = ll(truth) - J's stored best loglik, ll(truth) on
    the J configuration's objective; beside it that objective at J's best point against J's stored loglik."""
    store, rules = _fake_store(), ACC.read_rules()
    rt = ACC.stored_rt(store, rules, _fake_ll(store))
    assert rt["rule"]["passed"] and rt["rule"]["worst_nats"] == pytest.approx(-0.5) and rt["rule"]["n_above"] == 0
    assert rt["numerics_check"]["n"] >= 1 and rt["numerics_check"]["max_abs_nats"] == 0.0
    out = ACC.stored_summary(store, rules, rt=rt)
    assert out["status"] == "pass" and out["equal_case"]["R-T"]["passed"] is True
    bad = ACC.stored_rt(store, rules, _fake_ll(store, plant=2.5))
    assert not bad["rule"]["passed"] and bad["rule"]["n_above"] == 1 and bad["above"] == [store["ids"][0]]
    out = ACC.stored_summary(store, rules, rt=bad)
    assert out["status"] == "fail" and any(f.startswith("R-T: fails J against itself") for f in out["failures"])


def _g2a_pairs(stale_dex=0.05):
    """G2a-shaped pairs: 4 pure synthetic (one stale, its ends moved `stale_dex`), a human life table and a censored
    cohort whose ends moved 1 dex (both outside the population)."""
    def row(c, k, dex):
        cl = {p: {"shape": "closed", "lower": 0.5, "upper": 2.0, "point": 1.0} for p in ("eta", "beta", "epsilon")}
        mv = {p: dict(v, lower=v["lower"] * 10 ** dex, upper=v["upper"] * 10 ** dex) for p, v in cl.items()}
        return {"cohort": c, "cluster_key": k, "claims": {"J": cl, "engine": mv}}
    ids = [("pure-k0.01-p00-c0-s0", "a", 0.0), ("pure-k0.01-p00-c0-s1", "a", stale_dex), ("pure-k0.01-p01-c0-s0", "b", 0.0),
           ("pure-k0.0316-p01-c0-s0", "c", 0.0), ("pure-real-Sweden_F_1910_homo-c0-s0", "h", 1.0),
           ("censor-k0.0316-p05-c0-s1", "d", 1.0)]
    return {"pairs": [{"cohort": c, "attributable": c != "pure-k0.01-p00-c0-s1", "row": row(c, k, d)}
                      for c, k, d in ids]}


def test_freeze_precondition_counts_the_pure_synthetic_pairs_stale_included():
    """The precondition's population (Naveh 2026-11-22): G2a's pure synthetic pairs, stale included, as R-E counts."""
    pre = ACC.freeze_precondition(_g2a_pairs(), ACC.read_rules())
    assert pre["population"] == "pure synthetic" and pre["n_cohorts"] == 4
    assert pre["share"] == pytest.approx(4 / 16) and pre["n_ends"] == 16       # the stale cohort's 4 ends counted
    assert pre["beta"]["n_ends"] == 8 and pre["beta"]["share"] == pytest.approx(2 / 8)
    rules = ACC.read_rules()
    rules["precondition"]["population"] = "every cohort"
    with pytest.raises(ValueError):
        ACC.freeze_precondition(_g2a_pairs(), rules)


def test_stored_a_defect_that_does_not_fail_fails_the_phase_and_is_named():
    rules = ACC.read_rules()
    rules["rules"]["R-K"]["max_changes"] = 1000                     # R-K can no longer catch the gross defect
    out = ACC.stored_summary(_fake_store(), rules)
    assert out["status"] == "fail" and len(out["failures"]) == 1 and out["failures"][0].startswith("R-K:")
    assert not out["defects"]["R-K"]["fails"]


def test_stored_a_rule_that_fails_j_against_itself_fails_the_phase():
    store = _fake_store()
    for c in store["ids"]:
        store["records"]["null"][c]["claim_set"]["claims"] = [         # a null narrower than J: R-W's null clause fails
            {"parameter": p, "shape": "closed", "lower": 0.9, "upper": 1.1, "point": 1.0} for p in ("eta", "epsilon")]
    out = ACC.stored_summary(store, ACC.read_rules())
    assert out["status"] == "fail" and any(f.startswith("R-W: fails J against itself") for f in out["failures"])


def test_stored_phase_writes_the_payload(monkeypatch):
    import types
    seen = {}
    monkeypatch.setattr(ACC, "start", lambda phase, dev: types.SimpleNamespace(phase=phase))
    monkeypatch.setattr(ACC, "finish", lambda run, payload, budget=None: seen.update(payload))
    store = _fake_store()
    monkeypatch.setattr(ACC, "load_stored", lambda: store)
    monkeypatch.setattr(ACC, "stored_ll_of", lambda data: _fake_ll(store))
    monkeypatch.setattr(ACC, "read_g2a", lambda: _g2a_pairs(stale_dex=0.0))
    ACC.phase_stored(types.SimpleNamespace(dev=True))
    assert seen["status"] == "pass" and seen["n_cohorts"] == 5 and seen["n_clusters"] == 3
    assert seen["equal_case"]["R-T"]["passed"] is True and seen["precondition"]["n_cohorts"] == 4


def test_stored_missing_or_changed_records_are_not_applicable_never_a_pass(monkeypatch):
    import types
    seen = {}
    monkeypatch.setattr(ACC, "start", lambda phase, dev: types.SimpleNamespace(phase=phase))
    monkeypatch.setattr(ACC, "finish", lambda run, payload, budget=None: seen.update(payload))
    monkeypatch.setattr(ACC, "load_stored", lambda: {**_fake_store(), "problems": ["UnsupportedOptionError: planted"]})
    with pytest.raises(SystemExit) as ex:
        ACC.phase_stored(types.SimpleNamespace(dev=True))
    assert ex.value.code == 3 and seen["status"] == "not_applicable" and seen["reasons"]


def test_stored_loader_refuses_a_tester_root_without_the_pinned_files(tmp_path):
    out = ACC.load_stored(root=str(tmp_path))
    assert out["problems"] and not out["ids"]


def test_stored_phase_is_registered_and_non_dev_refused_before_the_freeze(monkeypatch):
    assert ACC.PHASE_FUNCS["stored"] is ACC.phase_stored and "stored" in ACC.RULE_GATED
    monkeypatch.setattr(ACC, "read_rules", lambda: _rules(False))
    with pytest.raises(SystemExit) as ex:
        ACC.main(["stored"])
    assert "not frozen" in str(ex.value)


# ---------------------------------------------------------------------------------------- spec 001's 40 (T014, T015)
SMALL = os.path.join(REPO, "tests", "unit", "data", "small_cohort.csv")


def test_the_g1_panel_is_spec_001s_40_with_a_stored_v033_cpu_each():
    ids, prices = ACC.g1_ids(), ACC.v033_cpu()
    assert len(ids) == 40 == len(set(ids)) and set(ids) <= set(prices)
    assert ACC.read_rules()["panel"]["g1"] == ACC.G1_PANEL_REL
    roles = ACC.g1_roles()
    assert sum(1 for c in ids if roles[c] == "quick") == 30 and roles["pure-k2-p04-c0-s0"] == "dt_ceiling"


def test_the_shims_cohorts_are_the_two_cheapest_and_fit_the_cap():
    prices, ids = ACC.v033_cpu(), ACC.g1_ids()
    got = ACC.shim_ids()
    assert got == ["censor-k0.01-p05-c0-s0", "censor-k0.01-p05-c1-s1"]
    assert max(prices[c] for c in got) <= min(prices[c] for c in ids if c not in got)
    assert sum(prices[c] for c in got) * ACC.SHIM_FACTOR / H <= ACC.CAPS["shim"]


def test_g1_plan_orders_the_40_by_stored_cpu_in_waves_of_at_most_10_and_a_quarter_of_the_price():
    plan = ACC.g1_plan()
    flat = [c for w in plan["waves"] for c in w]
    assert sorted(flat) == sorted(ACC.g1_ids()) and len(flat) == 40
    assert [plan["prices"][c] for c in flat] == sorted(plan["prices"].values())
    assert all(len(w) <= ACC.G1_WAVE_MAX for w in plan["waves"])
    quarter = ACC.G1_PRICE_H * H / 4
    assert all(sum(plan["expected_s"][c] for c in w) <= quarter or len(w) == 1 for w in plan["waves"])
    assert sum(plan["expected_s"].values()) == pytest.approx(ACC.G1_PRICE_H * H)
    with pytest.raises(KeyError):
        ACC.g1_plan({c: 1.0 for c in ACC.g1_ids()[1:]})                     # a cohort without a price


def test_pack_waves_n_splits_on_count_and_on_cpu():
    w = ACC.pack_waves_n({"a": 1.0, "b": 1.0, "c": 1.0, "d": 5.0}, 1.0, 3.0, 2)
    assert w == [["a", "b"], ["c"], ["d"]]


def test_the_cell_lives_under_its_own_phase_dir_and_the_job_calls_the_g1_element():
    p = ACC.cell_paths("abc1234", "g1")
    assert p["root"] == "sraging_006b/abc1234/g1"
    assert all(v.startswith(p["root"] + "/") for k, v in p.items() if k != "root")
    s = ACC.job_script(p)
    assert "tools/gate_006b.py element g1 " in s and f"--data $HOME/{p['data']}" in s and f"--out $HOME/{p['out']}" in s


def test_pack_can_lift_tarpacks_age_rule():
    line = ACC.pack_command("sraging_006b/abc1234/g1", "g1 deploy", "tree", age_min=0)[-1]
    assert "-a 0 " in line and "-r sraging" in line and line.endswith("tree sraging_006b/abc1234/g1")
    assert "-a " not in ACC.pack_command("x", "n", "tree")[-1]


def test_the_shim_and_g1_phases_are_registered():
    assert ACC.PHASE_FUNCS["shim"] is ACC.phase_shim and ACC.PHASE_FUNCS["g1"] is ACC.phase_g1


# ------------------------------------------------------------------------------------------------- the shim (T014)
def _small():
    from sraging import Cohort
    return Cohort.from_csv(SMALL, delta=1.0, name="small")


def test_the_shim_takes_the_frozen_objectives_call_exactly():
    """V's `_Objective` passes (t, e, L) by position and the rest by keyword: exactly the shim's parameters."""
    import inspect
    import numpy as np
    import shim_006b as S
    from sraging.compat.v033 import estimator as V
    seen = {}

    class Rec:
        def make_loglik(self, *a, **k):
            seen.update(a=a, k=k)
            return None, None
    c = _small()
    t, e = np.asarray(c.ages, float), np.asarray(c.events, int)
    L, kw, _ = V.solver_grid(t, e, 1.0)
    V._Objective(Rec(), t, e, L, kw, V.box_for(300.0))
    params = list(inspect.signature(S.EngineFJ.make_loglik).parameters)[1:]
    assert params == ["t", "e", "L", "N", "dt", "tau_max", "Gtol", "sampling_dt"]
    assert len(seen["a"]) == 3 and list(seen["k"]) == params[3:]
    assert seen["a"][0] is t and seen["a"][1] is e


@pytest.mark.engine
def test_the_shim_gives_the_frozen_objective_fp_jaxs_bytes():
    """Fit-free: V's `_Objective` on the shim and on `fp_jax`, compiled as V's `fit` compiles them, then the same value
    and gradient requests: the same bytes, request for request; the shim's grid is V's."""
    import numpy as np
    import shim_006b as S
    from sraging.compat.v033 import estimator as V
    from sraging.compat.v033 import fp_jax
    c = _small()
    t, e = np.asarray(c.ages, float), np.asarray(c.events, int)
    L, kw, _ = V.solver_grid(t, e, 1.0)
    fj = S.EngineFJ()
    a, b = (V._Objective(f, t, e, L, kw, V.box_for(300.0)) for f in (fj, fp_jax))
    for o in (a, b):
        o.f(np.zeros(4)).block_until_ready()
        o.vg(np.zeros(4))[0].block_until_ready()
    zs = [np.log([1.23e-3, 2.1e-2, 3.6e-3, 1.2e-3]), np.log([1.23e-3, 2.1e-2, 1.4e-2, 1.2e-3]),
          np.log([5e-4, 0.3, 2e-3, 10.0])]
    for z in zs:
        assert float(a.nll(z)).hex() == float(b.nll(z)).hex()
        (va, ga), (vb, gb) = a.nll_grad(z), b.nll_grad(z)
        assert float(va).hex() == float(vb).hex() and np.asarray(ga).tobytes() == np.asarray(gb).tobytes()
    assert fj.grids == [{"L": float(L).hex(), "N": 900, "dt": kw["dt"].hex(), "tau_max": kw["tau_max"].hex(),
                         "Gtol": kw["Gtol"].hex(), "sampling_dt": (1.0).hex()}]


def test_the_shim_refuses_a_grid_the_engine_does_not_build():
    import math
    import numpy as np
    import shim_006b as S
    from sraging.compat.v033 import estimator as V
    c = _small()
    t, e = np.asarray(c.ages, float), np.asarray(c.events, int)
    L, kw, _ = V.solver_grid(t, e, 1.0)
    with pytest.raises(S.ShimGridError, match="'L'"):
        S.EngineFJ().make_loglik(t, e, math.nextafter(L, math.inf), N=kw["N"], dt=kw["dt"], tau_max=kw["tau_max"],
                                 Gtol=kw["Gtol"], sampling_dt=1.0)
    with pytest.raises(S.ShimGridError, match="'N'"):
        S.EngineFJ().make_loglik(t, e, L, N=901, dt=kw["dt"], tau_max=kw["tau_max"], Gtol=kw["Gtol"], sampling_dt=1.0)


def _res(**over):
    import gate_006b as G
    d = {"verdicts": {"eta": "identified", "beta": "flat", "epsilon": "identified", "kappa": "one-sided:<"},
         "grid": {p: {"recentred": False, "n_nodes": 9, "down": "dev_stop", "up": "dev_stop"} for p in G.SR},
         **{k: i for i, k in enumerate(G.G1_COUNTERS)}}
    out = {"theta": [1e-3, 0.1, 2e-3, 3.0], "loglik": -100.25, "dt_ceiling": None,
           "ci": {f"{p}@0.95": (1e-4, 1e-2) for p in G.SR}, "diagnostics": d}
    out.update(over)
    return out


def test_the_walker_level_comparison_names_a_planted_difference():
    import copy
    import math
    import shim_006b as S
    a = _res()
    assert S.res_compare(a, copy.deepcopy(a))["equal"]
    b = _res(ci={**a["ci"], "epsilon@0.95": (1e-4, math.nextafter(1e-2, 1.0))})
    assert S.res_compare(a, b)["first_difference"] == "ci/epsilon@0.95/1"
    b = _res(theta=[1e-3, 0.1, 2e-3, math.nextafter(3.0, 4.0)])
    assert S.res_compare(a, b)["first_difference"] == "theta/kappa"
    b = copy.deepcopy(a)
    b["diagnostics"]["n_restart"] += 1
    assert S.res_compare(a, b)["first_difference"] == "counters/n_restart"


def _shim_row(cid, agree=True, d14=True, complete=True, polish_fails=False):
    eq, ne = {"equal": True, "first_difference": None}, {"equal": False, "first_difference": "claims/eta/lower"}
    return {"cohort_id": cid, "complete": complete, "stopped_before": None if complete else "swap_polish",
            "all_three_agree": agree, "res": {"shim_vs_v033": eq if agree else ne, "engine_vs_v033": eq},
            "g1": {"engine_vs_v033": eq}, "fits": {},
            "d14": {"profile_ci": {"fails": d14, "g1": ne if d14 else eq},
                    "polish": {"fails": polish_fails, "g1": ne if polish_fails else eq,
                               "window": {"visible": False, "nearest_distance": 0.05, "n_comparisons": 57},
                               "consistent": not polish_fails}}}


def test_the_shim_verdict_needs_agreement_and_the_swap_failing_on_both():
    import shim_006b as S
    ok = S.shim_verdict([_shim_row("a"), _shim_row("b")], 2)
    assert ok["status"] == "pass" and ok["all_three_agree"] and ok["d14_fails_on_every_cohort"]
    assert ok["d14_polish_literal"]["a"] == {"fails": False, "first_difference": None, "visible": False,
                                             "nearest_distance": 0.05, "n_comparisons": 57, "consistent": True}
    bad = S.shim_verdict([_shim_row("a"), _shim_row("b", agree=False)], 2)
    assert bad["status"] == "fail" and bad["failures"][0].startswith("b: the walkers differ")
    bad = S.shim_verdict([_shim_row("a", d14=False), _shim_row("b")], 2)
    assert bad["status"] == "fail" and "G1-equal" in bad["failures"][0]
    bad = S.shim_verdict([_shim_row("a"), _shim_row("b", complete=False)], 2)
    assert bad["status"] == "fail" and "stopped before swap_polish" in bad["failures"][0]
    assert S.shim_verdict([_shim_row("a"), _shim_row("b", polish_fails=True)], 2)["status"] == "pass"   # recorded


def _patch_shim_phase(monkeypatch, seen, budget=None):
    import types
    import gate_006b as G
    import shim_006b as S
    monkeypatch.setattr(ACC, "start", lambda phase, dev: types.SimpleNamespace(phase=phase))
    monkeypatch.setattr(ACC, "finish", lambda run, payload, budget=None: seen.update(
        payload, capped=getattr(budget, "capped", None)))
    monkeypatch.setattr(ACC, "library_v1", lambda: "/no/library")
    monkeypatch.setattr(ACC, "g1_entries", lambda ids, root=None: {c: {"role": "x"} for c in ids})
    monkeypatch.setattr(G, "g1_cohort", lambda cid, entry, root: types.SimpleNamespace(name=cid))
    monkeypatch.setattr(S, "run_cohort", lambda cohort, budget=None: _shim_row(cohort.name))
    if budget is not None:
        monkeypatch.setattr(ACC, "Budget", lambda phase, cap: budget)


def test_the_shim_phase_writes_both_cohorts_rows():
    import types
    seen = {}
    with pytest.MonkeyPatch.context() as mp:
        _patch_shim_phase(mp, seen)
        ACC.phase_shim(types.SimpleNamespace(dev=True))
    assert seen["status"] == "pass" and seen["cohorts"] == ACC.shim_ids() and len(seen["rows"]) == 2
    assert seen["planted"] == "profile_ci" and seen["rows"][0]["v033_cpu_s_stored"] > 0


def test_the_shim_phase_stops_at_its_cap():
    import types

    class Spent:
        capped = False

        @staticmethod
        def reached():
            return True
    seen = {}
    with pytest.MonkeyPatch.context() as mp:
        _patch_shim_phase(mp, seen, budget=Spent())
        with pytest.raises(SystemExit):
            ACC.phase_shim(types.SimpleNamespace(dev=True))
    assert seen["capped"] is True and seen["rows"] == [] and seen["status"] == "fail"


# ---------------------------------------------------------------------------------------------------- g1 (T015)
def test_g1_dry_run_prints_each_waves_bsub_with_one_log_and_no_stderr_file(capsys):
    with pytest.raises(SystemExit) as ex:
        ACC.main(["g1", "--dry-run"])
    assert ex.value.code == 0
    lines = [ln for ln in capsys.readouterr().out.splitlines() if "bsub" in ln]
    assert len(lines) == len(ACC.g1_plan()["waves"]) >= 4
    for ln in lines:
        assert "-o ~/sraging_006b/" in ln and "/g1/logs/%J_%I.out" in ln and "-n 1" in ln
        assert " -e " not in ln and ".err" not in ln



def test_g1_rerun_is_its_own_cell_at_its_own_cap_and_counts_in_the_spec_spend(capsys, monkeypatch, tmp_path):
    """T049 (FR-018; Naveh 2026-11-22): G1's conditional re-run at the close is `g1 --rerun`: the cell `g1-rerun`
    (its deploy tree, logs, ledger, rows and record g1_rerun_006b.json), cap 20 on WEXAC (Naveh 2026-11-25: both sides,
    as G1 ran), never G1's own cell or
    record; its spend counts in the spec's WEXAC total. --rerun is g1's only."""
    import json
    with pytest.raises(SystemExit) as ex:
        ACC.main(["g1", "--rerun", "--dry-run"])
    assert ex.value.code == 0
    out = capsys.readouterr().out
    lines = [ln for ln in out.splitlines() if "bsub" in ln]
    assert lines and all("/g1-rerun/logs/%J_%I.out" in ln and "g006b_g1-rerun_" in ln for ln in lines)
    assert "cap 20.0" in out and "/g1/logs/" not in out
    assert ACC.cap_for("g1-rerun") == 20.0 and ACC.where_of("g1-rerun") == "wexac" and ACC.where_of("g1") == "wexac"
    assert ACC.price_of("g1-rerun").startswith("16 CPU-h, WEXAC")
    monkeypatch.setattr(ACC, "RESULTS_GATE", str(tmp_path))
    json.dump({"phase": "g1-rerun", "waves": [{"job_id": "9", "element_cpu_s": 3.0 * H}]},
              open(ACC.ledger_path("g1-rerun"), "w"))
    assert ACC.spec_spent_wexac_h() == pytest.approx(3.0)
    with pytest.raises(SystemExit):
        ACC.main(["g3", "--rerun", "--dry-run"])


def _side(ll=-100.25):
    import gate_006b as G
    return {"view": G.VIEW, "status": "ok", "theta_hat": {p: (1e-3).hex() for p in G.SR}, "loglik": ll.hex(),
            "claims": {}, "grid": {}, "counters": {k: 1 for k in G.G1_COUNTERS}}


def _g1_rows(ids, **edit):
    rows = {c: {"cohort_id": c, "status": "ok", "equal": True, "v033": _side(), "engine": _side(),
                "sraging_from_deploy": True, "cpu_s": {"v033": 10.0, "engine": 11.0},
                "fit_cpu_s": {"v033": 25.0, "engine": 26.0}, "element_cpu_s": 30.0, "host": "node1",
                "cpu_model": "AMD EPYC", "trace": None} for c in ids}
    for c, upd in edit.items():
        rows[c] = {**rows[c], **upd}
    return rows


def test_g1_verdict_forty_equal_rows_pass():
    ids = [f"c{i}" for i in range(40)]
    out = ACC.g1_verdict(_g1_rows(ids), ids, {c: 10.0 for c in ids})
    assert out["status"] == "pass" and out["n_equal"] == 40 and not out["unequal"] and not out["missing"]
    assert out["r_host"]["median"] == pytest.approx(2.5) and out["hosts"] == ["node1"]


def test_g1_verdict_one_unequal_row_fails_naming_the_cohort_its_field_and_its_first_diverging_request():
    import math
    ids = [f"c{i}" for i in range(40)]
    rows = _g1_rows(ids, c7={"equal": False, "engine": _side(math.nextafter(-100.25, 0.0)),
                             "trace": {"first_diverging_request": 1234, "request": {"v033": None, "engine": None}}})
    out = ACC.g1_verdict(rows, ids)
    assert out["status"] == "fail" and not ACC.counts_as_pass(out["status"]) and out["n_equal"] == 39
    assert out["unequal"] == [{"cohort_id": "c7", "first_difference": "loglik", "row_equal": False,
                               "first_diverging_request": 1234, "request": {"v033": None, "engine": None}}]


def test_g1_verdict_a_missing_row_is_never_a_pass_and_an_error_fails():
    ids = [f"c{i}" for i in range(40)]
    rows = _g1_rows(ids)
    del rows["c39"]
    out = ACC.g1_verdict(rows, ids)
    assert out["status"] == "incomplete" and out["missing"] == ["c39"] and not ACC.counts_as_pass(out["status"])
    rows = _g1_rows(ids, c3={"status": "error", "error": "ValueError: digest"})
    out = ACC.g1_verdict(rows, ids)
    assert out["status"] == "fail" and out["errors"] == [{"cohort_id": "c3", "error": "ValueError: digest"}]


def test_g1_verdict_recomputes_equality_from_the_stored_sides_and_needs_the_deploys_src():
    ids = [f"c{i}" for i in range(40)]
    out = ACC.g1_verdict(_g1_rows(ids, c1={"engine": _side(-1.0)}), ids)        # the row says equal; its sides do not
    assert out["status"] == "fail" and out["unequal"][0]["cohort_id"] == "c1" and out["unequal"][0]["row_equal"] is True
    out = ACC.g1_verdict(_g1_rows(ids, c2={"sraging_from_deploy": False, "sraging_file": "/x"}), ids)
    assert out["status"] == "fail" and out["not_from_deploy"] == [{"cohort_id": "c2", "sraging_file": "/x"}]


def _fake_wexac(monkeypatch, tmp_path, plan, head, lsf_s=50.0):
    """WEXAC replaced: a bsub writes its wave's rows (as the elements, then the fetch, would); every other ssh/rsync is
    recorded and answers nothing."""
    import json
    import re
    calls, local = [], tmp_path / "rows"
    local.mkdir()
    monkeypatch.setattr(ACC, "RESULTS_GATE", str(tmp_path / "gate"))

    def remote(cmd, capture=True):
        line = " ".join(cmd)
        calls.append(("bsub" if "bsub" in line else "fetch" if cmd[0] == "rsync" and ":" in cmd[-2] else "other",
                      line))
        if "bsub" in line:
            k = int(re.search(r"wave_(\d+)\.txt", line).group(1))
            for c in plan["waves"][k - 1]:
                json.dump({"cohort_id": c, "head": head, "status": "ok", "element_cpu_s": 40.0,
                           "lsf_jobid": str(1000 + k)}, open(local / f"{c}.json", "w"))
            return f"Job <{1000 + k}> is submitted to queue <long>."
        return ""
    monkeypatch.setattr(ACC, "_remote", remote)
    monkeypatch.setattr(ACC, "running_job", lambda name: None)
    monkeypatch.setattr(ACC, "poll_array", lambda jid, n: {"DONE": n})
    monkeypatch.setattr(ACC, "lsf_cpu", lambda jid: {1: lsf_s})
    monkeypatch.setattr(ACC, "pack", lambda paths, note, mode="tree", age_min=None, name=None: calls.append(
        ("pack", (tuple(paths), mode, age_min)) if name is None else ("pack", (tuple(paths), mode, age_min), name)))
    return calls, str(local)


def test_g1_waves_log_to_one_file_count_their_spend_and_pack_logs_and_tree_after_the_last_fetch(monkeypatch, tmp_path):
    import json
    head = "a" * 40
    plan = {"ids": ["c1", "c2", "c3"], "waves": [["c1", "c2"], ["c3"]], "expected_s": {"c1": 60.0, "c2": 60.0,
                                                                                          "c3": 60.0}}
    calls, local = _fake_wexac(monkeypatch, tmp_path, plan, head)
    paths = ACC.cell_paths(head[:7], "g1")
    b = ACC.Budget("g1", 20.0, clock=Clock(), children=False)
    out = ACC.run_waves("g1", plan, head, paths, local, b, {"budget": {"wexac_cpu_h": 125.0}}, rundir=str(tmp_path))
    subs = [c[1] for c in calls if c[0] == "bsub"]
    assert len(subs) == 2 and all("-o ~/" in s and " -e " not in s for s in subs)
    assert not out["stopped"] and out["packed"] == {"logs": f"{paths['logs']} '*.out'", "tree": paths["root"]}
    kinds = [c[0] for c in calls]
    last_fetch = max(i for i, k in enumerate(kinds) if k == "fetch")
    assert kinds[last_fetch + 1:] == ["pack", "pack"]
    assert last_fetch > max(i for i, k in enumerate(kinds) if k == "bsub")
    assert calls[-2][1] == ((f"{paths['logs']} '*.out'",), "files", 0)
    assert calls[-1][1] == ((paths["root"],), "tree", 0)
    led = json.load(open(ACC.ledger_path("g1")))["waves"]
    assert [w["job_id"] for w in led] == ["1001", "1002"] and led[0]["element_cpu_s"] == 80.0   # max(2 x 40, LSF 50)
    assert b.remote_cpu_s == pytest.approx(80.0 + 50.0)


def test_g1_stops_between_waves_at_its_cap_and_keeps_its_tree(monkeypatch, tmp_path):
    head = "b" * 40
    plan = {"ids": ["c1", "c2"], "waves": [["c1"], ["c2"]], "expected_s": {"c1": 60.0, "c2": 60.0}}
    calls, local = _fake_wexac(monkeypatch, tmp_path, plan, head, lsf_s=19.99 * H)
    b = ACC.Budget("g1", 20.0, clock=Clock(), children=False)
    out = ACC.run_waves("g1", plan, head, ACC.cell_paths(head[:7], "g1"), local, b, {"budget": {}},
                        rundir=str(tmp_path))
    assert out["stopped"] and b.capped and out["packed"] is None
    assert [c[0] for c in calls].count("bsub") == 1 and "pack" not in [c[0] for c in calls]


def test_g1_resume_never_submits_and_does_not_pack(monkeypatch, tmp_path):
    head = "c" * 40
    plan = {"ids": ["c1"], "waves": [["c1"]], "expected_s": {"c1": 60.0}}
    calls, local = _fake_wexac(monkeypatch, tmp_path, plan, head)
    b = ACC.Budget("g1", 20.0, clock=Clock(), children=False)
    out = ACC.run_waves("g1", plan, head, ACC.cell_paths(head[:7], "g1"), local, b, {}, rundir=str(tmp_path),
                        resume=True)
    assert out["unsubmitted"] == ["c1"] and out["packed"] is None and "bsub" not in [c[0] for c in calls]


def test_the_node_is_checked_against_the_oracles_freeze_and_python():
    import json
    import oracle_v033 as O
    want = O._freeze()
    py = json.load(open(O.MANIFEST))["python"].split()[0]
    freeze = "\n".join(f"{p}=={want[p]}" for p in O.FREEZE_CRITICAL)
    assert ACC.oracle_pin_problems(freeze, py) == []
    bad = freeze.replace(f"jax=={want['jax']}", "jax==0.0.1")
    assert ACC.oracle_pin_problems(bad, py) == [f"jax: 0.0.1 on WEXAC, {ACC.ORACLE_FREEZE_REL} {want['jax']}"]
    assert ACC.oracle_pin_problems(freeze, "3.14.5")[0].startswith("python: 3.14.5")


# ------------------------------------------------------------------------------------------ the G1 element (T015)
def _fit_result(ll=-100.25):
    import gate_006b as G
    from sraging.params import SRParams
    from sraging.result import FitResult
    return FitResult(status="ok", cohort={}, theta_hat=SRParams(eta=1e-3, beta=0.1, epsilon=2e-3, kappa=3.0),
                     theta_labels={}, claims=(), loglik=ll, warnings=(), checks=(),
                     diagnostics={"grid": {}, **{k: 1 for k in G.G1_COUNTERS}}, timing={"cpu_s": 1.0}, provenance={})


def test_g1_cohort_refuses_arrays_whose_digest_is_not_the_manifests(tmp_path):
    import numpy as np
    import gate_006b as G
    ages, ev = np.array([1.0, 2.0, 3.0]), np.array([1, 0, 1])
    (tmp_path / "cohorts").mkdir()
    np.savez(tmp_path / "cohorts" / "x.npz", ages=ages, events=ev)
    d = G.v1_cohort_digest()(ages, ev)
    c = G.g1_cohort("x", {"digest": d, "delta": 1.0, "window": None}, str(tmp_path))
    assert c.n == 3 and c.delta == 1.0 and c.name == "x"
    with pytest.raises(ValueError, match="digest"):
        G.g1_cohort("x", {"digest": "0" * 64, "delta": 1.0, "window": None}, str(tmp_path))
    with pytest.raises(ValueError, match="window"):
        G.g1_cohort("x", {"digest": d, "delta": 1.0, "window": [1.0, 2.0]}, str(tmp_path))


def test_the_v1_digest_is_the_manifests_on_a_real_cohort():
    """The shim's first cohort from the tester's library v1 (read-only), as the deploy ships it."""
    import gate_006b as G
    root = ACC.library_v1()
    cid = ACC.shim_ids()[0]
    if not os.path.exists(os.path.join(root, "cohorts", f"{cid}.npz")):
        pytest.skip("the tester's library v1 is not on this machine")
    c = G.g1_cohort(cid, ACC.g1_entries([cid], root)[cid], root)
    assert c.n == 1000 and c.delta == 1.0


def test_g1_element_writes_one_row_and_traces_a_mismatch(monkeypatch, tmp_path):
    import json
    import types
    import gate_006b as G
    from sraging.calibrators import profile_engine, profile_v033
    panel = {"head": "h" * 40, "cohorts": {"a": {"role": "quick", "n": 3}, "b": {"role": "quick", "n": 3}}}
    (tmp_path / "panel.json").write_text(json.dumps(panel))
    (tmp_path / "wave.txt").write_text("a\nb\n")
    traced = []
    monkeypatch.setattr(G, "g1_cohort", lambda cid, entry, data: types.SimpleNamespace(name=cid))
    monkeypatch.setattr(profile_v033, "fit", lambda c: _fit_result())
    monkeypatch.setattr(profile_engine, "fit_v033", lambda c: _fit_result(-100.25 if c.name == "a" else -100.0))
    monkeypatch.setattr(G, "traced_divergence", lambda c: traced.append(c.name) or {"first_diverging_request": 7})
    out = tmp_path / "out"
    args = ["g1", "--panel", str(tmp_path / "panel.json"), "--wave", str(tmp_path / "wave.txt"), "--data",
            str(tmp_path), "--out", str(out)]
    G.element_main(args + ["--index", "1"])
    G.element_main(args + ["--index", "2"])
    a, b = (json.load(open(out / f"{c}.json")) for c in ("a", "b"))
    assert a["status"] == "ok" and a["equal"] and a["first_difference"] is None and a["trace"] is None
    assert a["v033"] == a["engine"] == json.loads(json.dumps(G.g1_side(_fit_result())))
    assert set(a["cpu_s"]) == {"v033", "engine"} and a["head"] == panel["head"] and a["cpu_model"] is not None
    assert a["sraging_from_deploy"] is True and a["identity_view_equal"]
    assert not b["equal"] and b["first_difference"] == "loglik" and b["trace"] == {"first_diverging_request": 7}
    assert traced == ["b"]
    os.utime(out / "a.json", (0, 0))
    G.element_main(args + ["--index", "1"])                                      # written already: skipped
    assert os.stat(out / "a.json").st_mtime == 0
    assert sorted(os.listdir(out)) == ["a.json", "b.json"]                       # one file per element, no temp left


def test_g1_element_a_crash_is_a_row(monkeypatch, tmp_path):
    import gate_006b as G

    def boom(cid, entry, data):
        raise ValueError("planted")
    monkeypatch.setattr(G, "g1_cohort", boom)
    row = G.g1_row("a", {"role": "quick"}, head="h", data_dir=str(tmp_path))
    assert row["status"] == "error" and "planted" in row["error"] and row["element_cpu_s"] > 0


def test_g1_a_last_wave_past_the_cap_reads_capped_and_its_fetched_batch_is_packed(monkeypatch, tmp_path):
    head = "d" * 40
    plan = {"ids": ["c1"], "waves": [["c1"]], "expected_s": {"c1": 60.0}}
    calls, local = _fake_wexac(monkeypatch, tmp_path, plan, head, lsf_s=20.5 * H)
    b = ACC.Budget("g1", 20.0, clock=Clock(), children=False)
    out = ACC.run_waves("g1", plan, head, ACC.cell_paths(head[:7], "g1"), local, b, {}, rundir=str(tmp_path))
    assert b.capped and ACC.phase_status("pass", b) == "capped"
    assert not out["stopped"] and out["packed"] is not None and [c[0] for c in calls][-2:] == ["pack", "pack"]


# ================================================================ spec 006b T024, T030, T032, T033, T034 (fakes only)
SR = ("eta", "beta", "epsilon", "kappa")
ARGS = dict(dev=False, dry_run=False, resume=None, job_head=None)


def _args(**over):
    import types
    return types.SimpleNamespace(**{**ARGS, **over})


def _capture_finish(monkeypatch, seen):
    import types
    monkeypatch.setattr(ACC, "start", lambda phase, dev: types.SimpleNamespace(phase=phase))
    monkeypatch.setattr(ACC, "finish", lambda run, payload, budget=None: seen.update(
        payload, _capped=getattr(budget, "capped", None)))


def _bsub_lines(capsys):
    return [ln for ln in capsys.readouterr().out.splitlines() if "bsub" in ln]


def test_the_new_phases_are_registered_and_their_jobs_call_their_element_mode():
    for p in ("pc1", "pc2", "g2a", "g2b"):
        assert ACC.PHASE_FUNCS[p] is getattr(ACC, f"phase_{p}"), p
    for mode in ("pc1", "g2a", "g2b"):
        s = ACC.job_script(ACC.cell_paths("abc1234", mode), mode)
        assert f"tools/gate_006b.py element {mode} " in s and "OMP_NUM_THREADS=1" in s


# ------------------------------------------------------------------------------------------------ PC1 (T024)
def _pc1_row(cid, fired=True, status="ok"):
    return {"cohort_id": cid, "status": status, "head": "e" * 40, "error": None if status == "ok" else "ValueError: x",
            "refit": {"enabled": True, "fired": fired, "n_rounds": int(fired), "n_refit": int(fired),
                      "stop": "converged" if fired else "no_signature", "gain_nats": 4.75 if fired else 0.0},
            "theta_before": {"eta": 2e-3}, "theta_after": {"eta": 1e-3}, "fit_cpu_s": 100.0, "element_cpu_s": 120.0}


def test_pc1_is_the_rules_cohort_and_passes_iff_the_refit_fired():
    P, B = ACC.pc1_ids(ACC.read_rules())
    assert (P, B) == ("pure-real-Denmark_M_1900_hetro-c2-s0", "pure-real-Denmark_F_1890_hetro-c2-s0")
    out = ACC.pc1_verdict({P: _pc1_row(P)}, P, B)
    assert out["status"] == "pass" and out["cohort_used"] == P and out["fired"] and out["gain_nats"] == 4.75
    assert out["n_rounds"] == 1 and out["stop"] == "converged" and out["theta_before"] == {"eta": 2e-3}
    out = ACC.pc1_verdict({P: _pc1_row(P, fired=False), B: _pc1_row(B)}, P, B)      # the backup never rescues
    assert out["status"] == "fail" and out["cohort_used"] == P and not out["fired"]


def test_pc1_the_backup_counts_only_when_the_primary_errors():
    P, B = "p", "b"
    out = ACC.pc1_verdict({P: _pc1_row(P, status="error"), B: _pc1_row(B)}, P, B)
    assert out["status"] == "pass" and out["cohort_used"] == B and out["primary_error"] == "ValueError: x"
    assert ACC.pc1_verdict({P: _pc1_row(P, status="error")}, P, B)["status"] == "incomplete"
    both = ACC.pc1_verdict({P: _pc1_row(P, status="error"), B: _pc1_row(B, status="error")}, P, B)
    assert both["status"] == "fail" and not ACC.counts_as_pass(both["status"])
    assert ACC.pc1_verdict({}, P, B)["status"] == "incomplete"


def _fake_waves(monkeypatch, local, outcome):
    """run_waves replaced: each wave's cohorts get the row `outcome[cohort]` builds (unless written already); every
    call and the final fetch-and-pack are recorded."""
    import json
    calls = []

    def run_waves(phase, plan, head, paths, local_, budget, rules, *, rundir, resume=False, pack=True):
        calls.append(("waves", [list(w) for w in plan["waves"]], pack))
        for w in plan["waves"]:
            for c in w:
                p = os.path.join(local_, f"{c}.json")
                if not os.path.exists(p):
                    json.dump({**outcome[c], "head": head}, open(p, "w"))
        return {"waves": [{"wave": len(calls)}], "stopped": False, "unsubmitted": [], "packed": None}
    monkeypatch.setattr(ACC, "run_waves", run_waves)
    monkeypatch.setattr(ACC, "fetch_then_pack", lambda paths, local_, note: calls.append(("pack",)) or {"tree": "t"})
    return calls


def test_pc1_runs_the_backup_only_after_the_primary_errors_and_packs_once_after_both(monkeypatch, tmp_path):
    head, P, B = "e" * 40, "p", "b"
    plan = ACC.pc1_plan(P, B)
    assert plan["waves"] == [[P]] and set(plan["expected_s"]) == {P, B}
    b = ACC.Budget("pc1", 2.0, clock=Clock(), children=False)
    calls = _fake_waves(monkeypatch, str(tmp_path), {P: _pc1_row(P, status="error"), B: _pc1_row(B)})
    out = ACC.pc1_cell(P, B, plan, head, ACC.cell_paths("eeeeeee", "pc1"), str(tmp_path), b, {}, rundir=str(tmp_path))
    assert calls == [("waves", [[P]], False), ("waves", [[P], [B]], False), ("pack",)]
    assert out["backup_ran"] and out["packed"] == {"tree": "t"}
    twin = tmp_path / "twin"
    twin.mkdir()
    calls = _fake_waves(monkeypatch, str(twin), {P: _pc1_row(P), B: _pc1_row(B)})
    out = ACC.pc1_cell(P, B, plan, head, ACC.cell_paths("eeeeeee", "pc1"), str(twin), b, {}, rundir=str(twin))
    assert calls == [("waves", [[P]], False), ("pack",)] and not out["backup_ran"]
    assert sorted(os.listdir(twin)) == ["p.json"]


def test_pc1_dry_run_prints_the_primarys_bsub_with_one_log_and_no_stderr_file(capsys):
    with pytest.raises(SystemExit) as ex:
        ACC.main(["pc1", "--dry-run"])
    assert ex.value.code == 0
    out = capsys.readouterr().out
    lines = [ln for ln in out.splitlines() if "bsub" in ln]
    assert len(lines) == 1 and "[1-1]" in lines[0] and "/pc1/logs/%J_%I.out" in lines[0] and "-o ~/" in lines[0]
    assert " -e " not in lines[0] and ".err" not in lines[0]
    assert "pure-real-Denmark_F_1890_hetro-c2-s0" in out                         # the backup is named


def test_waves_can_leave_the_batch_unpacked_for_a_later_wave(monkeypatch, tmp_path):
    head = "f" * 40
    plan = {"ids": ["c1"], "waves": [["c1"]], "expected_s": {"c1": 60.0}}
    calls, local = _fake_wexac(monkeypatch, tmp_path, plan, head)
    b = ACC.Budget("pc1", 2.0, clock=Clock(), children=False)
    out = ACC.run_waves("pc1", plan, head, ACC.cell_paths(head[:7], "pc1"), local, b, {}, rundir=str(tmp_path),
                        pack=False)
    assert out["packed"] is None and "pack" not in [c[0] for c in calls] and [c[0] for c in calls].count("bsub") == 1


# ------------------------------------------------------------------------------------------------ PC2 (T030)
def _pc2_row(label="flag", age=0.0, status="ok", fit_status="ok"):
    return {"cohort_id": ACC.PC2_ID, "status": status, "error": None if status == "ok" else "ValueError: x",
            "fit_status": fit_status, "label": label, "reason": None, "dropped_age": age, "R": 12.5, "delta_total": 3.0,
            "delta_nats": 3.0, "fit_cpu_s": 900.0, "element_cpu_s": 950.0, "host": "n1", "cpu_model": "x"}


def test_pc2_passes_only_when_the_age0_death_is_flagged():
    out = ACC.pc2_verdict(_pc2_row())
    assert out["status"] == "pass" and out["flagged_age0"] is True and out["why"] is None and out["R"] == 12.5
    for row, named in ((_pc2_row(age=30.0), "30.0"), (_pc2_row(label="no_flag"), "no_flag"),
                       (_pc2_row(label="not_run"), "not_run"), (_pc2_row(fit_status="error:ValueError"), "error:Val"),
                       (_pc2_row(status="error"), "errored")):
        out = ACC.pc2_verdict(row)
        assert out["status"] == "fail" and not out["flagged_age0"] and named in out["why"], row
    assert ACC.pc2_verdict(None)["status"] == "incomplete"


def test_pc2_is_a_wexac_cell_shipping_the_itp_csv_with_the_deploy():
    assert ACC.pc2_plan()["waves"] == [[ACC.PC2_ID]] and ACC.pc2_plan()["expected_s"][ACC.PC2_ID] == 3 * 3600.0
    arrays = ACC.pc2_arrays()
    assert list(arrays) == ["itp_plus_age0.csv"] and arrays["itp_plus_age0.csv"].endswith(ACC.A6.ITP_AGE0)
    assert os.path.exists(arrays["itp_plus_age0.csv"])
    assert "tools/gate_006b.py element pc2 " in ACC.job_script(ACC.cell_paths("abc1234", "pc2"), "pc2")


def test_pc2_dry_run_prints_one_bsub_with_one_log_and_no_stderr_file(capsys):
    with pytest.raises(SystemExit) as ex:
        ACC.main(["pc2", "--dry-run"])
    assert ex.value.code == 0
    lines = _bsub_lines_of(capsys.readouterr().out)
    assert len(lines) == 1 and "[1-1]" in lines[0] and "/pc2/logs/%J_%I.out" in lines[0] and "-o ~/" in lines[0]
    assert " -e " not in lines[0] and ".err" not in lines[0]
    print(lines[0])


def _bsub_lines_of(out):
    return [ln for ln in out.splitlines() if "bsub" in ln]


def test_phase_pc2_deploys_the_csv_submits_one_element_and_packs_logs_then_tree(monkeypatch, tmp_path):
    head = "a" * 40
    seen, deployed = {}, {}
    _capture_finish(monkeypatch, seen)
    calls, local = _fake_wexac(monkeypatch, tmp_path, {"waves": [[ACC.PC2_ID]]}, head)
    monkeypatch.setattr(ACC, "pack", lambda *a, **k: None)
    monkeypatch.setattr(ACC, "RESULTS_GATE", str(tmp_path / "gate"))
    monkeypatch.setattr(ACC, "job_head", lambda args, phase: (head, False))
    monkeypatch.setattr(ACC, "node_pin_problems", lambda: [])
    monkeypatch.setattr(ACC, "read_rules", lambda: {"budget": {"wexac_cpu_h": 125.0}})
    monkeypatch.setattr(ACC, "ledger_path", lambda phase: str(tmp_path / "ledger.json"))

    def deploy(tmp, head_, paths, **kw):
        deployed.update(kw)
        return []
    monkeypatch.setattr(ACC, "deploy_cell", deploy)
    row = _pc2_row(label="no_flag")
    import json
    monkeypatch.setattr(ACC, "run_waves", lambda *a, **k: (json.dump({**row, "head": head}, open(
        os.path.join(str(tmp_path / "gate"), "pc2", f"{ACC.PC2_ID}.json"), "w")) or
        {"waves": [], "stopped": False, "unsubmitted": []}))
    monkeypatch.setattr(ACC, "fetch_then_pack", lambda paths, local_, note: {"tree": "t"})
    with pytest.raises(SystemExit) as ex:
        ACC.phase_pc2(_args(dev=True))
    assert ex.value.code == 1 and seen["status"] == "fail" and "no_flag" in seen["why"]
    assert deployed["mode"] == "pc2" and list(deployed["arrays"]) == ["itp_plus_age0.csv"]


# ----------------------------------------------------------------------------------------- census, part B (T032)
def _j_record(cpu=50.0):
    """A stored J record: theta-hat, its 8 extent points (each coordinate +-1 in z) and four claims: eta closed
    half-width 0.5 dex, beta lower_bound 1 dex, epsilon upper_bound 0.25 dex, kappa none."""
    import math
    th = {"eta": 1e-3, "beta": 0.1, "epsilon": 2e-3, "kappa": 3.0}
    z0 = [math.log(th[p]) for p in SR]
    ext = {}
    for i, p in enumerate(SR):
        lo, hi = list(z0), list(z0)
        lo[i] -= 1.0
        hi[i] += 1.0
        ext[p] = {"z_qmin": lo, "z_qmax": hi, "theta_qmin": [math.exp(x) for x in lo]}
    claims = [{"parameter": "eta", "shape": "closed", "lower": 1e-3 * 10 ** -0.5, "upper": 1e-3 * 10 ** 0.5,
               "point": 1e-3},
              {"parameter": "beta", "shape": "lower_bound", "lower": 0.01, "point": 0.1},
              {"parameter": "epsilon", "shape": "upper_bound", "upper": 2e-3 * 10 ** 0.25, "point": 2e-3},
              {"parameter": "kappa", "shape": "none"}]
    return {"cpu_seconds": cpu, "claim_set": {"claims": claims, "diagnostics": {
        "estimate": {"params": list(SR), "theta_hat": th}, "self_consistency": {"extents": ext}}}}


def _g2_store():
    ids = ["A", "B", "C"]
    return {"ids": ids, "specs": {c: {"cohort_id": c, "cluster_key": f"k{c}", "delta": 1.0} for c in ids},
            "records": {"J": {c: _j_record() for c in ids}, "V": {c: {"cpu_seconds": 10.0 * (i + 1)}
                                                                 for i, c in enumerate(ids)}}, "problems": []}


#: the fake Delta(z) = ll_v1 - ll_v033 per cohort: A constant, B moving with eta's z, C with epsilon's
_DELTAS = {"A": lambda z: (0.003, 0.0), "B": lambda z: (0.1 * z[0], 0.0), "C": lambda z: (0.01 * z[2], 0.0)}


def _done(name):
    return {"source": name, "status": "done", "cohorts": []}


def test_census_g2_a_fake_store_goes_from_delta_to_spread_to_bound_to_selection():
    import types
    import rules_006b as R
    rules = ACC.read_rules()
    items = ACC.j688_items(_g2_store(), cohort_of=lambda cid, exact: types.SimpleNamespace(name=cid))
    assert [i["key"] for i in items] == ["A", "B", "C"] and all(i["fittable"] for i in items)
    assert len(items[0]["points"]) == 9 and items[0]["groups"]["eta"] == ["theta_hat", "eta_qmin", "eta_qmax"]
    assert items[1]["v033_cpu_s"] == 20.0 and items[1]["cluster_key"] == "kB"
    blk = ACC.census_source("j688", items, delta_of=lambda item: _DELTAS[item["key"]])
    assert blk["status"] == "done" and blk["n_done"] == 3
    rows = {r["key"]: {c["param"]: c for c in r["claims"]} for r in blk["cohorts"]}
    assert rows["A"]["eta"]["spread_nats"] == 0.0 and rows["A"]["eta"]["bound_dex"] == 0.0
    assert rows["B"]["eta"]["spread_nats"] == pytest.approx(0.2)
    assert rows["B"]["eta"]["half_width_dex"] == {"eta": pytest.approx(0.5)}
    assert rows["B"]["eta"]["bound_dex"] == pytest.approx(R.g2_bound(0.2, 0.5))           # 0.026 > 0.0049
    assert rows["B"]["beta"]["spread_nats"] == 0.0 and rows["B"]["kappa"]["bound_dex"] == 0.0
    assert rows["C"]["epsilon"]["bound_dex"] == pytest.approx(R.g2_bound(0.02, 0.25))     # 0.0013 < 0.0049
    g2 = ACC.g2_block({"j688": blk, **{s: _done(s) for s in ACC.G2_SOURCES if s != "j688"}}, rules)
    assert g2["complete"] and [s["key"] for s in g2["selection"]] == ["B"]
    sel = g2["selection"][0]
    assert sel["param"] == "eta" and sel["library"] == "v6" and not sel["exact"] and sel["v033_cpu_s"] == 20.0
    assert g2["bounds"]["j688"]["eta"]["max_bound_dex"] == pytest.approx(R.g2_bound(0.2, 0.5))
    assert g2["bounds"]["j688"]["eta"]["argmax"] == "B" and g2["bounds"]["j688"]["eta"]["n_above_cut"] == 1
    pending = ACC.g2_block({"j688": blk, "g1_walk": {"source": "g1_walk", "status": "pending G1", "cohorts": []},
                            "roundoff": _done("roundoff"), "quick_exact": _done("quick_exact")}, rules)
    assert not pending["complete"] and pending["pending"] == ["g1_walk"] and len(pending["selection"]) == 1


def test_census_an_evaluation_failure_is_named_and_leaves_its_point_out():
    import types
    items = ACC.j688_items(_g2_store(), cohort_of=lambda cid, exact: types.SimpleNamespace(name=cid), ids=["B"])

    def bad(item):
        def f(z):
            if z[0] > -6.0:                                   # eta_qmax only
                raise ValueError("planted")
            return 0.1 * z[0], 0.0
        return f
    blk = ACC.census_source("j688", items, delta_of=bad)
    r = blk["cohorts"][0]
    assert "planted" in r["errors"]["eta_qmax"] and r["deltas"]["eta_qmax"] is None
    eta = {c["param"]: c for c in r["claims"]}["eta"]
    assert eta["n_points"] == 2 and eta["spread_nats"] == pytest.approx(0.1)


def test_census_stops_at_its_cap_and_reads_capped():
    import types

    class Spent:
        capped = False
        reached = staticmethod(lambda: True)
    items = ACC.j688_items(_g2_store(), cohort_of=lambda cid, exact: types.SimpleNamespace(name=cid))
    blk = ACC.census_source("j688", items, delta_of=lambda item: _DELTAS[item["key"]], budget=Spent)
    assert blk["status"] == "capped" and blk["n_done"] == 0 and Spent.capped


def test_g2_selection_takes_at_most_ten_fittable_cohorts_one_entry_each_largest_first():
    rules = ACC.read_rules()

    def cohort(key, bounds, fittable=True):
        claims = {p: {"shape": "closed", "lower": 0.1, "upper": 10.0, "point": 1.0} for p in bounds}   # w = 1 dex
        deltas = {"t": 0.0, **{f"{p}_e": b * 7.68 / 2.0 for p, b in bounds.items()}}
        groups = {p: ["t", f"{p}_e"] for p in bounds}
        return {"key": key, "cohort_id": key, "library": "v6", "exact": False, "source": "j688",
                "fittable": fittable, "why_not": None if fittable else "a window", "v033_cpu_s": 1.0,
                "claims": ACC.claim_rows(key, claims, deltas, groups)}
    rows = [cohort(f"c{i:02d}", {"eta": 0.01 * (i + 1)}) for i in range(12)]
    rows += [cohort("two", {"eta": 0.5, "epsilon": 0.3}), cohort("win", {"eta": 1.0}, fittable=False)]
    sel, unfit = ACC.g2_selection(rows, rules)
    assert [s["key"] for s in sel] == ["two"] + [f"c{i:02d}" for i in range(11, 2, -1)]
    assert len(sel) == rules["g2"]["max_fits"] == 10 and sel[0]["param"] == "eta"
    assert sel[0]["bound_dex"] == pytest.approx(0.5) and unfit == [{"key": "win", "bound_dex": pytest.approx(1.0),
                                                                   "why_not": "a window"}]


def test_half_width_is_the_largest_distance_from_the_point_to_a_finite_end():
    assert ACC.half_width_dex({"shape": "closed", "lower": 0.1, "upper": 100.0, "point": 1.0}) == pytest.approx(2.0)
    assert ACC.half_width_dex({"shape": "upper_bound", "upper": 10.0, "point": 1.0}) == pytest.approx(1.0)
    assert ACC.half_width_dex({"shape": "lower_bound", "lower": 0.01, "point": 1.0}) == pytest.approx(2.0)
    assert ACC.half_width_dex({"shape": "closed", "lower": 0.1, "upper": 10.0, "point": None}) == pytest.approx(1.0)
    assert ACC.half_width_dex({"shape": "none"}) is None
    assert ACC.half_width_dex({"shape": "upper_bound", "upper": 10.0, "point": None}) is None


def test_end_points_put_each_claims_finite_ends_around_the_stored_theta_hat():
    import math
    th = {"eta": 1e-3, "beta": 0.1, "epsilon": 2e-3, "kappa": 3.0}
    claims = {"eta": {"shape": "closed", "lower": 1e-4, "upper": 1e-2, "point": 1e-3},
              "beta": {"shape": "lower_bound", "lower": 0.01, "upper": None, "point": 0.1},
              "epsilon": {"shape": "none"}, "kappa": {"shape": "none"}}
    pts, groups = ACC.end_points(th, claims)
    z0 = [math.log(th[p]) for p in SR]
    assert pts["theta_hat"] == z0 and pts["eta_lower"] == [math.log(1e-4)] + z0[1:]
    assert pts["eta_upper"][0] == math.log(1e-2) and pts["beta_lower"][1] == math.log(0.01)
    assert groups == {"eta": ["theta_hat", "eta_lower", "eta_upper"], "beta": ["theta_hat", "beta_lower"],
                      "epsilon": ["theta_hat"], "kappa": ["theta_hat"]}


def _g1_walk_row(cid, gap=0.001):
    import math
    import gate_006b as G
    z = [math.log(x) for x in (1e-3, 0.1, 2e-3, 3.0)]
    nodes = {p: [[1.0, -100.0 - k, [x + (0.1 * k if j == i else 0.0) for j, x in enumerate(z)]] for k in range(3)]
             for i, p in enumerate(SR)}
    return {"cohort_id": cid, "status": "ok", "head": "g" * 40, "engine": _g2_side(),
            "engine_walk": {"z_hat": z, "gap_nats": gap, "nodes": nodes, "configuration": {"numerics": "v033"}},
            "v033": _g2_side(), "equal": True, "view": G.VIEW}


def test_census_reads_g1s_walk_nodes_or_records_pending_g1():
    import types
    ids = ["a", "b"]
    blk = ACC.census_g1_walk(None, rows={}, ids=ids)
    assert blk["status"] == "pending G1" and blk["cohorts"] == [] and blk["missing"] == ids
    rows = {"a": _g1_walk_row("a"), "b": {**_g1_walk_row("b"), "engine_walk": None}}
    items, missing = ACC.g1_walk_items(rows, {c: {"cluster_key": "k"} for c in ids},
                                       cohort_of=lambda cid: types.SimpleNamespace(name=cid))
    # library v1's ids repeat v6's (pure-k0.01-p01-c0-s0 is in both, other arrays): a v1 key says so
    assert [i["key"] for i in items] == ["a__v1"] and missing == ["b"] and items[0]["library"] == "v1"
    assert items[0]["groups"]["eta"] == ["theta_hat", "eta_node0", "eta_node1", "eta_node2"]
    assert items[0]["claims"]["eta"]["shape"] == "closed" and items[0]["claims"]["eta"]["lower"] == 1e-4
    blk = ACC.census_g1_walk(None, rows=rows, ids=ids, delta_of=lambda item: (lambda z: (z[0], 0.0)),
                             cohort_of=lambda cid: types.SimpleNamespace(name=cid), entries={c: {} for c in ids})
    assert blk["status"] == "partial: pending G1" and blk["missing"] == ["b"] and len(blk["cohorts"]) == 1
    eta = {c["param"]: c for c in blk["cohorts"][0]["claims"]}["eta"]
    assert eta["spread_nats"] == pytest.approx(0.2)


def test_d214_delta_ll_is_graded_start_minus_early_schedule_at_js_theta_hat():
    import types
    ref = {"nodes": (0.0, 1e-8, 2.05e-8), "early": {"dt0": 1e-8, "ratio": 1.05}, "dt": 0.002, "tau_max": 2.0,
           "L": 100.0, "N": 900, "Gtol": 1e-11}
    seen = []

    def value_of(cohort, policy):
        seen.append(policy.name)
        return lambda z: float(sum(z)) + (0.5 if policy.name == "fixed" else 0.0)
    d = ACC.d214_delta_ll(types.SimpleNamespace(name="x"), [1.0, 2.0, 3.0, 4.0], reference_of=lambda c: ref,
                          value_of=value_of)
    assert d["delta_ll"] == pytest.approx(0.5) and d["ll_early_schedule"] == pytest.approx(10.0)
    assert seen == ["jax2-1.0.1", "fixed"] and d["n_graded_start"] > 3
    assert ACC.d214_delta_ll(types.SimpleNamespace(name="u"), [0.0] * 4, reference_of=lambda c: {**ref, "nodes": None},
                             value_of=value_of) is None


# ------------------------------------------------------------------------------------------- G2a, G2b (T033, T034)
def _g2_side(eta=1e-3, eps=2e-3, ll=-100.0, eta_lo=1e-4, kappa_shape="none"):
    import json
    import gate_006b as G
    from sraging.params import SRParams
    from sraging.result import Claim, FitResult
    k = {"none": (None, None, None), "upper_bound": (None, 10.0, 3.0)}[kappa_shape]
    claims = (Claim("eta", "closed", eta_lo, 1e-2, eta, 0.95, 1, ""),
              Claim("beta", "upper_bound", None, 50.0, 0.1, 0.95, 1, ""),
              Claim("epsilon", "closed", 1e-4, 1e-2, eps, 0.95, 1, ""),
              Claim("kappa", kappa_shape, k[0], k[1], k[2], 0.95, 1, ""))
    fr = FitResult(status="ok", cohort={}, theta_hat=SRParams(eta=eta, beta=0.1, epsilon=eps, kappa=3.0),
                   theta_labels={}, claims=claims, loglik=ll, warnings=(), checks=(), diagnostics={"grid": {}},
                   timing={}, provenance={})
    return json.loads(json.dumps(G.g1_side(fr)))


def _g2a_rows():
    ids = [f"c{i}" for i in range(6)]
    g1 = {c: {"cohort_id": c, "status": "ok", "head": "g" * 40, "engine": _g2_side(),
              "engine_walk": {"gap_nats": 0.001}} for c in ids}
    g2a = {c: {"cohort_id": c, "status": "ok", "head": "h" * 40, "side": _g2_side(), "walk": {"gap_nats": 0.002},
               "element_cpu_s": 60.0} for c in ids}
    g2a["c1"]["side"] = _g2_side(eta=1e-3 * 10 ** 0.001, ll=-100.0 + 1e-9, eta_lo=1e-4 * 10 ** 0.01)
    g2a["c2"] = {**g2a["c2"], "side": _g2_side(eta_lo=1e-4 * 10 ** 0.02), "walk": {"gap_nats": 0.05}}   # stale
    g2a["c3"]["side"] = _g2_side(kappa_shape="upper_bound")
    clusters = {c: f"k{i // 2}" for i, c in enumerate(ids)}
    return ids, g1, g2a, clusters


def test_g2a_pairs_with_g1s_engine_side_and_attributes_nothing_on_a_stale_cohort():
    ids, g1, g2a, clusters = _g2a_rows()
    out = ACC.g2a_verdict(g2a, g1, ids, clusters, ACC.read_rules())
    assert out["status"] == "pass" and out["label"] == "path noise under a 1e-10-nat perturbation"
    pairs = {p["cohort"]: p for p in out["pairs"]}
    assert pairs["c1"]["dloglik"] == pytest.approx(1e-9, abs=1e-12)
    assert pairs["c1"]["dtheta_dex"]["eta"] == pytest.approx(0.001) and pairs["c1"]["attributable"]
    assert pairs["c1"]["dtheta_dex"]["beta"] == 0.0 and pairs["c0"]["shape_changes"] == []
    assert not pairs["c2"]["attributable"] and pairs["c2"]["dtheta_dex"] is None
    assert pairs["c2"]["gap_nats"] == {"J": 0.001, "engine": 0.05} and pairs["c2"]["dtheta_dex_measured"] is not None
    assert pairs["c3"]["shape_changes"] == ["kappa"] and out["excluded_stale"] == ["c2"]
    assert out["share"]["n"] == 20 and out["share"]["k"] == 1 and out["share"]["share"] == pytest.approx(0.05)
    assert out["share_all_cohorts"]["n"] == 24 and out["share_all_cohorts"]["k"] == 2
    pre = out["precondition"]
    assert pre["n_ends"] == 20 and pre["share"] == pytest.approx(0.05) and "upper95" in pre and "passed" in pre


def test_g2a_a_missing_arm_never_passes_an_error_fails_and_an_unrecorded_gap_is_not_attributed():
    rules = ACC.read_rules()
    ids, g1, g2a, clusters = _g2a_rows()
    del g1["c5"]
    out = ACC.g2a_verdict(g2a, g1, ids, clusters, rules)
    assert out["status"] == "incomplete" and out["missing_g1"] == ["c5"] and not ACC.counts_as_pass(out["status"])
    ids, g1, g2a, clusters = _g2a_rows()
    g2a["c4"] = {"cohort_id": "c4", "status": "error", "error": "RuntimeError: planted"}
    out = ACC.g2a_verdict(g2a, g1, ids, clusters, rules)
    assert out["status"] == "fail" and out["errors"] == [{"cohort_id": "c4", "arm": "v1 (g2a)",
                                                          "error": "RuntimeError: planted"}]
    ids, g1, g2a, clusters = _g2a_rows()
    g1["c0"] = {**g1["c0"], "engine_walk": None}                        # a G1 row from before the walk was kept
    p = {x["cohort"]: x for x in ACC.g2a_verdict(g2a, g1, ids, clusters, rules)["pairs"]}["c0"]
    assert not p["attributable"] and "not recorded" in p["why_not_attributable"]


def test_g2a_dry_run_prints_the_40_in_waves_with_one_log_and_no_stderr_file(capsys):
    with pytest.raises(SystemExit) as ex:
        ACC.main(["g2a", "--dry-run"])
    assert ex.value.code == 0
    lines = _bsub_lines(capsys)
    plan = ACC.g2a_plan()
    assert len(lines) == len(plan["waves"]) and sorted(c for w in plan["waves"] for c in w) == sorted(ACC.g1_ids())
    assert all(len(w) <= ACC.G1_WAVE_MAX for w in plan["waves"])
    assert sum(plan["expected_s"].values()) == pytest.approx(ACC.G2A_PRICE_H * H)
    for ln in lines:
        assert "-o ~/sraging_006b/" in ln and "/g2a/logs/%J_%I.out" in ln and " -e " not in ln and ".err" not in ln


def _census_file(tmp_path, g2):
    import json
    p = tmp_path / "census_006b.json"
    p.write_text(json.dumps({"status": "pass", **({} if g2 is None else {"g2": g2})}))
    return str(p)


def test_g2b_with_an_empty_selection_passes_with_zero_fits_and_contacts_nothing(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr(ACC, "CENSUS_RESULT", _census_file(tmp_path, {"complete": True, "selection": []}))
    _capture_finish(monkeypatch, seen)
    monkeypatch.setattr(ACC, "_remote", lambda *a, **k: pytest.fail("G2b contacted WEXAC with nothing to fit"))
    ACC.phase_g2b(_args())
    assert seen["status"] == "pass" and seen["n_fits"] == 0 and seen["note"] == "no cohort's bound exceeds 0.0049 dex"
    assert seen["selection"] == []


def test_g2b_refuses_without_a_complete_census_g2_block(monkeypatch, tmp_path):
    monkeypatch.setattr(ACC, "CENSUS_RESULT", _census_file(tmp_path, None))
    with pytest.raises(SystemExit) as ex:
        ACC.phase_g2b(_args())
    assert "T032" in str(ex.value) and "REFUSED" in str(ex.value)
    monkeypatch.setattr(ACC, "CENSUS_RESULT", _census_file(tmp_path, {"complete": False, "pending": ["g1_walk"],
                                                                      "selection": []}))
    with pytest.raises(SystemExit) as ex:
        ACC.phase_g2b(_args())
    assert "incomplete" in str(ex.value) and "g1_walk" in str(ex.value)


def test_g2b_dry_run_prints_the_selections_bsub_with_one_log_and_no_stderr_file(monkeypatch, tmp_path, capsys):
    sel = [{"key": "pure-real-x-c0-s0", "cohort_id": "pure-real-x-c0-s0", "library": "v6", "exact": False,
            "bound_dex": 0.02, "param": "eta", "v033_cpu_s": 600.0, "source": "j688", "cluster_key": "k1"},
           {"key": "pure-y__exact", "cohort_id": "pure-y", "library": "v6", "exact": True, "bound_dex": 0.01,
            "param": "epsilon", "v033_cpu_s": None, "source": "quick_exact", "cluster_key": "k2"}]
    monkeypatch.setattr(ACC, "CENSUS_RESULT", _census_file(tmp_path, {"complete": True, "selection": sel}))
    with pytest.raises(SystemExit) as ex:
        ACC.phase_g2b(_args(dry_run=True))
    assert ex.value.code == 0
    lines = _bsub_lines(capsys)
    assert lines and sum(int(ln.split("[1-")[1].split("]")[0]) for ln in lines) == 2
    for ln in lines:
        assert "/g2b/logs/%J_%I.out" in ln and "-o ~/" in ln and " -e " not in ln and ".err" not in ln
    plan = ACC.g2b_plan(sel)
    assert sum(plan["expected_s"].values()) == pytest.approx(ACC.G2B_PRICE_H * H)


def test_g2b_pairs_the_two_arms_of_each_row():
    rules = ACC.read_rules()
    sel = [{"key": "x", "cohort_id": "x", "cluster_key": "k1"}, {"key": "y", "cohort_id": "y", "cluster_key": "k2"}]
    arms = lambda v1: {"v033": {"side": _g2_side(), "walk": {"gap_nats": 0.001}},          # noqa: E731
                       "v1": {"side": v1, "walk": {"gap_nats": 0.001}}}
    rows = {"x": {"cohort_id": "x", "status": "ok", "arms": arms(_g2_side(eta=1e-3 * 10 ** 0.03, ll=-99.0))},
            "y": {"cohort_id": "y", "status": "ok", "arms": arms(_g2_side())}}
    out = ACC.g2b_verdict(rows, sel, rules)
    pairs = {p["cohort"]: p for p in out["pairs"]}
    assert out["status"] == "pass" and pairs["x"]["dloglik"] == pytest.approx(1.0)
    assert pairs["x"]["dtheta_dex"]["eta"] == pytest.approx(0.03) and pairs["y"]["dloglik"] == 0.0
    assert ACC.g2b_verdict({"x": rows["x"]}, sel, rules)["status"] == "incomplete"


# ------------------------------------------------------------------------------------------------- ids (T027)
# The verdict logic on fakes: walker results whose profiles are exact Gaussians in log value (so profile_ci's
# sqrt-deviance interpolation is exact), built in the identity path's shape (V's `res`) and the joint path's. Nothing
# here fits; the phase itself is driven with W.fit replaced by these fakes.
IDS_SR = ("eta", "beta", "epsilon", "kappa")
IDS_THETA = {"A": {"eta": 1e-4, "beta": 0.1, "epsilon": 0.01, "kappa": 1.0},
             "B": {"eta": 3e-4, "beta": 0.05, "epsilon": 0.02, "kappa": 0.3}}
IDS_LL = {"A": -1000.0, "B": -1500.0}
IDS_S = 0.3


def _gauss_rows(theta, ll0, factor=1.0, s=IDS_S, n=25, span=3.5, upto=None):
    import math
    import numpy as np
    u = np.linspace(-span * s, span * s if upto is None else upto, n)
    return [dict(value=float(theta * math.exp(x)), loglik=float(ll0 - factor * 0.5 * (x / s) ** 2)) for x in u]


def _with_ci(rows):
    from sraging.compat.v033 import fp_gof as GOF
    ci, verdicts = {}, {}
    for q, r in rows.items():
        c = GOF.profile_ci(r)
        ci[f"{q}@0.95"] = (c["ci_lo"], c["ci_hi"])
        verdicts[q] = c["verdict"]
    return ci, verdicts


def _single_res(label, plant=None):
    """An identity-path result (V's shape) of a Gaussian centred at IDS_THETA[label]."""
    import math
    th, ll0 = IDS_THETA[label], IDS_LL[label]
    rows = {p: _gauss_rows(th[p], ll0) for p in IDS_SR}
    if plant:
        plant(rows)
    ci, verdicts = _with_ci(rows)
    return dict(theta=[th[p] for p in IDS_SR], z_hat=[math.log(th[p]) for p in IDS_SR], loglik=ll0, ci=ci,
                diagnostics=dict(verdicts=verdicts, profiles=rows))


def _joint_res(names, ll0, factor, *, z_shift=None, ll_shift=0.0, plant=None):
    """A joint result: `names` {coordinate: theta}; every profile a Gaussian with `factor` x the single's deviance."""
    import math
    rows = {q: _gauss_rows(th, ll0, factor) for q, th in names.items()}
    if plant:
        plant(rows)
    ci, verdicts = _with_ci(rows)
    z = {q: math.log(th) + (z_shift or {}).get(q, 0.0) for q, th in names.items()}
    return dict(kind="joint", status="ok", names=list(names), theta={q: math.exp(v) for q, v in z.items()},
                z_hat=[z[q] for q in names], loglik=ll0 + ll_shift, ci=ci, verdicts=verdicts, profiles=rows)


def _dup(**kw):
    return _joint_res(dict(IDS_THETA["A"]), 2.0 * IDS_LL["A"], 2.0, **kw)


def _dis(factor_b=1.0, **kw):
    names = {f"{p}_{k}": IDS_THETA[k][p] for k in "AB" for p in IDS_SR}
    out = _joint_res(names, IDS_LL["A"] + IDS_LL["B"], 1.0, **kw)
    if factor_b != 1.0:
        rows = {q: (_gauss_rows(th, IDS_LL["A"] + IDS_LL["B"], factor_b) if q.endswith("_B") else out["profiles"][q])
                for q, th in names.items()}
        out["ci"], out["verdicts"] = _with_ci(rows)
        out["profiles"] = rows
    return out


def _ids_fits(**over):
    fits = {"single_A": _single_res("A"), "duplicate": _dup(), "single_B": _single_res("B"), "disjoint": _dis()}
    fits.update(over)
    return {k: ACC.ids_summary(v) for k, v in fits.items() if v is not None}


def test_ids_equal_known_answers_pass_with_power():
    out = ACC.ids_verdict(_ids_fits())
    assert out["status"] == "pass" and out["failures"] == []
    for b in ("duplicate", "disjoint"):
        blk = out["blocks"][b]
        assert blk["status"] == "pass" and blk["power"] and blk["loglik_ok"]
        assert all(r["control_fails"] for r in blk["rows"])                # every claim shows the control failing
    assert out["blocks"]["duplicate"]["scale"] == 2.0 and out["blocks"]["disjoint"]["scale"] == 1.0
    assert {r["coordinate"] for r in out["blocks"]["disjoint"]["rows"]} == {f"{p}_{k}" for k in "AB" for p in IDS_SR}


def test_ids_the_tolerances_are_stated_with_the_optimisers():
    t = ACC.IDS_TOLERANCES
    assert t["gtol"] == 1e-6 and t["ftol"] == 1e-13
    from sraging.inference import walker as W
    assert W._LBFGS_MLE["gtol"] == t["gtol"] and W._LBFGS_MLE["ftol"] == t["ftol"]
    assert {"theta_z_abs", "theta_z_rel_half_width", "loglik_nats_per_cohort", "end_rel_half_width", "note"} <= set(t)


@pytest.mark.parametrize("plant, block, what", [
    (dict(duplicate=_dup(z_shift={"eta": 0.01})), "duplicate", "eta: theta-hat"),
    (dict(duplicate=_joint_res(dict(IDS_THETA["A"]), 2.0 * IDS_LL["A"], 1.0)), "duplicate", "end"),   # not doubled
    (dict(duplicate=_dup(ll_shift=-0.01)), "duplicate", "loglik"),
    (dict(disjoint=_dis(factor_b=2.0)), "disjoint", "eta_B"),
    (dict(disjoint=_dis(z_shift={"kappa_A": -0.02})), "disjoint", "kappa_A: theta-hat"),
    (dict(duplicate=_dup(plant=lambda r: r.__setitem__("kappa", _gauss_rows(1.0, -2000.0, 2.0, upto=0.2)))),
     "duplicate", "kappa: verdict"),
], ids=["theta", "deviance-not-doubled", "loglik", "block-not-separated", "disjoint-theta", "verdict"])
def test_ids_a_planted_defect_fails_its_block_naming_it(plant, block, what):
    out = ACC.ids_verdict(_ids_fits(**plant))
    assert out["status"] == "fail" and out["blocks"][block]["status"] == "fail"
    assert any(what in f for f in out["failures"]), out["failures"]
    other = "disjoint" if block == "duplicate" else "duplicate"
    assert out["blocks"][other]["status"] == "pass"


def test_ids_a_block_without_power_does_not_pass():
    flat = lambda r: [r.__setitem__(p, _gauss_rows(1.0, -1000.0, 0.0)) for p in IDS_SR]   # noqa: E731
    flat2 = lambda r: [r.__setitem__(p, _gauss_rows(1.0, -2000.0, 0.0)) for p in IDS_SR]  # noqa: E731
    out = ACC.ids_verdict(_ids_fits(single_A=_single_res("A", plant=flat), duplicate=_dup(plant=flat2)))
    blk = out["blocks"]["duplicate"]
    assert blk["status"] == "fail" and not blk["power"] and any("no power" in f for f in blk["failures"])


def test_ids_a_capped_run_is_incomplete_and_a_failed_fit_fails_never_a_pass():
    out = ACC.ids_verdict(_ids_fits(single_B=None, disjoint=None))
    assert out["status"] == "incomplete" and out["blocks"]["duplicate"]["status"] == "pass"
    assert out["blocks"]["disjoint"] == {"status": "missing", "needs": ["single_B", "disjoint"]}
    fits = _ids_fits()
    fits["disjoint"] = {"status": "error:FloatingPointError", "error": "planted"}
    out = ACC.ids_verdict(fits)
    assert out["status"] == "fail" and out["blocks"]["disjoint"]["status"] == "fail"
    fits = _ids_fits()
    fits["duplicate"]["status"] = "all starts failed"
    assert ACC.ids_verdict(fits)["blocks"]["duplicate"]["status"] == "fail"
    assert not ACC.counts_as_pass(ACC.ids_verdict({})["status"])


def test_ids_summary_reads_both_result_shapes_by_name():
    one = ACC.ids_summary(_single_res("A"))
    assert one["names"] == list(IDS_SR) and one["status"] == "ok" and one["theta"] == IDS_THETA["A"]
    assert set(one["ci"]) == set(IDS_SR) and set(one["profiles"]) == set(IDS_SR)
    j = ACC.ids_summary(_dis())
    assert j["names"][0] == "eta_A" and j["z"]["kappa_B"] == pytest.approx(__import__("math").log(0.3))
    failed = dict(_single_res("A"), z_hat=None, ci={})
    assert ACC.ids_summary(failed)["status"] == "all starts failed"


def test_ids_records_each_walk_sides_stop_reason_and_names_it_in_a_miss():
    """The walker's `grid` rows (the identity path's diagnostics["grid"], a joint fit's grid) reach the summary as
    `walks`, each block row carries both fits' stop reasons, and a missed end names how its side's walks stopped."""
    one = _single_res("A")
    one["diagnostics"]["grid"] = {p: {"down": "dev_stop", "up": "box_edge", "n_nodes": 9, "recentred": False}
                                  for p in IDS_SR}
    dup = _dup(plant=lambda r: r.__setitem__("kappa", _gauss_rows(1.0, -2000.0, 2.0, upto=0.2)))
    dup["grid"] = {p: {"down": "dev_stop", "up": "max_nodes", "n_nodes": 26, "scale": 2,
                       "walk": {"up": {"reason": "max_nodes", "n_accepted": 48, "n_rejected": 3}}} for p in IDS_SR}
    dup["multiplicity"] = {p: 2 for p in IDS_SR}
    s1, sd = ACC.ids_summary(one), ACC.ids_summary(dup)
    assert s1["walks"]["kappa"] == {"down": "dev_stop", "up": "box_edge", "n_nodes": 9, "recentred": False}
    assert sd["walks"]["kappa"]["scale"] == 2 and sd["walks"]["kappa"]["walk"]["up"]["n_accepted"] == 48
    assert sd["multiplicity"] == {p: 2 for p in IDS_SR}
    out = ACC.ids_verdict(_ids_fits(single_A=one, duplicate=dup))
    row = next(r for r in out["blocks"]["duplicate"]["rows"] if r["coordinate"] == "kappa")
    assert row["walk"] == {"single": {"down": "dev_stop", "up": "box_edge"},
                           "joint": {"down": "dev_stop", "up": "max_nodes"}}
    assert any("kappa:" in f and "end" in f and "'max_nodes'" in f and "'box_edge'" in f for f in out["failures"]), \
        out["failures"]
    assert ACC.ids_summary(_single_res("A"))["walks"] == {}                 # no grid: an empty record, never an error


def test_ids_maps_configuration_and_specs_fit_free():
    import numpy as np
    from sraging import Cohort
    from sraging import generator as GEN
    from sraging.inference.walker import STAGES
    cfg = ACC.ids_configuration()
    assert cfg.order is None and cfg.numerics == "v033" and cfg.grid.name == "v033"
    assert not any(cfg.stages[s] for s in STAGES) and cfg.ll_source == "memo" and cfg.exceptions == "swallow"
    for k, kw in ACC.IDS_SPECS.items():
        spec = GEN.CohortSpec(**kw)                                     # a valid sraging-gen-1 spec; nothing drawn
        assert spec.n <= 1000 and spec.seed in (20261117, 20261118)
    c = {k: Cohort.from_arrays(np.arange(1.0, 21.0), np.ones(20, int), delta=1.0, name=k) for k in "AB"}
    maps = ACC.ids_maps(c)
    dup, dis = maps["duplicate"]["map"], maps["disjoint"]["map"]
    assert dup.names == IDS_SR and dup.labels == ("A1", "A2") and dup.cohorts == (c["A"], c["A"])
    assert all(np.count_nonzero(dup.A[:, k]) == 2 for k in range(4))   # every coordinate shared
    assert dis.labels == ("A", "B") and len(dis.names) == 8
    assert all(np.count_nonzero(dis.A[:, k]) == 1 for k in range(8))   # no shared column
    assert not dup.is_identity and not dis.is_identity


class _FakeBudget:
    """Reaches its cap after `after` checks."""

    def __init__(self, after):
        self.after, self.n, self.capped, self.spent_cpu_h = after, 0, False, 0.0

    def __call__(self, phase, cap):
        return self

    def reached(self):
        self.n += 1
        return self.n > self.after


def _fake_phase(monkeypatch, seen, *, budget_after=99, fits=None):
    import numpy as np
    from sraging import Cohort
    from sraging.inference import walker as W
    _capture_finish(monkeypatch, seen)
    monkeypatch.setattr(ACC, "ids_cohort", lambda k: (Cohort.from_arrays(np.arange(1.0, 21.0), np.ones(20, int),
                                                                         delta=1.0, name=k), {"label": k, "spec": {
                                                                             "name": k}, "seed": 1}))
    calls = []
    results = fits or {"single_A": _single_res("A"), "duplicate": _dup(), "single_B": _single_res("B"),
                       "disjoint": _dis()}

    def fake_fit(pmap, config, **k):
        assert config == ACC.ids_configuration()
        key = (f"single_{pmap.cohorts[0].name}" if pmap.is_identity
               else "disjoint" if "eta_A" in pmap.names else "duplicate")
        calls.append(key)
        r = results[key]
        if isinstance(r, Exception):
            raise r
        return r
    monkeypatch.setattr(W, "fit", fake_fit)
    monkeypatch.setattr(ACC, "Budget", _FakeBudget(budget_after))
    return calls


def test_ids_phase_runs_the_four_fits_in_order_and_writes_the_verdict(monkeypatch):
    seen = {}
    calls = _fake_phase(monkeypatch, seen)
    ACC.phase_ids(_args(dev=True))
    assert calls == ["single_A", "duplicate", "single_B", "disjoint"]
    assert seen["status"] == "pass" and list(seen["fits"]) == calls
    assert seen["tolerances"] == ACC.IDS_TOLERANCES and "least squares" in seen["start_rule"]
    assert set(seen["cohorts"]) == {"A", "B"} and seen["maps"]["disjoint"]["labels"] == ["A", "B"]
    assert seen["configuration"]["name"] == "ids-v033" and seen["_capped"] is False
    assert ACC.PHASE_FUNCS["ids"] is ACC.phase_ids
    import json
    json.dumps(seen, allow_nan=True, default=A3._jsonable)              # what Run.write does with the payload
    assert seen["fits"]["duplicate"]["counters"] is None or isinstance(seen["fits"]["duplicate"]["counters"], dict)


def test_ids_phase_fails_on_a_defect_and_stops_at_its_cap(monkeypatch):
    seen = {}
    _fake_phase(monkeypatch, seen, fits={"single_A": _single_res("A"), "duplicate": _dup(z_shift={"beta": 0.05}),
                                         "single_B": _single_res("B"), "disjoint": RuntimeError("planted")})
    with pytest.raises(SystemExit) as ex:
        ACC.phase_ids(_args(dev=True))
    assert ex.value.code == 1 and seen["status"] == "fail"
    assert seen["fits"]["disjoint"]["status"] == "error:RuntimeError"
    seen = {}
    calls = _fake_phase(monkeypatch, seen, budget_after=2)
    with pytest.raises(SystemExit):
        ACC.phase_ids(_args(dev=True))
    assert calls == ["single_A", "duplicate"] and seen["_capped"] is True
    assert seen["blocks"]["duplicate"]["status"] == "pass" and seen["status"] == "incomplete"


# ================================================================== spec 006b T038: the pilot and G3 (fakes only)
# The pilot (wave 0, before the freeze) reads CPU only: r = fit CPU / J's stored CPU per cohort and the re-priced cell,
# never a rule. G3 (after the freeze) runs the rest of medium pure 85 in waves of at most 1/4 of the re-priced cell,
# reusing the pilot's rows at the same code digest, then pairs each row with J's stored record and scores the eight
# rules.
DIG, OTHER = "c" * 64, "e" * 64
PILOT_IDS = ["c0", "c1", "c2"]


def _g3_store(n=8):
    """`_fake_store` (medium pure "85" cut to n) with J's stored CPU (100 s x (i + 1)) and N per record."""
    s = _fake_store(n)
    for i, c in enumerate(s["ids"]):
        s["records"]["J"][c]["cpu_seconds"] = 100.0 * (i + 1)
        s["records"]["J"][c]["claim_set"]["diagnostics"]["solver"] = {"N": 900}
    return s


def _g3_rules(frozen=False):
    import tomllib
    r = tomllib.load(open(ACC.RULES, "rb"))                       # the draft itself (read_rules may be patched)
    r["frozen"] = frozen
    r["panel"] = {**r["panel"], "pilot": list(PILOT_IDS)}
    return r


def _g3_row(cid, store, head, digest=DIG, *, r=1.5, lev=0.1, phase="g3", **over):
    """A G3 element row (gate_006b.g3_row's shape) equal to J's stored record: J's claims, stages and best point."""
    rj, spec = store["records"]["J"][cid], store["specs"][cid]
    claims = {p: {**c, "label": "", "label_info": None, "widening": None} for p, c in ACC._claims(rj).items()}
    st = ACC._stages(rj)
    best = rj["claim_set"]["diagnostics"]["estimate"]["best_point"]["loglik"]
    fit = r * rj["cpu_seconds"]
    row = {"cohort_id": cid, "cell": "g3", "phase": phase, "head": head, "code_digest": digest, "dev": False,
           "status": "ok", "fit_status": "ok", "sraging_from_deploy": True, "host": "cn1", "cpu_model": "Xeon",
           "lsf_jobid": "77", "cluster_key": spec["cluster_key"], "n": 1000, "N": 900, "claims": claims,
           "theta_hat": {"eta": 1.0, "beta": 1.0, "epsilon": 1.0, "kappa": 1.0}, "ll_hat": best, "ll_hat_program": "f",
           "ll_truth": {"loglik": best, "program": "f", "in_box": True}, "truth": ACC._truth(spec),
           "estimate": {"best_point": {"loglik": best}, "gap_nats": 0.0, "class": "none"},
           "recentring": {"moved": False, "gap_before": 0.001},
           "stages": {**st, "refit_fired": False, "refit_rounds": 0, "recentred": False},
           "leverage": {"label": "flat_valley_slide", "flag": False, "reason": None},
           "kappa_ends": None, "fit_cpu_s": fit, "leverage_cpu_s": lev * fit, "ll_truth_cpu_s": 5.0,
           "fit_call_cpu_s": fit * (1 + lev) + 3.0, "element_cpu_s": fit * (1 + lev) + 10.0}
    row.update(over)
    return row


class _Sealed(type(os)):
    """rules_006b, poisoned: any use of it fails the test (the pilot is sealed: no rule is evaluated on its rows)."""

    def __getattr__(self, name):
        raise AssertionError(f"the pilot touched rules_006b.{name}")


def _pilot_fakes(monkeypatch, tmp_path, store, *, spent_h=0.5, rows=None):
    """phase_pilot with WEXAC, the store and the envelope replaced; run_waves writes `rows` (default: equal rows at r
    1.5, leverage 0.1) into the local dir."""
    import json
    head = "p" * 40
    seen, calls = {}, []
    _capture_finish(monkeypatch, seen)
    monkeypatch.setattr(ACC, "job_head", lambda args, phase: (head, False))
    monkeypatch.setattr(ACC, "load_stored", lambda: store)
    monkeypatch.setattr(ACC, "read_rules", lambda: _g3_rules(frozen=False))
    monkeypatch.setattr(ACC, "code_digest", lambda h: DIG)
    monkeypatch.setattr(ACC, "library_root", lambda version="v6": "/lib/v6")
    monkeypatch.setattr(ACC, "v6_entries", lambda ids, man=None: {
        c: {"cohort_id": c, "library": "v6", "delta": 1.0, "window": None, "digest": "d" * 64, "n": 1000,
            "cluster_key": store["specs"][c]["cluster_key"], "arm": "pure", "group": "main"} for c in ids})
    monkeypatch.setattr(ACC, "node_pin_problems", lambda: [])
    monkeypatch.setattr(ACC, "RESULTS_GATE", str(tmp_path / "gate"))
    monkeypatch.setattr(ACC, "ledger_spent_h", lambda cell: calls.append(("ledger", cell)) or spent_h)

    def deploy(tmp, head_, paths, **kw):
        calls.append(("deploy", paths["root"], kw))
        return []
    monkeypatch.setattr(ACC, "deploy_cell", deploy)

    def run_waves(phase, plan, head_, paths, local, budget, rules, *, rundir, resume=False, pack=True,
                  after_wave=None):
        calls.append(("waves", phase, [list(w) for w in plan["waves"]], pack))
        for c in (x for w in plan["waves"] for x in w):
            r = (rows or {}).get(c) or _g3_row(c, store, head_, phase="pilot")
            json.dump(r, open(os.path.join(local, f"{c}.json"), "w"))
        return {"waves": [{"wave": 1, "job_id": "77"}], "stopped": False, "unsubmitted": [],
                "packed": {"logs": "l", "tree": "t"}}
    monkeypatch.setattr(ACC, "run_waves", run_waves)
    return head, seen, calls


def test_the_pilot_and_g3_are_registered_and_no_longer_stubs():
    assert ACC.PHASE_FUNCS["pilot"] is ACC.phase_pilot and ACC.PHASE_FUNCS["g3"] is ACC.phase_g3
    assert "g3" in ACC.RULE_GATED and "pilot" not in ACC.RULE_GATED
    s = ACC.job_script(ACC.cell_paths("abc1234", "pilot"), "g3")
    assert "tools/gate_006b.py element g3 " in s and "OMP_NUM_THREADS=1" in s


def test_the_pilot_records_cpu_r_and_the_reprice_and_never_calls_a_rule(monkeypatch, tmp_path):
    store = _g3_store(8)
    monkeypatch.setitem(sys.modules, "rules_006b", _Sealed("rules_006b"))
    head, seen, calls = _pilot_fakes(monkeypatch, tmp_path, store)
    ACC.phase_pilot(_args())
    waves = [c for c in calls if c[0] == "waves"]
    assert waves == [("waves", "pilot", [PILOT_IDS], True)]                   # one wave, packed after its fetch
    dep = [c for c in calls if c[0] == "deploy"][0]
    assert dep[1].endswith("/pilot") and dep[2]["mode"] == "g3" and set(dep[2]["cohorts"]) == set(PILOT_IDS)
    e = dep[2]["cohorts"]["c1"]
    assert e["code_digest"] == DIG and e["phase"] == "pilot" and e["rho_eta"] == store["specs"]["c1"]["rho_eta"]
    assert e["L_phys"] == 1.0 and e["j"]["cpu_s"] == 200.0 and e["j"]["N"] == 900
    assert set(dep[2]["arrays"]) == {f"cohorts/{c}.npz" for c in PILOT_IDS}
    assert seen["status"] == "pass" and seen["code_digest"] == DIG and seen["head"] == head
    per = {x["cohort"]: x for x in seen["cohorts"]}
    assert set(per) == set(PILOT_IDS) and per["c2"]["r"] == pytest.approx(1.5)
    assert per["c2"]["j_cpu_s"] == 300.0 and per["c2"]["fit_cpu_s"] == pytest.approx(450.0)
    assert per["c2"]["leverage_share"] == pytest.approx(0.1)
    rp = seen["reprice"]
    assert rp["median_r"] == pytest.approx(1.5) and rp["leverage_overhead"] == pytest.approx(0.1)
    assert rp["j_cpu_h"] == pytest.approx(3600.0 / H)                             # 100 + ... + 800 s
    assert rp["repriced_cpu_h"] == pytest.approx(1.0 * 1.5 * 1.1)
    assert rp["remaining_cpu_h"] == pytest.approx(3000.0 / H * 1.65) and rp["n_remaining"] == 5
    assert rp["cap_cpu_h"] == 82.0 and rp["over_cap"] is False and ("ledger", "g3") in calls
    m = seen["mechanics"]
    assert m["complete"] and m["n_rows"] == 3 and not m["errors"] and not m["not_from_deploy"] and not m["incomplete"]
    sealed = {"claims", "score", "pairs", "rules", "failed_rules", "theta_hat", "ll_hat", "ll_truth", "leverage",
              "stages"}
    assert not sealed & set(seen) and not any(sealed & set(x) for x in seen["cohorts"])


def test_the_pilot_says_when_its_spend_plus_the_remaining_price_passes_the_cap(monkeypatch, tmp_path):
    store = _g3_store(8)
    _, seen, _ = _pilot_fakes(monkeypatch, tmp_path, store, spent_h=81.0)
    with pytest.raises(SystemExit) as ex:
        ACC.phase_pilot(_args())
    assert ex.value.code == 1 and seen["status"] == "over_cap" and seen["reprice"]["over_cap"] is True
    assert "Naveh" in seen["reprice"]["stop"]


def test_the_pilot_names_an_element_that_failed_or_ran_outside_the_deploy(monkeypatch, tmp_path):
    store = _g3_store(8)
    head = "p" * 40
    rows = {"c0": {"cohort_id": "c0", "head": head, "status": "error", "error": "ValueError: digest",
                   "element_cpu_s": 3.0},
            "c1": _g3_row("c1", store, head, phase="pilot", sraging_from_deploy=False)}
    _, seen, _ = _pilot_fakes(monkeypatch, tmp_path, store, rows=rows)
    with pytest.raises(SystemExit):
        ACC.phase_pilot(_args())
    m = seen["mechanics"]
    assert seen["status"] == "fail" and m["errors"] == [{"cohort_id": "c0", "error": "ValueError: digest"}]
    assert m["not_from_deploy"] == ["c1"] and not m["complete"]


def test_the_pilot_dry_run_prints_one_wave_with_one_log_and_no_stderr_file(monkeypatch, capsys):
    store = _g3_store(8)
    monkeypatch.setattr(ACC, "load_stored", lambda: store)
    monkeypatch.setattr(ACC, "read_rules", lambda: _g3_rules())
    with pytest.raises(SystemExit) as ex:
        ACC.main(["pilot", "--dry-run"])
    assert ex.value.code == 0
    lines = _bsub_lines(capsys)
    assert len(lines) == 1 and "[1-3]" in lines[0] and "/pilot/logs/%J_%I.out" in lines[0] and "-o ~/" in lines[0]
    assert " -e " not in lines[0] and ".err" not in lines[0]


def test_the_pilots_waves_spend_from_g3s_cell_ledger(monkeypatch, tmp_path):
    import json
    head = "a" * 40
    plan = {"ids": ["c1"], "waves": [["c1"]], "expected_s": {"c1": 60.0}}
    calls, local = _fake_wexac(monkeypatch, tmp_path, plan, head)
    os.makedirs(tmp_path / "gate")
    json.dump({"phase": "g3", "waves": [{"job_id": "1", "element_cpu_s": 2.0 * H}]},
              open(ACC.ledger_path("g3"), "w"))                                   # an earlier attempt of the cell
    b = ACC.Budget("pilot", ACC.cap_for("pilot"), clock=Clock(), children=False)
    ACC.run_waves("pilot", plan, head, ACC.cell_paths(head[:7], "pilot"), local, b, {"budget": {"wexac_cpu_h": 125.0}},
                  rundir=str(tmp_path))
    led = json.load(open(ACC.ledger_path("g3")))["waves"]
    assert not os.path.exists(ACC.ledger_path("pilot")) and led[-1]["phase"] == "pilot" and len(led) == 2
    assert b.remote_cpu_s == pytest.approx(2.0 * H + 50.0)                        # the cell's spend, both attempts
    assert ACC.spec_spent_wexac_h() == pytest.approx(2.0 + 50.0 / H)
    assert "g006b_pilot_" in [c[1] for c in calls if c[0] == "bsub"][0]


def test_g3_is_refused_before_the_freeze_and_without_the_pilots_reprice(monkeypatch, tmp_path):
    monkeypatch.setattr(A3, "tree_dirty", lambda: False)
    monkeypatch.setattr(ACC, "read_rules", lambda: _rules(False))
    with pytest.raises(SystemExit) as ex:
        ACC.main(["g3"])
    assert "REFUSED" in str(ex.value) and "not frozen" in str(ex.value)
    import types
    monkeypatch.setattr(ACC, "start", lambda phase, dev: types.SimpleNamespace(phase=phase))
    monkeypatch.setattr(ACC, "PILOT_RESULT", str(tmp_path / "pilot_006b.json"))
    with pytest.raises(SystemExit) as ex:
        ACC.phase_g3(_args())
    assert "REFUSED" in str(ex.value) and "pilot" in str(ex.value) and "T039" in str(ex.value)


def _pilot_record(tmp_path, *, repriced=1.65, factor=1.65, dev=False, over=False):
    import json
    p = tmp_path / "pilot_006b.json"
    p.write_text(json.dumps({"phase": "pilot", "status": "over_cap" if over else "pass",
                             "status_for_acceptance": "development" if dev else "acceptance",
                             "repo_head": "p" * 40, "code_digest": DIG,
                             "reprice": {"repriced_cpu_h": repriced, "per_cohort_factor": factor, "over_cap": over}}))
    return str(p)


def test_g3_reads_its_price_from_the_pilots_record(tmp_path):
    rp, why = ACC.read_pilot_reprice(_pilot_record(tmp_path), dev=False)
    assert why is None and rp["repriced_cpu_h"] == 1.65 and rp["per_cohort_factor"] == 1.65
    assert ACC.read_pilot_reprice(str(tmp_path / "none.json"), dev=False)[0] is None
    rp, why = ACC.read_pilot_reprice(_pilot_record(tmp_path, dev=True), dev=False)
    assert rp is None and "development" in why
    assert ACC.read_pilot_reprice(_pilot_record(tmp_path, dev=True), dev=True)[1] is None


def test_g3_reuses_pilot_rows_at_the_same_code_digest_and_reruns_those_at_another():
    head, pilot = "g" * 40, "p" * 40
    rows = {"a": {"head": pilot, "code_digest": DIG, "status": "ok"},
            "b": {"head": pilot, "code_digest": OTHER, "status": "ok"},
            "c": {"head": head, "code_digest": DIG, "status": "ok"},
            "d": {"head": pilot, "code_digest": DIG, "status": "ok", "dev": True}}
    out = ACC.g3_split(rows, ["a", "b", "c", "d", "e"], head, DIG, dev=False)
    assert out == {"reused": ["a"], "rerun": ["b", "d"], "current": ["c"], "fresh": ["e"]}
    assert ACC.g3_split(rows, ["d"], head, DIG, dev=True)["reused"] == ["d"]      # a dev run may reuse dev rows


def test_the_g3_plan_orders_by_js_stored_cpu_in_waves_of_a_quarter_of_the_repriced_cell():
    j = {f"c{i}": 100.0 * (i + 1) for i in range(8)}
    plan = ACC.g3_plan(["c7", "c3", "c4", "c5", "c6"], j, {"repriced_cpu_h": 3600.0 * 1.65 / H,
                                                             "per_cohort_factor": 1.65})
    assert [c for w in plan["waves"] for c in w] == ["c3", "c4", "c5", "c6", "c7"]
    assert plan["limit_s"] == pytest.approx(3600.0 * 1.65 / 4)
    for w in plan["waves"]:
        assert len(w) == 1 or sum(plan["expected_s"][c] for c in w) <= plan["limit_s"] + 1e-9
    assert plan["expected_s"]["c7"] == pytest.approx(800.0 * 1.65)


def test_g3_packs_each_waves_logs_after_its_fetch_and_the_tree_after_the_last(monkeypatch, tmp_path):
    head = "a" * 40
    plan = {"ids": [f"c{i}" for i in range(6)], "waves": [["c0", "c1"], ["c2", "c3"], ["c4", "c5"]],
            "expected_s": {f"c{i}": 60.0 for i in range(6)}}
    calls, local = _fake_wexac(monkeypatch, tmp_path, plan, head)
    paths = ACC.cell_paths(head[:7], "g3")
    b = ACC.Budget("g3", 82.0, clock=Clock(), children=False)
    out = ACC.g3_cell(plan, head, paths, local, b, {"budget": {"wexac_cpu_h": 125.0}}, rundir=str(tmp_path))
    kinds = [c[0] for c in calls]
    subs = [i for i, k in enumerate(kinds) if k == "bsub"]
    assert len(subs) == 3 and all(" -e " not in calls[i][1] and "-o ~/" in calls[i][1] for i in subs)
    for i, j in zip(subs, subs[1:] + [len(kinds)]):
        seg = kinds[i + 1:j]
        assert "fetch" in seg and "pack" in seg and seg.index("fetch") < seg.index("pack"), seg
    logs = (f"{paths['logs']} '*.out'",)
    packs = [c[1] for c in calls if c[0] == "pack"]
    assert packs == [(logs, "files", 0), (logs, "files", 0), (logs, "files", 0), ((paths["root"],), "tree", 0)]
    assert [c[2] for c in calls if c[0] == "pack" and len(c) == 3] == ["logs_w1", "logs_w2"]   # one archive each
    assert out["packed"] == {"logs": logs[0], "tree": paths["root"]} and not out["stopped"]


def _j_side_pair(store, cid):
    rj = store["records"]["J"][cid]
    return ACC._claims(rj), ACC._stages(rj)


def test_the_paired_row_builder_gives_rules_006bs_schema_from_a_g3_row_and_js_record():
    import rules_006b as R
    store = _g3_store(3)
    row = _g3_row("c1", store, "h" * 40, ll_truth={"loglik": -9.0, "program": "f", "in_box": True})
    p = ACC.g3_pair("c1", row, store)
    assert set(p) == {"cohort", "cluster_key", "status", "claims", "truth", "ll_hat", "ll_truth", "j_best_loglik",
                      "stages", "null_closed_width_dex"}
    jc, js = _j_side_pair(store, "c1")
    assert p["cohort"] == "c1" and p["cluster_key"] == store["specs"]["c1"]["cluster_key"]
    assert p["status"] == {"engine": "ok", "J": "ok"} and p["claims"]["J"] == jc
    assert p["claims"]["engine"] == {q: {k: jc[q][k] for k in ("shape", "lower", "upper", "point")} for q in SR}
    assert p["truth"] == ACC._truth(store["specs"]["c1"]) and p["ll_truth"] == -9.0 and p["ll_hat"] == -9.5
    assert p["j_best_loglik"] == -9.5 and p["stages"] == {"engine": js, "J": js}
    assert p["null_closed_width_dex"]["eta"] == pytest.approx(15.0) and p["null_closed_width_dex"]["kappa"] is None
    assert R.score_g3([p, ACC.g3_pair("c0", _g3_row("c0", store, "h"), store)], ACC.read_rules())["R-T"]["passed"]
    err = ACC.g3_pair("c2", {"cohort_id": "c2", "status": "error", "error": "x"}, store)
    assert err["status"]["engine"] == "error" and all(err["claims"]["engine"][q]["shape"] == "none" for q in SR)
    failed = ACC.g3_pair("c2", _g3_row("c2", store, "h", fit_status="error:ValueError", claims={}), store)
    assert failed["status"]["engine"] == "error:ValueError" and failed["claims"]["engine"]["eta"]["shape"] == "none"


def test_the_g3_verdict_passes_on_equal_rows_and_names_each_failed_rule(monkeypatch):
    store, head = _g3_store(8), "h" * 40
    rules = _g3_rules(frozen=True)
    rows = {c: _g3_row(c, store, head) for c in store["ids"]}
    out = ACC.g3_verdict(rows, store, rules, store["ids"])
    assert out["status"] == "pass" and out["failed_rules"] == [] and out["score"]["passed"]
    assert out["n_rows"] == 8 and len(out["pairs"]) == 8
    bad = dict(rows, c3=_g3_row("c3", store, head, ll_truth={"loglik": -9.5 + 5.0}),           # R-T: 5 nats
               c5=_g3_row("c5", store, head, fit_status="error:ValueError"))                    # R-A
    out = ACC.g3_verdict(bad, store, rules, store["ids"])
    assert out["status"] == "fail" and out["failed_rules"] == ["R-A", "R-T"]
    assert "R-A" in out["why"] and "R-T" in out["why"]
    foreign = dict(rows, c1=_g3_row("c1", store, head, sraging_from_deploy=False))
    out = ACC.g3_verdict(foreign, store, rules, store["ids"])
    assert out["status"] == "fail" and out["failed_rules"] == [] and out["not_from_deploy"] == ["c1"]
    missing = {c: r for c, r in rows.items() if c != "c7"}
    out = ACC.g3_verdict(missing, store, rules, store["ids"])
    assert out["status"] == "incomplete" and out["missing"] == ["c7"] and out["score"] is None


def test_the_g3_report_gives_coverage_beside_the_null_ends_recentring_leverage_and_cpu():
    store, head = _g3_store(8), "h" * 40
    rows = {c: _g3_row(c, store, head) for c in store["ids"]}
    rows["c2"]["leverage"] = {"label": "flag", "flag": True}
    rows["c4"]["leverage"] = {"label": "not_assessed", "flag": False}
    rows["c6"]["recentring"] = {"moved": True, "gap_before": 0.4}
    pairs = [ACC.g3_pair(c, rows[c], store) for c in store["ids"]]
    rep = ACC.g3_report(pairs, rows, store)
    cov = rep["coverage"]["eta"]
    assert cov["engine"]["n"] == cov["J"]["n"] == 8 and cov["engine"]["hits"] == 8
    assert cov["engine"]["wilson95"][0] < 1.0 <= cov["engine"]["wilson95"][1] + 1e-12 and cov["null"]["n"] == 8
    assert rep["coverage"]["beta"]["engine"]["n"] == 8 and rep["coverage"]["kappa"]["engine"]["n"] == 0
    assert set(rep["beta_kappa_ends"]) == {"beta", "kappa"} and rep["beta_kappa_ends"]["beta"]["n_ends"] == 16
    assert rep["recentring"]["engine_moved"] == ["c6"] and rep["recentring"]["j_gap_above_0p01"] == list(store["ids"])
    assert rep["leverage"]["flags"] == 1 and rep["leverage"]["refusals"] == 1 and rep["leverage"]["n"] == 8
    assert rep["leverage"]["labels"] == {"flag": 1, "flat_valley_slide": 6, "not_assessed": 1}
    assert rep["cpu"]["r"]["median"] == pytest.approx(1.5) and rep["cpu"]["fit_cpu_h"] == pytest.approx(1.5 * 1.0)


def test_phase_g3_reuses_the_pilot_rows_moves_the_superseded_ones_aside_and_scores_all(monkeypatch, tmp_path):
    import json
    store, head, pilot = _g3_store(8), "g" * 40, "p" * 40
    seen, calls = {}, []
    _capture_finish(monkeypatch, seen)
    monkeypatch.setattr(ACC, "job_head", lambda args, phase: (head, False))
    monkeypatch.setattr(ACC, "load_stored", lambda: store)
    monkeypatch.setattr(ACC, "read_rules", lambda: _g3_rules(frozen=True))
    monkeypatch.setattr(ACC, "code_digest", lambda h: DIG)
    monkeypatch.setattr(ACC, "PILOT_RESULT", _pilot_record(tmp_path))
    monkeypatch.setattr(ACC, "library_root", lambda version="v6": "/lib/v6")
    monkeypatch.setattr(ACC, "v6_entries", lambda ids, man=None: {c: {"cohort_id": c, "library": "v6",
                                                                       "digest": "d" * 64} for c in ids})
    monkeypatch.setattr(ACC, "node_pin_problems", lambda: [])
    monkeypatch.setattr(ACC, "RESULTS_GATE", str(tmp_path / "gate"))
    monkeypatch.setattr(ACC, "ledger_spent_h", lambda cell: 3.0)
    local = tmp_path / "gate" / "g3"
    local.mkdir(parents=True)
    for c in ("c0", "c1"):                                                     # pilot rows at this code digest
        json.dump(_g3_row(c, store, pilot, phase="pilot"), open(local / f"{c}.json", "w"))
    json.dump(_g3_row("c2", store, pilot, OTHER, phase="pilot"), open(local / "c2.json", "w"))   # another digest
    monkeypatch.setattr(ACC, "deploy_cell", lambda tmp, h, paths, **kw: calls.append(("deploy", kw)) or [])

    def g3_cell(plan, head_, paths, local_, budget, rules, *, rundir, resume=False):
        calls.append(("cell", [list(w) for w in plan["waves"]]))
        for c in (x for w in plan["waves"] for x in w):
            json.dump(_g3_row(c, store, head_), open(os.path.join(local_, f"{c}.json"), "w"))
        return {"waves": [], "stopped": False, "unsubmitted": [], "packed": {"tree": "t"}}
    monkeypatch.setattr(ACC, "g3_cell", g3_cell)
    ACC.phase_g3(_args())
    ran = [c for w in calls[-1][1] for c in w]
    assert sorted(ran) == ["c2", "c3", "c4", "c5", "c6", "c7"] and ran[0] == "c2"         # J's cheapest first
    assert set(calls[0][1]["cohorts"]) == set(ran) and calls[0][1]["mode"] == "g3"
    assert sorted(os.listdir(local / "superseded")) == ["c2@ppppppp.json"]
    assert seen["status"] == "pass" and seen["reused"] == ["c0", "c1"] and seen["rerun"] == ["c2"]
    assert seen["n_rows"] == 8 and seen["reused_heads"] == {"c0": pilot, "c1": pilot}
    assert seen["reprice"]["repriced_cpu_h"] == 1.65 and "report" in seen and seen["failed_rules"] == []


def test_the_g3_dry_run_prints_its_waves_with_one_log_and_no_stderr_file(monkeypatch, tmp_path, capsys):
    store = _g3_store(8)
    monkeypatch.setattr(ACC, "load_stored", lambda: store)
    monkeypatch.setattr(ACC, "read_rules", lambda: _g3_rules(frozen=False))
    monkeypatch.setattr(ACC, "PILOT_RESULT", _pilot_record(tmp_path))
    monkeypatch.setattr(ACC, "RESULTS_GATE", str(tmp_path / "gate"))
    with pytest.raises(SystemExit) as ex:
        ACC.main(["g3", "--dry-run"])
    assert ex.value.code == 0
    lines = _bsub_lines(capsys)
    assert len(lines) >= 2 and sum(int(ln.split("[1-")[1].split("]")[0]) for ln in lines) == 8
    for ln in lines:
        assert "/g3/logs/%J_%I.out" in ln and "-o ~/" in ln and " -e " not in ln and ".err" not in ln



# ---------------------------------------------------------------------------------------------- unchanged (T050)
def test_the_unchanged_groups_are_the_suites_every_earlier_results_test_and_006bs_closure_checks():
    """FR-031 (T050): the unit and parity suites, every earlier spec's results test (006's bounded at 894eb0c), never
    006b's own, and 006b's two closure checks."""
    g = ACC.unchanged_groups()
    assert g["unit"] == ["tests/unit"] and g["parity"] == ["tests/parity"]
    assert "tests/acceptance/test_results_006.py" in g["results"] and "tests/acceptance/test_results_005.py" in g["results"]
    assert not any(p.endswith("test_results_006b.py") for p in g["results"])
    assert g["closure"] == ["tests/acceptance/test_results_006b.py::test_closure_edits_are_listed",
                            "tests/acceptance/test_results_006b.py::test_the_listed_engine_files_are_the_engine_files_edited"]
    assert ACC.PHASE_FUNCS["unchanged"] is ACC.phase_unchanged


def test_the_unchanged_phase_passes_only_with_its_groups_and_spec_001s_claims_reading(monkeypatch, tmp_path):
    """The phase's verdict: every group passing (0 failures and errors, every skip listed) and the claims reading ok.
    The groups and the reading are stubbed; a planted failing group, and a planted not-ok reading, each fail it."""
    import types
    import acceptance_003e as E
    seen = []
    monkeypatch.setattr(A3, "tree_dirty", lambda: False)
    monkeypatch.setattr(ACC, "finish", lambda run, payload, budget=None: seen.append(payload))
    monkeypatch.setattr(ACC, "start", lambda phase, dev: types.SimpleNamespace(phase=phase))
    monkeypatch.setattr(ACC, "unchanged_groups", lambda: {"unit": ["x"], "parity": ["y"]})
    for groups_ok, reading_ok, want in ((True, True, "pass"), (False, True, "fail"), (True, False, "fail")):
        monkeypatch.setattr(E, "unchanged_verdict", lambda groups, ok=groups_ok: (ok, []))
        monkeypatch.setattr(ACC.A6, "claims_reading", lambda path=None, ok=reading_ok: {
            "ok": ok, "checks_40_of_40": ok, "claims_head": "a" * 40, "closure_changed_since": []})
        monkeypatch.setattr(ACC.A4, "unchanged_group", lambda g, paths, tmp: {"passed": 1, "failed": 0}, raising=False)
        ACC.phase_unchanged(types.SimpleNamespace(dev=True))
        assert seen[-1]["status"] == want and seen[-1]["claims"]["ok"] is reading_ok
