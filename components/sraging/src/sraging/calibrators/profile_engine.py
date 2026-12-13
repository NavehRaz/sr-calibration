"""`profile_engine`: sraging's own profile estimator on the engine (spec 006b; FR-003, FR-006; research R1, R5, R6;
data-model "Configuration", "The FitResult"). Registered on import as `profile_engine@1.0.0` since G3 passed (T043,
Dl; `registry.CALIBRATOR_MODULES`), non-default (FR-003): selected by name.

THE J CONFIGURATION (T023), `fit(cohort)`: the walker (`sraging.inference.walker`) at numerics "v1" on
`GridPolicy("jax2-1.0.1")`, every stage of `sraging.inference.stages` on (re-fit, inner polish, bracket bisection,
re-centring, widening), exceptions "raise" (J's `_strict()`) and ll_source "memo". Its FitResult is built as
`profile_jax2.fit_result` builds J's:
- theta-hat: the re-centred point, exp of its exact z (`diagnostics.estimate.theta_z`); `loglik`: the value program's at
  that z (the value memo or one value call), not scipy's `fun` (research R3; a stated difference from J);
- four claims: jax2 1.0.1's `claim_kwargs` of the profile intervals, widened by the frozen `sc_widen_claim` over the
  final archive's extents (`sc_extents(store_z=True)`); `labels.labels`, then box-limited, saturated and widened
  (`claims/shapes.py`, as `profile_jax2.apply_labels`). Negligible labels only the r-bar/eta combination, so it cannot
  fire: no combination claims (FR-010; a recorded constitution X deviation, as for profile_v033);
- `diagnostics`: V's walk diagnostics (verdicts, grid, counters, solver), `profiles` (the final nodes with full z),
  `switches`, `estimate` (theta-hat's z, the best point, the gap, its class, the re-centring moves), `refit`,
  `inner_polish`, `bracket_bisect`, `widening`, `self_consistency` (the extents), `kappa_ends` (walk nodes),
  `floor_report` (J's grid, `floors.report_jax2`), and `leverage`: the engine's own drop-one check in this
  configuration (`sraging.inference.leverage.check_engine`, T029; FR-026), with its LEVERAGE warning and no caveat
  (`LEVERAGE_CAVEAT`: G3's flag and refusal rates do not exceed 003f's null, T044);
- `archive_points`, `gap_nats` (the final archive's best point minus theta-hat's value), provenance naming numerics v1,
  the policy "jax2-1.0.1" and every switch. The gap is measured, not bounded: re-centring moves theta-hat when it
  exceeds 0.01 nats, and the widening, which runs after, can still find a better point. On G3's 85 fits it was at most
  0.0098 nats (T044).
Refused by name, before anything is built: a window (W and H), a hazard (H), heterogeneity (row 007b), entry ages, a
per-row delta, the exactly degenerate free set, any other free set (T026's maps). When every MLE start fails: status
"ok", the seed as theta-hat, `all_starts_failed`, four "none" claims, and the stages, the leverage check and the kappa
ends "not run" with the reason (research R5). An exception: status `error:<Type>`.

THE v033 CONFIGURATION (T012): the v033 configuration's FitResult. `fit_v033(cohort)` runs `sraging.inference.walker` in
`v033_configuration()` on `ParameterMap.identity(cohort)` and maps the walker's `res` exactly as `profile_v033.fit` maps
v0.3.3's (`compat.v033.claims.build`, the labels, the floor report, the leverage check, the six checks, the kappa ends),
so G1 compares like with like: `fit_v033(c).identity_view()` is meant to equal `profile_v033.fit(c).identity_view()`.

What differs from `profile_v033`, all outside `identity_view()` (which drops the name, version, provenance and timings):
- the provenance names the calibrator `profile_engine@1.0.0` in its v033 configuration, and records the configuration
  (numerics, grid policy, the stage switches, exceptions, ll_source);
- the kappa ends come from the walker's own final kappa nodes (`res["profiles"]["kappa"]`), with
  `profile_v033.kappa_ends_v033`'s definition, instead of a capture around v0.3.3's `_repair`;
- the leverage check is still `leverage.check_v033`, called as profile_v033 calls it, so its block names profile_v033's
  refits (the J configuration runs the engine's own, `sraging.inference.leverage.check_engine`, T029).

"""
from __future__ import annotations

import math
import time

import numpy as np

from sraging import provenance, registry
from sraging.calibrators import profile_v033 as _PV
from sraging.compat.v033 import claims as _claims
from sraging.compat.v033 import runtime
from sraging.compat.v033.estimator import box_for
from sraging.engine.grid import GridPolicy
from sraging.errors import UnsupportedOptionError
from sraging.inference import stages, walker
from sraging.inference.coords import ParameterMap
from sraging.labels import labels
from sraging.params import SRParams
from sraging.result import CHECK_CODES, CheckRecord, Claim, FitResult

NAME = "profile_engine"
VERSION = "1.0.0"
KAPPA_MAX = 300.0
LEVELS = (0.95,)
#: the v033 configuration's coordinate order (asserted by the walker)
PARAMS = walker.V033_ORDER
BOX = box_for(KAPPA_MAX)


def v033_configuration() -> walker.Configuration:
    """The walker's v033 configuration (re-exported): v0.3.3's estimator on the engine, G1's target. Never registered."""
    return walker.v033_configuration()


#: Every setting of the v033 configuration, explicit (FR-011): profile_v033's, plus the configuration itself
SETTINGS_V033 = {**_PV.SETTINGS, "box": BOX, "configuration": v033_configuration().summary()}

#: The J configuration (data-model "Configuration"; registered as profile_engine@1.0.0 after G3, T043)
J_CONFIGURATION = walker.Configuration(name="J", numerics="v1", grid=GridPolicy("jax2-1.0.1"),
                                       stages={s: True for s in walker.STAGES}, exceptions="raise", ll_source="memo")
#: Every setting of the J configuration, explicit (FR-011)
SETTINGS = {"kappa_max": KAPPA_MAX, "levels": LEVELS, "box": BOX, "configuration": J_CONFIGURATION.summary(),
            "stage_constants": dict(stages.CONSTANTS), "scheme": "bdf2", "polish": True, "n_profile": 11,
            "claims": "jax2 1.0.1 claim_kwargs, widened by sc_widen_claim over sc_extents(store_z=True) of the final "
                      "archive", "combinations": None, "floor_report": "floors.report_jax2 (profile_jax2, 1.0.1)",
            "pjrt_nproc": 1, "x64": True}
NO_COMBINATIONS = ("profile_engine gives no combination claims (FR-010; a recorded constitution X deviation, as for "
                   "profile_v033); the fit's archive keeps every evaluated point, so a later version can compute them "
                   "from it with no extra solves, but a FitResult does not carry the archive")
#: T044 (C10, FR-026): the J configuration's LEVERAGE flag message carries no caveat. G3's 85 fits had 0 flags and 0
#: refusals, which do not exceed 003f's null (0 and 0 of 26); profile_v033's carries R-9's (`V033_LEVERAGE_CAVEAT`)
LEVERAGE_CAVEAT = None
#: research R5: what does not run when every MLE start fails
ALL_FAILED = "all starts failed"
#: the J configuration's leverage block when every MLE start failed (no theta-hat to check)
LEVERAGE_NOT_RUN = {"label": "not_run", "status": "not run", "reason": ALL_FAILED}


def _not_run():
    return tuple(CheckRecord(c, False, False) for c in CHECK_CODES)


def _checks(cohort, claims, diagnostics, theta_hat, floor_report=None):
    """The six truth-free checks, as profile_v033's `_checks` with the map's box (v0.3.3's)."""
    from sraging.warnings import evaluate
    return evaluate(cohort, claims, diagnostics, theta_hat=None if theta_hat is None else theta_hat.as_dict(),
                    box=BOX, floor_report=floor_report)


def kappa_walk(res) -> dict:
    """The walker's final kappa nodes in the shape `profile_v033.capture_kappa_walk` gives ({fidx, pts: [kappa,
    loglik, nuisance z]}), read from the walker's own full-z nodes: no module patch. {} without a kappa profile."""
    prof = (res.get("profiles") or {}).get("kappa")
    if not prof:
        return {}
    names = list(prof["coords"])
    fidx = [names.index(q) for q in prof["nuisance"]]
    return {"fidx": fidx, "pts": [[v, ll, None if z is None else [z[k] for k in fidx]] for v, ll, z in prof["nodes"]]}


def _spec_v033():
    """The v033 configuration's calibrator record for provenance (never registered)."""
    return registry.CalibratorSpec(name=NAME, version=VERSION, numerics="v033", settings=SETTINGS_V033, fit=fit_v033)


#: the leverage block of a fit whose caller skipped the check (`fit_v033(..., leverage=False)`: a planted-swap or a G2
#: fit, outside G1's comparison; tools/gate_006b.py)
LEVERAGE_SKIPPED = {"label": "not_run", "reason": "skipped: a planted-swap or unit-test fit (outside G1's comparison)"}


def fit_v033(cohort, *, config=None, leverage=True) -> FitResult:
    """Fit one cohort with profile_engine's v033 configuration (v0.3.3's estimator on the engine). `config` runs a
    configuration derived from it instead (G2a's numerics v1, PC1's re-fit; tools/gate_006b.py), mapped the same way;
    `leverage=False` skips the check (LEVERAGE_SKIPPED). The defaults are G1's path."""
    config = v033_configuration() if config is None else config
    if cohort.has_features:
        what = ("entry ages" if cohort.entry is not None else "a fit window" if cohort.window is not None
                else "a per-row delta")
        raise UnsupportedOptionError(what, f"{NAME}'s v033 configuration (v0.3.3's estimator) has no likelihood for "
                                     f"{what}")
    runtime.check()
    g = config.grid.grid(cohort, "bdf2")                          # v0.3.3's solver_grid, through the policy
    delta = cohort.delta                                          # None only for continuous
    grid = {"N": g.N, "dt": g.dt, "tau_max": g.tau_max, "Gtol": g.Gtol, "scheme": g.scheme,
            "sampling_dt": float(delta) if delta else None, "L_km": float(g.L), "dt_ceiling": g.dt_ceiling,
            "policy": g.policy, "policy_version": g.policy_version}
    prov = provenance.collect(_spec_v033(), grid, runtime.state())
    prov["calibrator"]["configuration"] = config.name
    prov["configuration"] = config.summary()
    summary = {"name": cohort.name, "n": cohort.n, "n_deaths": cohort.n_deaths,
               "n_censored": cohort.n_censored, "delta": cohort.delta, "continuous": cohort.continuous}

    t0, c0 = time.perf_counter(), time.process_time()
    try:
        res = walker.fit(ParameterMap.identity(cohort), config, levels=LEVELS, kappa_max=KAPPA_MAX)
    except Exception as ex:  # noqa: BLE001 -- recorded as a status, as profile_v033 does
        return FitResult(
            status=f"error:{type(ex).__name__}", cohort=summary, theta_hat=None, theta_labels={},
            claims=(), loglik=float("nan"), warnings=(), checks=_not_run(),
            diagnostics={"exception": str(ex)[:500]},
            timing={"wall_s": time.perf_counter() - t0, "cpu_s": time.process_time() - c0},
            provenance=prov)
    cpu = time.process_time() - c0

    claim_dicts, diag = _claims.build(res)
    diag["code"] = provenance.code_line(prov) + f"; configuration {config.name}"
    ends = _PV.kappa_ends_v033(kappa_walk(res), BOX)
    if ends is not None:
        diag["kappa_ends"] = ends

    theta = list(res["theta"])
    if len(theta) != len(PARAMS):
        raise AssertionError(f"the walker returned {len(theta)} parameters, expected {len(PARAMS)}")
    theta_labels = {}
    try:
        theta_hat = SRParams(**{p: float(v) for p, v in zip(PARAMS, theta)})
    except ValueError as ex:                                     # e.g. an underflowed seed on failure
        theta_hat = None
        theta_labels["_theta_hat"] = f"theta-hat not representable as SRParams: {ex}"

    bare = tuple(Claim(c["parameter"], c["shape"], c["lower"], c["upper"], c["point"], c["level"],
                       c["n_components"]) for c in claim_dicts)
    lab = labels(bare, theta_hat)
    claims = tuple(Claim(c.parameter, c.shape, c.lower, c.upper, c.point, c.level, c.n_components,
                         lab[c.parameter]) for c in bare)
    theta_labels.update(lab)
    floor_report = None
    if theta_hat is not None:                  # spec 002: per-individual terms at theta-hat, after the fit
        from sraging.floors import report as _floor_report
        floor_report = _floor_report(cohort, theta_hat)
        diag["floor_report"] = floor_report
    from sraging.leverage import check_v033                    # as profile_v033 (T029 replaces it for J)
    from sraging.warnings import V033_LEVERAGE_CAVEAT, leverage_warnings
    diag["leverage"] = (check_v033(cohort, theta_hat, diag, fit_cpu_s=cpu) if leverage
                        else dict(LEVERAGE_SKIPPED))
    warnings, checks = _checks(cohort, claims, diag, theta_hat, floor_report)
    warnings = tuple(warnings) + leverage_warnings(diag["leverage"], caveat=V033_LEVERAGE_CAVEAT)

    return FitResult(
        status="ok", cohort=summary, theta_hat=theta_hat, theta_labels=theta_labels, claims=claims,
        loglik=res.get("loglik"), warnings=tuple(warnings), checks=tuple(checks), diagnostics=diag,
        timing={"wall_s": res.get("wall_s"), "cpu_s": cpu, "compile_s": diag.get("compile_s"),
                "seed_s": diag.get("seed_s"), "mle_s": diag.get("mle_s")},
        provenance=prov)


# ---- the J configuration (T023) -------------------------------------------------------------------------------------

def _spec():
    """The J configuration's calibrator record, registered at the end of this module (T043, after G3)."""
    return SPEC


def _refuse(cohort, hazard, heterogeneity, free):
    """FR-011: every refusal by name, before anything is built."""
    if free is not None:
        f = tuple(free)
        if isinstance(free, (str, bytes)) or not all(isinstance(x, str) for x in f):
            raise UnsupportedOptionError("free", f"free is a set of names (constitution VIII), got {free!r}")
        if "h_ext" in f:
            hazard = True
        elif "het_v" in f:
            heterogeneity = "het_v"
        elif "xc" in f and set(PARAMS) <= set(f):
            raise UnsupportedOptionError("xc", f"{NAME}: the exactly degenerate free set -- xc together with eta, "
                                         f"beta, epsilon and kappa: the likelihood is invariant under (xc, eta, beta, eps, "
                                         f"kappa) -> (c xc, c eta, c beta, c^2 eps, c kappa), so the five are not "
                                         f"identified")
        elif set(f) != set(PARAMS) or len(f) != len(PARAMS):
            raise UnsupportedOptionError("free", f"{NAME} fits {PARAMS}; another free set is a ParameterMap's "
                                         f"(spec 006b T026), got {f}")
    if hazard is not None and hazard is not False:
        raise UnsupportedOptionError("hazard", f"{NAME} fits no external hazard; profile_jax2_h (H) fits h as a "
                                     f"nuisance parameter")
    if heterogeneity is not None:
        raise UnsupportedOptionError("heterogeneity", f"{NAME} fits no heterogeneity: fitting a spread is PHASE_PLAN "
                                     f"row 007b")
    if cohort.entry is not None:
        raise UnsupportedOptionError("entry ages", f"{NAME} does not fit entry ages (no tester arm scores them; spec "
                                     f"006 Not Covered)")
    if cohort.window is not None:
        raise UnsupportedOptionError("window", f"{NAME} does not fit a window; use profile_jax2_w (W, h = 0) or "
                                     f"profile_jax2_h (H, h fitted), which apply the tester's window rule (spec 006)")
    if np.ndim(cohort.delta) == 1:
        raise UnsupportedOptionError("per-row delta", f"{NAME} takes one recording resolution, not a per-row delta")


def _widened_point(claim, ext):
    """The archive point that set a widened upper end (the extents' theta_qmax), or None (profile_jax2's rule)."""
    if not ext or claim.upper is None or not ((claim.widening or {}).get("upper_moved_dex") or 0) > 0:
        return None
    return ext.get("theta_qmax")


def _apply_labels(claims, res, cohort):
    """box-limited, saturated and widened (claims/shapes.py), as `profile_jax2.apply_labels` gives them to the four
    per-parameter claims: each profile's endpoint node read against max(ll_hat, its nodes), a widened upper end at the
    archive point that set it. The text is appended to the label; label_info is the first that applies."""
    import dataclasses
    from sraging.claims import shapes as SH
    ll_hat = float(res["loglik"])
    ext = ((res.get("self_consistency") or {}).get("extents") or {})
    out = []
    for c in claims:
        nodes = ((res.get("profiles") or {}).get(c.parameter) or {}).get("nodes") or []
        ns = [(v, ll, None if z is None else np.asarray(z, float)) for v, ll, z in nodes if np.isfinite(ll)]
        ll_ref = max([ll_hat] + [n[1] for n in ns])
        infos = [SH.box_limited_label(c, ns, ll_ref, BOX, PARAMS,
                                      archive_theta=_widened_point(c, ext.get(c.parameter)))]
        if c.parameter == "kappa" and c.shape == "upper_bound":
            infos.append(SH.saturated_label(c.upper, cohort.n_deaths))
        wt = SH.widened_text(c)
        if wt:
            infos.append({"kind": "widened", "edge": None, "log10_cap_over_floor": None, "regime": None, "text": wt})
        infos = [x for x in infos if x]
        if not infos:
            out.append(c)
            continue
        text = " · ".join([c.label] + [x["text"] for x in infos] if c.label else [x["text"] for x in infos])
        out.append(dataclasses.replace(c, label=text, label_info={k: v for k, v in infos[0].items() if k != "text"}))
    return out


def _j_claims(res, theta_hat, failed):
    """(claims, theta labels): jax2 1.0.1's claim mapping of the walker's intervals, widened (the walker's `claims`),
    with `labels.labels` and each widened claim's record (profile_jax2.fit_result's shape)."""
    if failed:                                             # four "none" claims (research R5)
        kw = stages.claims_profile(dict(zip(PARAMS, res["theta"])), {}, {})
        wb = {}
    else:
        kw, wb = res["claims"], res["stages"]["widening"]
    bare = tuple(Claim(c["parameter"], c["shape"], c.get("lower"), c.get("upper"), c.get("point"), c["level"], 1)
                 for c in kw)
    lab = labels(bare, theta_hat)
    prof = {c["parameter"]: c for c in (wb.get("claims_profile") or [])}
    recs = {r["parameter"]: r for r in (wb.get("widening") or [])}
    out = []
    for c in bare:
        r = recs.get(c.parameter)
        widening = None
        if r is not None and r.get("changed"):
            p = prof.get(c.parameter, {})
            widening = {"claims_profile": {"shape": p.get("shape"), "lower": p.get("lower"), "upper": p.get("upper")},
                        "lower_moved_dex": r.get("lower_moved_dex"), "upper_moved_dex": r.get("upper_moved_dex")}
        out.append(Claim(c.parameter, c.shape, c.lower, c.upper, c.point, c.level, 1, lab[c.parameter],
                         widening=widening))
    return out, lab


def _diagnostics(res, config, prov, failed):
    """The J configuration's diagnostics (data-model "The FitResult")."""
    diag = dict(res.get("diagnostics") or {})
    diag["loglik"] = res.get("loglik")
    diag["dt_ceiling"] = res.get("dt_ceiling")
    diag["code"] = provenance.code_line(prov) + f"; configuration {config.name}"
    diag["switches"] = dict(config.stages)
    diag["exc_counts"] = dict(res.get("exc_counts") or {})
    st = res["stages"]
    for k in ("refit", "inner_polish", "bracket_bisect", "widening"):
        diag[k] = st[k]
    if failed:
        why = f"{ALL_FAILED}: no MLE, so no profile, stage, leverage check or kappa walk (research R5)"
        diag["estimate"] = {"params": list(PARAMS), "theta_z": None,
                            "theta_hat": {p: float(v) for p, v in zip(PARAMS, res["theta"])},
                            "loglik": float("nan"), "loglik_program": None, "best_point": None, "gap_nats": None,
                            "class": None, "recentring": st["recentre"]}
        diag["not_run"] = {"stages": why, "leverage": why, "kappa_ends": why}
        diag["leverage"] = {**LEVERAGE_NOT_RUN, "reason": ALL_FAILED}
        return diag
    sc = res["self_consistency"]
    diag["profiles"] = res["profiles"]                    # the final nodes with full z (research R4)
    diag["self_consistency"] = sc
    best = res.get("archive_best")
    diag["estimate"] = {"params": list(PARAMS), "theta_z": list(res["z_hat"]),
                        "theta_hat": {p: float(v) for p, v in zip(PARAMS, res["theta"])},
                        "loglik": res["loglik"], "loglik_program": res["loglik_program"],
                        "best_point": None if best is None else {
                            "loglik": float(sc["ll_best"]), "z": best["z"],
                            "theta": {p: math.exp(x) for p, x in zip(PARAMS, best["z"])},
                            "program": best["program"], "archive_row": best["row"]},
                        "gap_nats": float(sc["gap_nats"]), "class": sc["stale"], "recentring": st["recentre"]}
    ends = _PV.kappa_ends_v033(kappa_walk(res), BOX)
    if ends is not None:
        diag["kappa_ends"] = box_stopped(ends, kappa_walk(res), (diag.get("grid") or {}).get("kappa") or {})
    return diag


def box_stopped(ends: dict, walk: dict, kgrid: dict) -> dict:
    """The J configuration's kappa ends, also labelled box-limited when the end is its side's outermost node and that
    side's walk stopped at the box ("box_edge"). v0.3.3's walk stops at 1.01 x lo and 0.99 x hi, so `kappa_ends_v033`'s
    1e-9 rule alone never labels a real fit's end (T029; profile_v033 shares that gap, the v033 configuration keeps it
    for G1)."""
    ks = [p[0] for p in (walk or {}).get("pts") or [] if p[2] is not None]
    if not ks:
        return ends
    return {**ends,
            "box_limited_lo": bool(ends["box_limited_lo"] or (kgrid.get("down") == "box_edge"
                                                              and ends["kappa_lo"] == min(ks))),
            "box_limited_hi": bool(ends["box_limited_hi"] or (kgrid.get("up") == "box_edge"
                                                              and ends["kappa_hi"] == max(ks)))}


def fit(cohort, *, hazard=None, heterogeneity=None, free=None) -> FitResult:
    """Fit one cohort with profile_engine's J configuration (module docstring). `hazard`, `heterogeneity` and `free`
    exist to be refused by name (FR-011): this configuration fits the SR four, with no hazard and no heterogeneity."""
    _refuse(cohort, hazard, heterogeneity, free)
    runtime.check()
    config = J_CONFIGURATION
    g = config.grid.grid(cohort, "bdf2")                          # J's grid, through the policy
    delta = cohort.delta
    grid = {"N": g.N, "dt": g.dt, "dt_tail": g.dt_tail, "tau_max": g.tau_max, "Gtol": g.Gtol, "scheme": g.scheme,
            "sampling_dt": float(delta) if delta else None, "L_km": float(g.L), "dt_ceiling": g.dt_ceiling,
            "policy": g.policy, "policy_version": g.policy_version, "mesh": g.summary()["mesh"]}
    prov = provenance.collect(_spec(), grid, runtime.state())
    prov["calibrator"]["configuration"] = config.name
    prov["configuration"] = config.summary()
    summary = {"name": cohort.name, "n": cohort.n, "n_deaths": cohort.n_deaths,
               "n_censored": cohort.n_censored, "delta": cohort.delta, "continuous": cohort.continuous}

    t0, c0 = time.perf_counter(), time.process_time()
    try:
        res = walker.fit(ParameterMap.identity(cohort), config, levels=LEVELS, kappa_max=KAPPA_MAX)
    except Exception as ex:  # noqa: BLE001 -- recorded as a status, as profile_v033's wrapper does
        return FitResult(
            status=f"error:{type(ex).__name__}", cohort=summary, theta_hat=None, theta_labels={},
            claims=(), loglik=float("nan"), warnings=(), checks=_not_run(),
            diagnostics={"exception": str(ex)[:500]},
            timing={"wall_s": time.perf_counter() - t0, "cpu_s": time.process_time() - c0},
            provenance=prov)
    cpu = time.process_time() - c0
    failed = (res.get("diagnostics") or {}).get("error") == ALL_FAILED

    theta = list(res["theta"])
    if len(theta) != len(PARAMS):
        raise AssertionError(f"the walker returned {len(theta)} parameters, expected {len(PARAMS)}")
    theta_labels = {}
    try:
        theta_hat = SRParams(**{p: float(v) for p, v in zip(PARAMS, theta)}, time_unit=cohort.time_unit)
    except ValueError as ex:                                     # e.g. an underflowed seed on failure
        theta_hat = None
        theta_labels["_theta_hat"] = f"theta-hat not representable as SRParams: {ex}"
    diag = _diagnostics(res, config, prov, failed)
    claims, lab = _j_claims(res, theta_hat, failed)
    theta_labels.update(lab)
    if not failed and theta_hat is not None:
        claims = _apply_labels(claims, res, cohort)
    floor_report = None
    if theta_hat is not None:                  # on J's grid, after the fit
        from sraging.calibrators import profile_jax2 as _PJ
        from sraging.floors import report_jax2
        floor_report = report_jax2(cohort, theta_hat, "profile_jax2", port=_PJ.PORTS["1.0.1"])
        diag["floor_report"] = floor_report
    if not failed:                             # FR-026 (T029): the engine's own check, after the fit, never altering it
        from sraging.inference.leverage import check_engine
        diag["leverage"] = check_engine(cohort, theta_hat, diag, config=config, fit_cpu_s=cpu, version=VERSION)
    gap = None if failed else float(res["self_consistency"]["gap_nats"])
    from sraging.warnings import evaluate, leverage_warnings
    warnings, checks = evaluate(cohort, tuple(claims), diag,
                                theta_hat=None if theta_hat is None else theta_hat.as_dict(), box=BOX,
                                floor_report=floor_report, gap_nats=gap)
    warnings = tuple(warnings) + leverage_warnings(diag["leverage"], caveat=LEVERAGE_CAVEAT)
    st = res["stages"]
    mechanisms = None if failed else {
        "refit": {"fired": bool(st["refit"].get("fired")), "rounds": int(st["refit"].get("n_refit") or 0)},
        "recentred": bool(st["recentre"].get("moved")),
        "inner_polish_improved": int(st["inner_polish"].get("n_improved") or 0),
        "bisect_nodes": int(st["bracket_bisect"].get("n_nodes") or 0), "N": g.N,
        "n_fallback": int(diag.get("n_fallback") or 0),
        "widened": [r["parameter"] for r in (st["widening"].get("widening") or []) if r.get("changed")]}
    return FitResult(
        status="ok", cohort=summary, theta_hat=theta_hat, theta_labels=theta_labels, claims=tuple(claims),
        loglik=res.get("loglik"), warnings=warnings, checks=tuple(checks), diagnostics=diag,
        timing={"wall_s": res.get("wall_s"), "cpu_s": cpu, "compile_s": diag.get("compile_s"),
                "seed_s": diag.get("seed_s"), "mle_s": diag.get("mle_s")},
        provenance=prov, mechanisms=mechanisms, gap_nats=gap, archive_points=int(res["archive_points"]),
        combinations={"on": False, "cost_s": 0.0, "order": [], "order_source": NO_COMBINATIONS})


#: spec 006b T043: registered after G3 passed (Dl), non-default (FR-003)
SPEC = registry.CalibratorSpec(name=NAME, version=VERSION, numerics="v1", settings=SETTINGS, fit=fit)
registry.register(SPEC, current=True)
