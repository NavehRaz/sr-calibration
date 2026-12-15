"""`sraging fit-cohort` (T034; contracts/cli.md), and spec 005's `fit-set` and `clean` (specs/005-data-plots-cli/
contracts/cli.md); spec 008's `--version`, cost line, data fingerprint and profile_engine provenance line
(specs/008-interface-release/contracts/cli.md).

fit-cohort's exit codes: 0 fit completed (warnings may have fired) | 2 usage error | 3 CSV refused | 4 unsupported
calibrator, option or runtime | 5 the fit failed (status error:*; JSON still written if requested).
fit-set and clean: 0 ok | 2 usage or a refused option | 3 data refused | 4 a fit failed (fit-set) | 5 other.
"""
from __future__ import annotations

import argparse
import dataclasses
import math
import sys

_DELTA_WHY = ("delta (the recording resolution) changes how every death is scored: with it, a death "
              "counts as happening somewhere inside its recording interval; without it, at exactly that "
              "age. Pass --delta D in the ages' units, or --continuous if the ages are exact times.")


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        if "--delta" in message or "--continuous" in message:
            message = f"{message}\n{_DELTA_WHY}"
        super().error(message)


def build_parser() -> argparse.ArgumentParser:
    from sraging import registry
    import sraging
    p = _Parser(prog="sraging", description="The SR (saturating-removal) ageing model.")
    p.add_argument("--version", action="version", version=f"sraging {sraging.__version__}")
    sub = p.add_subparsers(dest="command", required=True, parser_class=_Parser)
    f = sub.add_parser("fit-cohort", help=f"fit one cohort (default calibrator {registry.DEFAULT})",
                       description=f"Fit one survival cohort (CSV: age, event) with a calibrator (default "
                                   f"{registry.DEFAULT}). See docs/user/tutorial.md and docs/user/prepare-data.md.")
    f.add_argument("--csv", required=True, help="two columns: age, event (1 death, 0 right-censored)")
    g = f.add_mutually_exclusive_group(required=True)
    g.add_argument("--delta", type=float, help="recording resolution, in the ages' units (> 0)")
    g.add_argument("--continuous", action="store_true", help="the ages are exact, continuous times")
    f.add_argument("--json", help="also write the full FitResult as JSON here")
    f.add_argument("--name", help="cohort label (default: the CSV file name)")
    f.add_argument("--time-unit", default="input units", help="label for theta-hat's time unit")
    f.add_argument("--window", nargs=2, type=float, metavar=("LO", "HI"),
                   help="fit the time range [LO, HI] (HI may be inf), as the tester's window rule applies it; only "
                        "profile_jax2_w (h = 0) and profile_jax2_h (h fitted) fit a window")
    f.add_argument("--calibrator", default=registry.DEFAULT, help=f"NAME[@VERSION] (default {registry.DEFAULT}; also "
                                                                    "profile_jax2_h, profile_jax2_w (fits a window), "
                                                                    "profile_v033, profile_engine (opt-in))")
    cg = f.add_mutually_exclusive_group()
    cg.add_argument("--combinations", choices=("lead", "all"), default=None,
                    help="jax2 calibrators: 'lead' (the default, the frozen lead group) or 'all' (all six); "
                         "profile_v033 and profile_engine give none")
    cg.add_argument("--no-combinations", action="store_true",
                    help="skip the combination claims (jax2 calibrators; profile_v033 and profile_engine give none)")
    _add_fit_set(sub)
    _add_clean(sub)
    _add_compare(sub)
    for mod in _plugins():
        mod.add_parser(sub)
    return p


def _add_compare(sub):
    """spec 008 FR-011 (research R11): a thin wrapper over spec 007's sraging.compare.compare."""
    from sraging.compare.scope import EXPERIMENTAL_LINE
    q = sub.add_parser("compare", help="compare a treated arm with its own control (experimental)",
                       description=f"{EXPERIMENTAL_LINE.replace(' (spec 007)', '')}. Reads both CSVs as cohorts with "
                                   "the same data options, calls "
                                   "sraging.compare.compare and prints its decision, effects and coverage label; "
                                   "--json writes the ComparisonResult.")
    q.add_argument("--control", required=True, help="the control's CSV (age, event)")
    q.add_argument("--arm", required=True, help="the treated arm's CSV (age, event)")
    g = q.add_mutually_exclusive_group(required=True)
    g.add_argument("--delta", type=float, help="recording resolution, in the ages' units (> 0), for both cohorts")
    g.add_argument("--continuous", action="store_true", help="the ages are exact, continuous times")
    q.add_argument("--time-unit", required=True, help="the ages' unit, for both cohorts")
    q.add_argument("--window", nargs="+", type=float, required=True, metavar="T",
                   help="T0 [T1]: the treatment window; T1 omitted for an open window, T0 0 for chronic")
    q.add_argument("--mode", choices=("joint", "fixed"), default="joint",
                   help="joint (the default: the control's parameters fitted with the arm) or fixed (held at the "
                        "control-alone fit, as ITP recal)")
    q.add_argument("--json", help="write the ComparisonResult JSON here")


def _main_compare(args) -> int:
    """`sraging compare`: two Cohorts, sraging.compare.compare, the decision printed, the result written (FR-011)."""
    import sraging.compare as C
    from sraging.cohort import Cohort
    from sraging.compare.scope import EXPERIMENTAL_LINE, scoped
    from sraging.errors import CohortDataError, CohortSpecError, UnsupportedOptionError
    w = args.window
    if len(w) > 2 or (len(w) == 2 and not w[1] > w[0]):
        build_parser().error(f"argument --window: give T0 or T0 T1 with T1 > T0, got {' '.join(f'{x:g}' for x in w)}")
    window = (w[0], w[1] if len(w) == 2 else None)
    try:
        import os
        cohorts = [Cohort.from_csv(path, delta=args.delta, continuous=args.continuous, time_unit=args.time_unit,
                                   name=os.path.splitext(os.path.basename(path))[0])      # each named by its file stem
                   for path in (args.control, args.arm)]
    except (CohortDataError, CohortSpecError, OSError) as ex:
        print(f"sraging: CSV refused: {ex}", file=sys.stderr)
        return 3
    print(EXPERIMENTAL_LINE, flush=True)
    try:
        res = C.compare(cohorts[0], cohorts[1], window=window, mode=args.mode)
    except UnsupportedOptionError as ex:
        print(f"sraging: {ex}", file=sys.stderr)
        return 4
    except Exception as ex:  # noqa: BLE001 -- reported by name, exit 5
        print(f"sraging: the comparison failed: {type(ex).__name__}: {ex}", file=sys.stderr)
        return 5
    dec = res.decision or {}
    om = dec.get("omnibus") or {}
    print(f"decision: {dec.get('verdict')} · selected {', '.join(dec.get('selected') or []) or 'none'} · "
          f"equivalence group {', '.join(dec.get('equivalence_group') or []) or 'none'}")
    print(f"omnibus: Lambda {_fmt(om.get('Lambda'))} on {om.get('df')} df, p {_fmt(om.get('p'))} "
          f"({scoped(om.get('calibration_source') or 'not measured')})")
    for e in res.effects or []:                # compare.claims.effect_claim: delta = log m, ends in delta
        print(f"effect delta_{e.get('direction')}: {e.get('shape')} [{_fmt(e.get('lo')) or 'box'}, "
              f"{_fmt(e.get('hi')) or 'box'}] (delta-hat {_fmt(e.get('delta_hat'))}, m {_fmt(e.get('m_hat'))}; box "
              f"null {_fmt((e.get('null_box') or [None])[0])} to {_fmt((e.get('null_box') or [None, None])[1])}) "
              f"{e.get('label') or ''}".rstrip())
    print(f"coverage: {scoped(res.coverage)}")
    if args.json:
        res.to_json(args.json)
        print(f"-> {args.json}")
    return 0 if res.status == "ok" else 5


#: spec 008's subcommands defined by their own modules: each module has add_parser(subparsers) and main(args) -> int
#: (contracts/cli.md). A module not built yet is absent from the parser; any other import error propagates.
SUBCOMMAND_MODULES = {"check": "sraging.check", "report": "sraging.report"}


def _plugins() -> list:
    import importlib
    out = []
    for name in SUBCOMMAND_MODULES.values():
        try:
            m = importlib.import_module(name)
        except ModuleNotFoundError as ex:
            if ex.name != name:
                raise
            continue
        if hasattr(m, "add_parser"):
            out.append(m)
    return out


def _add_input(q, *, cage):
    src = q.add_mutually_exclusive_group(required=True)
    src.add_argument("--csv", help="one long CSV (columns age/death times, event/events, and the cohort column)")
    src.add_argument("--dir", help="a directory of CSVs (one cohort per file, named by its stem, unless --cohort-col)")
    g = q.add_mutually_exclusive_group(required=True)
    g.add_argument("--delta", type=float, help="recording resolution, in the ages' units (> 0)")
    g.add_argument("--continuous", action="store_true", help="the ages are exact, continuous times")
    q.add_argument("--time-unit", required=True, help="the ages' unit, passed into every cohort read (FR-009)")
    q.add_argument("--cohort-col", help="the column naming each row's cohort")
    if cage:
        q.add_argument("--cage-col", required=True, help="the column naming each row's cage")


def _add_fit_set(sub):
    from sraging import registry
    q = sub.add_parser("fit-set", help="fit every cohort of a set, one spawned process per fit",
                       description="Fit each cohort of a long CSV or a directory in its own process, W at a time; "
                                   "results do not depend on W.")
    _add_input(q, cage=False)
    q.add_argument("--calibrator", default=registry.DEFAULT, help=f"NAME[@VERSION] (default {registry.DEFAULT})")
    q.add_argument("--window", nargs=2, type=float, metavar=("LO", "HI"),
                   help="fit every cohort on [LO, HI] (HI may be inf); profile_jax2_w or profile_jax2_h")
    q.add_argument("--workers", type=int, default=1, help="processes at a time (default 1); provenance only")
    q.add_argument("--out", required=True, help="writes <cohort>.json, summary.csv and run.json here")


def _add_clean(sub):
    q = sub.add_parser("clean", help="the MAD cage cleaning: flags, removes only with --drop",
                       description="Judge each cage against the others of its cohort (sraging.cleaning). Writes "
                                   "cleaning.csv and cleaning.json; a cleaned set only with --drop.")
    _add_input(q, cage=True)
    q.add_argument("--k", type=float, required=True, help="the radius in robust sigmas (required: no default)")
    q.add_argument("--axes", choices=("both", "median"), default="both", help="'median': judge on the median alone")
    q.add_argument("--floors", help="PHI_ML,PHI_ST given (default: pooled over cohorts with >= --min-cages cages)")
    q.add_argument("--min-cages", type=int, default=10, help="cages a cohort needs to enter the pooled floors")
    q.add_argument("--spread-by", metavar="COLUMN",
                   help="pool the own-spread null over the cohorts sharing this design column's value (default: "
                        "every cohort)")
    q.add_argument("--seed", type=int, required=True, help="the noise baseline's seed (required)")
    q.add_argument("--out", required=True, help="writes cleaning.csv and cleaning.json here")
    q.add_argument("--drop", action="store_true", help="also write cleaned/<cohort>.csv without the flagged cages")


def _fit(cohort, calibrator, version, combinations=None):
    import sraging
    return sraging.fit_cohort(cohort, calibrator=calibrator, version=version, combinations=combinations)


def _fmt(v):
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "" if v is None else repr(v)
    return f"{v:.5g}"


def _print_result(r, args, out):
    from sraging.calibrators.profile_v033 import REFERENCE_COST_SECONDS as cost
    import sraging
    c = r.cohort
    res = "continuous" if c.get("continuous") else f"delta={c.get('delta'):g}"
    cal = r.provenance.get("calibrator", {})
    if cal.get("name") == "profile_v033":
        cost_text = (f"reference cost median {cost['median']:.0f} CPU-s, range {cost['min']:.0f}–{cost['max']:.0f} "
                     f"CPU-s")
    else:                              # spec 003: the calibrator's own measured cost (no declared reference cost)
        cost_text = f"fit cost {_fmt(r.timing.get('cpu_s'))} CPU-s (measured)"
    win = (r.diagnostics or {}).get("window") or {}
    fitted = (f" as given · fitted on the window: {win['n_rows_kept']} rows, {win['n_deaths_fitted']} deaths"
              if win.get("n_rows_kept") is not None and win.get("n_deaths_fitted") is not None else "")   # T069 R10
    print(f"sraging {sraging.__version__} · calibrator {cal.get('name')}@{cal.get('version')} · "
          f"n={c['n']} ({c['n_deaths']} deaths, {c['n_censored']} censored){fitted} · {res} · {cost_text}",
          file=out)
    th = r.theta_hat.as_dict() if r.theta_hat is not None else {}
    shapes = [_shape_column(cl) for cl in r.claims]                         # T069 R06: as the report reads them
    w = max([12] + [len(s) for s in shapes])
    print(f"{'parameter':10s} {'claim':{w}s} {'theta-hat':>12s} {'lower':>12s} {'upper':>12s}  label",
          file=out)
    for cl, shape in zip(r.claims, shapes):
        print(f"{cl.parameter:10s} {shape:{w}s} {_fmt(th.get(cl.parameter, cl.point)):>12s} {_fmt(cl.lower):>12s} "
              f"{_fmt(cl.upper):>12s}  {cl.label}", file=out)
    print(f"loglik {r.loglik!r}  (wall {_fmt(r.timing.get('wall_s'))} s, cpu {_fmt(r.timing.get('cpu_s'))} s)",
          file=out)
    wl = window_line(r)
    if wl:
        print(wl, file=out)
    _print_jax2(r, out)
    if cal.get("name") == "profile_v033":       # spec 003 FR-018
        print("note: " + sraging.NO_COMBINATIONS_NOTE.format(name="profile_v033"), file=out)
    for w in r.warnings:
        print(f"WARNING {w.code} {w.message}", file=out)
    print("checks: " + " ".join(f"{k.code}={'ran' if k.ran else 'NOT-RUN'}/{'fired' if k.fired else 'quiet'}"
                                for k in r.checks), file=out)
    if r.status != "ok":
        print(f"RESULT FAILED — {r.status}: {r.diagnostics.get('exception', '')}", file=out)
    elif r.all_starts_failed:
        print("RESULT FAILED — every optimiser start failed (D-015): v0.3.3 still reports status ok with four "
              "`none` claims, but nothing here is an estimate", file=out)
    elif r.clean:
        print("RESULT ok — no warnings fired", file=out)
    elif r.warnings:
        print(f"RESULT ok — {len(r.warnings)} WARNING(S): {', '.join(w.code for w in r.warnings)} — read "
              f"before using these numbers", file=out)
    elif r.leverage_not_run:
        print("RESULT ok — the leverage check NOT RUN (this result was written before spec 003f)", file=out)
    else:
        print("RESULT ok — warning checks NOT RUN — this result has not been checked for the known "
              "v0.3.3 failure signatures", file=out)
    print(provenance_line(r), file=out)


def _shape_column(cl) -> str:
    """The claims table's shape column (T069 R06): `sraging.check.shape_reading` on the claim, as the report's."""
    from sraging.check import shape_reading
    d = cl.to_dict() if hasattr(cl, "to_dict") else dict(vars(cl))
    return shape_reading(d)


def provenance_line(r) -> str:
    """The run's provenance line. For profile_engine, whose J grid has no single dt (dt and dt_ceiling are None), the
    grid's policy and mesh summary are printed instead ([T-ENGINE-CLI-PROVENANCE], spec 008 FR-013); every other
    calibrator's line is unchanged."""
    p = r.provenance
    pk, g = p.get("package", {}), p.get("grid", {})
    sha = str(pk.get("git_sha"))
    sha = sha[:12] if all(ch in "0123456789abcdef" for ch in sha) else sha      # T069 R09: never cut a reason
    head = (f"provenance: sraging {pk.get('version')} @ {sha}"
            f"{' (dirty)' if pk.get('dirty') else ''} · numerics {p.get('numerics')} · engine {p.get('engine')} · ")
    if (p.get("calibrator") or {}).get("name") == "profile_engine" and g.get("policy"):
        m = g.get("mesh") or {}
        if m.get("kind") == "graded":
            mesh = (f"graded mesh {m.get('n_nodes')} nodes, dt {_fmt(m.get('dt_min'))} to {_fmt(m.get('dt_max'))}, "
                    f"tau_end {_fmt(m.get('tau_end'))}")
        elif m.get("kind") == "uniform":
            mesh = f"uniform mesh dt {_fmt(m.get('dt'))}"
        else:
            mesh = "mesh not recorded"
        return (head + f"grid N={g.get('N')} · grid policy {g.get('policy')} (v{g.get('policy_version')}) · {mesh} · "
                       f"tau_max={g.get('tau_max')}")
    return head + (f"grid N={g.get('N')} dt={g.get('dt')} tau_max={g.get('tau_max')} "
                   f"dt_ceiling={g.get('dt_ceiling')}")


#: spec 008 FR-013, research R12: measured costs on the public example, written from P2's records
COSTS_RESOURCE = "data/costs_008.json"
NOT_MEASURED = "cost: not measured for this calibrator and mode"
_MODE_TEXT = {"none": "without combinations", "lead": "with lead combinations", "all": "with all combinations"}


def _load_costs() -> dict:
    import importlib.resources
    import json
    try:
        return json.loads(importlib.resources.files("sraging").joinpath(COSTS_RESOURCE).read_text())
    except (FileNotFoundError, OSError, ValueError):
        return {"entries": []}


def cost_line(name: str, version: str, mode: str, costs: dict) -> str:
    """The line printed before a fit: the measured cost of `name@version` in combinations `mode` ("none", "lead",
    "all") on the public example, or that it is not measured (a prediction for another cohort is not a measurement)."""
    want = f"{name}@{version}"
    e = next((x for x in costs.get("entries") or () if x.get("calibrator") == want and x.get("combinations") == mode),
             None)
    if e is None:
        return NOT_MEASURED
    return (f"cost: {want} {_MODE_TEXT[mode]} took {e['cpu_s']:,.0f} CPU-s ({e['wall_s'] / 60.0:.0f} min) on "
            f"{e['cohort']} (n {e['n']}, {e['host']}); your cohort's cost depends on its data and your machine, not "
            f"mainly on its size.")


def _combinations_mode(name: str, combos) -> str:
    """The combinations mode a fit-cohort call runs: none for calibrators without combinations or --no-combinations,
    lead by default for the jax2 calibrators."""
    if name in NO_COMBINATIONS or combos is False:
        return "none"
    return combos or "lead"


#: spec 006 (FR-024): profile_v033 runs its own leverage check; a v033 result without the block predates it
V033_LEVERAGE_LINE = "leverage: NOT RUN (a profile_v033 result written before spec 006)"
#: calibrators that give no combination claims: a combination flag is ignored with a note (spec 003 FR-018; 006b)
NO_COMBINATIONS = ("profile_v033", "profile_engine")


def window_refused(calibrator: str):
    """Spec 006 FR-012: why `calibrator` ("NAME[@VERSION]") cannot fit a window, or None when it can (profile_jax2_w,
    and profile_jax2_h from 1.0.1) or is not registered (the fit names that)."""
    from sraging import registry
    from sraging.calibrators import profile_jax2 as PJ
    from sraging.errors import UnknownCalibratorError
    name, _, version = calibrator.partition("@")
    try:
        spec = registry.get(name, version or None)
    except UnknownCalibratorError:
        return None
    if spec.name in PJ.WINDOW_FITTERS and spec.version != "1.0.0":
        return None
    return (f"{spec.name}@{spec.version} does not fit a window; use profile_jax2_w (h = 0) or profile_jax2_h "
            "(h fitted), which apply the tester's window rule")


def window_line(r):
    """The report's window line (spec 006, contracts/cli.md): the window used, the hi mapping, the rows dropped below
    lo and the deaths the window's edge censored; None for a fit with no window."""
    w = (r.diagnostics or {}).get("window")
    if not w:
        return None
    lo, hi = w["window_eff"]
    given = ", ".join(x if isinstance(x, str) else f"{x:g}" for x in w["window_given"])
    mapped = f"; hi = inf mapped to {w['hi_used']:g}" if w.get("hi_mapped_from") else ""
    return (f"window: [{lo:g}, {hi:g}] used (given [{given}]{mapped}) · {w['n_dropped_below_lo']} row(s) dropped "
            f"below lo · {w['n_deaths_censored']} death(s) censored at the window's edge "
            f"({w['n_censored_at_hi_eff']} record(s) at hi_eff)")


def _leverage_line(r):
    """Spec 003f: the leverage check's one line for a jax2 result, since spec 006 (FR-024) for profile_v033's own and
    since spec 006b for profile_engine's (`inference.leverage.check_engine`, the same block); a result without the
    block says it was not run ("no warnings fired" must not read as "the leverage check passed"); None for anything
    else."""
    name = ((r.provenance or {}).get("calibrator") or {}).get("name")
    v033 = name == "profile_v033"
    if (r.provenance or {}).get("numerics") != "jax2" and name not in ("profile_v033", "profile_engine"):
        return None
    b = (r.diagnostics or {}).get("leverage")
    if b is None:
        return V033_LEVERAGE_LINE if v033 else "leverage: NOT RUN (result written before spec 003f)"
    c = b.get("cost") or {}
    share = c.get("share_of_fit")
    cost = f"cost {_fmt(c.get('cpu_s'))} s CPU" + (f" ({share:.0%} of the fit)" if share is not None else "")
    g = b.get("gap_sd") or {}
    gap = f"; gap/sd {_fmt(g.get('g'))} > 2 (an isolated latest death)" if g.get("flagged") else ""
    d, ra = b.get("dropped"), b.get("ratios")
    if not d or not ra:
        return f"leverage: {b.get('label')} -- {b.get('reason')}{gap}; {cost}"
    q = {k: (ra.get(k) or {}).get("ratio") for k in ("eta_over_eps", "rbar_over_eta", "eta", "epsilon")}
    kind = "death" if d.get("event") == 1 else "censored"
    start = {"mle_stage": "the MLE stage", "warm": "the warm start"}.get((b.get("refit") or {}).get("start"), "?")
    tie = f", tied with {b['n_tied_top'] - 1} more" if (b.get("n_tied_top") or 1) > 1 else ""
    return (f"leverage: {b.get('label')} -- dropped row {d.get('row')} (age {d.get('age'):g}, {kind}{tie}); "
            f"eta/eps {_fmt(q['eta_over_eps'])}x, rbar/eta {_fmt(q['rbar_over_eta'])}x, eta {_fmt(q['eta'])}x, "
            f"eps {_fmt(q['epsilon'])}x; refit gains {_fmt(b.get('delta_total'))} nats (by {start}){gap}; {cost}")


def _print_jax2(r, out):
    """Spec 003 (contracts/cli.md): what only a jax2 fit has, and its notes; for profile_v033 only its leverage line
    (its own check since spec 006)."""
    line = _leverage_line(r)
    if line is not None:
        print(line, file=out)
    for n in (r.diagnostics or {}).get("notes") or []:        # spec 003b: notes are not warnings
        if n.get("code") != "SHARP_COHORT_LIMIT":              # printed on the DT_RULE line (spec 003g N2)
            print(f"note: {n.get('message')}", file=out)
    if ((r.provenance or {}).get("calibrator") or {}).get("name") == "profile_engine":
        _print_engine(r, out)
        return
    if r.mechanisms is None and r.nuisance is None:
        return
    assumption = (r.diagnostics or {}).get("assumptions")
    if assumption:
        print(f"note: {assumption}", file=out)
    if r.nuisance is not None:
        n = r.nuisance
        print(f"external hazard (nuisance, not scored): h={_fmt(n.get('h_ext'))} per time unit, "
              f"h*L={_fmt(n.get('hL'))}, ExtH={_fmt(n.get('ExtH'))}", file=out)
    m = r.mechanisms or {}
    bf, dtf = m.get("basin_refit") or {}, m.get("dt_floor") or {}
    print(f"mechanisms: N={m.get('N')} · basin re-fit {'fired (' + str(bf.get('rounds')) + ' rounds)' if bf.get('fired') else 'not fired'}"
          f" · censor-tie relabel {m.get('relabelled_rows', 0)} rows · floored dt {'binds' if dtf.get('binds') else 'no'}"
          f" · widened {', '.join(m.get('widened') or []) or 'none'} · Nelder-Mead fallbacks {m.get('n_fallback', 0)}",
          file=out)
    rule = ((r.diagnostics or {}).get("dt_floor") or {}).get("grid_rule") or {}
    if rule.get("dt_in_scope"):                                # spec 003g FR-013
        print(f"DT_RULE: in scope (CV_c {rule.get('cv_c'):.4g} < 0.05); dt capped at CV/80", file=out)
        for n in (r.diagnostics or {}).get("notes") or []:
            if n.get("code") == "SHARP_COHORT_LIMIT":
                print(f"  limits in this regime: {n.get('message')}", file=out)
    from sraging.claims.combinations import KEYS
    co = r.combinations or {}
    if not co.get("on"):
        print("combination claims: off", file=out)
    else:
        lead, n = co.get("lead_group") or [], len(co.get("order") or [])
        which = (f"the lead group: {', '.join(lead)}; --combinations all adds the other {len(KEYS) - len(lead)}"
                 if co.get("mode") == "lead" else f"all {n}")
        ratio = co.get("ratio_to_fit")
        print(f"combination claims ({which}): {_fmt(co.get('cost_s'))} CPU-s"
              f"{f' ({ratio:.2g}x the fit)' if ratio else ''}; order {co.get('order_source')}", file=out)
    lc = co.get("combination_claims_contradicted") or []
    if lc:
        ends = ", ".join(f"{x['parameter']} {x['side']}" for x in lc)
        print(f"note: the later walks evaluated points beyond {len(lc)} lead claim end(s) within the threshold "
              f"({ends}); the lead claims are the default fit's, unchanged", file=out)
    pc = co.get("param_claims_contradicted") or []
    if pc:
        ends = ", ".join(f"{x['parameter']} {x['side']}" for x in pc)
        print(f"note: the combination walks evaluated points beyond {len(pc)} per-parameter claim end(s) within the "
              f"threshold ({ends}); the per-parameter claims are the port's, unchanged", file=out)
    lsr, bl = (r.diagnostics or {}).get("L_SR") or {}, (r.diagnostics or {}).get("box_lsr") or {}
    if lsr.get("L_SR"):
        sym = {"eta": "eta*L^2", "beta": "beta*L", "epsilon": "eps*L", "kappa": "kappa", "h": "h*L"}
        print(f"L_SR = {_fmt(lsr['L_SR'])} {lsr.get('time_unit') or ''} (the SR mean lifetime at theta-hat); box in "
              f"L_SR units: " + ", ".join(f"{sym[p]} in [{_fmt(v[0])}, {_fmt(v[1])}]" for p, v in bl.items() if p in sym),
              file=out)
    _print_gap(r, out)


def _print_engine(r, out):
    """Spec 006b (contracts/cli.md): profile_engine's stages, its no-combinations note and the gap (its leverage line
    is `_leverage_line`'s)."""
    import sraging
    m = r.mechanisms
    if m is not None:
        rf = m.get("refit") or {}
        refit = f"fired ({rf.get('rounds')} rounds)" if rf.get("fired") else "not fired"
        widened = ", ".join(m.get("widened") or []) or "none"
        recentred = "re-centred" if m.get("recentred") else "not re-centred"
        print(f"mechanisms: N={m.get('N')} · re-fit {refit} · {recentred}"
              f" · inner polish improved {m.get('inner_polish_improved', 0)}"
              f" · bisected nodes {m.get('bisect_nodes', 0)} · widened {widened}"
              f" · Nelder-Mead fallbacks {m.get('n_fallback', 0)}", file=out)
    print("note: " + sraging.NO_COMBINATIONS_NOTE.format(name="profile_engine"), file=out)
    _print_gap(r, out)


def _print_gap(r, out):
    if r.gap_nats:
        print(f"gap: the best point the fit evaluated beats theta-hat by {r.gap_nats:.3g} nats "
              f"({'above' if r.gap_nats > 1.92 else 'below'} the 1.92-nat threshold)", file=out)


def main(argv=None) -> int:
    from sraging.errors import (CohortDataError, CohortSpecError, RuntimeConfigError,
                                UnknownCalibratorError, UnsupportedOptionError)
    from sraging.cohort import Cohort

    args = build_parser().parse_args(argv)
    if args.command in SUBCOMMAND_MODULES:     # spec 008: check, report
        import importlib
        return importlib.import_module(SUBCOMMAND_MODULES[args.command]).main(args)
    if args.delta is not None and not (math.isfinite(args.delta) and args.delta > 0):
        build_parser().error(f"argument --delta: must be a finite number > 0, got {args.delta!r}")
    if args.command == "compare":
        return _main_compare(args)
    if args.command == "fit-set":
        return _main_fit_set(args)
    if args.command == "clean":
        return _main_clean(args)
    name, _, version = args.calibrator.partition("@")
    why = window_refused(args.calibrator) if args.window else None
    if why:                                    # spec 006 FR-012: before any read or fit
        print(f"sraging: {why}", file=sys.stderr)
        return 4
    try:
        cohort = Cohort.from_csv(args.csv, delta=args.delta, continuous=args.continuous, name=args.name,
                                 window=None if args.window is None else tuple(args.window))
    except (CohortDataError, CohortSpecError, OSError) as ex:
        print(f"sraging: CSV refused: {ex}", file=sys.stderr)
        return 3
    combos = False if args.no_combinations else args.combinations
    if combos is not None and name in NO_COMBINATIONS:
        flag = "--no-combinations" if args.no_combinations else f"--combinations {args.combinations}"
        print(f"note: {flag} ignored: {name} gives no combination claims", file=sys.stderr)
        combos = None
    try:                                       # spec 008 FR-013: the measured cost, before the fit starts
        from sraging import registry
        resolved = registry.get(name, version or None).version
    except Exception:  # noqa: BLE001 -- an unknown calibrator is refused by the fit itself, by name
        resolved = None
    if resolved is not None:
        print(cost_line(name, resolved, _combinations_mode(name, combos), _load_costs()), file=sys.stderr, flush=True)
    try:
        r = _fit(cohort, name, version or None, combos)
    except (UnknownCalibratorError, UnsupportedOptionError, RuntimeConfigError) as ex:
        print(f"sraging: {ex}", file=sys.stderr)
        return 4
    except Exception as ex:  # noqa: BLE001 -- a jax2 calibrator re-raises what the frozen code re-raises
        if str(ex).startswith("REFUSING"):
            print(f"sraging: {ex}", file=sys.stderr)
            return 4
        print(f"sraging: the fit failed on cohort {cohort.name!r}: {type(ex).__name__}: {ex}", file=sys.stderr)
        return 5
    if r.theta_hat is not None and args.time_unit != r.theta_hat.time_unit:
        r = dataclasses.replace(r, theta_hat=dataclasses.replace(r.theta_hat, time_unit=args.time_unit))
    if isinstance(r.cohort, dict):             # spec 008 FR-010: the data fingerprint, written by the CLI only
        from sraging.fingerprint import data_sha256
        sha, unit = data_sha256(cohort.ages, cohort.events, args.time_unit)
        r = dataclasses.replace(r, cohort={**r.cohort, "data_sha256": sha, "data_unit": unit})
    _print_result(r, args, sys.stdout)
    if args.json:
        r.to_json(args.json)
        print(f"-> {args.json}")
    return 0 if r.status == "ok" and not r.all_starts_failed else 5


def _read_set(args, cage_col=None):
    """(CohortSet, None) or (None, exit code 3) after printing why: a refused file, or any refused row."""
    from sraging.cohorts import read_cohorts
    from sraging.errors import CohortDataError, CohortSpecError
    try:
        s, refused = read_cohorts(args.csv or args.dir, delta=args.delta, continuous=args.continuous,
                                  time_unit=args.time_unit, cohort_col=args.cohort_col, cage_col=cage_col,
                                  window=tuple(args.window) if getattr(args, "window", None) else None)
    except (CohortDataError, CohortSpecError, OSError) as ex:
        print(f"sraging: data refused: {ex}", file=sys.stderr)
        return None, 3
    if refused:
        print(f"sraging: data refused: {len(refused)} row(s) cannot be used (fix the file; nothing was skipped):",
              file=sys.stderr)
        for r in refused:
            print(f"  {r.file}:{r.row}: {r.reason}", file=sys.stderr)
        return None, 3
    for n in s.notes:
        print(f"note: {n}", file=sys.stderr)
    return s, None


def _main_fit_set(args) -> int:
    """`sraging fit-set` (FR-021, FR-009): exit 4 when any cohort's fit failed (the others complete)."""
    from sraging.errors import UnknownCalibratorError, UnsupportedOptionError
    from sraging.fitset import fit_set
    if args.workers < 1:
        build_parser().error(f"argument --workers: must be >= 1, got {args.workers}")
    why = window_refused(args.calibrator) if args.window else None
    if why:                                    # spec 006 FR-012: before any read or fit
        print(f"sraging: {why}", file=sys.stderr)
        return 2
    s, code = _read_set(args)
    if s is None:
        return code
    try:
        run = fit_set(s, workers=args.workers, calibrator=args.calibrator, out_dir=args.out)
    except (UnknownCalibratorError, UnsupportedOptionError) as ex:
        print(f"sraging: {ex}", file=sys.stderr)
        return 2
    for f in run.fits:
        print(f"{f.name}: {f.status}" + (f" -- {f.error}" if f.error else f" -> {f.path}"))
    print(f"summary -> {run.summary_path} ({sum(f.status == 'ok' for f in run.fits)} of {len(run.fits)} ok)")
    return 0 if run.status == "ok" else 4


def _main_clean(args) -> int:
    """`sraging clean` (FR-022): the report always; the cleaned set only with --drop."""
    import csv
    import json
    import os
    from dataclasses import fields
    from sraging.cleaning import CageVerdict, clean, drop
    from sraging.errors import CohortDataError, CohortSpecError, UnsupportedOptionError
    if args.csv and not args.cohort_col:
        build_parser().error("argument --cohort-col: required with --csv (the column naming each row's cohort)")
    floors = None
    if args.floors is not None:
        try:
            floors = tuple(float(x) for x in args.floors.split(","))
            assert len(floors) == 2
        except (ValueError, AssertionError):
            build_parser().error(f"argument --floors: PHI_ML,PHI_ST, got {args.floors!r}")
    s, code = _read_set(args, cage_col=args.cage_col)
    if s is None:
        return code
    try:
        report = clean(s, by="cohort", k=args.k, axes=args.axes, floors=floors, min_cages=args.min_cages,
                       spread_by=args.spread_by, seed=args.seed)
    except UnsupportedOptionError as ex:
        print(f"sraging: {ex}", file=sys.stderr)
        return 2
    except (CohortDataError, CohortSpecError) as ex:
        print(f"sraging: data refused: {ex}", file=sys.stderr)
        return 3
    os.makedirs(args.out, exist_ok=True)
    cols = [f.name for f in fields(CageVerdict)]
    with open(os.path.join(args.out, "cleaning.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for r in report.cages:
            w.writerow([repr(v) if isinstance(v, float) else v for v in (getattr(r, c) for c in cols)])
    d = report.as_dict()
    d.pop("cages")
    import sraging
    d.update(report_sha256=report.sha256, provenance={"sraging": sraging.__version__, "input": args.csv or args.dir,
                                                      "cage_col": args.cage_col, "cohort_col": args.cohort_col,
                                                      "time_unit": args.time_unit})
    with open(os.path.join(args.out, "cleaning.json"), "w") as fh:
        json.dump(d, fh, indent=1, allow_nan=True, default=str)
        fh.write("\n")
    flagged = report.flagged
    print(f"cleaning: {len(report.cages)} cages in {len(report.cohorts)} cohorts, {len(flagged)} flagged at k = "
          f"{report.k:g} ({report.axes}); floors {report.floors} ({report.floors_source}); report sha256 "
          f"{report.sha256}")

    def expected(n):
        return f"{n['expected_flags']:.2f}" if math.isfinite(n["expected_flags"]) else n["reason"]
    for c in report.cohorts:
        f, o = c.noise
        pool = "all cohorts" if o["spread_by"] is None else f"{o['spread_by']} = {o['pool']}"
        print(f"  {c.cohort}: {c.n_flagged} of {c.n_cages} flagged; expected from scatter like the floor: "
              f"{expected(f)}; like the group's own spread ({pool}: {o['pool_cohorts']} cohorts, "
              f"{o['pool_cages']} cages): {expected(o)}")
    if args.drop:
        kept = drop(s, report)
        out = os.path.join(args.out, "cleaned")
        os.makedirs(out, exist_ok=True)
        for co, sub in kept.by("cohort").items():
            with open(os.path.join(out, f"{str(co).replace(os.sep, '__')}.csv"), "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["age", "event", "cage"])
                for key in sub:
                    cage = sub.design[key].get("cage", key)
                    for a, e in zip(sub[key].ages, sub[key].events):
                        w.writerow([repr(float(a)), int(e), cage])
        print(f"cleaned set -> {out} (dropped {len(flagged)}; report sha256 {report.sha256})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
