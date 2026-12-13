"""T062/T064 (tools/exit_draft_008.py): write the draft [exit] for rules_008.toml from the committed records and spec.md's table (verbatim).
The draft lives in specs/008-interface-release/review/exit_draft_008.toml until Naveh's OK (T064)."""
import json
import os
import re
import subprocess
import tomllib

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = f"{REPO}/specs/008-interface-release/review/exit_draft_008.toml"


def q(s):
    return json.dumps(s, ensure_ascii=False)


def last_commit(rel):
    return subprocess.run(["git", "-C", REPO, "log", "-1", "--format=%h", "--", rel], capture_output=True,
                          text=True).stdout.strip()


tau = json.load(open(f"{REPO}/tests/acceptance/results/tau_008.json"))
refs = json.load(open(f"{REPO}/tests/acceptance/results/refs_008.json"))
plants = json.load(open(f"{REPO}/tests/acceptance/results/plants_008.json"))

# spec.md's "Pre-registered rules" table, row by row, verbatim
spec = open(f"{REPO}/specs/008-interface-release/spec.md").read()
block = spec.split("### Pre-registered rules")[1].split("\n## ")[0]
rows = {}
for line in block.splitlines():
    m = re.match(r"^\| \*\*(.+?)\*\* \| (.+) \|$", line)
    if m:
        rows[m.group(1)] = m.group(2)
KEYS = {"Non-author": "non_author", "Mix and order": "mix_and_order", "Given": "given", "Timestamps": "timestamps",
        "τ": "tau_rule", "Plants that must FAIL": "plants_must_fail", "Plants that must PASS": "plants_must_pass",
        "(II) adjudication": "adjudication", "Session pass": "session_pass", "S5, the reading": "s5_reading",
        "The misreadings, r1–r7": "misreadings", "Blocking assist": "blocking_assist", "Overall": "overall",
        "Classes": "classes", "GUI trigger": "gui_trigger", "Time": "time"}
assert set(rows) == set(KEYS), set(rows) ^ set(KEYS)

L = []
w = L.append
w("# DRAFT of rules_008.toml [exit] (T062 reviews it, T064 freezes it with Naveh's OK). Not frozen; not read by any")
w("# tool. Values come from the committed records named in each table; the session rules are spec.md's")
w("# \"Pre-registered rules\" table, verbatim. On Naveh's OK this block replaces rules_008.toml's [exit], frozen = true,")
w("# and results/freeze_008.json chains the file's hash.")
w("[exit]")
w("frozen = false")
w(f"drafted = {q('2026-12-10')}")
w("")
w("# P1 (T058): tau_008.json, acceptance run at " + tau["repo_head"][:7] + ", committed " +
  last_commit("tests/acceptance/results/tau_008.json"))
w("[exit.tau]")
w(f"tau_dex = {tau['tau_dex']!r}")
w(f"tau_loglik = {tau['tau_loglik']!r}")
w(f"d_dex = {tau['d_dex']!r}")
w(f"d_loglik = {tau['d_loglik']!r}")
w(f"ends = {q(tau['ends_compared'])}")
hosts = [f"mac: {tau['mac']['host']}"] + [f"{m}: {v['cpu_model']} ({v['host'].split('.')[0]}, job {v['job']})"
                                         for m, v in tau["wexac"].items()]
w(f"hosts = {q(hosts)}")
w(f"categorical_differences = {len(tau['categorical_differences'])}")
w(f"reference_condition = {str(tau['reference_condition']).lower()}")
w(f"other_mac = {q(tau['other_mac'])}")
# sr-naveh T062 B1: the CPU models P1 measured; S2's ENV clause applies on any other
cpu_models = [tau["mac"]["host"]] + [v["cpu_model"] for v in tau["wexac"].values()]
w(f"cpu_models = {q(cpu_models)}")
# T062 N1: at d this small, 5 d sets nothing; the floors set tau
w(f"note = {q(f'tau and tau_l are the floors, {1e-3 / tau["d_dex"]:.1e} and {1e-4 / tau["d_loglik"]:.1e} times the measured spread across the hosts; OS version, thread count and Intel CPUs are not measured')}")
w(f"record = {q('tests/acceptance/results/tau_008.json')}")
w(f"record_sha256 = {q(__import__('hashlib').sha256(open(f'{REPO}/tests/acceptance/results/tau_008.json','rb').read()).hexdigest())}")
w("")
w(f"# P2 (T057): refs_008.json, {refs['status_for_acceptance']}: fits at "
  f"{(refs.get('fit_head') or refs['repo_head'])[:7]} (src = "
  f"{(refs.get('candidate') or {}).get('tag') or 'v0.2.0rc1'}'s)"
  + (f", re-judged without a refit at {refs['repo_head'][:7]} (Naveh 2026-12-10)" if refs.get("rejudged") else "")
  + ", committed " + last_commit("tests/acceptance/results/refs_008.json"))
w("[exit.references]")
for k, v in refs["references"].items():
    w(f"{k} = {{ path = {q(v['path'])}, sha256 = {q(v['sha256'])} }}")
w("")
w("# P3 (T060): plants_008.json, acceptance run at " + plants["repo_head"][:7] + ", committed " +
  last_commit("tests/acceptance/results/plants_008.json") + ". Each plant: its expected verdict and the fields check")
w("# named; expected_fields is plants_008.build's a-priori set, against which a re-run is judged (T062 B3). P-a fails on")
w("# ε's upper end and the log-likelihood; it would be reported only at τ ≥ 7.1e-3 and τ_ℓ ≥ 2.3e-4.")
w("[exit.plants]")
w(f"verdict = {q(plants['status'])}")
w(f"code = {q(plants['code'])}")
for r in plants["plants"] + plants["protocol"]:
    exp = r.get("expected_fields")
    extra = f", expected_fields = {q(exp)}" if exp is not None else ""
    w(f"{q(r['id'])} = {{ expected = {q(r['expected'])}, verdict = {q(r['verdict'])}, fields = {q(r['fields'])}{extra} }}")
w("")
# T062 B4: the 0.03 values as frozen numbers (the code constants are asserted equal to them)
import hashlib
import sys
sys.path[:0] = [f"{REPO}/tools", f"{REPO}/src"]
import sessions_008
from sraging.check import PROTOCOL_TAU_DEX
assert PROTOCOL_TAU_DEX == sessions_008.TAU_ENV == 0.03, (PROTOCOL_TAU_DEX, sessions_008.TAU_ENV)
w("# The second-line tolerances (T062 B4): check.PROTOCOL_TAU_DEX and sessions_008.TAU_ENV equal these.")
w("[exit.tolerances]")
w(f"protocol_dex = {PROTOCOL_TAU_DEX!r}")
w(f"env_dex = {sessions_008.TAU_ENV!r}")
w(f"env_loglik = {tau['tau_loglik']!r}")
w(f"adjudication_dex = {0.03!r}")
w("")
w("# The code that scores against these rules (T062 B4): a later change to any of these files is a re-registration.")
w("[exit.scoring]")
for key, rel in (("reading_key", "tools/reading_key_008.py"), ("sessions", "tools/sessions_008.py"),
                 ("session_schema", "specs/008-interface-release/contracts/session-record.schema.json")):
    w(f"{key} = {{ path = {q(rel)}, sha256 = {q(hashlib.sha256(open(f'{REPO}/{rel}', 'rb').read()).hexdigest())} }}")
w("")
w("# The session rules: spec.md \"Pre-registered rules\", verbatim (Naveh 2026-12-06; sr-naveh B1-B6 of the seed gate")
w("# and T062's B1-B5 and S1-S6 applied).")
w("[exit.sessions]")
for k, key in KEYS.items():
    if key in ("tau_rule", "plants_must_fail", "plants_must_pass"):
        continue
    w(f"{key} = {q(rows[k])}")
w("")
w("# The P1 and P3 rules as stated, beside their measured values above.")
w("[exit.rules]")
for key in ("tau_rule", "plants_must_fail", "plants_must_pass"):
    k = next(a for a, b in KEYS.items() if b == key)
    w(f"{key} = {q(rows[k])}")
text = "\n".join(L) + "\n"
tomllib.loads(text)
open(OUT, "w").write(text)
print(OUT, len(L), "lines")
