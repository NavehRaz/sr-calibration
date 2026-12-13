"""The v0.3.3 oracle's host check (tools/oracle_v033.py): the snapshot's own host, or one in ACCEPTED_HOSTS with its
decision; any other host is refused by name (spec 006b T049; Naveh 2026-11-23)."""
import json

import oracle_v033 as O


def test_the_snapshot_host_and_an_accepted_host_pass_and_another_is_refused():
    man = json.load(open(O.MANIFEST))["host"]
    assert O.host_problems(man["machine"], man["platform"]) == []
    for (machine, plat), why in O.ACCEPTED_HOSTS.items():
        assert O.host_problems(machine, plat) == [] and "Naveh" in why and "40/40" in why
    bad = O.host_problems("arm64", "macOS-26.8.0-arm64-arm-64bit-Mach-O")               # the twin: not listed
    assert len(bad) == 1 and "is not the snapshot host" in bad[0] and "ACCEPTED_HOSTS" in bad[0]
    assert O.host_problems("x86_64", man["platform"]) != []                              # the machine counts too


def test_the_manifest_keeps_the_snapshot_host():
    assert json.load(open(O.MANIFEST))["host"]["platform"] == "macOS-26.5.2-arm64-arm-64bit-Mach-O"
