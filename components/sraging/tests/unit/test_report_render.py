"""The report's file format (spec 008 US2; contracts/report.md "Format"; research R5; tasks T023): one HTML5 file with
inline screen and print CSS, base64 PNG figures, no script and nothing fetched; every number in its span; the sections
in the contract's order; each marker a visible box; names escaped. Fit-free (stored results; `fit_cohort` raises)."""
import base64
import json
import os
import re

import numpy as np
import pytest

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
STORED_J = os.path.join(REPO, "examples", "results", "itp_c2016_het3_control_female_jax2.json")
STORED_V033 = os.path.join(REPO, "examples", "results", "itp_c2016_het3_control_female.json")
CSV = os.path.join(REPO, "examples", "data", "itp_c2016_het3_control_female.csv")
E2E_ROW = os.path.join(REPO, "tests", "data", "comparison_fixture_008.json")      # synthetic (007's e2e row is held back)
CREATED = "2026-12-09T12:00:00Z"
PNG = b"\x89PNG\r\n\x1a\n"
FIT_SECTIONS = ["1. Header", "2. Data against the fit", "3. Claims", "4. Combinations", "5. Warnings and checks",
                "6. Leverage", "7. Provenance", "8. How to read this report"]
CMP_SECTIONS = ["1. Header", "2. Decision", "3. Effects", "4. Coverage", "5. Leverage", "6. Figure", "7. Provenance"]


@pytest.fixture(autouse=True)
def never_fits(monkeypatch):
    import sraging
    import sraging.cli

    def boom(*a, **k):
        raise AssertionError("the report called a fit")
    monkeypatch.setattr(sraging, "fit_cohort", boom)
    monkeypatch.setattr(sraging.cli, "_fit", boom)


def write_cmp_csvs(tmp_path):
    rng = np.random.default_rng(2009)
    out = []
    for name, n, cens, mu in (("control.csv", 300, 5, 880.0), ("arm.csv", 156, 14, 990.0)):
        ages = np.clip(np.round(rng.normal(mu, 190.0, n)), 20, None)
        ev = np.ones(n, int)
        ev[np.argsort(ages)[-cens:]] = 0
        p = tmp_path / name
        with open(p, "w") as fh:
            fh.write("death times,events\n")
            fh.writelines(f"{a:.1f},{e}\n" for a, e in zip(ages, ev))
        out.append(str(p))
    return out


def report(out_dir, result, csvs):
    from sraging.report import write_report
    w = write_report(result, csvs, str(out_dir), created_at=CREATED)
    with open(w["html"]) as fh:
        html = fh.read()
    with open(w["numbers"]) as fh:
        numbers = json.load(fh)
    return w, html, numbers


@pytest.fixture(scope="module")
def fit_report(tmp_path_factory):
    return report(tmp_path_factory.mktemp("fit"), STORED_J, [CSV])


@pytest.fixture(scope="module")
def cmp_report(tmp_path_factory):
    d = tmp_path_factory.mktemp("cmp")
    path = d / "arm_fixture.json"
    with open(path, "w") as fh:
        json.dump(json.load(open(E2E_ROW))["result"], fh, indent=1)
    return report(d / "out", str(path), write_cmp_csvs(d))


def h2s(html):
    return [re.sub(r"<[^>]+>", "", h).strip() for h in re.findall(r"<h2[^>]*>(.*?)</h2>", html, re.S)]


def test_one_html5_file_and_its_numbers_file(fit_report):
    w, html, numbers = fit_report
    files = sorted(os.listdir(os.path.dirname(w["html"])))
    stem = "itp_c2016_het3_control_female_jax2"
    assert files == [f"{stem}.numbers.json", f"{stem}.report.html"]
    assert html.startswith("<!DOCTYPE html>")
    assert '<html lang="en">' in html and '<meta charset="utf-8">' in html
    assert numbers["schema"] == "sraging.report-numbers/1"
    assert set(numbers) == {"schema", "inputs", "kind", "sraging", "numbers", "figures", "markers"}
    assert numbers["kind"] == "fit" and set(numbers["inputs"]) == {"result", "csv"}


def test_inline_css_with_a_print_block_and_no_external_fetch(fit_report, cmp_report):
    for _, html, _ in (fit_report, cmp_report):
        styles = re.findall(r"<style>(.*?)</style>", html, re.S)
        assert len(styles) == 1 and "@media print" in styles[0]
        low = html.lower()
        assert "<script" not in low and "javascript:" not in low
        assert "@import" not in low and "<link" not in low and "url(" not in low
        assert "http://" not in low and "https://" not in low
        assert re.search(r'(?:src|href)="(?!data:)', html) is None             # every src is a data: URI


def test_figures_are_base64_png_data_uris(fit_report, cmp_report):
    for (_, html, numbers), n in ((fit_report, 2), (cmp_report, 1)):
        srcs = re.findall(r'<img [^>]*src="data:image/png;base64,([^"]+)"', html)
        assert len(srcs) == n == len(numbers["figures"])
        for s in srcs:
            assert base64.b64decode(s).startswith(PNG)


def test_every_number_sits_in_its_span_and_every_span_has_its_number(fit_report, cmp_report):
    from sraging.report.render import scan
    for _, html, numbers in (fit_report, cmp_report):
        spans, unmarked = scan(html)
        keys = {k for k, _ in spans}
        assert keys == set(numbers["numbers"])
        assert all(numbers["numbers"][k]["text"] == t for k, t in spans)
        assert unmarked == []
        assert re.search(r'<span class="n" data-k="cohort\.n">304</span>', fit_report[1])


def test_sections_in_the_contracts_order(fit_report, cmp_report):
    assert h2s(fit_report[1]) == FIT_SECTIONS
    assert h2s(cmp_report[1]) == CMP_SECTIONS


def test_each_marker_is_a_visible_box(fit_report, tmp_path):
    _, html, numbers = fit_report
    assert numbers["markers"] == {"not_available": ["kappa_ends"]}
    assert len(re.findall(r'<div class="marker"', html)) == 1
    css = re.search(r"<style>(.*?)</style>", html, re.S).group(1)
    rule = re.search(r"\.marker\s*\{([^}]*)\}", css).group(1)
    assert "border" in rule
    _, html3, numbers3 = report(tmp_path, STORED_V033, [CSV])
    assert sorted(numbers3["markers"]["not_available"]) == ["combinations", "kappa_ends", "leverage"]
    assert len(re.findall(r'<div class="marker"', html3)) == 3
    assert "leverage not run" in html3


def test_cohort_names_are_html_escaped(tmp_path):
    from sraging.report.render import scan
    d = json.load(open(STORED_J))
    d["cohort"]["name"] = '<b>A&B</b> "7"'
    p = tmp_path / "named.json"
    with open(p, "w") as fh:
        json.dump(d, fh)
    _, html, numbers = report(tmp_path / "out", str(p), [CSV])
    assert "<b>A&B</b>" not in html
    assert "&lt;b&gt;A&amp;B&lt;/b&gt; &quot;7&quot;" in html
    spans, unmarked = scan(html)
    assert ("cohort.name", '<b>A&B</b> "7"') in spans and unmarked == []


def test_the_how_to_read_paragraph_points_to_the_reading_page(fit_report):
    _, html, _ = fit_report
    sec = html.split("8. How to read this report")[1]
    assert "docs/user/reading-the-report.md" in sec
