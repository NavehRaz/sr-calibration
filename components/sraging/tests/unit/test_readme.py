"""tools/verify_readme.py recomputes marked README numbers and fails on a changed digit (T058; II)."""
import os

import pytest

import verify_readme as V
from test_result_json import make

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@pytest.fixture
def stored(tmp_path):
    p = tmp_path / "res.json"
    make().to_json(p)
    return p


def readme(stored, loglik_text, block=None):
    rel = os.path.relpath(stored, REPO)
    text = (f"The fit's log-likelihood is <!-- verify:{rel}:loglik:.6f -->{loglik_text}<!-- /verify --> nats, "
            f"and eta's upper bound is <!-- verify:{rel}:claims.eta.upper:.4g -->0.0035<!-- /verify -->.\n\n")
    if block is not None:
        text += f"<!-- verify-output:{rel} -->\n```text\n{block}\n```\n"
    return text


def test_correct_numbers_pass(stored):
    assert V.verify(readme(stored, "-1234.567890")) == []


def test_one_changed_digit_fails(stored):
    problems = V.verify(readme(stored, "-1234.567891"))
    assert len(problems) == 1 and "loglik" in problems[0]


def test_output_block_must_equal_the_rendering(stored):
    good = V.render(os.path.relpath(stored, REPO))
    assert V.verify(readme(stored, "-1234.567890", good)) == []
    bad = good.replace("RESULT", "RESULTS", 1)
    assert any("example output differs" in p for p in V.verify(readme(stored, "-1234.567890", bad)))


def test_unmarked_readme_fails():
    assert V.verify("A README with a number 3.14 but no markers.") != []


def test_the_real_readme_verifies():
    """Once T057 has written README.md with markers, it must verify against the stored results."""
    text = open(os.path.join(REPO, "README.md")).read()
    if "<!-- verify" not in text:
        pytest.skip("README.md has no verify markers yet (task T057: the worked example is pending)")
    assert V.verify(text) == []


def test_the_printouts_version_token_does_not_stale_the_readme(stored):
    """Spec 008 (Di): a version bump in pyproject changes the printout's first line ('sraging X · ...'); the README
    block is compared with that token normalised. Any other change still fails."""
    good = V.render(os.path.relpath(stored, REPO))
    assert good.startswith("sraging ")
    old = V.HEADER_VERSION.sub("sraging 0.0.9 · ", good, count=1)
    assert old != good and V.verify(readme(stored, "-1234.567890", old)) == []
    assert V.verify(readme(stored, "-1234.567890", old.replace("RESULT", "RESULTS", 1)))


def test_shipped_only_refuses_a_marker_outside_the_shipped_tree(stored):
    """Spec 008 R13: a marker into specs/ (never shipped) is refused; one into examples/ is not; a page without
    markers is allowed in this mode."""
    comp = {"paths": ["src", "examples", "docs/user", "tests"], "exclude": ["tests/acceptance/results/exit_005.json"]}
    ok = "<!-- verify:examples/results/x.json:loglik:.6f -->1<!-- /verify -->"
    bad = "<!-- verify:specs/007-interventions/review/evidence/x.json:n:d -->0<!-- /verify -->"
    gone = "<!-- verify:tests/acceptance/results/exit_005.json:n:d -->0<!-- /verify -->"
    assert V.shipped_problems(ok, comp) == []
    assert len(V.shipped_problems(bad, comp)) == 1 and len(V.shipped_problems(gone, comp)) == 1
    assert V.verify("no numbers here", require_markers=False) == []
    assert V.verify("no numbers here")
