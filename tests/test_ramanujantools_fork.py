"""RD uses the user's ramanujantools fork (ledger R45; user 2026-12-03: "pyproject should pin for now my forked
version" — "we will use the forks master").  The team's repository lacks fixes RD relies on (FLINT memory leak, R8).
Since R109 (user 2026-12-30: "yes, open the pin PR") the pin is a fork commit, not ``@master``: a new RT merge
reaches RD only through an RD PR that CI tests."""
import json
import tomllib
from importlib import metadata
from pathlib import Path

import pytest

FORK = "github.com/UriKH/ramanujantools"
PINNED_COMMIT = "0b73d8b60f409abf40ab3f128b12361181c7e9e6"  # RT master after PRs #5, #3, #4 (#6)


def test_pyproject_pins_a_fork_commit():
    """pyproject.toml pins exactly one ramanujantools dependency: a full commit of the fork."""
    data = tomllib.loads((Path(__file__).resolve().parents[1] / "pyproject.toml").read_text())
    deps = [d for d in data["project"]["dependencies"] if d.replace(" ", "").startswith("ramanujantools@")]
    assert len(deps) == 1
    assert FORK in deps[0] and deps[0].rstrip().endswith("@" + PINNED_COMMIT)


def test_installed_package_comes_from_the_fork():
    """When installed from git (CI, fresh installs) the recorded source is the fork."""
    text = metadata.distribution("ramanujantools").read_text("direct_url.json")
    if text is None:
        pytest.skip("ramanujantools not installed from a URL (e.g. an editable checkout)")
    assert FORK in json.loads(text)["url"]
