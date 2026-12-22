"""RD uses the user's ramanujantools fork (ledger R45; user 2026-12-03: "pyproject should pin for now my forked
version" — "we will use the forks master").  The team's repository lacks fixes RD relies on (FLINT memory leak, R8)."""
import json
import tomllib
from importlib import metadata
from pathlib import Path

import pytest

FORK = "github.com/UriKH/ramanujantools"


def test_pyproject_pins_the_fork_master():
    """pyproject.toml pins exactly one ramanujantools dependency: the fork's master."""
    data = tomllib.loads((Path(__file__).resolve().parents[1] / "pyproject.toml").read_text())
    deps = [d for d in data["project"]["dependencies"] if d.replace(" ", "").startswith("ramanujantools@")]
    assert len(deps) == 1
    assert FORK in deps[0] and deps[0].rstrip().endswith("@master")


def test_installed_package_comes_from_the_fork():
    """When installed from git (CI, fresh installs) the recorded source is the fork."""
    text = metadata.distribution("ramanujantools").read_text("direct_url.json")
    if text is None:
        pytest.skip("ramanujantools not installed from a URL (e.g. an editable checkout)")
    assert FORK in json.loads(text)["url"]
