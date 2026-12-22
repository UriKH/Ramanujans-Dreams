"""
The code version stored with result rows is the same in a run's main process and in its pool workers.

A worker may import another copy of ``dreamer`` than its parent (CI: the parent imports the installed
package, a 3.11 worker the checkout), so a worker that asks git itself can write another commit than
its parent into rows of the same run. The parent therefore hands its value to the processes it starts.
"""

import concurrent.futures as cf
import multiprocessing as mp

import pytest

from dreamer.utils import run_environment
from dreamer.utils.mp_context import pool_context


def _worker_code_version():
    from dreamer.utils.storage.trajectory_attributes import result_code_version
    return result_code_version()


@pytest.fixture
def fresh_cache(monkeypatch):
    monkeypatch.setenv(run_environment.RESULT_CODE_VERSION_ENV, "")
    run_environment._result_code_version.cache_clear()
    yield
    run_environment._result_code_version.cache_clear()


def test_workers_write_the_parents_code_version(fresh_cache, monkeypatch):
    """A spawned pool worker reports the parent's commit, not one it reads from its own dreamer copy."""
    monkeypatch.setattr(run_environment, "code_version", lambda *a: {"commit": "parent-sha", "dirty": False})
    pool_context()  # every package pool is made from this context
    with cf.ProcessPoolExecutor(1, mp_context=mp.get_context("spawn")) as ex:
        child = ex.submit(_worker_code_version).result(timeout=120)
    assert child["commit"] == "parent-sha"
    assert child == run_environment.result_code_version()


def test_unreadable_git_leaves_commit_out(fresh_cache, monkeypatch):
    """Without readable git the code version has no ``commit`` key (instead of a wrong one)."""
    monkeypatch.setattr(run_environment, "code_version", lambda *a: {})
    assert "commit" not in run_environment.result_code_version()
