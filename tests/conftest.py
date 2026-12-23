"""Shared pytest fixtures for Ramanujan Agent tests."""
import os
import signal
import threading

import mpmath
import pytest


@pytest.fixture(autouse=True)
def set_high_precision():
    """Ensure all tests run with sufficient precision."""
    old_dps = mpmath.mp.dps
    mpmath.mp.dps = 200
    yield
    mpmath.mp.dps = old_dps


@pytest.fixture(autouse=True)
def isolated_run_monitor(tmp_path, monkeypatch):
    """Tests that call ``System.run`` start the live run monitor: keep its run
    directories inside the test's temp dir (never in the repository)."""
    from dreamer.configs import config
    monkeypatch.setattr(config.monitor, "RUN_DIR", str(tmp_path / "monitor-runs"))
    yield
    from dreamer.utils import monitoring
    monitoring.end_run("test-teardown")


def pytest_addoption(parser):
    parser.addoption(
        "--test-timeout",
        action="store",
        type=float,
        default=60.0,
        help="Default timeout in seconds per test (set <=0 to disable).",
    )
    parser.addoption(
        "--run-slow",
        action="store_true",
        default=False,
        help="Also run tests marked slow (end-to-end example runs; minutes each). Same as RD_RUN_SLOW=1.",
    )
    parser.addoption(
        "--lll-backend",
        action="store",
        choices=("flint", "fpylll"),
        default=None,
        help="Run with this identification LLL backend as the default (R89: run the suite once per backend).",
    )


@pytest.fixture(autouse=True)
def lll_backend_option(request, monkeypatch):
    """``--lll-backend``: makes that backend the default of the config and of the lattice module for every test."""
    backend = request.config.getoption("--lll-backend")
    if backend is not None:
        from dreamer.configs import config
        from dreamer.utils.identification import lattice
        monkeypatch.setattr(config.identification, "LLL_BACKEND", backend)
        monkeypatch.setattr(lattice, "DEFAULT_LLL_BACKEND", backend)
    yield


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "timeout(seconds): override timeout for an individual test",
    )
    config.addinivalue_line(
        "markers",
        "slow: end-to-end runs (minutes each); skipped unless --run-slow or RD_RUN_SLOW=1",
    )


def pytest_collection_modifyitems(config, items):
    """Skip ``slow`` tests unless ``--run-slow`` or ``RD_RUN_SLOW=1`` (CI stays fast)."""
    if config.getoption("--run-slow") or os.environ.get("RD_RUN_SLOW") == "1":
        return
    skip = pytest.mark.skip(reason="slow end-to-end test: run with --run-slow or RD_RUN_SLOW=1")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(autouse=True)
def enforce_test_timeout(request):
    """Guardrail: fail tests that exceed a bounded runtime."""
    # SIGALRM is supported on Linux/WSL test runners used by this project.
    if not hasattr(signal, "SIGALRM"):
        yield
        return

    marker = request.node.get_closest_marker("timeout")
    timeout_seconds = float(marker.args[0]) if marker and marker.args else request.config.getoption("--test-timeout")
    if timeout_seconds <= 0:
        yield
        return

    if threading.current_thread() is not threading.main_thread():
        yield
        return

    old_handler = signal.getsignal(signal.SIGALRM)

    def _handle_timeout(_signum, _frame):
        raise TimeoutError(f"Test timed out after {timeout_seconds:.1f}s: {request.node.nodeid}")

    signal.signal(signal.SIGALRM, _handle_timeout)
    signal.setitimer(signal.ITIMER_REAL, timeout_seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old_handler)


@pytest.fixture(autouse=True)
def serial_stage_pools():
    """Run the per-stage trajectory pools (analysis, hedgehog search, Tier-3)
    serially in-process by default.

    Unit tests monkeypatch module/class attributes that a spawned worker would
    not see, and spawning a full-machine pool per test is slow.  Tests that
    exercise the real multi-process path override ``STAGE_POOL_WORKERS``
    explicitly (see ``tests/test_stage_pool.py``).
    """
    from dreamer.configs.system import sys_config

    original = sys_config.STAGE_POOL_WORKERS
    sys_config.STAGE_POOL_WORKERS = 1
    yield
    sys_config.STAGE_POOL_WORKERS = original


@pytest.fixture(autouse=True)
def memory_unaware_pools():
    """Size pools by cores only in the unit tests, so results do not depend on how
    much memory the test machine happens to have free.  The memory-aware
    behaviour is tested explicitly in ``tests/test_memory_budget.py``."""
    from dreamer.configs.system import sys_config

    original = sys_config.MEMORY_AWARE_WORKERS
    sys_config.MEMORY_AWARE_WORKERS = False
    yield
    sys_config.MEMORY_AWARE_WORKERS = original
