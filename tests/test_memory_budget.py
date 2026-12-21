"""Tests for memory-aware worker counts.

  - Parsers: Linux ``/proc/meminfo``, cgroup v2 / v1 limits ("max" = none),
    macOS ``vm_stat``.
  - ``available_memory_mb`` with ``MEMORY_LIMIT_MB``: limit minus the RSS of
    this process and its live children (a real budget).
  - ``memory_worker_cap``: ``min(cores, floor((avail - reserve) / per_worker))``,
    floored at 1, disabled by ``MEMORY_AWARE_WORKERS = False``.
  - ``ResilientPool`` applies the cap at construction and **shrinks** a running
    pool when available memory falls below the reserve — while every task still
    completes with the right result (the heuristic must never corrupt a run).
  - The measured worker baseline is plausible on this machine.
"""

import os

import pytest

from dreamer.configs import config
from dreamer.utils import memory_budget as mb
from dreamer.utils.resilient_pool import ResilientPool

MEMINFO = """MemTotal:       65536000 kB
MemFree:         1000000 kB
MemAvailable:   40960000 kB
"""
VM_STAT = """Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                                   100000.
Pages active:                                 370342.
Pages inactive:                               200000.
Pages speculative:                              4000.
"""


class TestParsers:
    def test_meminfo_and_vm_stat(self):
        """Linux MemAvailable and macOS free+inactive+speculative pages convert to MB; garbage gives None."""
        assert mb.parse_meminfo_available_mb(MEMINFO) == pytest.approx(40000.0)
        assert mb.parse_meminfo_available_mb("nothing") is None
        assert mb.parse_vm_stat_available_mb(VM_STAT) == pytest.approx(304000 * 16384 / 2**20)
        assert mb.parse_vm_stat_available_mb("garbage") is None

    def test_cgroup_v2_and_v1(self, tmp_path):
        """cgroup limit minus usage (v2 and v1); "max" means no limit."""
        (tmp_path / "memory.max").write_text(str(8 * 2**30) + "\n")
        (tmp_path / "memory.current").write_text(str(2 * 2**30) + "\n")
        assert mb.cgroup_available_mb(str(tmp_path)) == pytest.approx(6 * 1024)
        (tmp_path / "memory.max").write_text("max\n")
        assert mb.cgroup_available_mb(str(tmp_path)) is None   # no limit
        v1 = tmp_path / "v1" / "memory"
        v1.mkdir(parents=True)
        (v1 / "memory.limit_in_bytes").write_text(str(4 * 2**30))
        (v1 / "memory.usage_in_bytes").write_text(str(1 * 2**30))
        assert mb.cgroup_available_mb(str(tmp_path / "v1")) == pytest.approx(3 * 1024)


def test_limit_is_a_budget_minus_current_usage(monkeypatch):
    """MEMORY_LIMIT_MB is a budget: available = limit minus the RSS of this process tree."""
    monkeypatch.setattr(config.system, "MEMORY_LIMIT_MB", 100_000)
    own = mb.rss_mb([os.getpid()])
    assert own > 10
    assert mb.available_memory_mb() == pytest.approx(100_000 - own, rel=0.05)


class TestCap:
    def test_formula(self, monkeypatch):
        """cap = min(requested, floor((avail - reserve) / per_worker)), floored at 1; off when disabled."""
        monkeypatch.setattr(mb, "per_worker_mb", lambda: 600)
        monkeypatch.setattr(config.system, "MEMORY_RESERVE_MB", 1_000)
        monkeypatch.setattr(config.system, "MEMORY_AWARE_WORKERS", True)
        for requested, avail, expected in ((80, 64_000, 80), (80, 20_000, 31), (80, 1_200, 1)):
            monkeypatch.setattr(mb, "available_memory_mb", lambda a=avail: a)
            assert mb.memory_worker_cap(requested, log=False) == expected, avail
        monkeypatch.setattr(config.system, "MEMORY_AWARE_WORKERS", False)
        assert mb.memory_worker_cap(64, log=False) == 64

    @pytest.mark.timeout(180)
    def test_per_worker_configured_or_measured(self, monkeypatch):
        """WORKER_MEMORY_MB wins; otherwise a plausible measured worker baseline plus headroom."""
        monkeypatch.setattr(config.system, "WORKER_MEMORY_MB", 700)
        assert mb.per_worker_mb() == 700
        monkeypatch.setattr(config.system, "WORKER_MEMORY_MB", None)
        monkeypatch.setattr(config.system, "WORKER_TASK_HEADROOM_MB", 100)
        base = mb.measured_worker_baseline_mb()
        # spawn: ~120 MB of private imports; forkserver: modules shared with the server, far less.
        assert 10 < base < 400
        assert mb.per_worker_mb() == pytest.approx(base + 100)


# ---------------------------------------------------------------------------
# Pool integration
# ---------------------------------------------------------------------------

def _hog(args):
    """Hold ~``mb_`` MB for ``hold`` seconds, return a checksum (memory-hungry task)."""
    i, mb_, hold = args
    import time
    block = bytearray(mb_ * 2**20)
    block[::4096] = b"x" * len(block[::4096])
    time.sleep(hold)
    return i * i


@pytest.mark.timeout(300)
class TestPoolIntegration:
    def test_pool_is_capped_at_construction(self, monkeypatch):
        """The memory cap limits a pool's start-up size; results stay correct."""
        monkeypatch.setattr(config.system, "MEMORY_AWARE_WORKERS", True)
        monkeypatch.setattr(mb, "available_memory_mb", lambda: 1_000 + 2 * 300)
        monkeypatch.setattr(mb, "per_worker_mb", lambda: 300)
        monkeypatch.setattr(config.system, "MEMORY_RESERVE_MB", 1_000)
        with ResilientPool(16, name="t") as pool:
            assert pool._processes == 2
            assert list(pool.imap(_hog, [(i, 1, 0) for i in range(5)])) == [i * i for i in range(5)]

    def test_memory_pressure_shrinks_pool_and_keeps_results(self, monkeypatch):
        """Once available memory falls below the reserve, the running pool shrinks
        (drain, then a smaller executor) — and every result is still correct and in
        order.  The memory reading is controlled, so this holds on any machine (CI-safe)."""
        monkeypatch.setattr(config.system, "MEMORY_AWARE_WORKERS", True)
        monkeypatch.setattr(config.system, "MEMORY_RESERVE_MB", 200)
        monkeypatch.setattr(mb, "per_worker_mb", lambda: 1)       # start wide on purpose
        monkeypatch.setattr(config.system, "POOL_SLOW_START", 0)
        reading = {"mb": 10_000.0}
        monkeypatch.setattr(mb, "available_memory_mb", lambda: reading["mb"])
        with ResilientPool(4, name="t") as pool:
            assert pool._processes == 4
            assert list(pool.imap(_hog, [(i, 1, 0.05) for i in range(8)])) == [i * i for i in range(8)]
            assert pool.shrinks == 0
            reading["mb"] = 100.0                                  # below the reserve from now on
            out = list(pool.imap(_hog, [(i, 1, 0.05) for i in range(16)]))
        assert out == [i * i for i in range(16)]
        assert pool.shrinks >= 1 and pool._processes == 1          # halved until one worker is left


@pytest.mark.timeout(300)
def test_pool_grows_in_place_after_warm_up(monkeypatch):
    """Started below the core count by a conservative estimate, a pool grows in
    place (no executor replacement) once warm workers measure small — and all
    results stay correct.  Needs dynamically spawned workers (spawn/forkserver)."""
    from dreamer.utils import resilient_pool as rp
    from dreamer.utils.mp_context import start_method

    if start_method() == "fork":
        pytest.skip("in-place growth needs spawn/forkserver workers")
    monkeypatch.setattr(config.system, "MEMORY_AWARE_WORKERS", True)
    monkeypatch.setattr(config.system, "MEMORY_RESERVE_MB", 100)
    monkeypatch.setattr(config.system, "MEMORY_LIMIT_MB", None)
    monkeypatch.setattr(mb, "available_memory_mb", lambda: 100 + 2 * 10_000)   # 2 by estimate...
    monkeypatch.setattr(mb, "per_worker_mb", lambda: 10_000)                   # ...pessimistic
    monkeypatch.setattr(rp.ResilientPool, "_GROW_INTERVAL", 0.0)
    with ResilientPool(4, name="t") as pool:
        assert pool._processes == 2
        executor = pool._executor
        # warm workers measure ~100-200 MB, far below the estimate → room to grow
        monkeypatch.setattr(mb, "available_memory_mb", lambda: 100 + 4 * 1_000)
        out = list(pool.imap(_hog, [(i, 1, 0.05) for i in range(24)]))
    assert out == [i * i for i in range(24)]
    assert pool.grows >= 1 and pool._processes == 4
    assert pool._executor is executor          # grown in place
