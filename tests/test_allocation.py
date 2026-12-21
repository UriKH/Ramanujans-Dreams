"""Tests for :mod:`dreamer.utils.allocation` — sizing to the batch job, not the node.

Motivation (measured on the Zeus PBS cluster, 2026-10-15): a job with
``ncpus=4`` on an 80-core node sees ``os.cpu_count() == 80`` and an 80-CPU
affinity mask, and no memory cgroup.  The run must size its pools to the
*request*: core allocation never exceeds what the scheduler granted.
"""

import os

import pytest

from dreamer.configs import config
from dreamer.utils import allocation as al
from dreamer.utils import memory_budget as mb

QSTAT_F = """Job Id: 4797556.zeus-master
    Job_Name = zeus_smoke
    resources_used.walltime = 00:00:00
    Resource_List.mem = 8gb
    Resource_List.ncpus = 4
    Resource_List.walltime = 00:10:00
"""


@pytest.fixture
def clean_env(monkeypatch):
    """No scheduler variables, no cached allocation, no core/memory overrides."""
    for var in ("PBS_JOBID", "NCPUS", "SLURM_JOB_ID", "SLURM_CPUS_PER_TASK",
                "SLURM_JOB_CPUS_PER_NODE", "SLURM_MEM_PER_NODE", "SLURM_MEM_PER_CPU",
                al._MEM_ENV, *al.THREAD_ENV_VARS):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(al, "_mem_cache", False)
    monkeypatch.setattr(config.system, "TOTAL_CORES", None)
    monkeypatch.setattr(config.system, "MEMORY_LIMIT_MB", None)
    return monkeypatch


def _pbs(monkeypatch, ncpus="4"):
    monkeypatch.setenv("PBS_JOBID", "4797556.zeus-master")
    monkeypatch.setenv("NCPUS", ncpus)


def _machine(monkeypatch, cpus, affinity):
    monkeypatch.setattr(al.os, "cpu_count", lambda: cpus)
    monkeypatch.setattr(al, "affinity_cores", lambda: affinity)


class TestCores:
    def test_scheduler_core_request(self):
        """PBS/Slurm core requests are read only inside a job; garbage values are ignored."""
        assert al.scheduler({}) is None
        assert al.scheduler_cores({"PBS_JOBID": "1", "NCPUS": "4"}) == 4
        assert al.scheduler_cores({"NCPUS": "4"}) is None            # no job id: not an allocation
        assert al.scheduler_cores({"SLURM_JOB_ID": "1", "SLURM_CPUS_PER_TASK": "8"}) == 8
        assert al.scheduler_cores({"SLURM_JOB_ID": "1", "SLURM_JOB_CPUS_PER_NODE": "16(x2),8"}) == 16
        for bad in ("0", "four"):
            assert al.scheduler_cores({"PBS_JOBID": "1", "NCPUS": bad}) is None

    def test_cores_never_exceed_the_allocation(self, clean_env, monkeypatch):
        """Smallest of request / affinity / cpu_count; TOTAL_CORES wins; never below one."""
        _pbs(monkeypatch, "4")
        _machine(monkeypatch, 80, 80)
        assert al.available_cores() == 4              # the Zeus case: 80 visible, 4 granted
        _pbs(monkeypatch, "32")
        _machine(monkeypatch, 80, 8)
        assert al.available_cores() == 8              # affinity mask caps a larger request
        monkeypatch.setattr(config.system, "TOTAL_CORES", 2)
        assert al.available_cores() == 2              # explicit user choice wins
        monkeypatch.setattr(config.system, "TOTAL_CORES", None)
        monkeypatch.delenv("PBS_JOBID")
        _machine(monkeypatch, 12, None)
        assert al.available_cores() == 12             # outside a job: the machine
        _machine(monkeypatch, None, None)
        assert al.available_cores() == 1

    def test_every_pool_budget_follows_the_allocation(self, clean_env, monkeypatch):
        """Search, stage, extraction and executor pools are all sized from the job request."""
        from dreamer.extraction.v2.ray_extractor import _resolve_workers
        from dreamer.utils.multi_processing import create_process_pool_executor, search_worker_budget
        from dreamer.utils.stage_pool import total_core_budget
        _pbs(monkeypatch, "4")
        _machine(monkeypatch, 80, 80)
        assert search_worker_budget() == 4
        assert total_core_budget() == 4
        assert _resolve_workers(None) == 4
        assert _resolve_workers(3) == 3   # an explicit worker count is kept
        monkeypatch.setattr(config.system, "TOTAL_CORES", 2)
        ex = create_process_pool_executor()
        try:
            assert ex._max_workers == 2
        finally:
            ex.shutdown()


class TestMemory:
    def test_pbs_size_and_qstat_parsing(self):
        """PBS size strings and ``qstat -f`` memory are converted to MB; garbage gives None."""
        for text, expected in (("8gb", 8192.0), ("8192mb", 8192.0), ("1048576kb", 1024.0),
                               ("1tb", 1024.0 ** 2), (str(2 * 2**20), 2.0)):
            assert al.parse_pbs_size_mb(text) == pytest.approx(expected), text
        assert al.parse_pbs_size_mb("lots") is None and al.parse_pbs_size_mb("8 pb") is None
        assert al.parse_qstat_mem_mb(QSTAT_F) == pytest.approx(8192.0)
        assert al.parse_qstat_mem_mb("Job Id: 1\n    Resource_List.ncpus = 4\n") is None

    def test_pbs_lookup_runs_qstat_once_and_children_inherit(self, clean_env, monkeypatch):
        """One ``qstat`` per process tree: cached, exported to children; a missing qstat means unknown."""
        _pbs(monkeypatch)
        calls = []

        class Done:
            stdout = QSTAT_F

        def fake_run(cmd, **kw):
            calls.append(cmd)
            return Done()

        monkeypatch.setattr(al.subprocess, "run", fake_run)
        assert al.scheduler_memory_mb() == pytest.approx(8192.0)
        assert al.scheduler_memory_mb() == pytest.approx(8192.0)
        assert calls == [["qstat", "-f", "4797556.zeus-master"]]
        assert float(os.environ[al._MEM_ENV]) == pytest.approx(8192.0)
        monkeypatch.setattr(al, "_mem_cache", False)            # as in a worker process
        assert al.scheduler_memory_mb() == pytest.approx(8192.0)
        assert len(calls) == 1

        monkeypatch.delenv(al._MEM_ENV)
        monkeypatch.setattr(al, "_mem_cache", False)

        def boom(*a, **k):
            raise FileNotFoundError("qstat")

        monkeypatch.setattr(al.subprocess, "run", boom)
        assert al.scheduler_memory_mb() is None

    def test_slurm_memory_and_precedence(self, clean_env, monkeypatch):
        """Slurm per-node / per-CPU memory; MEMORY_LIMIT_MB wins; no job means no allocation."""
        env = {"SLURM_JOB_ID": "1", "SLURM_MEM_PER_NODE": "16000"}
        assert al.scheduler_memory_mb(env) == pytest.approx(16000.0)
        env = {"SLURM_JOB_ID": "1", "SLURM_MEM_PER_CPU": "2000", "SLURM_CPUS_PER_TASK": "4"}
        assert al.scheduler_memory_mb(env) == pytest.approx(8000.0)
        assert al.allocated_memory_mb() is None
        _pbs(monkeypatch)
        monkeypatch.setenv(al._MEM_ENV, "8192")
        monkeypatch.setattr(config.system, "MEMORY_LIMIT_MB", 3000)
        assert al.allocated_memory_mb() == 3000.0

    def test_available_memory_is_the_job_budget(self, clean_env, monkeypatch):
        """Inside a job the budget is the request minus our RSS — not the node's free RAM."""
        _pbs(monkeypatch)
        monkeypatch.setenv(al._MEM_ENV, "100000")
        monkeypatch.setattr(mb, "_machine_available_mb", lambda: 344_000.0)
        own = mb.rss_mb([os.getpid()])
        avail = mb.available_memory_mb()
        assert avail <= 100_000 - own + 1
        assert avail > 100_000 - own - 500    # only this process (+ maybe a child)


class TestWorkerThreads:
    def test_pbs_thread_count_reduced_to_one(self, clean_env, monkeypatch):
        """PBS's ``OMP_NUM_THREADS = $NCPUS`` becomes 1 for workers (also via pool_context)."""
        from dreamer.utils.mp_context import pool_context
        _pbs(monkeypatch, "4")
        monkeypatch.setenv("OMP_NUM_THREADS", "4")      # what PBS sets
        changed = al.limit_worker_threads()
        assert os.environ["OMP_NUM_THREADS"] == "1"
        assert os.environ["MKL_NUM_THREADS"] == "1"     # unset -> 1 as well
        assert changed["OMP_NUM_THREADS"] == "1"
        monkeypatch.setenv("OMP_NUM_THREADS", "4")
        pool_context()
        assert os.environ["OMP_NUM_THREADS"] == "1"

    def test_user_value_kept_and_nothing_outside_a_job(self, clean_env, monkeypatch):
        """A deliberate user thread count is kept; outside a job nothing is changed."""
        assert al.limit_worker_threads() == {}
        assert "OMP_NUM_THREADS" not in os.environ
        _pbs(monkeypatch, "4")
        monkeypatch.setenv("OMP_NUM_THREADS", "2")
        al.limit_worker_threads()
        assert os.environ["OMP_NUM_THREADS"] == "2"
