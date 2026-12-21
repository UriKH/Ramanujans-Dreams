"""The structured events a run leaves for later analysis (``events.jsonl``).

  - ``environment``: code version, packages, machine, scheduler job and the
    settings, collected once at the start (:mod:`dreamer.utils.run_environment`).
  - ``shard_start`` / ``shard_end`` around every shard × constant, with the
    elapsed time, status (``failed`` when the block raised) and the node's metrics.
  - ``new_best`` (throttled) and ``eval_stats`` (reuse counts, best score,
    look-ahead hit rate) from :class:`EvalStats` / :func:`log_eval_stats`.
  - ``slow_task`` and per-pool task timing from :class:`ResilientPool`.
  - ``flush`` when the walltime grace period flushes the logs.
"""

import json
import os
import shutil
import subprocess
import time

import pytest

import runmon
from dreamer.configs import config
from dreamer.search.methods.flatland.evaluator import EvalStats, log_eval_stats
from dreamer.utils import monitoring, run_environment
from dreamer.utils.resilient_pool import ResilientPool
from runmon import events as ev


def _events(run_dir, kind=None):
    hub = runmon.hub()
    if hub is not None:
        hub._drain()                              # queued events reach the file every 0.25 s
    evs = list(ev.iter_events(os.path.join(run_dir, "events.jsonl")))
    return [e for e in evs if kind is None or e["kind"] == kind]


@pytest.fixture
def run():
    directory = monitoring.start_run("events-test")
    yield directory
    monitoring.end_run()


def _sleepy(x):
    time.sleep(x)
    return x


class TestEnvironment:
    def test_collect_is_json_ready_and_never_raises(self, monkeypatch):
        """The environment record is JSON-ready (odd config values stringified) and survives a failing probe."""
        monkeypatch.setenv("PBS_JOBID", "4797602.zeus")
        env = run_environment.collect({"system": {"A": 1, "B": object()}})
        json.dumps(env)
        assert env["machine"]["cpu_count"] and env["machine"]["python"]
        assert isinstance(env["packages"], dict) and isinstance(env["code"], dict)
        assert env["config"]["system"]["A"] == 1 and isinstance(env["config"]["system"]["B"], str)
        assert run_environment.scheduler()["PBS_JOBID"] == "4797602.zeus"
        monkeypatch.setattr(run_environment, "code_version", lambda *a: 1 / 0)
        assert "code" not in run_environment.collect()

    def test_code_version_reads_a_git_repo(self, tmp_path):
        """Commit hash + clean flag from a throw-away git repo; nothing outside a repo."""
        if shutil.which("git") is None:
            pytest.skip("git not installed")
        assert run_environment.code_version(str(tmp_path)) == {}
        git = ["git", "-c", "user.name=t", "-c", "user.email=t@t"]
        subprocess.run([*git, "init", "-q"], cwd=tmp_path, check=True)
        (tmp_path / "f").write_text("x")
        subprocess.run([*git, "add", "f"], cwd=tmp_path, check=True)
        subprocess.run([*git, "commit", "-qm", "c"], cwd=tmp_path, check=True)
        info = run_environment.code_version(str(tmp_path))
        assert len(info["commit"]) == 40 and info["dirty"] is False

    def test_event_written_at_run_start(self, run):
        """One ``environment`` event at run start, carrying the machine and the monitor config."""
        env = _events(run, "environment")
        assert len(env) == 1
        f = env[0]["f"]
        assert f["machine"]["host"] and f["config"]["monitor"]["TIMELINE_SECONDS"] == 60.0


def test_shard_events_done_failed_and_off(run):
    """shard_start/shard_end per shard with elapsed time and metrics; a raising block is ``failed`` and re-raised."""
    with monitoring.shard("s1", "log(2)", label="micro-climb") as node:
        node.metric(best=0.5)
    with pytest.raises(ValueError):
        with monitoring.shard("s2"):
            raise ValueError("boom")
    start = [e for e in _events(run, "shard_start") if e["f"]["shard"] == "s1"]
    ends = {e["f"]["shard"]: e for e in _events(run, "shard_end")}
    assert len(start) == 1 and start[0]["f"]["label"] == "micro-climb"
    ok, failed = ends["s1"], ends["s2"]
    assert ok["f"]["status"] == "done" and ok["f"]["elapsed"] >= 0 and ok["level"] == "INFO"
    assert ok["f"]["metrics"] == {"best": 0.5}
    assert failed["f"]["status"] == "failed" and failed["level"] == "WARNING" and failed["f"]["constant"] is None


def test_shard_is_a_no_op_when_monitoring_is_off():
    """Without a run, monitoring.shard yields a null node that accepts every call."""
    with monitoring.shard("s3", "log(2)") as node:
        node.metric(x=1)


class TestEvalStatsEvents:
    def test_new_best_is_throttled_but_best_is_exact(self, run):
        """``best`` is the exact maximum (ignoring -inf/NaN) while new_best events skip tiny gains."""
        stats = EvalStats({}, "log(2)")
        for score in (0.1, 0.1004, 0.1008, float("-inf"), float("nan"), 0.05, 0.2):
            stats.note_score(score)
        assert stats.best == 0.2
        scores = [e["f"]["score"] for e in _events(run, "new_best")]
        assert scores == [0.1, 0.2]               # tiny gains within 10 s are not announced
        assert _events(run, "new_best")[0]["f"]["constant"] == "log(2)"

    def test_eval_stats_event(self, run):
        """eval_stats carries counts, best and the look-ahead hit rate (omitted when absent)."""
        stats = EvalStats({}, "log(2)")
        stats.walked("t1", cached_walk=False, ok=True)
        stats.note_score(0.3)
        log_eval_stats("Simulated Annealing", "shard-x", "log(2)", stats,
                       lookahead={"submitted": 10, "taken": 4, "dropped": 6})
        log_eval_stats("GA", "shard-y", "pi", EvalStats({}, "pi"))
        first, second = (e["f"] for e in _events(run, "eval_stats"))
        assert first["new"] == 1 and first["best"] == 0.3 and first["evaluations"] == 1
        assert first["lookahead"]["hit_rate"] == pytest.approx(0.4)
        assert second["best"] is None and "lookahead" not in second


class TestPoolTiming:
    def test_slow_task_event_and_timing_in_monitor_info(self, run, monkeypatch):
        """Tasks over SLOW_TASK_SECONDS give one (rate-limited) slow_task event and are counted in pool timing."""
        monkeypatch.setattr(config.monitor, "SLOW_TASK_SECONDS", 0.2)
        with ResilientPool(2, name="timing pool") as pool:
            list(pool.imap(_sleepy, [0.3, 0.3, 0.3]))
            info = pool.monitor_info()
        assert info["task_seconds"] >= 0.8 and info["longest_s"] >= 0.3
        slow = _events(run, "slow_task")
        assert len(slow) == 1                      # rate limited to one a minute per pool
        assert slow[0]["f"]["seconds"] >= 0.3 and slow[0]["f"]["fn"] == "_sleepy"
        closed = _events(run, "pool_closed")[-1]["f"]
        assert closed["slow_tasks"] == 3 and closed["task_seconds"] >= 0.8


def test_grace_flush_leaves_an_event(run):
    """The walltime grace flush leaves a WARNING ``flush`` event."""
    monitoring._flush_logs()
    assert _events(run, "flush")[0]["level"] == "WARNING"
