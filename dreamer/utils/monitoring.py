"""
Ramanujan's Dreams ↔ :mod:`runmon` (the live run monitor).

The only module that wires the project into the generic monitor:

* :func:`start_run` / :func:`end_run` — around :meth:`System.run`: one run
  directory per run under ``monitor.RUN_DIR`` (``latest`` points at the newest),
  the run's allocation (:mod:`dreamer.utils.allocation`) as the utilization
  baseline, and the project's log lines copied into the event log.
* :func:`stage` / :func:`shard` — progress nodes for pipeline stages and for
  "this shard × this constant" inside a search / analysis method (the method's
  own loops nest below; :func:`progress` returns the innermost node so a loop
  without a fixed length can report an estimate).
* :func:`worker_run_dir` / :func:`init_worker` — pool workers get their own
  event file (``ResilientPool`` passes the directory to its initializer).
* :func:`watch` — the hang watchdog behind :meth:`Logger.watchdog`.
* :func:`best_delta` / :func:`report_result` — the best δ found so far per CMF and
  shard (the web view's "Best values" card); every result row written by a search
  sink is reported (:func:`dreamer.utils.multi_processing.worker_pool`).

Everything is a cheap no-op when ``monitor.ENABLED`` is ``False`` or no run is
active, so callers report unconditionally.
"""

from __future__ import annotations

import logging
import math
import os
import time
from contextlib import contextmanager
from typing import Any, Dict, Iterator, Optional

import runmon
from runmon.events import JsonlHandler, level_value

from dreamer.configs import config

#: Monitor alerts echoed into run.log / the console (they originate in the hub,
#: not in a log line).
_ECHO_KINDS = {"walltime", "walltime_warning", "walltime_grace", "stall", "stall_cleared",
               "over_allocation", "monitor_error", "memory_pressure", "memory_recovered",
               "disk_low", "disk_recovered", "signal_received"}

_handler: Optional[logging.Handler] = None
_run_dir: Optional[str] = None
#: Run directory this process reports to as a worker (see :func:`worker_run_dir`).
_worker_dir: Optional[str] = None


class _EventHandler(JsonlHandler):
    """Copy log records into the event log: structured events always, plain
    lines from ``min_level`` up; never records echoed *from* the monitor."""

    def __init__(self, sink, min_level: int):
        """
        :param sink: Callable receiving each event (``runmon.publish``).
        :param min_level: Lowest ``logging`` level copied for plain (non-event) lines.
        """
        super().__init__(sink, logging.DEBUG)
        self.min_level = min_level

    def emit(self, record: logging.LogRecord) -> None:
        """
        Publish the record unless it was echoed from the monitor or is a plain line below ``min_level``.
        :param record: The log record.
        """
        if getattr(record, "runmon_echo", False):
            return
        if record.levelno < self.min_level and not getattr(record, "event", None):
            return
        super().emit(record)


def _sys_logger() -> logging.Logger:
    """
    The project's ``logging`` logger (imported lazily: the logger module imports this one).
    :return: ``dreamer.utils.logger.sys_logger``.
    """
    from dreamer.utils.logger import sys_logger
    return sys_logger


def _log_watchdog(label: str, elapsed: float, detail: Optional[str]) -> None:
    """
    Watchdog fire → a project warning (console + run.log + event log).
    :param label: The watched procedure.
    :param elapsed: Seconds it has been running.
    :param detail: Optional context appended to the message.
    """
    from dreamer.utils.logger import Logger
    Logger.event("watchdog", f"[watchdog] {label} still running after {elapsed:.0f}s"
                 + (f" — {detail}" if detail else ""), Logger.Levels.warning,
                 label=label, elapsed=round(elapsed, 1))


def _echo(event: Dict[str, Any]) -> None:
    """
    Hub-originated alerts → run.log / console (marked so they are not re-published). Only kinds in
    ``_ECHO_KINDS`` raised for this process are echoed.
    :param event: The monitor event (``kind``, ``level``, ``msg``, ``pid``, ...).
    """
    if event.get("kind") not in _ECHO_KINDS or event.get("pid") != os.getpid():
        return
    _sys_logger().log(level_value(event.get("level", "INFO")), f"[monitor] {event.get('msg', '')}",
                      extra={"runmon_echo": True})


# ---------------------------------------------------------------------------
# Run lifecycle (main process)
# ---------------------------------------------------------------------------

def enabled() -> bool:
    """
    Tell whether the run monitor is switched on.
    :return: ``monitor.ENABLED``.
    """
    return bool(getattr(config.monitor, "ENABLED", False))


def active() -> bool:
    """
    Tell whether a run is being monitored in this process.
    :return: True when a monitor hub runs here.
    """
    return runmon.hub() is not None


def run_dir() -> Optional[str]:
    """
    Directory of the monitored run.
    :return: The run directory, or None when no run is monitored.
    """
    return _run_dir if active() else None


def _point_latest(base: str, target: str) -> None:
    """
    Make ``<base>/latest`` point at ``target`` (relative symlink, replaced atomically; where symlinks fail,
    ``<base>/latest.txt`` holds the path).
    :param base: The ``RUN_DIR`` directory.
    :param target: The new run directory.
    """
    link = os.path.join(base, "latest")
    tmp = f"{link}.tmp{os.getpid()}"
    try:
        if os.path.lexists(tmp):
            os.remove(tmp)
        os.symlink(os.path.basename(target), tmp)
        os.replace(tmp, link)
    except OSError:
        try:
            with open(os.path.join(base, "latest.txt"), "w") as f:
                f.write(target + "\n")
        except OSError:
            pass


def start_run(run_id: str, meta: Optional[Dict[str, Any]] = None) -> Optional[str]:
    """
    Start monitoring this run (no-op when disabled): end any earlier monitored run, create
    ``<RUN_DIR>/<timestamp>-<run_id>``, start the monitor hub with the run's allocation, record the
    ``environment`` event, copy log lines into the event log and point ``latest`` at the new directory.
    :param run_id: The run's id (``system.RUN_ID``).
    :param meta: Extra run metadata stored by the monitor (constants, modules, ...).
    :return: The run directory, or None when the monitor is disabled.
    """
    global _handler, _run_dir
    if not enabled():
        return None
    end_run("restart")
    from dreamer.utils.allocation import allocated_memory_mb, available_cores, describe
    from dreamer.utils.logger import Logger

    cfg = config.monitor
    base = os.path.abspath(cfg.RUN_DIR)
    os.makedirs(base, exist_ok=True)
    directory = os.path.join(base, f"{time.strftime('%Y%m%d-%H%M%S')}-{run_id}")
    meta = dict(meta or {})
    meta.setdefault("allocation", describe())
    hub = runmon.start(
        directory, run_id=run_id,
        cores=available_cores(), memory_mb=allocated_memory_mb(),
        sample_s=float(cfg.SAMPLE_SECONDS), heartbeat_s=float(cfg.HEARTBEAT_SECONDS), timeline_s=float(cfg.TIMELINE_SECONDS),
        stall_s=float(cfg.STALL_SECONDS), walltime_grace_s=float(cfg.WALLTIME_GRACE_SECONDS),
        server=bool(cfg.SERVER), host=str(cfg.HOST), port=int(cfg.PORT or 0),
        on_watchdog=_log_watchdog, listeners=[_echo], grace_callbacks=[_flush_logs], meta=meta,
    )
    _run_dir = hub.run_dir
    _record_environment()
    _handler = _EventHandler(runmon.publish, level_value(cfg.EVENT_LOG_LEVEL))
    _sys_logger().addHandler(_handler)
    _point_latest(base, directory)
    hint = f"runmon watch {directory}"
    if hub.server is not None and hub.server.bind != "127.0.0.1":
        hint += f"   or from your machine: runmon watch {directory} --ssh <user>@<login node>"
    Logger(f"Run monitor: {directory}  (watch: {hint})", Logger.Levels.info).log()
    return directory


def _record_environment() -> None:
    """
    Record the ``environment`` event: code version, packages, machine, scheduler job, settings (skipped on error).
    """
    from dreamer.utils import run_environment
    try:
        env = run_environment.collect(config.export_configurations())
    except Exception:
        return
    code = env.get("code") or {}
    sha = (code.get("commit") or "unknown")[:8] + ("+dirty" if code.get("dirty") else "")
    runmon.event("environment", f"code {sha} on {(env.get('machine') or {}).get('host', '?')}", **env)


def event(kind: str, msg: str = "", level: str = "INFO", **fields: Any) -> None:
    """
    Record a structured event in the run's event log (no-op when off).
    Unlike :meth:`Logger.event` it writes no console / ``run.log`` line — for
    facts worth keeping and searching, not worth printing.
    :param kind: Machine-readable event type.
    :param msg: Human-readable message.
    :param level: Level name (``"INFO"``, ``"WARNING"``, ...).
    :param fields: JSON-friendly structured data.
    """
    runmon.event(kind, msg, level, **fields)


def end_run(reason: str = "exit") -> None:
    """
    Stop monitoring (idempotent) and detach the log handler.
    :param reason: Why the run ended (recorded by the monitor).
    """
    global _handler
    if _handler is not None:
        _sys_logger().removeHandler(_handler)
        _handler = None
    runmon.stop(reason)


def _flush_logs() -> None:
    """
    Walltime grace: push every log handler's buffer to disk (flush + fsync; errors ignored).
    """
    event("flush", "walltime grace: flushing every log handler to disk", "WARNING")
    for h in list(_sys_logger().handlers):
        try:
            h.flush()
            stream = getattr(h, "stream", None)
            if stream is not None and hasattr(stream, "fileno"):
                os.fsync(stream.fileno())
        except Exception:
            pass


@contextmanager
def monitored_run(run_id: str, meta: Optional[Dict[str, Any]] = None) -> Iterator[Optional[str]]:
    """
    ``with monitored_run(run_id): ...`` — start monitoring, and end with the right reason (``exit``, ``SIGINT``,
    ``SystemExit(code)`` or the error).
    :param run_id: The run's id.
    :param meta: Extra run metadata (see :func:`start_run`).
    :return: Yields the run directory (None when the monitor is disabled).
    """
    directory = start_run(run_id, meta)
    reason = "exit"
    try:
        yield directory
    except KeyboardInterrupt:
        reason = "SIGINT"
        raise
    except SystemExit as e:
        reason = f"SystemExit({e.code})"
        raise
    except BaseException as e:
        reason = f"error: {type(e).__name__}: {e}"[:300]
        raise
    finally:
        if directory is not None:
            end_run(reason)


# ---------------------------------------------------------------------------
# Progress
# ---------------------------------------------------------------------------

@contextmanager
def stage(name: str, total: Optional[float] = None) -> Iterator[Any]:
    """
    Progress node of a pipeline stage (``loading`` / ``extraction`` / ``analysis`` / ``search`` / ``postprocess``).
    :param name: The stage name.
    :param total: Optional number of work units, for a progress fraction.
    :return: Yields the progress node.
    """
    with runmon.task(name, total, kind="stage") as node:
        yield node


@contextmanager
def shard(shard_id: Any, constant: Any = None, total: Optional[float] = None,
          label: Optional[str] = None) -> Iterator[Any]:
    """
    The current shard (× constant) inside a method — the per-shard progress level. Records ``shard_start`` and
    ``shard_end`` events (status ``done`` / ``failed``, elapsed time, the node's metrics).
    :param shard_id: The shard's id.
    :param constant: Optional constant (a ``Constant`` or its name).
    :param total: Optional number of work units, for a progress fraction.
    :param label: Optional prefix naming the activity (e.g. ``"micro-climb"``).
    :return: Yields the progress node.
    """
    cname = getattr(constant, "name", constant)
    name = (f"{label} " if label else "") + f"shard {shard_id}" + (f" / {cname}" if constant is not None else "")
    started = time.time()
    fields = {"shard": str(shard_id), "constant": None if constant is None else str(cname), "label": label}
    event("shard_start", f"{name} started", **fields)
    status = "done"
    with runmon.task(name, total, kind="shard") as node:
        try:
            yield node
        except BaseException:
            status = "failed"
            raise
        finally:
            event("shard_end", f"{name} {status} after {time.time() - started:.1f}s",
                  "INFO" if status == "done" else "WARNING", status=status,
                  elapsed=time.time() - started, metrics=dict(getattr(node, "metrics", None) or {}), **fields)


def progress():
    """
    Innermost open progress node of this process.
    :return: The node (a no-op node when off).
    """
    return runmon.current_task()


def open_node(name: str, total: Optional[float] = None, kind: str = "loop"):
    """
    Open a progress node to close later (used by the progress bars).
    :param name: Node name.
    :param total: Optional number of work units.
    :param kind: Node kind (``"loop"``, ``"stage"``, ``"shard"``, ...).
    :return: The node.
    """
    return runmon.open_task(name, total, kind)


def current_node_id() -> Optional[int]:
    """
    Id of this process's innermost open progress node — passed to worker processes so the monitor shows their
    nodes under it.
    :return: The id, or None when off / no node is open.
    """
    return getattr(runmon.current_task(), "id", 0) or None


# ---------------------------------------------------------------------------
# Best δ
# ---------------------------------------------------------------------------

def best_delta(value: Any, cmf: Any, shard: Any, constant: Any = None) -> None:
    """
    Report a δ for the run's "best δ per CMF and shard" board (only improvements
    are kept; cheap otherwise; no-op when off or when ``value`` is None).  The item is named like the shard's
    progress node: ``shard <id>`` or ``shard <id> / <constant>``.
    :param value: The δ.
    :param cmf: The CMF (id or name; the board's group).
    :param shard: The shard id.
    :param constant: Optional constant (a ``Constant`` or its name).
    """
    report = getattr(runmon, "best", None)          # runmon versions before best values: none
    if report is None or value is None:
        return
    cname = getattr(constant, "name", constant)
    item = f"shard {shard}" + (f" / {cname}" if constant is not None else "")
    report("delta", value, group=str(cmf), item=item)


def deep_pick_delta(value: Any, cmf: Any, shard: Any, constant: Any, *, depths: Any, search_delta: Any) -> None:
    """
    Report a shard's deep re-walk pick (R96) on its own "deep δ" board, group ``<cmf> · deep re-walk``, next to the
    search δ board (which keeps only improvements, so the lower deep δ cannot replace it there). The item names the
    depths and the shard's search best δ. No-op when off or when ``value`` is None.
    :param value: The pick's mean δ over the deep depths.
    :param cmf: The CMF (id or name).
    :param shard: The shard id.
    :param constant: The constant (a ``Constant`` or its name).
    :param depths: The depths of the mean (ascending).
    :param search_delta: The shard's search best δ.
    """
    report = getattr(runmon, "best", None)
    if report is None or value is None:
        return
    cname = getattr(constant, "name", constant)
    depths = list(depths or ())
    span = "" if not depths else (str(depths[0]) if len(depths) == 1 else f"{depths[0]}…{depths[-1]}")
    item = f"shard {shard} / {cname} (mean δ over depths {span}; search best δ {float(search_delta):.4f})"
    report("deep δ", value, group=f"{cmf} · deep re-walk", item=item, depths=depths,
           search_delta=float(search_delta))


def report_result(row: Any) -> None:
    """
    A search result row (:class:`TrajectoryDTO`) → :func:`best_delta`, when it is an
    identified row with a finite δ (patch dicts and sentinels are skipped).
    :param row: A written result row.
    """
    if not runmon.active() or not getattr(row, "identified", False):
        return
    delta = getattr(row, "delta", None)
    if not isinstance(delta, (int, float)) or not math.isfinite(delta):
        return
    best_delta(delta, row.cmf_id, row.shard_id, row.constant)


def current_stage() -> Optional[str]:
    """
    Name of the running stage.
    :return: The stage name, or None when off / outside a stage.
    """
    h = runmon.hub()
    return h.tree.stage() if h is not None else None


# ---------------------------------------------------------------------------
# Pools and workers
# ---------------------------------------------------------------------------

def register_pool(pool: Any) -> Optional[int]:
    """
    Track a pool (``monitor_info()``) in the run's snapshots.
    :param pool: A pool with a ``monitor_info()`` method.
    :return: Handle for :func:`unregister_pool` (None when off).
    """
    return runmon.register_pool(pool)


def unregister_pool(handle: Optional[int]) -> None:
    """
    Stop tracking a pool.
    :param handle: The handle :func:`register_pool` returned.
    """
    runmon.unregister_pool(handle)


def worker_run_dir() -> Optional[str]:
    """Directory workers should write their events to (``None`` when off).

    In the main process: the monitored run's directory.  In a process that is
    itself a monitored worker running its own pool (e.g. a shard process of a
    concurrent search): the directory it was attached to, so its pool workers
    report to the same run.

    :return: The directory, or None.
    """
    return run_dir() or _worker_dir


def init_worker(directory: Optional[str], parent: Optional[int] = None) -> None:
    """
    In a pool worker: own event file + watchdog + log lines from ``WORKER_EVENT_LOG_LEVEL``;
    its progress nodes and pools are shown by the monitor (under node ``parent``, see
    :func:`current_node_id`). No-op without a directory or in a process that monitors a run itself.
    :param directory: The run directory (:func:`worker_run_dir` of the parent).
    :param parent: Optional id of the parent's progress node.
    """
    global _handler, _worker_dir
    if not directory or active():
        return
    _worker_dir = directory
    try:
        runmon.init_worker(directory, on_watchdog=_log_watchdog, parent=parent)
    except TypeError:                  # runmon before worker progress: no ``parent``
        runmon.init_worker(directory, on_watchdog=_log_watchdog)
    if _handler is None:
        _handler = _EventHandler(runmon.publish, level_value(config.monitor.WORKER_EVENT_LOG_LEVEL))
        _sys_logger().addHandler(_handler)


@contextmanager
def watch(label: str, threshold: float, *, detail: Any = None, repeat: bool = True) -> Iterator[bool]:
    """
    Watchdog through the monitor; yields ``False`` (and does nothing) when no
    monitor runs in this process, so the caller can fall back.
    :param label: The watched procedure.
    :param threshold: Seconds after which to warn.
    :param detail: Optional context (string or callable returning one).
    :param repeat: Warn again every *threshold* seconds while still running.
    :return: Yields True when the monitor watches the block.
    """
    if not runmon.active():
        yield False
        return
    with runmon.watch(label, threshold, detail=detail, repeat=repeat):
        yield True
