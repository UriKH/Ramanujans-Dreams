"""
What a run ran on and with — recorded once at the start (``environment`` event).

Months later "which code, which versions, which settings, which machine?" is the
first question about a result.  :func:`collect` gathers it cheaply and never
raises: every field that cannot be read is simply left out.
"""

from __future__ import annotations

import os
import platform
import subprocess
import json
import sys
from functools import lru_cache
from typing import Any, Dict, Optional

#: Packages whose version matters for reproducing a result.
_PACKAGES = ("ramanujantools", "sympy", "mpmath", "numpy", "scipy", "python-flint", "LIReC", "mip")

#: Scheduler variables worth keeping (job identity and shape, never credentials).
_SCHEDULER_VARS = ("PBS_JOBID", "PBS_JOBNAME", "PBS_QUEUE", "PBS_O_HOST", "PBS_NODEFILE",
                   "SLURM_JOB_ID", "SLURM_JOB_NAME", "SLURM_JOB_PARTITION", "SLURM_CPUS_PER_TASK",
                   "SLURM_NTASKS", "SLURM_MEM_PER_NODE")


def _git(args: list, cwd: str) -> Optional[str]:
    """
    Run a git command (5 s timeout).
    :param args: Arguments after ``git``.
    :param cwd: Directory to run it in.
    :return: Its stripped stdout, or None when git is missing, fails or times out.
    """
    try:
        out = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def code_version(repo: Optional[str] = None) -> Dict[str, Any]:
    """
    Commit, branch and whether the working tree had uncommitted changes (untracked files ignored).
    :param repo: Repository directory (default: the checkout this package is imported from).
    :return: ``{"commit", "branch", "dirty"}``, or ``{}`` outside a git checkout.
    """
    repo = repo or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    info: Dict[str, Any] = {}
    commit = _git(["rev-parse", "HEAD"], repo)
    if commit is None:
        return info
    info["commit"] = commit
    info["branch"] = _git(["rev-parse", "--abbrev-ref", "HEAD"], repo)
    status = _git(["status", "--porcelain", "--untracked-files=no"], repo)
    info["dirty"] = bool(status)
    return info


#: Environment variable through which a process hands its result code version to the processes it starts.
RESULT_CODE_VERSION_ENV = "DREAMER_RESULT_CODE_VERSION"


@lru_cache(maxsize=1)
def _result_code_version() -> tuple:
    """
    Cached core of :func:`result_code_version`: the parent's published value (environment variable) if present,
    else git commit + dirty flag + ramanujantools version of this process.
    :return: Sorted ``(key, value)`` pairs (hashable for ``lru_cache``).
    """
    raw = os.environ.get(RESULT_CODE_VERSION_ENV)
    if raw:
        try:
            return tuple(sorted(json.loads(raw).items()))
        except ValueError:
            pass
    info = dict(code_version())
    info = {k: info.get(k) for k in ("commit", "dirty") if k in info}
    rt = package_versions().get("ramanujantools")
    if rt is not None:
        info["ramanujantools"] = rt
    return tuple(sorted(info.items()))


def result_code_version() -> dict:
    """
    Code version stored with every result row: RD git commit + dirty flag, ramanujantools version.

    Read once per process (git is not called per row). A process started by one that called
    :func:`publish_result_code_version` takes its parent's value, so all rows of a run agree even when a
    worker imports another copy of the package. Fields that cannot be read are left out.
    :return: ``{"commit", "dirty", "ramanujantools"}`` (subset).
    """
    return dict(_result_code_version())


def publish_result_code_version() -> None:
    """Hand this process's :func:`result_code_version` to the processes it starts (environment variable)."""
    os.environ[RESULT_CODE_VERSION_ENV] = json.dumps(result_code_version(), sort_keys=True)


def package_versions() -> Dict[str, str]:
    """
    Installed versions of :data:`_PACKAGES` (missing ones are left out).
    :return: Mapping from distribution name to version.
    """
    from importlib import metadata
    out = {}
    for name in _PACKAGES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return out


def machine() -> Dict[str, Any]:
    """
    Host, OS, Python, cores and memory of the machine (memory only when ``psutil`` is installed).
    :return: The machine description.
    """
    info: Dict[str, Any] = {"host": platform.node(), "platform": platform.platform(),
                            "python": sys.version.split()[0], "executable": sys.executable,
                            "cpu_count": os.cpu_count()}
    try:
        import psutil
        info["memory_mb"] = round(psutil.virtual_memory().total / 2**20)
    except Exception:
        pass
    return info


def scheduler() -> Dict[str, str]:
    """
    Batch-job identity from the environment (empty outside PBS / Slurm).
    :return: The set variables of :data:`_SCHEDULER_VARS`.
    """
    return {k: os.environ[k] for k in _SCHEDULER_VARS if k in os.environ}


def settings(exported: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """
    The configuration sections with JSON-friendly values (anything else as ``str``).
    :param exported: Output of ``config.export_configurations()``.
    :return: The same mapping with every non-scalar value converted to ``str``.
    """
    def plain(v):
        """
        Keep JSON scalars, stringify anything else.
        :param v: A config value.
        :return: ``v`` or ``str(v)``.
        """
        return v if isinstance(v, (str, int, float, bool, type(None))) else str(v)
    return {section: {k: plain(v) for k, v in values.items()} for section, values in exported.items()}


def collect(exported_config: Optional[Dict[str, Dict[str, Any]]] = None) -> Dict[str, Any]:
    """
    Everything above as one JSON-ready dict (the fields of the ``environment`` event). Never raises: a part
    that fails is left out.
    :param exported_config: Optional ``config.export_configurations()`` output, stored under ``"config"``.
    :return: ``argv``, ``cwd``, ``pid``, ``code``, ``packages``, ``machine``, ``scheduler`` (and ``config``).
    """
    env: Dict[str, Any] = {"argv": list(sys.argv), "cwd": os.getcwd(), "pid": os.getpid()}
    for key, fn in (("code", code_version), ("packages", package_versions),
                    ("machine", machine), ("scheduler", scheduler)):
        try:
            env[key] = fn()
        except Exception:
            continue
    if exported_config is not None:
        try:
            env["config"] = settings(exported_config)
        except Exception:
            pass
    return env
