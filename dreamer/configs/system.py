"""
System-wide configuration (``config.system``): constants of the run, export directories, the optimisation
objective, attribute reuse, and the core / memory budget of every process pool.
"""
from .configurable import Configurable, require_number, _bad
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Tuple

#: Allowed values of ``REUSE_POLICY``, compared lower-case (``attribute_fingerprints.REUSE_POLICIES`` is this tuple).
REUSE_POLICY_CHOICES: Tuple[str, ...] = ("strict", "keep", "recompute")


@dataclass
class SystemConfig(Configurable):
    """
    System configuration (the module-level instance is ``sys_config``, also ``config.system``).
    """
    # ============================== Arguments ==============================
    CONSTANTS: List[str] | str = field(
        default_factory=list,
        metadata={"description": "Registered constants to search for (names) when System.run is called without constants."},
    )

    # ============================== Printing and errors ==============================
    MODULE_ERROR_SHOW_TRACE: bool = field(
        default=True,
        metadata={"description": "Whether errors caught by the stage modules (CatchErrorInModule) are logged with their stack trace. Read when the error is caught."},
    )
    TQDM_CONFIG: Dict[str, Any] = field(
        default_factory=lambda: {
            'bar_format': '{desc:<40}' + ' ' * 5 + '{bar} | {elapsed} {rate_fmt} ({percentage:.2f}%)',
            'ncols': 100,
        },
        metadata={"description": "Keyword arguments passed to every SmartTQDM progress bar. Default: RD's bar format (bar_format, ncols=100)."},
    )
    LOGGING_BUFFER_SIZE: int = field(
        default=150,
        metadata={"description": "Width of the log banner lines (Logger.buffer_print)."},
    )

    # ============================== constant mapping ==============================
    USE_LIReC: bool = field(
        default=True,
        metadata={"description": "Passed by System to the search module as use_LIReC, which forwards it to its search methods."},
    )

    # ============================== optimization objective ==============================
    OPTIMIZATION_OBJECTIVE: str = field(
        default="delta",
        metadata={"description": (
            "The trajectory attribute the WHOLE pipeline optimises for — steers "
            "both the analysis-stage shard ranking and the search-stage optimisers "
            "(identically, hence a system-level setting, not a per-stage one). Must "
            "be a numeric attribute registered in "
            "dreamer.utils.storage.optimization_objectives.OBJECTIVES, which also "
            "records whether its optimum is the highest or lowest value. 'delta' "
            "(default) reproduces the historical behaviour exactly. Identification "
            "(LIReC) is always required regardless of the objective."
        )},
    )

    DEFAULT_DIR_SUFFIX: str = field(
        default='tempdir',
        metadata={"description": "After the search stage, EXPORT_SEARCH_RESULTS is removed when its extension (text after the last '.') equals this suffix and the directory is empty."},
    )
    EXPORT_CMFS: Optional[str] = field(
        default=None,
        metadata={"description": "Directory for the loaded CMFs (per constant: <cmf>.json formatter files; cmfs.jsonl / cmf_families.jsonl) and their extracted shards (<cmf>__shards.jsonl). Shards are reloaded from here when System has no extractor, by extraction.LOAD_SHARD_CACHE, and to rebuild priorities. None = no export."},
    )
    EXPORT_ANALYSIS_PRIORITIES: Optional[str] = field(
        default=None,
        metadata={"description": "Directory where the analysis stage writes each constant's prioritised shard ids (<const>/<cmf>.json). When System has no analyzers, priorities are read back from here (shards rebuilt from EXPORT_CMFS). None = not written."},
    )
    EXPORT_GRAPHS: str = field(
        default='graphs.tempdir',
        metadata={
            "description": (
                "Directory the post-process graphing stage writes figures and "
                "tables to (delta-sequence plots, delta histograms, bumpiness "
                "tables). Only used when GraphConfig enables at least one graph."
            )
        },
    )
    EXPORT_SEARCH_RESULTS: str = field(
        default='search_results.tempdir',
        metadata={"description": "Directory of the per-shard trajectory records (<shard_id>.jsonl) written by the analysis and search stages. Kept across runs: stored attributes are reused (REUSE_POLICY)."},
    )
    EXPORT_SEARCH_RESULTS_FORMAT: str = field(
        default='pkl',
        metadata={"description": "Read only by the deprecated GeneticSearchMod (format of its result export: 'pkl' or 'json')."},
    )
    EXPORT_ANALYSIS_RESULTS: str = field(
        default='analysis_results.tempdir',
        metadata={
            "description": (
                "Directory for the analysis stage's separate per-trajectory store, "
                "used only when analysis.STORE_TRAJECTORIES_SEPARATELY is True. "
                "Each analysed shard is written to <shard_id>.jsonl here instead of "
                "in EXPORT_SEARCH_RESULTS. When the flag is False (default) the "
                "analyzer writes directly to EXPORT_SEARCH_RESULTS and this path is "
                "unused."
            )
        },
    )
    TOTAL_CORES: Optional[int] = field(
        default=None,
        metadata={
            "description": (
                "Total CPU cores the pipeline may use. None resolves at runtime to "
                "the cores this run was allocated: inside a PBS/Slurm job the "
                "scheduler's request ($NCPUS / $SLURM_CPUS_PER_TASK), capped by the "
                "CPU affinity mask and os.cpu_count() (dreamer.utils.allocation). "
                "Batch nodes may not confine jobs, so the machine's core count can "
                "exceed the allocation. Single source of truth for every "
                "process pool (stage pools, eval pools, extraction); nothing is "
                "reserved. See dreamer.utils.multi_processing.search_worker_budget."
            )
        },
    )
    REUSE_POLICY: str = field(
        default="strict",
        metadata={
            "description": (
                "How stored trajectory attributes are reused across runs. 'strict' "
                "(default): reuse a stored value only while its per-attribute "
                "fingerprint (the knobs it depends on, its dependencies, its code "
                "version) matches the current config — exactly the affected "
                "attributes are recomputed. 'keep': reuse any stored value, ignoring "
                "fingerprints (fast exploratory reruns; values may be stale). "
                "'recompute': ignore values stored by earlier runs (rows of this run, "
                "i.e. of the same RUN_ID, are reused). To resume a crashed "
                "'recompute' run, set RUN_ID to the id logged at its start."
            )
        },
    )
    RUN_ID: Optional[str] = field(
        default=None,
        metadata={
            "description": (
                "Identifier of the current pipeline run, logged at its start "
                "('RUN_ID <id>'). Used by REUSE_POLICY='recompute' to tell this "
                "run's rows from earlier ones. None (default): System.run draws a "
                "fresh id for each run (and resets it to None afterwards). Set it "
                "to an earlier run's id to resume that 'recompute' run: its rows "
                "are reused, earlier runs' rows are still recomputed."
            )
        },
    )
    STAGE_POOL_WORKERS: Optional[int] = field(
        default=None,
        metadata={
            "description": (
                "Worker cap for the per-stage trajectory pools (analysis, hedgehog "
                "search, Tier-3 post-process). None/0 = use the full core budget; a "
                "positive value caps at min(value, budget). A resolved count <= 1 "
                "runs every task serially in the main process (no subprocess)."
            )
        },
    )
    MEMORY_AWARE_WORKERS: bool = field(
        default=True,
        metadata={"description": (
            "Cap every process pool by available memory, not only by cores: "
            "workers = min(cores, (available - MEMORY_RESERVE_MB) / per-worker MB), and "
            "shrink a running pool when available memory drops below the reserve (before "
            "the OS kills workers). See dreamer.utils.memory_budget."
        )},
    )
    MEMORY_LIMIT_MB: Optional[int] = field(
        default=None,
        metadata={"description": (
            "Memory (MB) this run may use; None = the batch job's request when running "
            "under PBS (qstat Resource_List.mem) or Slurm ($SLURM_MEM_PER_NODE), else "
            "detect (Linux MemAvailable + cgroup limit, macOS vm_stat). See "
            "dreamer.utils.allocation."
        )},
    )
    MEMORY_RESERVE_MB: int = field(
        default=1024,
        metadata={"description": "Memory (MB) kept free for the main process and the OS."},
    )
    WORKER_MEMORY_MB: Optional[int] = field(
        default=None,
        metadata={"description": (
            "Memory budget per worker (MB). None = measured fresh-worker RSS (~130 MB) + "
            "WORKER_TASK_HEADROOM_MB."
        )},
    )
    WORKER_TASK_HEADROOM_MB: int = field(
        default=512,
        metadata={"description": (
            "Per-worker allowance (MB) for a task's own data on top of the import baseline "
            "(walked matrices, symbolic trajectory matrix, caches). Measured warm-up: "
            "~50 MB (2F1) to ~350 MB (4F3); raise it for very large CMFs."
        )},
    )
    POOL_START_METHOD: str = field(
        default="auto",
        metadata={"description": (
            "Process start method for all pools: 'auto' = forkserver on Linux (no "
            "fork-with-threads deadlocks, workers can be added at any time), spawn on "
            "macOS; or 'spawn' / 'forkserver' / 'fork' explicitly."
        )},
    )
    POOL_SLOW_START: int = field(
        default=2,
        metadata={"description": (
            "Memory-aware pools that can grow start with at most this many workers, "
            "measure the real per-task memory peak, then grow to every core that fits. "
            "Avoids starting all workers on a task that needs gigabytes each (e.g. long "
            "trajectories on a large CMF). 0 = start at the full memory cap."
        )},
    )
    POOL_BORROW_INTERVAL_S: float = field(
        default=2.0,
        metadata={"description": (
            "Elastic cores (search.ANNEAL_ELASTIC_CORES): an eval pool with more queued tasks "
            "than workers asks the run's spare-core budget for more workers at most once per "
            "this many seconds. A number >= 0 (0 = no rate limit)."
        )},
    )
    POOL_BORROW_IDLE_S: float = field(
        default=10.0,
        metadata={"description": (
            "Elastic cores: an eval pool that borrowed cores gives them back while still open once "
            "its unfinished tasks stayed at or below its own worker count for this many seconds "
            "(serial phases); its extra workers exit after their current task. 0 = only on close. A number >= 0."
        )},
    )
    SYMPY_CACHE_CLEAR_AFTER_SECONDS: Optional[float] = field(
        default=1.0,
        metadata={"description": (
            "After a trajectory task (worker or search evaluation) that took at least "
            "this many seconds, clear sympy's global cache, which otherwise keeps the "
            "huge rationals of long walks alive (~20 MB per long trajectory, up to GBs "
            "per worker). Light tasks skip it (~5 ms re-warm cost). 0 = after every "
            "task; None or negative = never."
        )},
    )
    TRAJECTORY_MATRIX_TIMEOUT_SECONDS: Optional[float] = field(
        default=600.0,
        metadata={
            "description": (
                "Wall-clock limit (seconds) for building one trajectory's symbolic matrix "
                "(ramanujantools `trajectory_matrix`), in analysis, search and post-process. A trajectory "
                "that is not built in time is skipped (a `trajectory_matrix_timeout` warning event names "
                "shard, start, direction and limit) and the run continues with the next one. Guards "
                "against a known blow-up of the symbolic build on long rays (Meijer-G G^{4,2}_{4,4}, "
                "L1 = 64: > 30 min), which otherwise holds a stage for hours. None or <= 0 = no limit. "
                "Enforced with SIGALRM in the worker's main thread (pure-Python work is interrupted at "
                "once, one long C call only when it returns); where that is impossible the limit is "
                "skipped with a `time_limit_unavailable` warning event."
            )
        },
    )
    POOL_MAX_TASKS_PER_CHILD: Optional[int] = field(
        default=300,
        metadata={
            "description": (
                "Recycle each pool worker after this many tasks (None = never). "
                "Bounds memory that long-lived workers never give back: python-flint "
                "<= 0.9.0 leaks the C string of every str() of a polynomial, which "
                "ramanujantools triggers thousands of times per walk (~0.3-0.5 MB per "
                "walk; 300 tasks cap it at ~150 MB per worker). A recycle costs ~0.4 s "
                "plus a slower first task (~1% at 300). Not available with the 'fork' "
                "start method (ignored there)."
            )
        },
    )
    WRITER_BATCH_SIZE: int = field(
        default=50,
        metadata={
            "description": (
                "Number of records the JSONL writer accumulates before issuing "
                "an explicit fsync. Larger values reduce I/O overhead but increase "
                "the worst-case loss window on a crash."
            )
        },
    )
    WRITER_FLUSH_TIMEOUT_SECONDS: float = field(
        default=5.0,
        metadata={
            "description": (
                "Seconds of queue inactivity that trigger a flush even when the "
                "batch is not full. Bounds tail-of-run latency before data is "
                "durable on disk."
            )
        },
    )


    def validate(self) -> None:
        """
        Check the elastic-core timing knobs (R23) here, not inside a shard's pool, and ``REUSE_POLICY`` here, not at
        every shard's planning (a typo there failed every shard and the run still exited 0).
        :raises ValueError: For ``POOL_BORROW_INTERVAL_S`` or ``POOL_BORROW_IDLE_S`` not a number >= 0, or
            ``REUSE_POLICY`` not a str in :data:`REUSE_POLICY_CHOICES` (any case).
        """
        if not isinstance(self.REUSE_POLICY, str) or self.REUSE_POLICY.lower() not in REUSE_POLICY_CHOICES:
            raise _bad("system", "REUSE_POLICY", self.REUSE_POLICY,
                       "one of " + ", ".join(repr(a) for a in REUSE_POLICY_CHOICES) + " (any case)")
        require_number("system", "POOL_BORROW_INTERVAL_S", self.POOL_BORROW_INTERVAL_S, minimum=0)
        require_number("system", "POOL_BORROW_IDLE_S", self.POOL_BORROW_IDLE_S, minimum=0)


sys_config: SystemConfig = SystemConfig()
