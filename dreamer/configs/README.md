# Configuration — `dreamer/configs/`

This directory holds **all** of the system's tunable settings, grouped into
**categories** (one per pipeline concern). Every category is a flat dataclass of
named, documented fields, and all of them are reached through a single global
manager.

For what each pipeline stage actually does, see the per-stage READMEs:
[loading](../loading/README.md) · [extraction](../extraction/README.md) ·
[analysis](../analysis/README.md) · [search](../search/README.md) ·
[post-process](../post_process/README.md) · [graphing](../graphing/README.md).
For the big picture, see the [main README](../../README.md).

---

## How configuration works

```python
from dreamer import config

# Read a setting
config.search.SEARCH_MAX_TRAJ_LEN
config.extraction.STRATEGY

# Change settings (any number of categories / fields at once)
config.configure(
    extraction={'STRATEGY': 'heuristic'},
    search={'MAX_TRAJECTORY_LENGTH': 15, 'SAMPLING_METHOD': 'pt'},
    analysis={'IDENTIFY_THRESHOLD': 1e-3},
)

# List a category's fields with their built-in descriptions (in the terminal)
config.search.display()
```

Every field carries a one-line `description`; **`config.<category>.display()` is
the authoritative, always-current reference** — the tables below are an orienting
summary of the knobs you are most likely to touch, not an exhaustive dump.

> **Reproducibility:** `config.search.GLOBAL_SEED` (default `42`) seeds *all*
> samplers and search methods. Set it to `None` for nondeterministic runs.

> **Bad values fail fast:** a category can check its knobs (`Configurable.validate`).
> `config.configure(...)` raises `ValueError` on an unknown category or knob name (with
> the closest real names; nothing is changed) and on a bad value (naming the knob, the
> value and the allowed values) and leaves the category unchanged; `System.run`
> checks every category again before its first stage, so a value set directly
> (`config.search.X = ...`) fails there, not hours into a run. Valid but suspicious
> combinations are logged as warnings at the same point.

### The categories

| Category | File | Drives |
|----------|------|--------|
| `config.system` | `system.py` | paths, export directories, core/worker budget |
| `config.database` | `database.py` | DB source retrieve/store mode |
| `config.extraction` | `extraction.py` | shard-extraction strategy + trajectory sampling |
| `config.analysis` | `analysis.py` | shard filtering / prioritisation |
| `config.search` | `search.py` | deep search + Tier-2 attributes (largest category) |
| `config.identification` | `identification.py` | identification of p/q forms by LLL (the pipeline's every knob) |
| `config.post_process` | `post_process.py` | Tier-3 attributes |
| `config.graph` | `graph.py` | post-process graphing |
| `config.logging` | `logging.py` | logging / profiling / watchdogs |
| `config.monitor` | `monitor.py` | live run monitor (event log, progress, resources, walltime) |

The plumbing — `config_manager.py` (the `ConfigManager` facade) and
`configurable.py` (the `Configurable` base giving every category `display()` /
export / metadata) — is shared and rarely touched.

---

## `system`

Mostly **where things go** and **how many cores to use**.

| Field | Meaning |
|-------|---------|
| `EXPORT_CMFS` | Directory loaded CMFs are exported to (enables extractor-free reloads; `None` = off). |
| `EXPORT_ANALYSIS_PRIORITIES` | Directory the ranked shard priorities are persisted to. |
| `EXPORT_SEARCH_RESULTS` | The canonical per-shard trajectory store (`<shard_id>.jsonl`), shared by analysis + search. |
| `EXPORT_ANALYSIS_RESULTS` | Separate analysis store, used only when `analysis.STORE_TRAJECTORIES_SEPARATELY` is on. |
| `EXPORT_GRAPHS` | Where the graphing stage writes figures/tables. |
| `EXPORT_SEARCH_RESULTS_FORMAT` | `'pkl'` or `'json'`; read only by the deprecated `GeneticSearchMod`. |
| `TOTAL_CORES` | The core budget for every process pool; nothing is reserved. `None` ⇒ the cores this run was allocated: inside a PBS/Slurm job the scheduler's request (`$NCPUS` / `$SLURM_CPUS_PER_TASK`), capped by the CPU affinity mask and the machine's core count. Batch nodes may not confine jobs, so the machine can show far more cores than the job owns. |
| `MEMORY_AWARE_WORKERS` / `MEMORY_LIMIT_MB` / `MEMORY_RESERVE_MB` / `WORKER_TASK_HEADROOM_MB` | Pools also fit available memory: `min(cores, (available − reserve) / per-worker)`, then grow once warm workers measure smaller and shrink (draining) when memory runs low. `MEMORY_LIMIT_MB` sets a budget for the run; inside a PBS/Slurm job the job's memory request is the budget by default; otherwise available memory is detected, including cgroup limits. Inside a batch job, workers' `OMP_NUM_THREADS`-style variables set to the allocation are reduced to 1. |
| `POOL_MAX_TASKS_PER_CHILD` | Recycle each pool worker after N tasks (default 300; `None` = never). Bounds memory a long-lived worker never gives back — python-flint ≤ 0.9.0 leaks a little on every `str()` of a polynomial, which ramanujantools does thousands of times per walk. A recycle costs well under a second plus a slower first task (~1% at 300). Ignored with `'fork'`. |
| `POOL_START_METHOD` | How pool workers are started: `'auto'` (default) = `forkserver` on Linux (no fork-with-threads deadlocks; pools can add workers mid-run) and `spawn` on macOS; or `'spawn'` / `'forkserver'` / `'fork'`. |
| `POOL_SLOW_START` | Memory-aware pools that can grow start with this many workers (default 2), measure each task's real peak memory, then grow to every core that fits. `0` = start at the full memory cap. |
| `POOL_BORROW_INTERVAL_S` | Elastic cores (`ANNEAL_ELASTIC_CORES`): an eval pool with more queued tasks than workers asks the run's spare-core budget for more workers at most once per this many seconds (default 2). |
| `POOL_BORROW_IDLE_S` | Elastic cores: a pool that borrowed cores returns them while open once its unfinished tasks stayed at or below its own worker count for this many seconds (default 10; its extra workers exit after their current task). `0` = only when the pool closes. |
| `TRAJECTORY_MATRIX_TIMEOUT_SECONDS` | Wall-clock limit for building one trajectory's symbolic matrix (ramanujantools `trajectory_matrix`), in analysis, search and post-process (default 600 s; `None` or ≤ 0 = no limit). A trajectory not built in time is skipped, the run goes on with the next one, and a WARNING event `trajectory_matrix_timeout` (shard, start, direction, limit) lands in the event log — an unwanted case that guards against a known blow-up of the symbolic build on long rays (Meijer-G G^{4,2}_{4,4}, L1 = 64: > 30 min). Enforced with `SIGALRM` in the worker's main thread (`dreamer.utils.time_limit`): pure-Python work such as sympy is interrupted at once, a single long C call only when it returns; elsewhere (helper thread, no `SIGALRM`) the limit is skipped with a `time_limit_unavailable` warning. |
| `SYMPY_CACHE_CLEAR_AFTER_SECONDS` | After a trajectory task that took at least this long (default 1 s), clear sympy's global cache, which otherwise keeps the huge numbers of long walks alive (tens of MB per long trajectory, growing per worker). Light tasks skip it. `0` = after every task; `None` = never. Independently of this knob, every task also bounds ramanujantools' per-trajectory result caches (`Matrix._companionization` & co.: ~3.7 MB per entry for a `relation` task; `CMF._calculate_diagonal_matrix`: ~2 MB per entry, ~12 entries per 8F7 search walk; up to 128 per worker, never hit by another trajectory) to a few recent entries. |
| `REUSE_POLICY` | How stored attributes are reused across runs: `'strict'` (default — per-attribute fingerprints decide, so a config change recomputes exactly the affected attributes), `'keep'` (reuse anything stored), `'recompute'` (ignore earlier runs: rows of another `RUN_ID` are recomputed; to resume a crashed `'recompute'` run, set `RUN_ID` to the id it logged at its start). |
| `RUN_ID` | Id of the current run, logged at its start (`RUN_ID <id>`). `None` (default): `System.run` draws a fresh id per run and resets it afterwards. A set value is kept; under `REUSE_POLICY='recompute'` this resumes the run of that id (its rows are reused). |
| `STAGE_POOL_WORKERS` | Cap for the per-stage trajectory pools (analysis, hedgehog search, Tier-3). `None`/`0` ⇒ full core budget; `1` ⇒ serial in-process. |
| `CONSTANTS` | Default constants to search when `run()` is given none. |
| `OPTIMIZATION_OBJECTIVE` | The numeric trajectory attribute the **whole pipeline** optimises for — both the analysis-stage shard ranking and the search-stage optimisers. `'delta'` (default) reproduces the historical behaviour exactly. Must be a registered objective (see below); each objective knows whether its optimum is the highest or lowest value, so "smaller is better" metrics work without inverting the search. Identification (see `identification`) is always required regardless of the objective. |

**Optimisation objectives.** `OPTIMIZATION_OBJECTIVE` must name an entry in
`dreamer.utils.storage.optimization_objectives.OBJECTIVES` — the registry that
gates which attributes are optimisable (numeric, with a known optimal direction)
and stores that direction. Shipped objectives: `delta` (max) and
`convergence_rate` (max, the length-normalised spectral rate
`approximated_digits_per_step / ‖direction‖₂`) and `joint_delta` (max, the
common-denominator δ of a joint target such as `joint(zeta(3), zeta(4))` from
`dreamer.utils.constants.ready_made_consts`; numerical evidence of Q-linear
independence, not proof — for joint targets "identified" means the joint forms
were found by the identification pipeline, every member passing every check). Since a stored result is one flat
row per `(trajectory, constant)`, the objective is simply a **column** on that row
(`delta` is the core field; `convergence_rate` etc. are their own key). Ranking
reads it via `optimization_objectives.score_record`; the objective is **not** part
of the config hash, so switching it never invalidates δ. To add an objective: add
a handler method + an `ATTRIBUTE_REGISTRY` entry, then register it in `OBJECTIVES`
with its direction.

## `database`

| Field | Meaning |
|-------|---------|
| `USAGE` | `RETRIEVE_DATA` / `STORE_DATA` / `STORE_THEN_RETRIEVE` for DB sources. |

## `extraction`

| Field | Meaning |
|-------|---------|
| `STRATEGY` | `'heuristic'` (default) / `'auto'` / `'exact'` / `'legacy'` — how shards are found (see [extraction README](../extraction/README.md)). |
| `EXACT_TIMEOUT_SECONDS` / `HEURISTIC_TIMEOUT_SECONDS` | Per-strategy wall-clock budgets, default 1 h each. `'auto'` falls back to the heuristic at the exact deadline; `'exact'` stops with an error there. |
| `CHECK_USER_START` | `True` (default, R59/R62). Every given start + trajectory gets the exact first-step check; decided by the exact rank only (R64, no walking): frozen → `user_start_frozen` warning; for a seed whose start **and** trajectory lie inside a hyperplane, the side its shard ray picks is checked too (`shard_side_frozen`). **A given start is never moved.** Costs one trajectory-matrix build per check (capped at 120 s). Seeds on hyperplanes: `selected_shard_rays`, see [start points](../extraction/README.md#start-points-which-ones-a-walk-can-use-behaviour-note-r59). |
| `LOAD_SHARD_CACHE` | Reuse a previously-extracted `…__shards.jsonl` instead of re-extracting. |
| `IGNORE_DUPLICATE_SEARCHABLES` | Drop symmetry-equivalent shards. |
| `TRAJECTORY_CONSTRAINTS` | Optional `{var: int}` direction constraint, e.g. `{'x0': 12, 'y1': 28}` — pins the scale-invariant **ratio + sign** of every sampled trajectory and **drops shards** whose cone admits no such direction. Honoured by all samplers + search (see [extraction README](../extraction/README.md)). `None` = unconstrained. |
| `HEURISTIC_WORKERS` / `HEURISTIC_PARALLEL_AFTER_SECONDS` | Ray-shooting processes (`0` = all cores) and the in-process grace period before the pool starts. Results do not depend on them. |
| `HEURISTIC_REFINE_WORKERS` | Processes for the optional MILP witness refinement (`0` = all cores). |
| `HEURISTIC_*`, `EXACT_*` | Fine-tuning of the ray-shooter / reverse-search (see `display()`). |

## `analysis`

| Field | Meaning |
|-------|---------|
| `NUM_TRAJECTORIES_FROM_DIM` | `dim -> int` — trajectories for the whole direction space of that dimension; each shard samples its volume share (at least 5). |
| `IDENTIFY_THRESHOLD` | Minimum identified-fraction to keep a shard (`-1` disables filtering). Independent of the objective — identification is always a prerequisite; the shard is then *ranked* by `system.OPTIMIZATION_OBJECTIVE`. |
| `SAMPLING_METHOD` | `'pt'` / `'discrete'` / `'raycast'` — sampler for analysis (independent of the search sampler). |
| `STORE_TRAJECTORIES_SEPARATELY` | Write analysis records to their own store instead of the shared one. |
| `IDENTIFICATION_DEPTH_LADDER` | Fit depths of the identification ladder **during the analysis stage only**. Default `None` = `identification.DEPTH_LADDER` (fit 800, δ at 1000), so the analysis walks like the search and the search reuses its rows (R85, user 2026-12-23). A tuple, e.g. (600, 1200, 2400) for δ at 750, replaces `identification.DEPTH_LADDER` while the analysis runs (restored after, also on an error; pool workers started by the analysis get it too); the search and post-process stages always use `identification.DEPTH_LADDER`. |
| `IDENTIFICATION_REQUIRED_DIGITS` | Digits the form must hold (where `IDENTIFICATION_REQUIRED_DIGITS_AT` counts them) during the analysis stage only. Default `None` = `identification.REQUIRED_DIGITS`. A value replaces `identification.REQUIRED_DIGITS` while the analysis runs. Rows the analysis writes with a ladder or digit count other than the search's carry another Tier-1 fingerprint; the search reuses them only when they were identified deeper (every rung and the digit count ≥ the search's, see `REQUIRED_DIGITS`), and recomputes shallower ones (accurate δ). |
| `IDENTIFICATION_REQUIRED_DIGITS_AT` | Where the required digits are counted during the analysis stage only: `'delta'` or `'fit'` (see `identification.REQUIRED_DIGITS_AT`). Default `None` = `identification.REQUIRED_DIGITS_AT`, applied and restored like the two knobs above. |
| `USE_LIReC` | Legacy δ path only (`SerialSearcher` / `Searchable.compute_trajectory_data`, deprecated). The identification engine of the current pipeline is `identification.ENGINE`. |

## `search`

The largest category. Shared knobs plus one block per optimiser
(see the [search README](../search/README.md)).

| Field | Meaning |
|-------|---------|
| `GLOBAL_SEED` | Master RNG seed for all samplers + search methods. |
| `DEFAULT_USES_INV_T` | Global walk type: `True` (default) = type 1 (`W^-T`), `False` = type 2 (`W`). A CMF's own `use_inv_t=True/False` overrides it for that CMF; `use_inv_t=None` follows it at walk time (see the [loading README](../loading/README.md)). Part of the fingerprints, as the row's resolved walk type. A type-2 `pFq` / `MeijerG` is walked as type 1 on its formal-adjoint CMF; rows keep the type-2 coordinates under `type2`. |
| `NUM_TRAJECTORIES_FROM_DIM` | The same for the hedgehog search (whole-space count, scaled by each shard's volume share). |
| `DEPTH_FROM_TRAJECTORY_LEN` | Walk depth as a function of trajectory length + dimension (default: between 1000 and 1500; shorter trajectories walk deeper). |
| `CONSTANT_NO_DIGITS_HIGH_RES` / `MAX_CONSTANT_RESOLUTION` | Precision of the constant for δ: starts at `HIGH_RES` digits (10 000) and doubles until the estimate's error is clearly larger than the constant's rounding, up to `MAX_CONSTANT_RESOLUTION` (1 000 000). Long trajectories need ~10⁵ digits; constants are evaluated with FLINT's arb, so this is cheap (ζ(3) at 10⁶ digits ≈ 0.4 s, 20 MB). |
| `MAX_CONSTANT_CACHE_MB` | Memory (MB, default 50) a constant may leave in mpmath's caches. Only constants arb cannot evaluate use mpmath, which keeps ≈ 0.42 MB·(digits/1000)² per precision and never frees it. Above `1000·√(MB/0.42)` digits (50 MB → ~10 900; 20 MB → ~6 900; 0 = always) RD logs a warning and frees those caches after the evaluation. Limits what stays after the call, not the peak during it; values are unchanged. |
| `JOINT_PSLQ_MAX_COEFF` | Joint targets (`joint(zeta(3), zeta(4))`) with `identification.ENGINE = 'lirec'`: coefficient bound of the homogeneous-PSLQ recognition, the LIReC engine's joint candidate generator. Joint targets go through the same identification pipeline as scalar ones (depths, checks, δ at the held-out depth: see `identification`); every member must pass every check. Part of the Tier-1 fingerprint. |
| `JOINT_SERIES_FRACTIONS` | Fractions of the walk depth at which `joint_series` stores the joint δ, interval scores and LS slope. |
| `JOINT_REUSE_SHARD_FORMS` | Start the joint search from forms found on another trajectory of the same shard (default `True`; a start, followed by a window step — never a shortcut). |
| `SEARCH_MAX_TRAJ_LEN` / `SEARCH_TRAJ_NORM` | Cap on trajectory length (bounds symbolic cost) and the norm it's measured in. |
| `SAMPLING_METHOD` | Sampler for the default hedgehog searcher. |
| `TIER2_ATTRIBUTES` | Background-worker attributes computed during search (empty ⇒ no subprocesses). |
| `CONSOLIDATE_SHARD_FORMS` | Shard consolidation pass (default on): after a shard's search every identified trajectory is offered the shard's distinct forms; a form enters only if it passes every identification check on that trajectory's own columns, and the highest δ replaces the row's form only when it beats the row's own δ (a row's δ never drops) — the result does not depend on the identification order. Rows run on the searcher's process pool and are tracked as a run-monitor task. Set `False` to turn the pass off. Columns go to a temporary file per row (`<shard>.jsonl.consolidate/`, removed after the pass); changed rows get a patch line. |
| `CONSOLIDATION_MAX_FORMS` | Shard consolidation pass: at most this many forms per constant are offered — the shard's forms with the best δ any of its rows reached. 0 (default): all forms. The cost grows with the forms that pass the first checks. |
| `DEEP_REWALK` | End-of-shard deep re-walk of the finalists (R96; default off): after the consolidation pass the top finalists are walked deeper with their stored form and the shard best is chosen by the mean δ over the depths walked; the search rows stay unchanged and get `deep_*` fields; a `deep_rewalk` event per shard and constant. See `dreamer/search/README.md`. |
| `DEEP_REWALK_FINALISTS` | Deep re-walk: number of distinct finalists (default 5; same form and δ within `DEEP_REWALK_DUPLICATE_TOL` count once). Int ≥ 2. |
| `DEEP_REWALK_GATE_BAND` | Deep re-walk gate: walk only when ≥ 2 finalists are within this δ of the best (default 0.005). |
| `DEEP_REWALK_DEPTHS` | Deep re-walk depths, strictly increasing (default 1000, 1250, 1600, 2000, 2500, 3200, 4000). |
| `DEEP_REWALK_SHARD_BUDGET` | Deep re-walk budget: share of the shard's own search wall time (default 0.01), in (0, 1]. |
| `DEEP_REWALK_RUN_BUDGET` | Deep re-walk whole-run cap: share of the run's summed shard search time (default 0.01), in (0, 1]. |
| `DEEP_REWALK_COST_EXPONENT` | Deep re-walk: cumulative walk cost ∝ depth^α (default 1.4; measured 1.32–1.38); ≥ 1. |
| `DEEP_REWALK_DUPLICATE_TOL` | Deep re-walk: δ tolerance of two same-form finalists counted once (default 1e-12). |
| `ENABLE_MICRO_HILL_CLIMB` | The shared resolution-doubling finalization endgame after every method. |
| `MICRO_CLIMB_MAX_TIES` | Micro-climb: at most this many trajectories tied (see `MICRO_CLIMB_TIE_BAND`) with a shard's best are climbed per constant (default 50; 0 = all) — the top ones by exact score, then shorter direction, then trajectory id; a cut tie set emits a `micro_climb_ties_capped` event (ties, kept, cut, kept score range, best cut score). No minimum-δ gate. |
| `MICRO_CLIMB_SCHEDULE` | Micro-climb schedule (R91): `'async'` (default) — each tied climb steps as soon as its own walks are back; `'rounds'` — one batch of all climbs' candidates per round, waiting for the slowest walk. Same moves, results, walks and rows, and byte-identical shard JSONLs (the micro-climb's rows are written during the climb in deterministic chunks); only the wall time differs — as far as every walk has the same outcome (the shared (p, q) form cache and failed walks, which are walked again, can depend on timing). |
| `MICRO_CLIMB_TIE_BAND` | Micro-climb: a trajectory is tied with the shard's best when its score ≥ best − band (inclusive; number ≥ 0 in the objective's units, 0 = equal scores only; default 0.01, R94). `None`: round to `MICRO_CLIMB_TIE_DECIMALS` instead. Band 0.01 contains every tie of the old 2-dp rule and has no rounding boundary. Bad values stop `System.run` at once. |
| `MICRO_CLIMB_TIE_DECIMALS` | Micro-climb, only with `MICRO_CLIMB_TIE_BAND = None`: tied = rounds to the same number of decimals as the best (int ≥ 0; default 2 = the rule before R94; 3 = 10× narrower buckets, still with boundaries). |
| `GA_*` | Genetic-algorithm knobs. |
| `SA_*` | Small-Angle search knobs. |
| `ANNEAL_*` | Simulated-Annealing knobs. Default schedule `ANNEAL_SCHEDULE='target'` (R87): T = median \|Δδ\| of the recent worsening moves / ln(1/p), p falling from `ANNEAL_P0` 0.9 to `ANNEAL_P_END` 0.01 with `ANNEAL_P_POWER` 4 (hot most of the run, cools at the end) over the walk budget — `ANNEAL_BUDGET_STEPS` 200 full neighbourhoods = 200·2·d_flat distinct rays evaluated (kite 2400; 200 ≥ 150 on every kite shard checked, 150 is the cheaper option), also the stop; a ray counts once whether walked or read from a stored row, so a resumed shard takes the same path; set `ANNEAL_WALK_BUDGET` for a fixed count; a stuck direction steps to the next resolution (`ANNEAL_SCALE_MODE='next'`, `ANNEAL_MAX_DOUBLINGS` 3), then kicks — restarts at a random-resolution rounding of the best direction (`ANNEAL_KICKS` 2, `ANNEAL_KICK_MODE='round'`) — then reseeds (`ANNEAL_RESERVOIR_SIZE` 200). `LEGACY_ANNEAL_SETTINGS` in `search.py` restores the old log schedule (500 accepted moves). `ANNEAL_LOOKAHEAD` (`auto`/`on`/`off`) speculatively pre-walks the next step's candidate neighbourhoods on idle eval workers — same search path and rows; fills both the workers a step does not use and those idle while the step waits for its slowest walk (`auto` = the pool may run more than d_flat workers). |
| `ANNEAL_CONCURRENT_SHARDS`, `ANNEAL_WORKERS_PER_SHARD`, `ANNEAL_OVERSUBSCRIBE` | Shards searched at once by simulated annealing (0 = auto: min(#shards, cores × `ANNEAL_OVERSUBSCRIBE` // workers per shard, shard processes that fit in memory); 1 = one after another) and workers per shard process (0 = max(D + 1, cores // #shards): one shard gains little from many workers, so many shards get small pools and more run at once). `ANNEAL_OVERSUBSCRIBE` > 1 runs more workers than cores so the cores one shard leaves idle are used (default 1.25: fastest measured, together with `ANNEAL_LOOKAHEAD` on; ~20 % more memory). Each shard process gets its share of `TOTAL_CORES` and of the memory budget (`MEMORY_LIMIT_MB`). Results per shard are unchanged (up to the known order effect of the shard's (p, q) form cache). |
| `ANNEAL_ELASTIC_CORES` | Elastic cores for concurrent shards (default `True`): once no shard is queued, a finished shard's cores go to a spare budget and the running shards' eval pools borrow them whenever they have more queued walks than workers (micro-climb batches above all). All workers together never exceed the plan's K × W; a borrowed core brings its slot's memory per core and is kept only if a worker fits; a shard that ends or dies (also SIGKILL) returns what it borrowed, once its eval workers are gone (stragglers are killed after `ORPHAN_WAIT_S`, 5 s); an idle pool returns borrowed cores while open (`POOL_BORROW_IDLE_S`). Rows are unchanged (up to the known (p, q) cache order effect). `False` = every shard keeps its own workers (`dreamer/utils/elastic_cores.py`). |
| `GRAD_*` | Gradient-Ascent knobs. |
| `SPSA_*` | Hybrid SPSA knobs: `SPSA_MODE` (`'batched'` default / `'classic'` / `'envelope'`, the latter with the `ENVELOPE_*` knobs below); batched: `SPSA_BATCH_SIZE`, `SPSA_PAIRS`, `SPSA_PROBE_PIXELS`, `SPSA_BATCHED_UPDATE` (`'ridge'` default / `'momentum'` / `'adam'`), `SPSA_MOMENTUM`, `SPSA_RIDGE_TOP`, `SPSA_PATIENCE`, `SPSA_WALK_BUDGET`, `SPSA_KICKS`, `SPSA_KICK_LO`, `SPSA_KICK_MOVES`, `SPSA_POLISH` (final polish order, default 3), `SPSA_POLISH_ROUNDS`, `SPSA_RESTART_RESERVOIR`; classic: `SPSA_C0`, `SPSA_GAMMA`, `SPSA_LR`, Adam moments, `SPSA_LOOP_WINDOW`, `SPSA_PROBE_RETRIES`, `SPSA_RESERVOIR_SIZE`. |
| `ENVELOPE_*` | Envelope search (`SPSA_MODE='envelope'`, R88 (search optimizer)); defaults = the research `run_env3` final version: global sample `ENVELOPE_SAMPLE` 300 Sobol rays at `ENVELOPE_SAMPLE_RES_DEG` 4°, start step `ENVELOPE_STEP_DEG` 6°, `ENVELOPE_MAX_STEPS` 200, `ENVELOPE_MAX_LOCAL` 40, convergence `ENVELOPE_QUIET` 5 / `ENVELOPE_BASIN_RUN` 10 (tolerance `ENVELOPE_CONV_TOL` 1e-4), `ENVELOPE_LASTLOOK` 100, `ENVELOPE_PLATEAU` 3, `ENVELOPE_MIN_GAIN` 1e-4, `ENVELOPE_GRADIENT`, `ENVELOPE_LOOKAHEAD` 99, `ENVELOPE_STORED_ROWS`, polishes `ENVELOPE_LOCAL_POLISH` 2 / `ENVELOPE_POLISH` 3; the length cap is `SEARCH_MAX_TRAJ_LEN` in `SEARCH_TRAJ_NORM` (the research tests used L2 ≤ 60). |

## `identification`

Identification of the integer form (p, q) with p·v / q·v → L, and its δ, by LLL
(`dreamer/utils/identification/`). Flow: refuse rational targets → walk once to the fit depth with the
convergence depths (0.9N, 0.95N, N−1, N) → stop if the column does not converge or is frozen → column dependences →
shard cache forms (each followed by window steps) or an LLL ladder, then window steps → accept a candidate only if
it is not a rational-limit form and is significant against chance → rank → held-out check and δ at `DELTA_DEPTH_FACTOR` × the fit depth → the chosen form must hold `REQUIRED_DIGITS`
where `REQUIRED_DIGITS_AT` counts them (default: at the δ depth; else the next depth). Rows store the reason (`identify_reason`), `delta_depth`, `identify_digits`, `identify_excess` and the code
version.

| Field | Meaning |
|-------|---------|
| `ENGINE` | `'lll'` (default) or `'lirec'` (the previous LIReC path, kept for comparison). Any other value is an error. |
| `REQUIRED_DIGITS` | The identified form must hold at least this many digits where `REQUIRED_DIGITS_AT` counts them (default 1000 at the δ depth: 1000 correct digits at depth 1000, where δ is read with the default ladder; R85, user 2026-12-23: "ensuring we have 1000 digits to work with for now" — lower it later if relevant; before R85: 1000 at the fit depth 1000); no p, q or δ is stored from a less accurate approximation — reason `low precision identification`. Search, post-process and (by default) analysis; `analysis.IDENTIFICATION_REQUIRED_DIGITS` overrides it for the analysis. Lowering it (or the ladder) does not outdate stored rows: a row identified with ≥ this many digits on a ladder at least as deep stays fresh (unidentified rows: only reason `low precision identification`, also counted at least as deep and no stricter digits per counted step; other unidentified reasons are compared strictly); raising it recomputes them (R85, user 2026-12-23). |
| `REQUIRED_DIGITS_AT` | Where `REQUIRED_DIGITS` are counted (R85, user 2026-12-23: "I approve you recommendation (read at 1000). [...] this method should be configurable"): `'delta'` (default) — at the δ depth round(`DELTA_DEPTH_FACTOR` × N), on the held-out column δ is read from; `'fit'` — at the fit depth N (before R85). In `'delta'` mode a form needs `REQUIRED_DIGITS` × N / δ depth − `DIGIT_MARGIN` digits at N (790 at 800 with the defaults) before its held-out column is walked; that value is also the required-digits LLL weight, and the "can it still reach them" estimate extends the form's digit line to the deepest rung's δ depth. The LIReC engine reads δ at N, so both modes count there. Stored in each row (`tier1_depth`): an identified row counted at the fit depth with ≥ the digits stays fresh under `'delta'`, an identified `'delta'` row is recomputed under `'fit'`. |
| `DEPTH_LADDER` | Fit depths tried in order (default 800, 1600, 3200, so δ is read at 1.25 × 800 = 1000; 1000, 2000, 4000 before R85, user 2026-12-23); a deeper rung continues the same walk. Search, post-process and (by default) analysis; `analysis.IDENTIFICATION_DEPTH_LADDER` overrides it for the analysis. |
| `DELTA_DEPTH_FACTOR` | δ is computed at this multiple of the fit depth (default 1.25), on a column the form was not fitted to. Must be a number > 1 (the held-out column lies beyond the fit depth). |
| `ALPHA` / `MAX_LATTICES` | Significance: accept iff K·cap·M·10^−E < α, E = digits beyond a chance relation of the same coefficient size; M a fixed bound on a run's LLL lattices (default 10^8; each ×10 adds one digit to the bar). |
| `RANKING` | How candidates are compared: `'level'` (default; a form independent of the fit depth — inside each convergence level the smallest reduced denominator, then smallest coefficients, one fixed representative along the column dependences; across levels the best δ (R97; smaller coefficients only break an exact tie; stored rows kept until a rerun, `system.REUSE_POLICY = 'recompute'`); joint targets use `'excess'`), `'excess'` (a form tuned to the fit depth along a column dependence does not win), `'digits'`, `'held_out_digits'`, `'delta'`. Any other value is an error. |
| `LINE_MARGIN` | Held-out line rule (default 10; `None` = report only — necessary in production: without it a form with coefficients 10^471 tuned to N was chosen). The tolerance is `LINE_MARGIN + (DELTA_DEPTH_FACTOR − 1)·log10 H`, H the form's largest coefficient (a genuine form's constant digit offset grows with its coefficient size; 6F5(1) ζ(5): H 10^65.5, deficit 14): a form must hold at least `DELTA_DEPTH_FACTOR`·D(N) − margin digits at the δ depth (line through the origin and its digits at the fit depth N). One-sided — faster-than-linear growth (1F1) passes — and fixed in digits: a genuine form misses ≤ 4 digits at any depth, a form tuned to N misses its tuning. The deficit is stored per row (`identify_line_deficit`), with the form's measured digit slope (D(δ depth) − D(N)) / (δ depth − N) (`measured_digits_per_step`, R71). |
| `DIGIT_MARGIN` | Noise margin (default 10 digits) of the `level` ranking: convergence levels within it at the δ depth are one level, reduced denominators within it are equal, a representative must keep the form's digits within it. Also the first weight of the column-dependence ladder (weights × k/(k−1) up to the column's size). Measured 2026-12-03: identifications identical for 2.5–40, forms change only below 5 (a genuine form's digit noise ≤ 3.8). |
| `MODULAR_LCM_FACTORS` | Congruence-constrained LLL calls of the `level` ranking (default `()` = off — a heuristic tested on two shards only; e.g. `(1, 2)` to enable): one call per k with p·a ≡ q·a ≡ 0 (mod lcm(1, …, k·N)) at the top level's weight — finds same-level forms whose P, Q share that factor (much better δ, e.g. 4F3(½) shard 4140: −0.07 → +0.15). Must be a tuple of positive ints. |
| `COMMON_FACTOR_SEARCH` | Common-factor search of the `level` ranking (LLL engine, scalar targets; R95): `'cells'` (default, user 2026-12-24) or `'off'` — the common-factor structure is measured from the walk column itself (lcm(1..N/2), small-prime powers, ≈ 200-digit blocks of larger primes up to a proved cap; each block's short kernel vectors of a mod M tested against chance at `ALPHA`; blocks with one rational span merge into a cell), and one relation LLL runs inside each cell's exact lattice {v : v·a ≡ 0 mod M_cell} unless the level's best candidate already shares M_cell. Finds same-level forms with a large gcd(P, Q) — much better δ — without the pFq lcm assumption of `MODULAR_LCM_FACTORS` (e.g. 3F2(½) log 2 row #3: 0.059 → 0.391). Every form still passes the usual checks and level choice. Changing it does not recompute stored rows: they keep their form until an explicit rerun (`system.REUSE_POLICY = 'recompute'`; `attribute_fingerprints.KEEP_STORED_KNOBS`). Details: `dreamer/utils/identification/README.md`. |
| `COMMON_FACTOR_LADDER` | With `'cells'`: each cell's relation LLL first at small weights (2r·(h+30) digits, at most the level's weight / 8), stopping at the first that returns an accepted form of the level (much cheaper on fast-converging columns, the same δ on every compared row, but not proved never to miss a better form); `False` (default, user 2026-12-24: identification must never get worse) = the level's weight only. Not part of the rows' fingerprint. |
| `COMMON_FACTOR_POWERS` | With `'cells'` (R95 `lampq`): `True` (default, user 2026-12-25) or `False` — after the level choice, one relation LLL per plateau end of each deep small-prime power ℓ^e (ℓ = 2, 3, 5, 7 and the primes dividing an entry; e far above the entries' valuations, read exactly as v_ℓ(gcd(W·a)) of the tiny kernel vectors W). A returned form replaces the chosen one only with a higher δ and a reduced denominator smaller by more than `DIGIT_MARGIN`, so a row's δ never drops. Not part of the rows' fingerprint (stored rows kept until a rerun). Details: `dreamer/utils/identification/README.md`. |
| `LLL_BACKEND` | LLL implementation of every identification lattice reduction (R89): `'fpylll'` (default; fplll) or `'flint'` (python-flint `fmpz_mat.lll`: about 4× faster per reduction, 12× on the largest, with python-flint 0.9 / FLINT 3.6; slower with 0.8 / FLINT 3.3, as on Zeus). Same parameters (δ = 0.99, η = 0.51): both return an LLL-reduced basis of the same lattice, but the bases can differ, so a chosen form can change in rare cases — see `context/investigations/search_speed/r89_parity` (main checkout). |

## `post_process`

| Field | Meaning |
|-------|---------|
| `TIER3_ATTRIBUTES` | Tuple of expensive attributes to compute after search, each optionally gated by a predicate (grammar below). Empty ⇒ no Tier-3 work. |
| `VERIFY_FORMS` | `True` (default, R36): deep-walk self-check of every distinct identified form (its best-δ trajectory, walked to `VERIFY_DEPTH_FACTOR` × its δ depth); a failure is a warning event and `verified = False` on the row, never a deletion. See [post_process](../post_process/README.md#form-self-check-r36-verify_forms-on-by-default). |
| `VERIFY_DEPTH_FACTOR` / `VERIFY_MARGIN_DIGITS` | `2.0` / `10.0`: depth of the check (× δ depth) and the digits a genuine form may miss beyond its coefficient-size offset. |

### The `TIER3_ATTRIBUTES` grammar

Each entry is **either** a bare attribute name (always computed) **or** an
`(attribute, predicate)` tuple (computed only for trajectories the predicate
accepts — this is how you avoid paying for an expensive attribute everywhere):

```python
config.configure(post_process={'TIER3_ATTRIBUTES': (
    'precision_at',                                       # always
    ('asymptotics', 'if_identified'),                     # only identified trajectories
    ('delta_sequence', 'top 10 highest delta in shard'),  # only the 10 best-δ per shard
    ('relation',     'max_degree below 4'),               # only low-degree recurrences
    ('kamidelta',    'top 3 highest convergence_rate in cmf')),
})
```

| Predicate | Meaning |
|-----------|---------|
| `if_identified` | the trajectory identified the constant |
| `if_has_degree_2` | the recurrence has a degree-2 coefficient |
| `max_degree below N` / `max_degree above N` | recurrence polynomial degree (max over coefficients) `< N` / `> N` |
| `top N highest/lowest <metric> in shard` | the N best/worst `<metric>` **within the trajectory's shard** |
| `top N highest/lowest <metric> in cmf` | …ranked across the **whole CMF** instead |

> **General template:** `top N highest|lowest <metric> in shard|cmf`.

The `<metric>` for a `top N …` selector **must already be stored** in the JSONL
(the ranking pass only *reads* values — it never re-walks). Available metrics:
`delta` (always present), `convergence_rate` (in the default `TIER2_ATTRIBUTES`),
`approximated_digits_per_step`, `spectral_gap`, `gcd_slope`, `precision_at`. Each
reads the handler-computed value straight from the record — `convergence_rate` is
the single system-wide definition (`approximated_digits_per_step / ‖direction‖₂`),
not recomputed here. To rank on one that isn't stored yet, add it to
`search.TIER2_ATTRIBUTES` (or as a bare Tier-3 attribute) first.

## `graph`

| Field | Meaning |
|-------|---------|
| `PLOT_BEST_DELTA_SEQUENCE` | δ-sequence plot of the best trajectory per `(CMF, constant)`. |
| `PLOT_DELTA_HISTOGRAMS` | δ histograms per shard and per CMF. |
| `WRITE_BUMPINESS_TABLE` | Per-shard δ-roughness table (semivariogram + δ-sequence total variation). |
| `DELTA_SEQUENCE_DEPTH` / `HISTOGRAM_BINS` / `VARIOGRAM_*` | Parameters for the above. |

See the [graphing README](../graphing/README.md) for what each artefact means.

## `logging`

| Field | Meaning |
|-------|---------|
| `GENERATE_LOGS` / `LOG_FILENAME` | Enable + locate the debug log file. |
| `PROFILE` / `PROFILE_SUMMARY` | Per-timer profiling output. |
| `WATCHDOG_ENABLED` / `WATCHDOG_*_SECONDS` | Hang-detection warnings for long-running trajectory/attribute computations. |
| `EXCEPTION_SHOW_TRACE` / `DEBUG_SHOW_TRACE` | Attach the traceback to exception-level / debug-level log lines written while an exception is being handled (both default `False`; debug lines need `GENERATE_LOGS`). |

## `monitor`

The live run monitor (`runmon`): one sleeping thread in the main process records a
searchable event log, progress per stage / shard, CPU and memory of every process
against the run's allocation, hang watchdogs and the batch job's walltime. Watch a
run with `runmon watch <RUN_DIR>/latest`. From your laptop, for a run inside a cluster
job, use `runmon watch <remote RUN_DIR>/latest --ssh user@login-node`. Search a run's
events with `runmon query`.

| Field | Meaning |
|-------|---------|
| `ENABLED` | Run the monitor (default `True`). Set `False` to run without it, e.g. quick local runs. |
| `SERVER` / `HOST` / `PORT` | Live server for `runmon watch` (token-protected; `monitor.json`). `HOST='auto'`: localhost, or all interfaces inside a PBS/Slurm job so the login node can forward to it. |
| `RUN_DIR` | One sub-directory per run (`events.jsonl`, `status.json`, workers' event files); `latest` points at the newest. |
| `EVENT_LOG_LEVEL` / `WORKER_EVENT_LOG_LEVEL` | Lowest level of main-process / worker log lines copied into the event log (structured events are always kept). |
| `SAMPLE_SECONDS` / `HEARTBEAT_SECONDS` | Resource sampling interval; compact snapshots written into the event log for replay. |
| `TIMELINE_SECONDS` | Seconds per record of `timeline.jsonl`: mean and max of the 1 s CPU / memory samples (what the reopened web view plots). |
| `SLOW_TASK_SECONDS` | A pool task running at least this long leaves a `slow_task` event (one per pool per minute; `0` = off). |
| `STALL_SECONDS` | Warn when no progress was reported for this long. |
| `WALLTIME_GRACE_SECONDS` | Inside a PBS/Slurm job: flush every log to disk this long before the walltime deadline. |

