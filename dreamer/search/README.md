# Search stage — `dreamer/search/`

> **Goal:** search the prioritised shards more deeply for high-δ trajectories,
> recording rich per-trajectory attributes.
> **Input:** `Dict[Constant, List[Shard]]` (the ranked analysis priorities).
> **Output:** per-shard `<shard_id>.jsonl` trajectory records (Tier-1 + optional
> Tier-2 attributes).

For where this stage sits in the whole pipeline, see the
[main README](../../README.md#system-structure).

---

## What this stage does

Search is where the budget goes. For each shard that survived analysis, it looks
much harder for trajectories with a high irrationality measure **δ**, and stores
not just Tier-1 values but optionally heavier **Tier-2** attributes
(eigenvalues, spectral gap, convergence rate, …).

There are **two families** of searcher, wired interchangeably via
`System(searcher=...)`:

### 1. The default "hedgehog" searcher — `SearcherModV1`

Re-samples many trajectory directions in the shard (same samplers as analysis,
but with the search config), computes Tier-1 for each, and computes any
configured Tier-2 attributes in the same task as each trajectory's walk. It
re-uses records already on disk (from analysis or earlier runs): a stored row
gets only its missing / out-of-date attributes, computed from the stored values
without re-identifying, so nothing is walked or identified twice. All of it runs
on one **stage-wide process pool** created once for all shards (every core,
capped by `config.system.STAGE_POOL_WORKERS`); `config.system.REUSE_POLICY`
controls how stored values are trusted.

### 2. The direction-space optimisers

Instead of sampling broadly, these *iteratively climb* δ in **flatland** — the
reduced integer direction space of the shard, where a trajectory direction is a
point and δ is the landscape:

| Searcher module | Method | Idea |
|-----------------|--------|------|
| `SmallAngleSearchMod` | small-angle hill-climb | nudge the direction by the smallest resolvable angle. **Deprecated** (oscillates, ignores the length cap). |
| `GeneticSearchModV2` | genetic algorithm | evolve a population of directions. |
| `SimulatedAnnealingMod` | simulated annealing | best-neighbour moves with Metropolis acceptance at a temperature set from the measured \|Δδ\| scale, cooled over a walk budget (`ANNEAL_BUDGET_STEPS` neighbourhoods; distinct rays, stored ones included, so a resumed shard repeats its path); a stuck direction is refined, then kicked from the best point, then reseeded (R87; `LEGACY_ANNEAL_SETTINGS` = the old log schedule); idle eval workers pre-walk the next step's candidates and the queued seed candidates (`ANNEAL_LOOKAHEAD`) without changing the search path. Independent shards run concurrently, each in its own process with its own eval pool of max(D + 1, cores // #shards) workers (`ANNEAL_CONCURRENT_SHARDS`, `ANNEAL_WORKERS_PER_SHARD`, `ANNEAL_OVERSUBSCRIBE`, `searchers/shard_concurrency.py`); once no shard is queued, the cores of finished shards are lent to the running shards' eval pools when they have queued walks, e.g. the micro-climb's wide batches (`ANNEAL_ELASTIC_CORES`, `dreamer/utils/elastic_cores.py`; never more than K × W workers in total; an idle pool gives them back after `POOL_BORROW_IDLE_S`) — every shard's rows match a one-after-another run — also after a shard process is killed, by any signal including a SIGTERM sent to that process alone (only that shard restarts, at once, from the rows it had before, with a pool that starts at one worker and grows with memory; its old workers exit with it), except where a trajectory's identification depends on which (p, q) forms its shard had cached by then (a known, rare order effect). |
| `GradientAscentMod` | gradient ascent (Adam) | follow a finite-difference δ-gradient. **Deprecated** (mis-scaled differences; use SPSA). |
| `HybridSPSAMod` | SPSA + discrete fallback | stochastic-gradient ascent. Default `SPSA_MODE='batched'` (R88): every step walks one batch of `SPSA_BATCH_SIZE` rays on the shard's eval pool (perturbation pairs for an averaged gradient + line-search points), works at the current ray's length and doubles it when stuck, certifies each local maximum with the ±1 climb, then kicks around the best ray and restarts from the stored rows and the reservoir until `SPSA_WALK_BUDGET` walks; the direction comes from the δ-ridge of the best rays (`SPSA_BATCHED_UPDATE='ridge'`, default) and the final best ray is polished over all 1–3-coordinate ±1 moves (`SPSA_POLISH=3`). `'classic'`: the original Adam loop (one ray at a time, one seed). `'envelope'` (R88 (search optimizer), port of the research `run_env3`, `envelope.py`): a Sobol sample of the cone plus the stored rows, local ascents started by multi-level single linkage on the envelope (best δ walked within a small angle), each a gradual ascent with an envelope gradient, line points and step-angle adaptation (every step also walks the shortest primitive rays within its step angle, `ENVELOPE_SHORT_RAYS`), ±1 polishes; stops by convergence (no walk budget), knobs `ENVELOPE_*`. |

All five share the **flatland** geometry/lattice utilities and end with the same
**discrete micro-hill-climb finalization** (an optional resolution-doubling
endgame, `config.search.ENABLE_MICRO_HILL_CLIMB`) that certifies the reported
best trajectory is a true lattice local maximum. They are reproducible from
`config.search.GLOBAL_SEED`.

The micro-climb refines the shard's best trajectory and those tied with it —
score ≥ best − `config.search.MICRO_CLIMB_TIE_BAND` (default 0.01) — at most
`config.search.MICRO_CLIMB_MAX_TIES` of them (default 50; 0 = all): the top ones
by exact score, then shorter direction, then trajectory id. The band replaced
rounding to 2 decimals (R94): rounding has boundaries (0.3451 and 0.3449 were not
tied, 0.3449 and 0.3351 were), and a ray's δ moves by ±0.002 with the read depth,
so the tie set jumped. Band 0.01 keeps every 2-dp tie. The old rule stays
available: `MICRO_CLIMB_TIE_BAND = None` rounds to `MICRO_CLIMB_TIE_DECIMALS`
decimals (default 2). When the cap cuts a tie set, a `micro_climb_ties_capped` event
(run log and run-monitor events) gives the number of ties, kept and cut, the
kept score range and the best score among the cut ties. The tied climbs run together on the shard's eval pool and
share one walk cache, so no ray is walked twice. `config.search.MICRO_CLIMB_SCHEDULE` chooses how they share the
pool: `'async'` (default) lets each climb take its next step as soon as its own walks are back, and a ray that
another climb is already walking is joined, not walked again; `'rounds'` batches the candidates of all climbs per
round and waits for the slowest walk of the round. Both give the same moves, results and rows, and **the same
bytes in the shard JSONL**: the micro-climb's rows are held in a small buffer and written during the climb in
chunks, chunk *r* being the rows the round schedule walks in round *r*, sorted by trajectory id. Under `'async'` a
chunk is written as soon as no climb and no running walk can still add to it (`parallel_micro_climb` docstring:
definition and proof), so the file is byte-identical from run to run and between the schedules, as far as every
walk has the same outcome: the shard's shared (p, q) form cache and failed walks (not cached, walked again; a
successful re-walk's row lands in the next flush) can depend on timing. The async evaluator keeps at most
2 × workers walks on the pool (borrowed cores included) and the rest in a local FIFO, in request order, so a
worker death exposes only that window. The buffer holds
only the rows of chunks still open — but chunks are coarse (a round's Phase-B fans are wide): on the kite job
replay a shard had 5–6 chunks and held up to 1,455 rows (of its 3,266; `report['max_buffered_rows']`), and at half
of a climb's time 21–24 % of its rows were on disk (54–61 % when rows were written as walks finished). A SIGKILL
loses the buffered rows, which the next run walks again. A SIGTERM (a PBS walltime kill sends SIGTERM, then SIGKILL
~30 s later) becomes `SystemExit` in a shard process, so its `finally` blocks write them, as an exception does. Climbs that reach the same
±1 local maximum are merged and run the resolution-doubling probes (Phase B) once; the result is the same as
climbing each tie on its own, whichever climb got there first.

Every searcher (also the hedgehog scan) then runs the **shard consolidation
pass** (`searchers/shard_consolidation.py`; on by default, off with
`config.search.CONSOLIDATE_SHARD_FORMS = False`): each identified trajectory is
offered the forms the shard's other trajectories found (all of them by default;
`config.search.CONSOLIDATION_MAX_FORMS` caps them to the best-δ ones). A form
enters only if it passes every identification check on that trajectory's own
columns, and the best of them replaces the trajectory's form only when its δ is
higher — a δ never drops. A tuned copy never enters: a form that holds another
passing form's (or the row's own) held-out digits while its digits at N are
inflated by more than `DIGIT_MARGIN`, with larger coefficients. Only trajectories with a written row take part: a
speculative look-ahead walk that SA drops unclaimed leaves no row and gets no
patch line. When a shard is searched again after a completed run, its stored
rows are reused without a walk, so they have no columns for the pass. If this
run found a form that no reused row holds (and that the pass offers), the pass
first re-walks the reused identified rows that are fresh under the current
settings (the usual walk path, with the shard's form cache); a re-walk that
raises a row's δ is written as the row's line, a lower one is dropped. If every
form of this run is already held by a reused row, nothing is re-walked: an
earlier pass offered it. The rows run on the searcher's process pool, and the
pass shows in the run monitor as a "consolidation shard …" task (log line: rows,
reused rows re-walked, changed).

Last, the **deep re-walk of the finalists** (`searchers/deep_rewalk.py`, ledger
R96; off by default, on with `config.search.DEEP_REWALK = True`): per constant
the top `DEEP_REWALK_FINALISTS` (5) distinct finalists by search δ (same form
and δ within `DEEP_REWALK_DUPLICATE_TOL`: one finalist, e.g. permutation
copies) are walked through `DEEP_REWALK_DEPTHS` (1000 … 4000) with a handler
seeded with the stored form (no LLL; each depth continues the previous walk),
and the shard best is chosen by the mean δ over the depths every walked finalist
reached. Skipped when fewer than 2 finalists are within `DEEP_REWALK_GATE_BAND`
(0.005) of the best. Budget: `DEEP_REWALK_SHARD_BUDGET` (1 %) of the shard's own
search wall time, within the whole-run cap `DEEP_REWALK_RUN_BUDGET` (1 %, read
from the other shards' records in `EXPORT_SEARCH_RESULTS/deep_rewalk/` of the
same `system.RUN_ID`). The finalists run in parallel on the eval pool (the
hedgehog scan: in its own process), each with the budget divided by the number
of waves; a ray predicts its next depth's cost from its own measured cost
(∝ depth^`DEEP_REWALK_COST_EXPONENT`, 1.4) and stops before a depth that does not
fit, or after a depth that overran (hard stop). A shard whose budget cannot pay
the first depth (estimated from the shard's mean walk) is skipped. The search
rows stay unchanged; the walked finalists get patch lines with `deep_delta`,
`deep_delta_depths`, `deep_delta_values`, `deep_delta_ladder` and
`deep_rewalk_pick`. A `deep_rewalk` event per shard and constant reports what was
walked or skipped (`reason`: `clear_winner`, `too_few_finalists`, `budget`,
`run_cap`, `too_few_walked`, `objective`) and the time used; `summary.md` lists
the decisions. The settings are checked when each shard starts
(`validate_deep_rewalk`). With it on (objective δ), the run's headline best δ
is ranked only among the picks (`headline_active`, `deep_pick`, `run_headline`):
by mean δ over the deep depths (labelled with them), with the pick's shard's
search best δ next to it; shards without a pick are listed apart as "not
deep-checked" (their search best), never ranked with the picks — in the System's "Best δ for …" log line
(`format_headline_log`: ray, form, δ at the deepest depth), the `summary.md`
overview / per-CMF / per-shard tables and "Overall best δ" block, and a separate
"deep δ" board per CMF in the run monitor (`monitoring.deep_pick_delta`; the
search δ board keeps improvements only). Off, or no pick: all unchanged.
Finalists come from fresh rows only (`fresh_rows`: no stale row, no orphan
patch line); a resumed shard keeps the record's search seconds and reuses an
earlier decision of the same settings and finalists; earlier picks that are not
the current one get `deep_rewalk_pick: False` (one pick per constant). Patches
carry `deep_run_id` and `deep_base` (`deep_stamp`: fingerprint, δ, form);
readers use deep fields only while `deep_fields_valid` and only from this run's
record (`system.RUN_ID`).

### Process pools: stage pool vs eval pool

Every process pool in the package is a `ResilientPool` (a dead worker does not
hang the run; worker counts follow cores and memory). Two kinds do the
trajectory work, and they differ in **what one task is** and **who waits for it**:

| | **Stage pool** (`StagePool`) | **Eval pool** (`make_eval_pool`) |
|---|---|---|
| Used by | analysis, the hedgehog searcher, Tier-3 post-process | the five optimisers above and the micro-climb |
| Lifetime | one per stage, for **all** shards | one per shard, for all constants of that shard |
| Workers hold | every CMF (each task carries a light copy of its shard) | this shard and its start point |
| One task | one trajectory (Tier-1 rows + Tier-2/3 for its constants) | one candidate direction of an optimiser step |
| Scheduling | the whole stage's trajectories stream through it | a batch per step; the optimiser waits for the batch (SA may pre-walk the next step) |

The writer that appends rows to `<shard_id>.jsonl` always runs in the main
process (`BufferedJsonlWriter` for stage pools, `worker_pool(...)` for the
optimisers — despite its name, a plain in-process writer).

### Reuse counts

Every searcher logs, per shard (and per constant for the optimisers), how its
trajectories were served — the same vocabulary as analysis:

```
Shard pFq_2_1_…: 120 trajectories → 80 reused · 10 Tier-2 only · 30 new
Simulated Annealing — shard pFq_2_1_…, log-2: 412 evaluations → 150 reused · 190 revisited · 72 new
```

`reused` = served from a stored row of an earlier run; `revisited` = computed
earlier in this run (an optimiser came back to the same ray); `new` = walked now
(`replacing stale rows` when a stored row's configuration fingerprint no longer
matches and the row was not identified deeper — a row from a deeper
`identification.DEPTH_LADDER` / higher `REQUIRED_DIGITS` (see `REQUIRED_DIGITS_AT`) counts as `reused`,
see `utils/storage/attribute_fingerprints.py`); also `on a cached walk`, `failed`, `outside the cone` when non-zero.

### Attribute tiers

- **Tier-1** — always computed (δ, identified, limit, recurrence, p/q).
- **Tier-2** — `config.search.TIER2_ATTRIBUTES`, computed during search together with
  Tier-1 (or from a stored row's Tier-1 values), on every core.
- **Tier-3** — the most expensive attributes, computed afterwards by the
  optional [post-process stage](../post_process/README.md).

---

## Directory contents

| Path | What it contains |
|------|------------------|
| `searchers/` | The **stage modules** (one per method) — the external interface wired into `System`: `hedgehog_scan_mod.py`, `small_angle_mod.py`, `genetic_search_mod.py`, `annealing_mod.py`, `gradient_ascent_mod.py`, `spsa_adam_mod.py`, plus the shared `micro_climb_finalize.py`, `shard_consolidation.py`, `deep_rewalk.py` (R96) and `shard_concurrency.py` (concurrent shard scheduler, used by simulated annealing). |
| `methods/` | The **algorithms** themselves. `hedgehog_scan.py` (the `SerialSearcher` reused by analysis), and one sub-package per optimiser: `small_angle/`, `genetic_search/`, `annealing/`, `gradient_ascent/`. |
| `methods/flatland/` | Shared direction-space machinery: `geometry.py`, `lattice.py`, `seed.py`, `discrete_local_max.py`, `evaluator.py`, `parallel_eval.py`. |

> Note: `methods/genetic.py` + `searchers/genetic_mod.py` are a legacy (V1)
> genetic searcher kept for reference; the pipeline uses `GeneticSearchModV2`.
> They, `SerialSearcher.search` and `Searchable.calc_delta` / `compute_trajectory_data`
> are the legacy δ path: **deprecated** (they warn), without the current identification
> and precision fixes, and removed in dreamer v2. `SerialSearcher.sample_pairs` stays.

---

## Key configurations

`config.search.*` is the largest config category: the shared δ-evaluation knobs
(`NUM_TRAJECTORIES_FROM_DIM`, `DEPTH_FROM_TRAJECTORY_LEN`, `SEARCH_MAX_TRAJ_LEN`,
`SAMPLING_METHOD`, `GLOBAL_SEED`, `TIER2_ATTRIBUTES`, `ENABLE_MICRO_HILL_CLIMB`)
plus per-method blocks (`GA_*`, `SA_*` small-angle, `ANNEAL_*`, `GRAD_*`,
`SPSA_*`). See the [configuration index](../configs/README.md#search).

---

## Extending this stage

Adding a search method is **two classes** (kept in separate files):

1. An **algorithm class** — picks which trajectory directions to evaluate inside
   a shard and emits a `TrajectoryDTO` per trajectory. Put it in
   `methods/<your_method>/<your_method>_scan.py`.
2. A **module** — subclass `SearcherModScheme`, implement `execute()` (returns
   `None`): dedup shards, open the per-shard JSONL `worker_pool`, and drive the
   algorithm. Put it in `searchers/<your_method>_mod.py`.

The default `SearcherModV1` and the optimiser mods show this JSONL/DTO pattern;
`examples/search.py` is a minimal copy-paste skeleton of both classes.

Wire it as `System(searcher=MySearchMod)`. Start from the ready-to-copy skeleton
in [`examples/search.py`](../../examples/search.py); the `*_scan.py` / `*_mod.py`
pairs already here are the production-grade reference implementations.
