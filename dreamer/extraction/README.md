# Extraction stage — `dreamer/extraction/`

> **Goal:** cut each CMF's integer lattice into bounded convex cells called
> **shards**, and provide the machinery to **sample integer trajectory
> directions** inside a shard.
> **Input:** `Dict[Constant, List[CMFData]]` (from loading).
> **Output:** `Dict[Constant, List[Shard]]`.

For where this stage sits in the whole pipeline, see the
[main README](../../README.md#system-structure).

---

## What this stage does

A CMF defines a family of **trajectories** (straight integer directions through
its lattice), and each trajectory yields one candidate formula. But the CMF's
matrices have singularities — **hyperplanes** where entries blow up — that carve
the lattice into regions. Inside one region every trajectory behaves
consistently; across a hyperplane the behaviour changes. Those regions are the
**shards**.

So extraction does two things:

1. **Find the hyperplanes** (`hyperplanes.py`): the canonical set of singular
   hyperplanes of the CMF (zeros of the matrix determinant + poles of entries;
   pFq and Meijer-G determinants use closed forms, so 10+ variable Meijer-G CMFs extract in seconds),
   restricted to those that actually touch the integer lattice, and **sorted
   deterministically** so that a shard's sign pattern over the hyperplanes means
   the same thing across runs.

2. **Locate the shards**: each shard is a convex cell `A·x < b` (an intersection
   of hyperplane half-spaces) together with an **interior integer point** to
   search from. A CMF can produce many shards; symmetry can be exploited to
   avoid extracting equivalent ones twice (`IGNORE_DUPLICATE_SEARCHABLES`).
   Each CMF family declares its own symmetry groups (pFq: permutations within
   the x block and within the y block; MeijerG: within `a[:n]`, `a[n:]`,
   `b[:m]`, `b[m:]`), always restricted to coordinates with the same
   fractional shift. Before use, every declared group is checked against the
   CMF matrices and dropped if it is not an exact symmetry, so a wrong
   declaration can only reduce deduplication — it never drops a shard.

Once a shard is known, this stage also knows how to **sample trajectory
directions** inside it — the recession cone of valid integer directions — which
the analysis and search stages consume.

### Extraction strategies

`config.extraction.STRATEGY` selects how shards are found:

- **`exact`** — `lrs` reverse-search enumeration + MILP witnesses (authoritative,
  but can be infeasible in high dimension).
- **`heuristic`** (default) — ray-shooting from the origin (+ an optional face-aligned
  phase for thin/unbounded cells). Scales to high-dimensional CMFs. Uses all
  cores (`HEURISTIC_WORKERS`, pool starts after `HEURISTIC_PARALLEL_AFTER_SECONDS`)
  and gives the **same shards for any worker count**; seeded from `GLOBAL_SEED`.
  It is not exhaustive: thin cells far from the origin can be missed (more so in
  high dimension — a lower `HEURISTIC_MISSING_MASS` finds more, at a time cost).
- **`auto`** — try `exact` within a time budget, fall back to
  `heuristic` on timeout. On a big CMF (e.g. full 6F5) exact does not finish, so `auto` spends the whole
  `EXACT_TIMEOUT_SECONDS` (1 h) before the heuristic runs.
- **`legacy`** — brute-force lattice scan (fallback only).

### Trajectory direction constraints (optional)

`config.extraction.TRAJECTORY_CONSTRAINTS` (default `None`) pins the **direction** of
every sampled trajectory, e.g. `{"x0": 12, "y1": 28}` means "always take 12 steps in
`x0` for every 28 in `y1`". Keys are CMF variable names; values are integers.

Because downstream trajectories may be length-scaled, only the **scale-invariant** part
is enforced: the reduced **ratio** between the fixed coordinates (`12:28 = 3:7`) and their
**sign**. So the constraint is a *homogeneous sub-cone* of the shard's recession cone,
which means:

- **Shards are filtered** — a shard whose cone admits no such direction is dropped at
  extraction (you only ever search shards that can contain a constrained trajectory).
- **Every sampler honours it** (folded into the flatland conditioner), and **search stays
  on the sub-cone** too — so all stages respect the constraint.
- A **single** fixed coordinate degenerates to a sign constraint (`x0 > 0`); you need
  **≥ 2** fixed coordinates for a real ratio. A fixed value of `0` means that coordinate
  is exactly `0`. The literal numbers survive only through their ratio/sign (a harvested
  direction for `{x0:12,y1:28}` may print as `(3,…,7)`).

### Trajectory samplers

The trajectory-direction samplers live in this package (`samplers/`,
`sampling_orchestrators/`), but they are **driven by the analysis and search
stages**, not by extraction itself — extraction only locates the shards. The
engine is chosen per stage by `config.analysis.SAMPLING_METHOD` /
`config.search.SAMPLING_METHOD` (there is no `extraction.SAMPLING_METHOD`):

- **`pt`** — Parallel-Tempering replica-exchange lattice walk (default; best in
  tightly constrained cones).
- **`discrete`** — a repulsive / PID-annealed discrete lattice walk.
- **`raycast`** — continuous guide-ray + raycast harvesting pipeline.

All randomness is reproducible from `config.search.GLOBAL_SEED` and runs in the
main process only (workers do deterministic work).

### Start points: which ones a walk can use (behaviour note, R59)

A walk reads p/q from the product of its step factors, from the start (`n = 0`) on: **type 2** multiplies `M(n)`,
**type 1** (RD's default) multiplies `M(n)^-T`. Whether a start can be used is decided by the **rank of the walk's
first factor, taken as its exact limit along the ray** (`dreamer/utils/walk_start.py`, `start_factor_rank`):

| first factor at the start | meaning | example (measured 2026-12-16) |
|---|---|---|
| rank ≥ 2 | **informative** — keep the start | type 2 from a start with `det M(0) = 0`: Marcovecchio's log 2 ray in 3F2(½) gives δ 0.3875 there and 0.058 one step further |
| rank ≤ 1 | **frozen** — every depth gives the same rational point | type 1 from a start with `det M(0) = 0`; a start on a pole wall walked towards the wall's far side |

Consequences:

* **"On a pole" and "`det M(0) = 0`" are not the criterion; the rank is.** The same wall start can be informative in
  one shard and frozen in the next. A pole of `M` can be informative for type 1 (its `M^-T` is finite: the
  type-1 image of a singular type-2 start), and `det M(0) = 0` is informative for type 2.
* **Never step along the ray just in case** — a singular start can carry the best δ of the ray.
* **A given start point is never moved.** When a given start + trajectory is frozen RD warns
  (`user_start_frozen`). The check is the exact rank alone — no walk of a fixed number of steps (R64): RD walks every
  informative start through its exact prefix. Switch with `extraction.CHECK_USER_START`.
* **`only_selected=True` stops instead of warning (R65).** When only the given seeds are searched, a seed RD cannot
  walk would silently change the run, so a frozen start (`user_start_frozen`), a frozen chosen side
  (`shard_side_frozen`) or a converted type-2 seed that cannot be walked (`type2_seed_unwalkable`) stops the run
  before any search, with a printout of what is wrong and what to give (`SelectedSeedError`). A start check that
  could not finish (time limit) tells nothing: RD warns (`start_check_unfinished`) and goes on.
* **Which shard a seed belongs to (R62).** A given start on a hyperplane does not say which shard is meant; RD
  steps along the given trajectory (past the last hyperplane it crosses) and takes the shard it lies in. When the
  trajectory **also** lies inside the hyperplane(s), stepping never leaves them and the shard cannot be determined.
  A second ray pointing from the start into the intended shard — the per-seed argument
  `selected_shard_rays=[...]` next to `selected_trajectories` (one entry per start point, `None` where not
  needed) — picks it: the seed is walked, from the given start, in the shard the second ray picks (any number of
  hyperplanes). If that side cannot be walked into from the given start, RD warns (`shard_side_frozen`) and does
  not move the start. **Without a second ray the seed is not treated (R83):** RD cannot know which side is meant,
  so it skips the seed with a warning event `seed_on_shard_wall` (the seed, the walls, and a request for another
  seed trajectory or a shard ray) and goes on with the other seeds and shards. A seed without trajectory whose start
  lies on a hyperplane is skipped with the same warning.
* **Walking through a pole (R61):** RD's numeric walk multiplies `M` and inverts at the end, which breaks on a
  pole of `M` (and, for type 1, on `det M = 0`). There the trajectory handler builds the exact product of the
  walk's first factors through the bad steps (`walk_prefix`: each `M^-T` — `M` for type 2 — as its limit along
  the ray) and continues numerically from the next step; the type-2 → type-1 conversion keeps such seeds.
  Marcovecchio's log 2 ray, requested as type 2 and converted, is walked this way and gives δ 0.388
  (`tests/test_pole_walk.py`). A ray that crosses a wall at a later step is assigned to the shard past its last
  crossing (a line crosses each wall once).

**Reloading shards without an extractor.** With `System(extractor=None)` the shards are rebuilt from
`system.EXPORT_CMFS` (`<cmf>__shards.jsonl` + the formatter JSON, `utils/storage/atlas_writer.load_shards_from_export`),
and without analyzers the prioritised ones again by `System.__import_priorities`. Only the encodings and interior points
are stored; the hyperplanes are re-derived with `extract_cmf_hyperplanes`, once per CMF and shared by all its shards
(R104: once per shard cost a dense CMF ~30 s each, ~40 min for the 81 kite shards on Zeus).

---

## Directory contents

| Path | What it contains |
|------|------------------|
| `extractor.py` | `ShardExtractorMod` — the stage orchestrator (groups CMFs, runs the strategy, exports `ShardDTO`s). |
| `hyperplanes.py` | `Hyperplane` + `extract_cmf_hyperplanes` — the canonical, deterministically-sorted singular hyperplane set. |
| `shard.py` | `Shard` — a CMF + constants + convex region (`A·x < b`) + interior point; trajectory validity tests. |
| `v2/` | The modern extractor: `lrs` I/O, MILP witnesses, reverse-search cells, ray-shooting, symmetry, and the `ExtractionManager` that routes the strategies. |
| `samplers/` | Trajectory-direction samplers (parallel tempering, discrete MCMC, raycaster, sphere, CHRR) + the flatland `conditioner`. |
| `sampling_orchestrators/` | `ShardSamplingOrchestrator` — picks + seeds the sampler per shard. |
| `utils/` | `initial_points.py` (legacy interior-point scan), `fast_gcd.py`. |

---

## Key configurations

`config.extraction.*` — `STRATEGY`, the `EXACT_*` / `HEURISTIC_*` budgets and
tuning knobs, `LOAD_SHARD_CACHE`, `IGNORE_DUPLICATE_SEARCHABLES`,
`CHECK_USER_START` (start points, above),
`TRAJECTORY_CONSTRAINTS` (the direction filter described above). (The sampler
engine is set on the analysis/search configs, not here — see above.) See the
[configuration index](../configs/README.md#extraction) for the full, annotated list.

---

## Extending this stage

**Add a new extraction module** → subclass `ExtractionModScheme` and implement
`execute()` returning `Dict[Constant, List[Shard]]`; wire it as
`System(extractor=MyExtractorMod)`. `ShardExtractorMod` is the reference.

**Add a new sampler** → implement a sampler in `samplers/` conforming to the
sampler interface and register it in the orchestrator's `SAMPLING_METHOD` switch.
