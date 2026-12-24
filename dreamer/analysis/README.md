# Analysis stage — `dreamer/analysis/`

> **Goal:** cheaply probe every shard, keep the ones that actually produce the
> constant, and rank them so the (expensive) search stage spends its budget
> where it matters.
> **Input:** `Dict[Constant, List[Shard]]` (from extraction).
> **Output:** `Dict[Constant, List[Shard]]` — the **same shards, filtered and
> ranked** (best first).

For where this stage sits in the whole pipeline, see the
[main README](../../README.md#system-structure).

---

## What this stage does

Extraction can hand over a lot of shards, and most of them may never converge to
the target constant. Analysis is the cheap triage pass:

1. **Sample** a modest number of trajectory directions in each shard
   (`config.analysis.NUM_TRAJECTORIES_FROM_DIM` controls how many, as a function
   of CMF dimension).
2. **Compute Tier-1 attributes** for each sampled trajectory — the cheap,
   always-available values: the irrationality measure **δ**, whether the
   trajectory **identified** the constant (identification pipeline: LLL by default, see
   `config.identification`), the limit, and the p/q
   convergent vectors. These are computed for *every* constant bound to the shard
   in a single shared walk, at the analysis stage's identification depth
   (`config.analysis.IDENTIFICATION_DEPTH_LADDER`,
   `IDENTIFICATION_REQUIRED_DIGITS` and `IDENTIFICATION_REQUIRED_DIGITS_AT`; R85). All default to `None` = the search's
   values (fit 800 → δ at 1000), so the search reuses the analysis rows. When set,
   the stage puts them on the `identification` section while it runs and restores
   the search values afterwards (also on an error).
3. **Filter**: a shard is discarded if the fraction of its sampled trajectories
   that identify the constant falls below `config.analysis.IDENTIFY_THRESHOLD`
   (`-1` disables filtering).
4. **Rank** the survivors by best δ (smaller CMF dimension breaks ties), and
   return them per constant.

### Where the results are written

Every analysed trajectory is one JSON line in a per-shard `<shard_id>.jsonl`
file. By default analysis writes into the **same** store the search stage uses
(`config.system.EXPORT_SEARCH_RESULTS`), so its Tier-1 records are already on
disk and **re-used** by the time search runs — when both stages identify at the
same depth, which is the default. With a separate analysis depth set
(`config.analysis.IDENTIFICATION_*`) the rows carry another Tier-1 fingerprint,
so the search **recomputes** the trajectories it samples again (accurate δ for
the search). Set `config.analysis.STORE_TRAJECTORIES_SEPARATELY = True` to keep the analysis
records in their own store (`EXPORT_ANALYSIS_RESULTS`); the search stage still
seeds its cache from there, so cross-stage reuse is preserved either way.

### Parallelism

Planning — loading each shard's JSONL, sampling its trajectories and checking
the cache — runs as one task per shard on a stage-wide process pool when there
are several shards and several cores (in the main process otherwise). The plans
are merged in shard order, so the result does not depend on the worker count.
A shard whose planning fails (after the pool's own recovery from dead workers:
fewer workers, then the task alone) is **skipped with a warning**, not fatal. At
the end of the stage one warning (event `analysis_shards_skipped`) lists every
skipped shard with its reason and start point, both absolute and relative to the
CMF shift. To rerun exactly that shard, pass the relative point to the CMF
formatter as `selected_start_points=[point]` with `only_selected=True`.
Every trajectory that needs a walk — across **all** shards — is then computed on
the same stage-wide process pool
(sized by `config.system.TOTAL_CORES`, capped by `STAGE_POOL_WORKERS`), with
dynamic load balancing (one trajectory at a time). Workers never touch
the JSONL files: they return rows to the main process, which is the single
writer (buffered appends). Results are taken **as they finish**
(`StagePool.imap_unordered`): one slow trajectory never holds back the workers
behind it. A shard's results are written and folded once all its trajectories are
in, in task order, so every shard file has the same row order whatever the
arrival order and worker count.

A trajectory whose symbolic matrix is not built within
`system.TRAJECTORY_MATRIX_TIMEOUT_SECONDS` (default 600 s) is skipped with a
`trajectory_matrix_timeout` warning event (shard, start, direction, limit) and the
stage carries on — a known blow-up of the symbolic build on long rays (Meijer-G
G^{4,2}_{4,4}, L1 = 64: > 30 min) otherwise holds the whole stage.

Because analysis and search share the same per-trajectory store and attribute
machinery, the analyzer is built on top of the search stage's `SerialSearcher`
(its `sample_pairs` only) rather than a separate engine.

---

## Directory contents

| Path | What it contains |
|------|------------------|
| `analyzers/serial_scan/analyzer_mod.py` | `AnalyzerModV1` — the stage orchestrator: dedup shards, sample, Tier-1, filter, rank. |
| `analysis_methods/serial_scan_analyzer.py` | **Deprecated** pre-DTO `Analyzer` (legacy δ path); not used by `AnalyzerModV1`, removed in dreamer v2. |

---

## Key configurations

`config.analysis.*` — `NUM_TRAJECTORIES_FROM_DIM`, `IDENTIFY_THRESHOLD`,
`SAMPLING_METHOD`, `STORE_TRAJECTORIES_SEPARATELY`, `USE_LIReC`, and the print
toggles. See the [configuration index](../configs/README.md#analysis).

---

## Extending this stage

**Add a new analysis module** → subclass `AnalyzerModScheme` and implement
`execute()` returning a ranked `Dict[Constant, List[Shard]]`; wire it as
`System(analyzers=[MyAnalyzerMod])`. You can pass several analyzers — the system
merges their rankings into a consensus order. `AnalyzerModV1` is the reference: it
samples trajectories, writes Tier-1 JSONL records, and ranks shards by best δ.

Start from the ready-to-copy skeleton in
[`examples/analysis.py`](../../examples/analysis.py), which stubs the probe-a-shard
class and the module, and matches the constructor signature `System` calls.
