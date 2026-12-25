# Ramanujan's Dreams — usage guide

This guide explains how to run Ramanujan's Dreams (RD): how to install it, how to describe what to search, how to
configure and run a search, how to read the results, and what to do when something goes wrong. It is written for
users. To change or extend RD, read [CONTRIBUTING.md](../CONTRIBUTING.md). For the mathematics behind each step, read
the [mathematical documentation](math/rd-math.pdf).

## Contents

1. [What RD does](#1-what-rd-does)
2. [Installation](#2-installation)
3. [A first run](#3-a-first-run)
4. [Describing what to search](#4-describing-what-to-search)
5. [Choosing the stage modules](#5-choosing-the-stage-modules)
6. [Configuration](#6-configuration)
7. [Results](#7-results)
8. [Running again: reuse and resume](#8-running-again-reuse-and-resume)
9. [Watching a run](#9-watching-a-run)
10. [Running on a cluster](#10-running-on-a-cluster)
11. [Recipes](#11-recipes)
12. [Warnings and troubleshooting](#12-warnings-and-troubleshooting)
13. [Further reading](#13-further-reading)

---

## 1. What RD does

RD looks for formulas for mathematical constants inside **CMFs** (conservative matrix fields). A CMF is a set of
matrices on an integer lattice. A **trajectory** is a walk on that lattice: a start point and a direction. Multiplying
the matrices along the walk gives a sequence of rationals `p_n / q_n`. When the sequence converges to a target constant
(for example ζ(3) or log 2), the walk is a formula for that constant. Its quality is measured by the **irrationality
measure δ**, which is better when higher.

The CMF's singular hyperplanes cut the lattice into **shards**. Every walk that stays inside one shard behaves alike,
so RD works shard by shard. One run passes through five stages:

| Stage | What it does |
|-------|--------------|
| **Loading** | Turns each target constant and its inspiration functions (for example a ₚF_q) into CMFs. |
| **Extraction** | Finds the shards of each CMF. |
| **Analysis** | Samples a few trajectories in every shard, records δ and identification, and ranks the shards. |
| **Search** | Searches the ranked shards hard for the trajectories with the highest δ. |
| **Post-process** | Checks the identified formulas with a deeper walk, and optionally computes expensive attributes and graphs. |

Every trajectory RD evaluates is stored as one JSON line on disk. A later run reuses what is stored instead of
computing it again.

---

## 2. Installation

RD runs on macOS and Linux. On Windows use [WSL](https://learn.microsoft.com/en-us/windows/wsl/install). It needs
Python 3.11 or newer.

```bash
pip install git+https://github.com/UriKH/Ramanujans-Dreams.git
```

To work from a clone instead (for the examples and tests):

```bash
git clone https://github.com/UriKH/Ramanujans-Dreams.git
cd Ramanujans-Dreams
conda env create -f environment.yaml      # or: pip install -e .
```

**Optional: the run monitor.** The live monitor described in [section 9](#9-watching-a-run) is a separate tool:

```bash
git clone https://github.com/RamanujanMachine/RD-RunMon.git
pip install rich
```

**Known installation issues**

- On macOS, installing `psycopg` / `psycopg2` can fail. In a conda environment run
  `conda install conda-forge::psycopg2` and install RD again.
- In an IDE the progress bars may look broken. In PyCharm enable
  `Run → Edit Configurations → Modify Options → Emulate terminal in output console`.

---

## 3. A first run

This searches the ₂F₁ CMF (z = −1) for log 2:

```python
from dreamer import System, analysis, search, extraction, log
from dreamer.loading import pFq

if __name__ == '__main__':
    System(
        function_sources=[pFq(log(2), 2, 1, -1)],         # the CMF to search, and the constant it is searched for
        extractor=extraction.extractor.ShardExtractorMod,  # find the shards
        analyzers=[analysis.AnalyzerModV1],                # rank the shards
        searcher=search.SearcherModV1,                     # search the ranked shards
    ).run(constants=[log(2)])
```

Keep the `if __name__ == '__main__':` guard. RD uses process pools, and without the guard every worker process would
start the run again.

**What you see.** RD prints each stage with progress bars, and a line for every warning. When it finishes, it writes:

| Where | What |
|-------|------|
| `search_results.tempdir/<shard_id>.jsonl` | One line per evaluated (trajectory, constant): δ, identification, the formula, … |
| `search_results.tempdir/summary.md` | A readable summary of the run: shards, best δ per constant and CMF, identified forms. |
| `runs/<run id>/` | The run monitor's event log (`events.jsonl`) and latest status (`status.json`); `runs/latest` is the newest run. |

All of these paths can be changed ([section 6](#6-configuration)). The file [examples/main_example.py](../examples/main_example.py)
is the same run with every commonly used setting written out and commented.

---

## 4. Describing what to search

### 4.1 Constants

Ready-made constants are imported from `dreamer`:

```python
from dreamer import pi, e, euler_gamma, catalan, gompertz, pi_squared, calegary, zeta, log, sqrt, power

zeta(3)          # ζ(3)
log(2)           # log 2
sqrt(2)          # √2
power(pi, 2)     # π²
```

A constant can also be given by its registered name (`'pi'`, `'zeta-3'`, …). `System.run(constants=...)` takes one
constant or a list. Without it, RD uses the names in `config.system.CONSTANTS`.

**Joint constants.** To look for one walk that gives several constants with a common denominator (for example ζ(3)
and ζ(4) together):

```python
from dreamer.utils.constants.ready_made_consts import joint
target = joint(zeta(3), zeta(4))
```

Set `config.system.OPTIMIZATION_OBJECTIVE = 'joint_delta'` so the search optimises the joint δ. See
[examples/joint_delta/](../examples/joint_delta).

**Your own constant.** `Constant(name, sympy_expression)` registers a new constant:

```python
import sympy as sp
from dreamer import Constant
my_const = Constant('apery_like', sp.zeta(3) / sp.pi**2)
```

### 4.2 CMFs: formatters

You don't build CMF matrices yourself. You name an inspiration function, and a **formatter** builds its CMF:

| Formatter | CMF | Arguments |
|-----------|-----|-----------|
| `pFq(const, p, q, z)` | hypergeometric ₚF_q | `p` upper and `q` lower parameters, argument `z` |
| `MeijerG(const, m, n, p, q, z)` | Meijer G | the four indices and `z` |
| `BaseCMF(const, cmf_name, cmf)` | any `ramanujantools` CMF | a name, and the CMF object itself |

All three are imported from `dreamer.loading`. `const` is the constant (or list of constants) to search this CMF for.
The same CMF can be listed for several constants; it is loaded once.

Every formatter also takes these optional arguments:

| Argument | Meaning |
|----------|---------|
| `shifts` | Shifts the lattice: one exact number per axis (an integer or `sp.Rational`, never a float). `None` = no shift. |
| `use_inv_t` | Walk type of this CMF: `True` = type 1 (the inverse transpose of the walk, RD's default), `False` = type 2 (the walk itself), `None` = follow `config.search.DEFAULT_USES_INV_T`. |
| `selected_start_points` | Your own start points (seeds), relative to `shifts`. |
| `selected_trajectories` | One direction per seed (or `None`), walked from that seed. |
| `selected_shard_rays` | One extra direction per seed (or `None`), needed only when a seed lies on a shard wall (see below). |
| `only_selected` | `True` = search only the shards of your seeds; `False` (default) = all shards, plus your seeds. |

**Type-2 walks of pFq and MeijerG.** A type-2 walk of these CMFs is the type-1 walk of another CMF of the same family
(its formal adjoint). RD converts the request, the seeds and the shifts by itself and stores your original
coordinates in each row (`"type2"`). See the [loading README](../dreamer/loading/README.md#type-2-requests-of-pfq-and-meijerg-are-walked-as-type-1).

### 4.3 Seeds: your own start points and directions

A seed is a start point and a direction you already know. RD searches the shard the seed lies in and walks the seed
itself:

```python
import sympy as sp
# Marcovecchio's log 2 formula: a type-2 walk of 3F2(1/2)
pFq(log(2), 3, 2, sp.Rational(1, 2), use_inv_t=False,
    selected_start_points=[(1, 1, 1, 2, 1)],
    selected_trajectories=[(7, 5, 6, 2, 1)],
    only_selected=True)                      # search only this seed's shard
```

How RD treats a seed:

- **The start point is never moved.** If the walk from it cannot read anything (it is "frozen": every depth gives the
  same rational), RD warns with `user_start_frozen`. With `only_selected=True` it stops before any search instead,
  because a run of only that seed would otherwise silently produce nothing (`SelectedSeedError`).
- **Which shard.** A start point on a wall is fine when the direction leaves the wall: RD takes the shard the walk
  enters.
- **A seed inside a wall.** When the start point **and** the direction both lie inside a wall (for example
  Σa − Σb = p − 1 of a Meijer G CMF), the walk never leaves it, and RD can't tell which shard on either side you mean.
  Give a shard ray: a second direction pointing from the start into the shard you want.

  ```python
  selected_shard_rays=[(-1, 0, 0, 0, 0, 0, 0, 0, 0, 0)]   # lower a0 by one: the side Σa − Σb < p − 1
  ```

  The shard ray only picks the side; the seed still walks its own direction. **Without a shard ray the seed is not
  treated:** RD skips it with the warning `seed_on_shard_wall` and goes on with the other seeds and shards. To use the
  seed, give another trajectory (one that leaves the wall) or a shard ray.

### 4.4 Other sources

`function_sources` may mix three kinds of source:

| Source | Example | Use |
|--------|---------|-----|
| Formatter | `pFq(log(2), 2, 1, -1)` | the usual case |
| Exported CMFs | `'./CMFs/log-2'` | reload the CMFs a past run exported to `config.system.EXPORT_CMFS` (the folder name is the constant) |
| Database module | `BasicDBMod(json_path='cmfs.json')` | read or store CMF descriptions in a database (`config.database.USAGE`) |

---

## 5. Choosing the stage modules

`System` takes one module per stage. The defaults below are what most runs use.

| Argument | Module | Notes |
|----------|--------|-------|
| `extractor` | `extraction.extractor.ShardExtractorMod` | Without it, shards are reloaded from `config.system.EXPORT_CMFS`. |
| `analyzers` | `[analysis.AnalyzerModV1]` | Without it, the ranked shards are reloaded from `config.system.EXPORT_ANALYSIS_PRIORITIES`. |
| `searcher` | one of the table below | Required. |
| `post_processor` | `post_process.Tier3PostProcessModV1` | The default. It runs even when you don't pass it ([section 7.3](#73-post-process-checks-and-extra-attributes)). |

**Searchers** (`from dreamer import search`):

| Searcher | Method | When to use |
|----------|--------|-------------|
| `SearcherModV1` | "hedgehog": sample many directions in each shard | The default; broad coverage. |
| `SimulatedAnnealingMod` | simulated annealing over directions | Climbing δ in large shards; runs several shards at once. |
| `HybridSPSAMod` | stochastic gradient (batched SPSA with restarts, line search along the δ-ridge of the best rays, `SPSA_BATCHED_UPDATE='ridge'`; `SPSA_MODE='classic'` = SPSA + Adam) | The recommended climber (R88): on real walks it reached the best δ more often than `SimulatedAnnealingMod` at about 2.5× less compute. |
| `GeneticSearchModV2` | genetic algorithm | An alternative climber. |
| `SmallAngleSearchMod`, `GradientAscentMod` | — | Deprecated; kept for old runs. |

Every searcher ends with the **shard consolidation pass**: each identified trajectory is offered the formulas its
shard's other trajectories found, and takes one only when it passes every identification check and raises δ. When a
shard is searched again, its stored rows are re-walked for the pass only if the new run found a formula none of them
holds.

**Deep re-walk of the finalists** (off by default; `config.search.DEEP_REWALK = True` turns it on): after the
consolidation pass, the shard's top 5 distinct finalists are walked deeper (depths 1000 … 4000) with the formula they
already have, and the shard best is chosen by the mean δ over the depths walked. One δ read is noisy, so the search's
pick is often slightly too high or the wrong ray; the mean of several depths is steadier. It is skipped when the
winner is clear (fewer than 2 finalists within 0.005 of the best). It costs at most 1 % of the shard's own search time,
and at most 1 % of the run's search time overall; a ray stops at the deepest depth its share of that budget allows.
The search rows are not changed: each walked finalist gets `deep_delta` (the mean), `deep_delta_depths`,
`deep_delta_values`, `deep_delta_ladder` and `deep_rewalk_pick`. A `deep_rewalk` event per shard and constant says
what was walked or skipped and the time used, and `summary.md` gets a "Deep re-walk of the finalists" section.

With the deep re-walk on, the run's headline **Best δ** is ranked only among the shards' deep picks, by their mean δ
over the deep depths (labelled, e.g. "deep re-walk pick, mean δ over depths 1000…4000"), with the pick's shard's
search best δ next to it. Shards without a pick (skipped: clear winner, budget, …) are never ranked with them — a
depth-1000 read is another kind of measurement — and are listed apart as **not deep-checked** with their search best.
When no shard has a pick, the headline is the search best as without the step. This holds for the "Best δ for …" log line at the end of the search (with the pick's ray, form and
δ at the deepest depth), the `summary.md` overview, per-CMF and per-shard tables and "Overall best δ" block, and the
run monitor, where the picks go to their own "deep δ" board per CMF (`<cmf> · deep re-walk`, the item names the
depths and the search best δ) next to the search δ board. Stored rows are unchanged; with the deep re-walk off, all of
these are exactly as before.

Finalists come only from rows that hold under the current settings (no stale row, no patch line without its base
row). A resumed shard keeps its earlier search time for the budget, and keeps an earlier result (same settings, same
finalists and search δ) instead of re-walking shallower; at most one row per constant carries `deep_rewalk_pick`.
The deep fields of a row count only for the row as it was walked (`deep_base`: its fingerprint, δ and form; a later
recompute or new form invalidates them) and only from this run (`deep_run_id`; the summary section and the headline
read only this run's records).

```python
config.configure(search={"DEEP_REWALK": True})                 # the approved rule (R96)
config.configure(search={"DEEP_REWALK": True,                  # every part is a setting
                         "DEEP_REWALK_FINALISTS": 5,           # K distinct finalists
                         "DEEP_REWALK_GATE_BAND": 0.005,       # skip unless 2 are within this of the best
                         "DEEP_REWALK_DEPTHS": (1000, 1250, 1600, 2000, 2500, 3200, 4000),
                         "DEEP_REWALK_SHARD_BUDGET": 0.01,     # share of the shard's search time
                         "DEEP_REWALK_RUN_BUDGET": 0.01,       # share of the run's search time
                         "DEEP_REWALK_COST_EXPONENT": 1.4,     # cost to depth D grows as D^1.4
                         "DEEP_REWALK_DUPLICATE_TOL": 1e-12})  # same form and δ within this: one finalist
```

**Extraction strategy** (`config.extraction.STRATEGY`):

| Value | Method | Notes |
|-------|--------|-------|
| `'heuristic'` (default) | ray shooting | Seconds even on large CMFs (a full ₆F₅ in about 16 s). May miss a few small shards: on log5 4F3 it found 276 of the 280. |
| `'exact'` | vertex enumeration (lrs) + integer programming | Every shard; can take hours on large CMFs. |
| `'auto'` | exact, then heuristic on timeout | Exact gets `EXACT_TIMEOUT_SECONDS` (1 h) first. |
| `'legacy'` | lattice scan | Old behaviour, small CMFs only. |

Use `'exact'` when you need every shard of a small CMF.

---

## 6. Configuration

All settings live in one global object, grouped in categories:

```python
from dreamer import config

config.extraction.STRATEGY                      # read a setting

config.configure(                               # change any number of settings
    extraction={'STRATEGY': 'heuristic', 'IGNORE_DUPLICATE_SEARCHABLES': True},
    search={'MAX_TRAJECTORY_LENGTH': 20},
    system={'EXPORT_SEARCH_RESULTS': './results'},
)

config.search.display()                         # list a category's settings, values and descriptions
```

Call `config.configure(...)` before `System(...).run()`. Settings that take a function (such as
`NUM_TRAJECTORIES_FROM_DIM`) need a function defined at module level, not a `lambda`, because worker processes
receive it by pickling.

A mistyped or out-of-range value fails at once: `config.configure(...)` raises `ValueError` naming the setting, the
bad value and the allowed values (and keeps the old value). A mistyped setting or section name (`COMMON_FACTOR_SERACH`,
`identifcation`) raises too, with the closest real names, before anything is changed; and `System(...).run()` checks every setting again before
its first stage, so a value set directly (`config.search.X = ...`) fails there too, not hours into a run.

### The settings you are most likely to change

| Setting | Default | Meaning |
|---------|---------|---------|
| `system.OPTIMIZATION_OBJECTIVE` | `'delta'` | What analysis ranks by and search maximises (`'joint_delta'` for joint constants). |
| `system.EXPORT_SEARCH_RESULTS` | `'search_results.tempdir'` | Folder of the per-shard result files. |
| `system.EXPORT_CMFS` | `None` | Folder to export the CMFs and their shards to (for reloading). |
| `system.EXPORT_ANALYSIS_PRIORITIES` | `None` | Folder to export the shard ranking to (to skip analysis next time). |
| `system.TOTAL_CORES` | `None` | Cores to use; `None` = what the machine or batch job gives. |
| `search.ANNEAL_BUDGET_STEPS` | `200` | Simulated annealing's budget and cooling clock, in full neighbourhoods: a shard × constant ends after 200 · 2 · d_flat distinct rays (kite: 2400), each counted once whether walked or read from a stored row (so a resumed shard repeats its path). The temperature keeps a typical worsening move's acceptance at `ANNEAL_P0` 0.9, falling to `ANNEAL_P_END` 0.01 near the end (`ANNEAL_P_POWER` 4). 150 is cheaper (equal δ on the non-kite families checked, worse on 3 kite shards). `config.configure(search=LEGACY_ANNEAL_SETTINGS)` (from `dreamer.configs.search`) restores the pre-R87 schedule. |
| `search.ANNEAL_ELASTIC_CORES` | `True` | Elastic cores: when shards run concurrently and none is queued, a finished shard's cores are lent to the shards still running (never more workers than the shard plan's total). Rows are unchanged. Needs a start method that can add workers (the default `'auto'`); with `system.POOL_START_METHOD='fork'` it does nothing and `System.run` warns. |
| `system.POOL_BORROW_INTERVAL_S` | `2.0` | Elastic cores: a pool asks for more workers at most once per this many seconds (a number ≥ 0; 0 = no limit). |
| `system.POOL_BORROW_IDLE_S` | `10.0` | Elastic cores: a pool gives borrowed cores back once its unfinished tasks stayed at or below its own workers this long (a number ≥ 0; 0 = only when the pool closes). |
| `system.REUSE_POLICY` | `'strict'` | How stored results are reused ([section 8](#8-running-again-reuse-and-resume)). |
| `extraction.STRATEGY` | `'heuristic'` | Shard extraction method ([section 5](#5-choosing-the-stage-modules)). |
| `extraction.IGNORE_DUPLICATE_SEARCHABLES` | `False` | Keep one shard per symmetry class of the CMF family. Recommended for pFq and Meijer G. |
| `extraction.TRAJECTORY_CONSTRAINTS` | `None` | Fix the ratio of some direction coordinates, e.g. `{'x0': 12, 'y1': 28}`. |
| `analysis.NUM_TRAJECTORIES_FROM_DIM` | `10 ** dim` | Trajectories analysis samples in the **whole** direction space of that dimension; each shard gets its share (below). |
| `analysis.IDENTIFY_THRESHOLD` | `-1` (off) | Drop shards where fewer than this fraction of the samples identify the constant. |
| `analysis.IDENTIFICATION_DEPTH_LADDER` | `None` (= the search's ladder) | Fit depths of the analysis stage only. By default the analysis walks as deep as the search (fit 800, δ at 1000), so the search reuses its rows; a tuple such as `(600, 1200, 2400)` makes the analysis cheaper, but the search then recomputes those rows. |
| `analysis.IDENTIFICATION_REQUIRED_DIGITS` | `None` (= the search's value) | Digits a formula must hold during the analysis stage. |
| `analysis.IDENTIFICATION_REQUIRED_DIGITS_AT` | `None` (= the search's value) | Where those digits are counted during the analysis stage (`'delta'` or `'fit'`). Each `analysis.IDENTIFICATION_*` override is `None` or follows the rule of its `identification.*` setting. |
| `search.NUM_TRAJECTORIES_FROM_DIM` | `10 ** dim` | The same for the hedgehog searcher. |
| `search.MAX_TRAJECTORY_LENGTH` | `60` | Largest length of a sampled direction. |
| `search.DEFAULT_USES_INV_T` | `True` | Global walk type (type 1). |
| `search.TIER2_ATTRIBUTES` | eigenvalues, … | Extra attributes computed during search ([section 7.2](#72-attributes-tier-1-2-and-3)). |
| `search.GLOBAL_SEED` | `42` | Seed of every random choice; `None` for a different run each time. |
| `search.MICRO_CLIMB_MAX_TIES` | `50` | Micro-climb: at most this many rays tied with a shard's best score are climbed (`0`/`None` = all; a cut is reported as a `micro_climb_ties_capped` event). A negative value is an error. |
| `search.MICRO_CLIMB_SCHEDULE` | `'async'` | How the tied climbs share the eval pool: `'async'` (each climb steps as soon as its own walks return) or `'rounds'` (every round waits for its slowest walk). Same results, only the wall time differs. Any other value is an error. |
| `search.MICRO_CLIMB_TIE_BAND` | `0.01` | Micro-climb: a ray is tied with the shard's best when its score is ≥ best − band (inclusive; a number ≥ 0 in the objective's units, `0` = equal scores only). `None` = round to `MICRO_CLIMB_TIE_DECIMALS` instead. A bad value is an error. |
| `search.MICRO_CLIMB_TIE_DECIMALS` | `2` | Micro-climb, only with `MICRO_CLIMB_TIE_BAND = None`: tied = the score rounds to the best's value at this many decimals (an int ≥ 0; `2` = the rule before R94). |
| `identification.DEPTH_LADDER` | `(800, 1600, 3200)` | Fit depths of the search (δ is read at 1.25 × the fit depth, so at 1000); a deeper rung only when the formula does not yet hold its digits. Strictly increasing positive ints. |
| `identification.REQUIRED_DIGITS` | `1000` | Digits a formula must hold before RD stores it; the walk goes deeper until it does. An int > 0. |
| `identification.REQUIRED_DIGITS_AT` | `'delta'` | Where those digits are counted: `'delta'` = at the depth δ is read (1000 with the default ladder), `'fit'` = at the fit depth (800). Any other value is an error. |
| `identification.COMMON_FACTOR_SEARCH` | `'cells'` | Also looks for a better formula of the same convergence rate whose numerator and denominator share a large factor (a much better δ), measured from the walk itself, for any CMF; `'off'` = without. Measured cost: 2–9 % of the walk + identification time per formula, about 3–4 % of a small whole search. Changing it does not recompute stored rows (use `system.REUSE_POLICY = 'recompute'` to re-identify them). Any other value is an error. |
| `identification.LLL_BACKEND` | `'fpylll'` | LLL implementation: `'fpylll'` (fplll, the default) or `'flint'` (python-flint; faster with python-flint 0.9, slower with 0.8 as on Zeus). Bases may differ, so a formula can change in rare cases; stored rows of either backend are reused. Any other value is an error. |
| `post_process.VERIFY_FORMS` | `True` | The deep-walk check of every identified formula. |
| `logging.GENERATE_LOGS` | `False` | Also write a log file with every message. |
| `monitor.ENABLED` | `True` | The live run monitor. |

**How many trajectories a shard gets.** `NUM_TRAJECTORIES_FROM_DIM` is a function of the dimension `d` that gives a
count for the whole `d`-dimensional direction space. Each shard samples that count times its share of the space's
volume (× 1.05), and at least 5. A CMF cut into many shards therefore gives few samples to each small shard; raise the
count to sample them more densely.

The [configuration README](../dreamer/configs/README.md) lists every category and setting. In a session,
`config.<category>.display()` always shows the current values.

---

## 7. Results

### 7.1 The result files

Each shard has one file, `<EXPORT_SEARCH_RESULTS>/<shard_id>.jsonl`. Each line is one (trajectory, constant) result.
The main fields:

| Field | Meaning |
|-------|---------|
| `cmf_id`, `shard_id`, `constant` | Where the walk lies, and the constant this row is about. |
| `start_point`, `direction` | The trajectory. Rationals are written as strings such as `"7/2"`. |
| `delta` | The irrationality measure δ (`-inf` = did not converge). |
| `identified` | Whether a formula `p/q` for the constant was found. |
| `p_vector`, `q_vector` | The formula: the constant is approximated by `(p · v_n)/(q · v_n)` on the walk's column. |
| `identify_reason` | Why the row is or is not identified (`identified`, `no form`, `not converging`, `frozen walk`, `walk failed`, …; see [identification/README.md](../dreamer/utils/identification/README.md#reasons)). |
| `walk_type`, `walk_depth`, `delta_depth` | How the walk was computed. |
| `verified`, `verify_digits`, … | The post-process check of the formula ([section 7.3](#73-post-process-checks-and-extra-attributes)). |
| `code_version` | Commit and library versions, to reproduce the row. |

Later stages never rewrite a line: they append *patch* lines with new fields for the same trajectory. Read the files
with the browser in [data_utils/search_data.py](../data_utils/search_data.py), which merges the patches:

```bash
python data_utils/search_data.py --root ./search_results.tempdir list-shards <cmf_id>
python data_utils/search_data.py --root ./search_results.tempdir list-trajectories <shard_id>
python data_utils/search_data.py --root ./search_results.tempdir show-trajectory <trajectory_id>
```

`summary.md`, next to the result files, gives the overview: shards, best δ per constant and CMF, and the identified
formulas.

### 7.2 Attributes: Tier 1, 2 and 3

| Tier | Computed | Examples | Set by |
|------|----------|----------|--------|
| 1 | for every trajectory | `delta`, `identified`, `p_vector`, `q_vector`, limit | always |
| 2 | during search, in the same task as the walk | eigenvalues, spectral gap, convergence rate | `search.TIER2_ATTRIBUTES` |
| 3 | once after search | asymptotics, full δ sequences, recurrence relations | `post_process.TIER3_ATTRIBUTES` |

An entry is an attribute name, or a pair `(attribute, condition)` that limits it to some trajectories:

```python
config.configure(post_process={'TIER3_ATTRIBUTES': (
    ('relation', 'if_identified'),                          # only identified trajectories
    ('delta_sequence', 'top 10 highest delta in shard'),     # the 10 best per shard
    ('asymptotics', 'top 3 highest convergence_rate in cmf'),
)})
```

The [post-process README](../dreamer/post_process/README.md) has the full list of attributes and conditions.

### 7.3 Post-process: checks and extra attributes

The post-process stage runs once after search. Even without `post_processor=` it does one thing by default:
**it checks every identified formula.** For each distinct formula in a shard, its best trajectory is walked to twice
its depth. The formula must still hold its digits there, or the row is marked `verified: false` and RD warns
(`form_verification_failed`). Nothing is deleted. Switch the check off with `post_process={'VERIFY_FORMS': False}`.
Formulas of joint constants are not checked yet; the stage says how many it skipped.

The stage also computes Tier-3 attributes and graphs, when configured. Graphs are switched on in `config.graph` and
written to `config.system.EXPORT_GRAPHS`:

```python
config.configure(graph={
    'PLOT_BEST_DELTA_SEQUENCE': True,   # δ against depth for the best trajectory per CMF and constant
    'PLOT_DELTA_HISTOGRAMS': True,      # δ histograms per shard and per CMF
    'WRITE_BUMPINESS_TABLE': True,      # how rough δ is across each shard
})
```

---

## 8. Running again: reuse and resume

**Results are reused.** The result folder is kept between runs (unless it is empty and its name ends with the
`.tempdir` suffix). Every stored value carries a fingerprint of the settings it depends on. A new run reuses a value
while its fingerprint matches, and computes only what is missing or out of date. Each stage reports this, for example
`120 trajectories → 80 reused · 10 Tier-2 only · 30 new`.

`system.REUSE_POLICY` controls this:

| Value | Behaviour |
|-------|-----------|
| `'strict'` (default) | Reuse a value only while its fingerprint matches. A row identified at a deeper `identification.DEPTH_LADDER` / higher `REQUIRED_DIGITS` (everything else the same) is reused too. |
| `'keep'` | Reuse every stored value, even when the settings changed. |
| `'recompute'` | Ignore what earlier runs stored. "Earlier runs" are told apart by `system.RUN_ID`: a fresh one is drawn per run unless you set it, so a resumed `'recompute'` run needs the same `RUN_ID` (see below). |

A Tier-1 row identified **deeper** than the current settings stays fresh too (R85, user 2026-12-23): same other Tier-1 inputs (walk depth, walk type, other knobs, code version), at least as many `identification.DEPTH_LADDER` rungs with each rung ≥ the current one, `REQUIRED_DIGITS` ≥ the current one, an identified row counted at the fit depth or both at the δ depth (`REQUIRED_DIGITS_AT`), and, for an unidentified row, only reason `low precision identification`, with digits counted at least as deep and no stricter digit bar per counted step at any rung (any other unidentified reason — walk failed, frozen walk, held-out check failed, not converging, no form — is compared strictly: it does not improve steadily with depth). Rows store the knob values for this (`tier1_depth`); rows written before 2026-12-23 have only the hash and are compared strictly.

**A stopped run resumes.** Run the same script again with the same result folder. What was stored is reused, and the
run continues from there. With `REUSE_POLICY='recompute'`, also set `config.system.RUN_ID` to the id the stopped run
logged at its start (the line `RUN_ID <id> (drawn; ...)`; it is also the end of the run's `runs/<timestamp>-<id>`
folder name). Without it the resumed run draws a new id and recomputes everything again.

**Skip stages you already ran:**

- *Extraction:* set `system.EXPORT_CMFS` in the first run. Next time either pass the exported folder as a source
  (`function_sources=['./CMFs/log-2']`), or keep the extractor and set `extraction.LOAD_SHARD_CACHE = True` to load the
  stored shards instead of extracting again.
- *Analysis:* set `system.EXPORT_ANALYSIS_PRIORITIES` in the first run. Next time leave out `analyzers=`, and the
  stored ranking is used.

**Re-running old results with new settings.** Some settings are not part of a stored row's fingerprint, so
`'strict'` keeps stored rows when you change them:

- `identification.COMMON_FACTOR_SEARCH` and `identification.COMMON_FACTOR_LADDER` (`KEEP_STORED_KNOBS`): a stored
  row keeps the form it was identified with. Only rows computed from now on use the new value.
- `identification.LLL_BACKEND` (`EXEMPT_KNOBS`): rows of both backends are treated as valid.

To recompute such rows, use a fresh result folder, or `system.REUSE_POLICY = 'recompute'`. A `'recompute'` run tells
its own rows from earlier ones by `system.RUN_ID`. To resume a stopped `'recompute'` run, set `RUN_ID` to the id it
logged at its start; otherwise everything is computed again. This needs PR #99 (`fix/audit-recompute-resume`).
Before that PR, every `System.run` draws a new id and a `'recompute'` run cannot resume.

---

## 9. Watching a run

Each run writes to `runs/<run id>/` (`config.monitor.RUN_DIR`; `runs/latest` points to the newest):

- `events.jsonl`: one JSON event per line, including warnings, failures, new best δ, watchdog alerts and walltime
  warnings. Search it with `grep` or `jq`.
- `status.json`: the latest snapshot of stage, progress and resources.

With the [run monitor](#2-installation), from its folder:

```bash
python runmon watch runs/latest                                       # stage, progress, CPU and memory per process, events
python runmon watch ~/work/myrun/runs/latest --ssh user@login.cluster # a run inside a cluster job
python runmon web runs/latest                                         # the same in a browser (http://127.0.0.1:8765/)
python runmon query runs/latest --level WARNING --since 2h            # search the event log
```

Switch the monitor off with `config.configure(monitor={'ENABLED': False})`.

---

## 10. Running on a cluster

Inside a PBS or Slurm job, RD sizes itself to the job: it uses the job's cores (`$NCPUS`, `$SLURM_CPUS_PER_TASK`) and
memory, and warns before the walltime runs out. You don't need to set `TOTAL_CORES` or `MEMORY_LIMIT_MB`.

- Keep the result folder on storage that outlives the job, so a stopped job can resume ([section 8](#8-running-again-reuse-and-resume)).
- Watch a running job from your own machine with `runmon watch <run dir> --ssh <login node>`.
- Worker memory is managed by RD: it starts fewer workers when memory is short, and restarts a worker that dies
  without losing the rows already written.
- With several shards at a time (`search.ANNEAL_CONCURRENT_SHARDS`), the cores of finished shards go to the shards
  still running (`search.ANNEAL_ELASTIC_CORES`, on by default), so the tail of a run keeps the job's cores busy without
  using more than it was given.

---

## 11. Recipes

**A quick test run.** Few trajectories, so the run takes seconds (the 2F1 log 2 run below: about 10 s on a laptop,
18 shards, 5–11 trajectories each):

```python
from dreamer import System, config, analysis, search, extraction, log
from dreamer.loading import pFq

def few(dim):          # module-level: worker processes receive it by pickling
    return 20          # for the whole space; each shard gets its volume share, at least 5

if __name__ == '__main__':
    config.configure(analysis={'NUM_TRAJECTORIES_FROM_DIM': few},
                     search={'NUM_TRAJECTORIES_FROM_DIM': few},
                     system={'EXPORT_SEARCH_RESULTS': './test_results'})
    System(function_sources=[pFq(log(2), 2, 1, -1)],
           extractor=extraction.extractor.ShardExtractorMod,
           analyzers=[analysis.AnalyzerModV1],
           searcher=search.SearcherModV1).run(constants=[log(2)])
```

**Search around a known formula.** Give it as a seed with `only_selected=True` ([section 4.3](#43-seeds-your-own-start-points-and-directions)).
Analysis samples the seed's shard, and the searcher climbs from there.

**Several constants in one CMF.** List them in the formatter and in `run`; one walk serves all of them:

```python
pFq([zeta(3), pi_squared], 3, 2, 1)
...run(constants=[zeta(3), pi_squared])
```

**A joint constant.** See [examples/joint_delta/](../examples/joint_delta) for two complete runs on a Meijer G CMF,
including a seed inside a wall with its shard ray.

**A large CMF (₆F₅, ₈F₇, Meijer G).** Keep `STRATEGY='heuristic'`, set `IGNORE_DUPLICATE_SEARCHABLES=True`, export the
CMFs (`EXPORT_CMFS`) so later runs skip extraction, and prefer `HybridSPSAMod` (or `SimulatedAnnealingMod`) to the
hedgehog searcher. Run it on a cluster.

**Directions with a fixed ratio.** `extraction={'TRAJECTORY_CONSTRAINTS': {'x0': 12, 'y1': 28}}` keeps only directions
with x0 : y1 = 3 : 7 (and those signs). Shards that cannot hold such a direction are dropped at extraction.

---

## 12. Warnings and troubleshooting

### Warnings RD prints

Every warning is also an event in `runs/<run id>/events.jsonl`.

| Warning | Meaning | What to do |
|---------|---------|------------|
| `seed_on_shard_wall` | A seed's start and direction lie inside a wall and no shard ray was given; the seed was skipped. | Give another trajectory that leaves the wall, or a shard ray ([4.3](#43-seeds-your-own-start-points-and-directions)). |
| `user_start_frozen` | The walk from your start point cannot read anything: every depth gives the same rational. | Choose another start point or direction. |
| `frozen_walk` | A walk's start is a pole whose exact limit is frozen (rank ≤ 1), or its exact product has rank ≤ 1; the row gets `identify_reason` `frozen walk` (not `walk failed`). The message names the pole step(s) or depth, the rank, and the nearest start on the ray that walks, start + k·direction with k ≤ 3 (checked; fields `suggested_k`, `suggested_start`). The start is not moved. | Walk the ray from the suggested start, or choose another start or direction. |
| `start_unwalkable` | A walk cannot pass a pole near its start and is not known to be frozen: the exact limit there cannot be decided (`prefix undecided`), cannot be built (`no exact prefix`: too long or over its time limit), or the walk is singular (`singular walk`). The row stays `walk failed`; the start is not moved. The message names the start, the direction, the reason and the nearest start on the ray that walks (as for `frozen_walk`). | Walk the ray from the suggested start, or choose another start or direction. |
| `shard_side_frozen` | The side your shard ray picks cannot be walked into from your start point. | Choose another start point, or the other side. |
| `type2_seed_unwalkable` | A type-2 seed, converted to type 1, cannot be walked; it was skipped. | Choose another seed. |
| `start_check_unfinished` | The check of a seed did not finish in time; the seed is used anyway. | Check the seed if its results look constant. |
| `form_verification_failed` | An identified formula failed the deeper walk. | Treat that formula as unconfirmed; look at its `verify_*` fields. |
| `milp_time_limit` | Extraction could not find a lattice point in one cell in time; that cell was skipped. | Usually harmless. Use `STRATEGY='exact'` if you need every shard. |
| `watchdog`, `walltime…` | A process looks stuck, or a batch job is near its walltime. | Watch the run; resume it later if it is stopped. |

### Errors that stop a run

- **`ValueError: bad setting <category>.<KNOB> = …; allowed: …`.** A setting is mistyped or out of range (raised by
  `config.configure` or at the start of `System.run`, before any work). Use one of the allowed values in the message.
- **`SelectedSeedError`.** With `only_selected=True`, a seed cannot be walked (frozen start, frozen side, or an
  unwalkable type-2 seed). The message says what is wrong. Fix the seed, or run with `only_selected=False`.
- **`ValueError` about `selected_shard_rays`.** The shard ray you gave also lies inside the wall, or points into a
  cell with no lattice point. Give a shard ray that leaves every wall the seed lies in.
- **`ValueError` about shifts.** Shifts must be exact integers or `sp.Rational`, never floats.

### Common problems

| Problem | Cause and fix |
|---------|---------------|
| Every worker starts the run again, or pickling errors | Put the run under `if __name__ == '__main__':`, and define functions passed in the config at module level. |
| Extraction takes an hour on a large CMF | `STRATEGY` is `'auto'` or `'exact'`; use `'heuristic'`. |
| No shards are searched | `IDENTIFY_THRESHOLD` dropped them all, or every seed of an `only_selected` run was skipped. Read the warnings and `summary.md`. |
| Results did not change after changing a setting | That setting is not part of the stored values' fingerprints, or `REUSE_POLICY='keep'`. Use `'recompute'` or a new result folder. |
| The run uses too much memory | Set `system.MEMORY_LIMIT_MB`, or fewer cores with `system.TOTAL_CORES`. |

---

## 13. Further reading

| Topic | Where |
|-------|-------|
| How the pipeline, processes and reuse fit together (diagrams) | [docs/ARCHITECTURE.md](ARCHITECTURE.md) |
| The mathematics of every stage | [docs/math/rd-math.pdf](math/rd-math.pdf) |
| Every setting | [dreamer/configs/README.md](../dreamer/configs/README.md) |
| Each stage in detail | [loading](../dreamer/loading/README.md) · [extraction](../dreamer/extraction/README.md) · [analysis](../dreamer/analysis/README.md) · [search](../dreamer/search/README.md) · [post-process](../dreamer/post_process/README.md) · [graphing](../dreamer/graphing/README.md) |
| Adding your own formatter, analyzer or searcher | [CONTRIBUTING.md](../CONTRIBUTING.md) |
| A guided tour in a notebook | [system_overview.ipynb](../system_overview.ipynb) |
