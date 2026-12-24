# Ramanujan's Dreams — Architecture

How a run flows through the system: the stages, the processes that do the work,
what one trajectory's computation involves, when stored work is reused, and how
the pools survive failures. The diagrams are [Mermaid](https://mermaid.js.org/):
GitHub renders them in place, and `npx -p @mermaid-js/mermaid-cli mmdc -i ARCHITECTURE.md -o arch.svg`
(or `-o arch.png`) exports them as images.

Contents:
1. [Pipeline](#1-pipeline) — stages, what each reads and writes
2. [Processes](#2-processes-and-pools) — main process, stage pools, eval pools, extraction pools
3. [One trajectory](#3-one-trajectory) — walk, identification, δ, Tier-2, rows
4. [Reuse](#4-reuse-what-is-computed-again-and-what-is-not) — fingerprints and reuse counts
5. [Search](#5-search-hedgehog-and-the-optimisers) — hedgehog vs. the optimisers
6. [Resilience and memory](#6-resilience-and-memory) — dead workers, memory-aware sizing

Terms used throughout:

| Term | Meaning |
|---|---|
| **CMF** | Conservative matrix field; the input object a constant is searched in. |
| **Shard** | One cell of a CMF's hyperplane arrangement; trajectories inside a shard share behaviour. |
| **Trajectory** | A direction + start point in a shard; walking it yields a sequence converging to a constant. |
| **Tier-1** | δ, identified, p/q vectors, projection column — computed for every trajectory. |
| **Tier-2** | Extra attributes (`search.TIER2_ATTRIBUTES`) computed during search. |
| **Tier-3** | Expensive attributes (`post_process.TIER3_ATTRIBUTES`) computed after search. |
| **Row** | One `(trajectory, constant)` record in `<shard_id>.jsonl` — the shared store. |
| **Stage pool** | A process pool per stage; one task = one trajectory. |
| **Eval pool** | A process pool per shard inside an optimiser; one task = one candidate direction. |

---

## 1. Pipeline

The stages run one after another (`System.run`); the parallelism is inside each
stage. Every stage reads and appends to the same per-shard store, so a later
stage — or a later run — reuses what an earlier one computed.

```mermaid
flowchart TB
    U(["constants + config"]) --> L

    subgraph PIPE["System.run — stages run in sequence"]
        direction TB
        L["<b>1. Loading</b><br/>constant → CMF formatters<br/>(pFq, MeijerG, …)"]
        E["<b>2. Extraction</b><br/>CMF → shards<br/>heuristic ray shooting or exact enumeration"]
        A["<b>3. Analysis</b><br/>sample trajectories per shard → Tier-1<br/>rank shards by the objective, drop unidentified"]
        S["<b>4. Search</b><br/>deep search in the ranked shards<br/>Tier-1 for new trajectories + Tier-2"]
        P["<b>5. Post-process</b> (optional)<br/>Tier-3 for selected rows<br/>+ graphs / tables"]
        M["<b>Summary</b><br/>summary.md of the run"]
        L --> E --> A --> S --> P --> M
    end

    subgraph STORE["On disk (config.system.EXPORT_*)"]
        direction TB
        C[("EXPORT_CMFS<br/>cmfs.jsonl, shards, formatters")]
        R[("EXPORT_ANALYSIS_PRIORITIES<br/>ranked shard ids per constant")]
        J[("EXPORT_SEARCH_RESULTS<br/>shard_id.jsonl — one row per<br/>(trajectory, constant)")]
        G[("EXPORT_GRAPHS<br/>figures, tables")]
    end

    E -- "write shards" --> C
    C -. "reload, skip extraction" .-> E
    A -- "append Tier-1 rows" --> J
    A -- "write ranking" --> R
    J -. "reuse rows" .-> A
    J -. "reuse rows" .-> S
    S -- "append rows / Tier-2 patches" --> J
    J -. "reuse rows" .-> P
    P -- "append Tier-3 patches" --> J
    P --> G
    J -. "read" .-> M
```

---

## 2. Processes and pools

Only the main process orchestrates and writes files. All heavy work runs in
process pools, and every pool is a `ResilientPool` (section 6). The two pools that
compute trajectories differ in what one task is and who waits for it.

```mermaid
flowchart LR
    subgraph MAIN["Main process"]
        direction TB
        ORCH["Stage orchestration<br/>plan: classify trajectories<br/>(reused / Tier-2 only / new)"]
        OPT["Optimiser loop<br/>SA · GA · Small Angle · GD · SPSA<br/>+ micro-climb"]
        WR["Writer<br/>BufferedJsonlWriter /<br/>direct sink — the only writer"]
        CACHE["Caches<br/>stored rows, handler LRU,<br/>shard p/q cache"]
    end

    subgraph SP["Stage pool — one per stage"]
        direction TB
        SPW["workers 1…N<br/>hold every CMF<br/>task = one trajectory"]
    end

    subgraph EP["Eval pool — one per shard"]
        direction TB
        EPW["workers 1…N<br/>hold this shard + start<br/>task = one candidate direction"]
    end

    subgraph XP["Extraction pools"]
        direction TB
        XPW["heuristic shooting ·<br/>witness refinement ·<br/>exact extraction · cell enumeration"]
    end

    PQ[("Shared p/q log<br/>(Manager, per shard)")]

    ORCH -- "Tier1Task (light shard copy)" --> SPW
    SPW -- "rows + patches, in task order" --> ORCH
    OPT -- "batch of directions per step" --> EPW
    EPW -- "rows (δ, Tier-2)" --> OPT
    ORCH --> WR
    OPT --> WR
    SPW -. "share identified p/q" .- PQ
    EPW -. "share identified p/q" .- PQ
    MAIN -- "extraction tasks" --> XPW
```

| | Stage pool (`StagePool`) | Eval pool (`make_eval_pool`) |
|---|---|---|
| Used by | analysis, hedgehog search, Tier-3 | the optimisers and the micro-climb |
| Lifetime | one stage, all shards | one shard, all its constants |
| One task | one trajectory: Tier-1 rows + Tier-2/3 for its constants | one candidate direction of an optimiser step |
| Waits | the stage streams all trajectories through it | the optimiser waits per step (SA may pre-walk the next step) |

Workers start with `forkserver` on Linux and `spawn` on macOS
(`system.POOL_START_METHOD`), and their number is fitted to cores and memory.

---

## 3. One trajectory

What a stage-pool task (or an eval-pool walk) does for one trajectory. The walk
products are exact rational matrices; the constant is evaluated with FLINT arb.

```mermaid
flowchart TB
    T(["trajectory = direction + start"]) --> M["Trajectory matrix M(n)<br/>cmf.trajectory_matrix — symbolic, entries polynomial in n"]
    M --> W1["Walk to the fit depth N (DEPTH_LADDER 800 → 1600 → 3200, only as deep as needed; the analysis stage the same unless analysis.IDENTIFICATION_DEPTH_LADDER is set)<br/>and to the held-out depth 1.25·N; W(d) = M(0)···M(d−1) stored on the way"]
    W1 --> FR{"Walk frozen, or a<br/>vanishing column entry?"}
    FR -- "vanishing" --> VE["other column, else start + one step<br/>(own row, original start noted)"]
    FR -- "frozen / walk failed" --> X
    FR -- "ok" --> ID{"Find a form (p, q) — engine LLL or LIReC, same pipeline<br/>column dependences: LLL weights ×k/(k−1) up to the column's size, kept if significant at N and 0.9N<br/>LLL weights from the column: its own digits, REQUIRED_DIGITS at N (counted at the δ depth: scaled to N − margin), one per eigen level, one above each dependence level<br/>start: best shard-cached form; window steps at its digits + its size margin"}
    VE --> ID
    ID --> SIG{"Accept? structural checks · rank safeguard ·<br/>significance (excess, α = 1e−6) · ≥ REQUIRED_DIGITS (1000) at the δ depth 1.25·N<br/>(REQUIRED_DIGITS_AT; 'fit' = at N) · converges on the form's ratio"}
    SIG -- "no form / not significant" --> NX["next weight, then the next depth rung"]
    NX -- "ladder exhausted" --> X["δ = −∞ · identified = false<br/>reason stored (no form, low precision, not converging, …)"]
    NX --> ID
    SIG -- "yes" --> HO{"Held out at 1.25·N:<br/>gains digits and stays significant?"}
    HO -- "no" --> NX
    HO -- "yes" --> CH["Choice per convergence level: smallest reduced denominator → smallest coefficients;<br/>one representative along the dependences, then the canonical member modulo the exact ones;<br/>across levels (holding REQUIRED_DIGITS; a slower level holds > margin fewer digits at 1.25·N): best δ at 1.25·N; smaller coefficients only break an exact tie (R97)"]
    CH --> DL["δ at 1.25·N = −1 − log(err) / log(q), err = |p·v/q·v − L|<br/>L from the per-worker arb constant cache, at a precision<br/>above the form's accuracy (never the noise floor)"]
    DL --> T2["Tier-2 attributes (search stage)<br/>eigenvalues, spectral gap, convergence rate, …"]
    X --> ROW
    T2 --> ROW["Row per (trajectory, constant)<br/>values + per-attribute fingerprints"]
    ROW --> WRT[("shard_id.jsonl<br/>via the main-process writer")]
    ROW -. "after a task ≥ 1 s" .-> REL["release memory<br/>clear sympy's cache, drop walk products"]
```

### What each identification rule rests on

Which parts are proved, which rest on a heuristic, and which are measured or chosen. Evidence lives in the
investigation notes named in `dreamer/utils/identification/pipeline.py`.

| Rule | Basis | Status |
|---|---|---|
| Scoring, convergence and frozen checks | exact integer arithmetic on the walk columns | exact |
| N−1 next to N catches any exact period | consecutive depths differ in parity | proved |
| Exact eigen-tie test (pFq) | certified roots of the exact Poincaré polynomial | exact |
| Significance (excess E, accept iff K·cap·M·10^−E < α) | counting argument for chance relations of a given height on a *generic* column | derived; K, M and the cap factor calibrated on null columns; not sufficient alone on real columns (measured) |
| LLL weight windows: a form or dependence with D digits and coefficients 10^h is returned only for w ∈ (D_slow + O(h), n/(n−1)·D) | Gaussian heuristic for the chance vectors; LLL returns a vector within 2^((n−1)/2) of the shortest | heuristic; window ends measured on 114 forms (1.06–1.20 vs model 1.14–1.20) |
| Form-search weights (column digits, REQUIRED_DIGITS, eigen levels, dependence levels + margin, window step D + h + h_r + margin) | the window model | heuristic, verified: same forms on 59 + 216 trajectories as the fixed schedule |
| Dependence ladder ×k/(k−1) up to log10 max\|a\| | each window spans a ratio ≥ k/(k−1) (window model); \|d·a\| ≥ 1 for an inexact integer relation | covering argument under the window model; the bound is proved |
| A dependence must be significant at N and 0.9N | a dependence of the walk holds at every depth (eigen expansion of the column); a relation of one depth's integers does not | argument; may drop a genuine dependence that is only barely significant |
| Exact relations count at most log10 max\|a\| digits | \|d·a\| ≥ 1 unless 0 | proved |
| Rank safeguard (reject rational-limit forms) | needed for rational targets (refused up front); for irrational L redundant with significance when 2k exceeds L's irrationality measure; its premise (ratio → the rational r of the rank decomposition) is checked on the column: rejected only when the ratio is at least as close to r as to L (q ∈ span D: only when it holds no digit of L) | measured: never decided on 275 trajectories; with an incomplete D it rejected genuine forms (kite job 5031402: 19/100 unidentified rows at depth 1000, R92) until the column check |
| Held-out check and line rule at 1.25·N (margin 10 + 0.25·log10 H) | genuine digits grow ≈ linearly, offset ≲ log10 H | measured: genuine forms miss ≤ 3.8 digits, tuned forms ≥ ≈ 24 |
| `DIGIT_MARGIN` 10 | must exceed a genuine form's digit noise (≤ 3.8) | measured: identical identifications for 2.5–40, forms change only below 5 |
| Canonical member modulo exact dependences | exactly equivalent forms have the same ratio at every depth; exact CVP + lexicographic ties | proved |
| `LIMIT_DIFF_ERROR_BOUND` 1e−10 | RD's convergence guardrail | measured: never binds (smallest agreement 43.5 digits) |
| Best δ across convergence levels, smaller coefficients only on an exact tie (R97); smallest reduced denominator inside a level | δ is the stored quantity (user 2026-12-24); in-level δ-first picks are a shallow offset of larger coefficients (decays as 1/N) | measured: cross-level gains genuine to depth 8000 (65/65), in-level δ-first 0/141 better deep, 0 picks with larger coefficients (`r97_form_choice/`) |
| Skip the ladder and rungs for a cached form certified at the top exact eigen level (pFq) | Poincaré–Perron: no form converges faster than the top level | proved that nothing faster is skipped; the level assignment at finite depth and the member of the top level reported are measured (same results and same forms per shard on 1373 trajectories) |
| Stored digits, line deficit, excess, δ rescored at a precision set by the form | the scoring precision moves the digits at ≈ 10⁻¹²; a form-determined precision makes them path-independent | exact except when the digits lie within that noise of a multiple of 100 |
| REQUIRED_DIGITS 1000 counted at the δ depth (REQUIRED_DIGITS_AT 'delta'), depth ladder 800/1600/3200 (analysis the same by default), δ at 1.25·N, α = 1e−6, M = 10^8 | policy | user decisions |
| Counting at the δ depth: fit-depth bar R·N/N_δ − 10 before the held-out walk; reach estimate to the deepest rung's δ depth | line through the origin of a genuine form's digits (line rule, offset ≤ 3.8 digits measured) | heuristic, decides only how deep to walk; acceptance is measured at N_δ |

How to add a CMF kind, fast eigen data or another candidate generator: `dreamer/utils/identification/README.md`.

---

## 4. Reuse: what is computed again and what is not

Every stored value carries a **fingerprint** of the configuration it depends on
(its own knobs plus its dependencies' fingerprints). A value is reused while its
fingerprint matches; `system.REUSE_POLICY` can also keep everything (`keep`) or
ignore earlier runs (`recompute`).

A Tier-1 row identified **deeper** than the current settings stays fresh too (R85, user 2026-12-23): same other Tier-1 inputs (walk depth, walk type, other knobs, code version), at least as many `identification.DEPTH_LADDER` rungs with each rung ≥ the current one, `REQUIRED_DIGITS` ≥ the current one, an identified row counted at the fit depth or both at the δ depth (`REQUIRED_DIGITS_AT`), and, for an unidentified row, only reason `low precision identification`, with digits counted at least as deep and no stricter digit bar per counted step at any rung (any other unidentified reason — walk failed, frozen walk, held-out check failed, not converging, no form — is compared strictly: it does not improve steadily with depth). Rows store the knob values for this (`tier1_depth`); rows written before 2026-12-23 have only the hash and are compared strictly. Tier-2/3 values of such a row embed the old Tier-1 fingerprint and are recomputed once from its stored
Tier-1 values (seeded).

```mermaid
flowchart TB
    Q(["trajectory × constant to evaluate"]) --> H{"Stored row for it?"}
    H -- "no" --> NEW["<b>new</b><br/>walk + Tier-1 (+ Tier-2)"]
    H -- "yes" --> F{"Tier-1 fingerprint matches?"}
    F -- "no (config changed,<br/>not identified deeper)" --> STALE["<b>new</b> — replaces a stale row"]
    F -- "yes" --> T2{"All requested Tier-2/3<br/>attributes fresh?"}
    T2 -- "yes" --> RE["<b>reused</b><br/>no walk, no identification"]
    T2 -- "no" --> PATCH["<b>Tier-2 only</b><br/>missing attributes computed from the<br/>stored Tier-1 values (seeded), appended as a patch"]
```

Each stage logs how its work was served:

```text
Shard pFq_2_1_…: 120 trajectories → 80 reused · 10 Tier-2 only · 30 new            (analysis, hedgehog)
Simulated Annealing — shard pFq_2_1_…, log-2: 412 evaluations →
    150 reused · 190 revisited · 72 new (4 replacing stale rows)                    (optimisers, micro-climb)
```

`revisited` = computed earlier in the same run (an optimiser returned to a ray).

---

## 5. Search: hedgehog and the optimisers

```mermaid
flowchart TB
    PR(["ranked shards per constant<br/>(from analysis)"]) --> CH{"System(searcher=…)"}
    CH -- "SearcherModV1" --> HH["<b>Hedgehog</b><br/>sample many directions per shard<br/>→ plan (reused / Tier-2 only / new)<br/>→ stage pool → writer"]
    CH -- "an optimiser module" --> PS["Per shard: flatland geometry (LLL),<br/>interior start, <b>eval pool</b>, stored rows"]
    PS --> PC["Per constant: seed from a reservoir<br/>of identified directions"]
    PC --> LOOP["Optimiser step<br/>SA neighbours · GA children ·<br/>SPSA / GD probes · Small-Angle perturbations"]
    LOOP --> EB["evaluate_batch<br/>stored row → score · cached walk → recompute ·<br/>else walk on the eval pool"]
    EB --> LOOP
    EB -. "SA: idle workers pre-walk<br/>the next step's candidates" .-> LA["look-ahead"]
    LOOP -- "done" --> MC["Micro-climb finalisation<br/>certify the best ray is a lattice local maximum"]
    MC --> LOG["log reuse counts per (shard, constant)"]
```

---

## 6. Resilience and memory

A worker killed by the out-of-memory killer used to hang `multiprocessing.Pool`
forever. `ResilientPool` notices the death, recovers, and keeps memory in check.

```mermaid
stateDiagram-v2
    [*] --> Sized: workers = min(cores, (available − reserve) / per-worker)<br/>start with 2 (POOL_SLOW_START)
    Sized --> Running
    Running --> Running: task done — record its peak memory
    Running --> Grow: warm and memory left for another<br/>worker at the measured peak
    Grow --> Running: raise the worker limit in place
    Running --> Shrink: available memory below the reserve
    Shrink --> Running: drain to half the workers
    Running --> Recover: a worker died
    Recover --> Running: half the workers,<br/>resubmit unfinished tasks
    Recover --> Isolate: same task suspected twice
    Isolate --> Running: runs alone — succeeds, or its<br/>caller gets a failure result (δ = −∞)
    Running --> InitError: worker initializer raised
    InitError --> [*]: WorkerInitError with the traceback<br/>(not retried as out-of-memory)
```

Memory per long trajectory (4F3, L2 128, depth 1000): walk ~16 MB, δ ~0 MB
(arb), peak ~0.4 GB per worker; sympy's cache is cleared after tasks ≥ 1 s so
nothing accumulates across trajectories.
