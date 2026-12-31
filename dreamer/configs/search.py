"""
Configuration of the search stage (``config.search``): the search methods (simulated annealing, SPSA, genetic,
gradient ascent, small angle, hedgehog), trajectory sampling, walk depth and walk type, Tier-2 attributes, the
numerical tolerances of δ / identification, and the shared seed.
"""
from dataclasses import dataclass, field
from typing import Callable, Optional
from .configurable import Configurable, require_choice, require_increasing_ints, require_int, require_number
from typing import Tuple
import math

#: Allowed values of ``MICRO_CLIMB_SCHEDULE`` (``discrete_local_max.MICRO_CLIMB_SCHEDULES`` is this tuple).
MICRO_CLIMB_SCHEDULE_CHOICES: Tuple[str, ...] = ("rounds", "async")


def traj_from_dim(dim: int) -> int:
    """
    Default number of trajectories the hedgehog search samples per shard.
    :param dim: Dimension of the shard (searchable).
    :return: ``10 ** dim``.
    """
    return 10 ** dim


def depth_from_len(traj_len, dim) -> int:
    """
    Default walk depth of a trajectory: ``1500 / max(traj_len / sqrt(dim), 1)``, rounded and clamped to
    [1000, 1500] (longer trajectories take more digits per step, so fewer steps).
    :param traj_len: Euclidean norm of the trajectory (original coordinates).
    :param dim: CMF dimension.
    :return: Walk depth, between 1000 and 1500.
    """
    return max(min(round(1500 / max(traj_len / math.sqrt(dim), 1)), 1500), 1000)

def ga_generations(dim: int) -> int:
    """
    Default genetic-algorithm generation count for dimension ``dim``.
    :param dim: Flatland dimensionality.
    :return: Number of generations (``15 + 3 * dim``).
    """
    return 15 + 3 * dim

def ga_population(dim: int) -> int:
    """
    Default genetic-algorithm population size for dimension ``dim``.
    :param dim: Flatland dimensionality.
    :return: Population size (``20 + 2 * dim``).
    """
    return 20 + 2 * dim


#: Values of ``SPSA_MODE`` (``HybridSPSASearch``): the batched R88 default, the original loop, the envelope search.
SPSA_MODE_CHOICES: Tuple[str, ...] = ("batched", "classic", "envelope")


def validate_envelope(cfg: "SearchConfig") -> None:
    """
    Check the envelope-search settings (``ENVELOPE_*``, R88 (search optimizer); fail fast: called at the start of
    every envelope search and by the search section's ``validate``).

    :param cfg: The search section (``config.search``).
    :raises ValueError: Naming the knob, its value and what is allowed, when an ``ENVELOPE_*`` setting is of the
        wrong type or out of range (see each field's description).
    """
    s = "search"
    require_int(s, "ENVELOPE_SAMPLE", cfg.ENVELOPE_SAMPLE, minimum=2)
    for knob in ("ENVELOPE_MORE", "ENVELOPE_PROBES", "ENVELOPE_PLATEAU", "ENVELOPE_LASTLOOK", "ENVELOPE_LOOKAHEAD",
                 "ENVELOPE_SHORT_RAYS"):
        require_int(s, knob, getattr(cfg, knob), minimum=0)
    for knob in ("ENVELOPE_MAX_STEPS", "ENVELOPE_QUIET", "ENVELOPE_BASIN_RUN", "ENVELOPE_MAX_LOCAL"):
        require_int(s, knob, getattr(cfg, knob), minimum=1)
    for knob in ("ENVELOPE_LOCAL_POLISH", "ENVELOPE_POLISH"):
        require_choice(s, knob, getattr(cfg, knob), (0, 1, 2, 3))
    for knob in ("ENVELOPE_SAMPLE_RES_DEG", "ENVELOPE_WINDOW_DEG", "ENVELOPE_STEP_DEG", "ENVELOPE_R_MULT",
                 "ENVELOPE_RHO"):
        require_number(s, knob, getattr(cfg, knob), above=0, finite=True)
    require_number(s, "ENVELOPE_GROW", cfg.ENVELOPE_GROW, minimum=1, finite=True)
    require_number(s, "ENVELOPE_SHRINK", cfg.ENVELOPE_SHRINK, above=0, below=1)
    require_number(s, "ENVELOPE_MOMENTUM", cfg.ENVELOPE_MOMENTUM, minimum=0, below=1)
    for knob in ("ENVELOPE_IMPROVE", "ENVELOPE_CONV_TOL", "ENVELOPE_TIE", "ENVELOPE_MIN_GAIN"):
        require_number(s, knob, getattr(cfg, knob), minimum=0, finite=True)
    for knob in ("ENVELOPE_GRADIENT", "ENVELOPE_STORED_ROWS"):
        require_choice(s, knob, getattr(cfg, knob), (True, False))


#: Values of ``ANNEAL_SCHEDULE`` (R87 'target' default; legacy 'log' / 'linear').
ANNEAL_SCHEDULE_CHOICES: Tuple[str, ...] = ("target", "log", "linear")


def validate_deep_rewalk(cfg: "SearchConfig") -> None:
    """
    Check the deep re-walk settings (R96; fail fast: called at the start of every shard search, and by the search
    section's ``validate`` where the settings validation exists).

    :param cfg: The search section (``config.search``).
    :raises ValueError: Naming the knob, its value and what is allowed, when a ``DEEP_REWALK*`` setting is out of
        range (see each field's description).
    """
    def bad(name, value, allowed):
        """The error of a bad setting."""
        return ValueError(f"bad setting search.{name} = {value!r}; allowed: {allowed}")

    def number(name, value, low, high=math.inf, low_open=False):
        """A finite real in [low, high] (or (low, high] when ``low_open``)."""
        allowed = f"a finite number {'>' if low_open else '>='} {low}" + (f" and <= {high}" if high < math.inf else "")
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise bad(name, value, allowed)
        if value < low or (low_open and value == low) or value > high:
            raise bad(name, value, allowed)

    on = getattr(cfg, "DEEP_REWALK", False)
    if not isinstance(on, bool):
        raise bad("DEEP_REWALK", on, "True or False")
    k = getattr(cfg, "DEEP_REWALK_FINALISTS", 5)
    if isinstance(k, bool) or not isinstance(k, int) or k < 2:
        raise bad("DEEP_REWALK_FINALISTS", k, "an int >= 2")
    number("DEEP_REWALK_GATE_BAND", getattr(cfg, "DEEP_REWALK_GATE_BAND", 0.005), 0)
    depths = getattr(cfg, "DEEP_REWALK_DEPTHS", ())
    if (not isinstance(depths, (tuple, list)) or not depths
            or any(isinstance(d, bool) or not isinstance(d, int) or d < 1 for d in depths)
            or any(b <= a for a, b in zip(depths, depths[1:]))):
        raise bad("DEEP_REWALK_DEPTHS", depths, "a non-empty, strictly increasing sequence of ints >= 1")
    number("DEEP_REWALK_SHARD_BUDGET", getattr(cfg, "DEEP_REWALK_SHARD_BUDGET", 0.01), 0, 1, low_open=True)
    number("DEEP_REWALK_RUN_BUDGET", getattr(cfg, "DEEP_REWALK_RUN_BUDGET", 0.01), 0, 1, low_open=True)
    number("DEEP_REWALK_COST_EXPONENT", getattr(cfg, "DEEP_REWALK_COST_EXPONENT", 1.4), 1)
    number("DEEP_REWALK_DUPLICATE_TOL", getattr(cfg, "DEEP_REWALK_DUPLICATE_TOL", 1e-12), 0)


@dataclass
class SearchConfig(Configurable):
    """
    Search-stage configuration (instance ``search_config``, also ``config.search``): knobs of every search method
    (simulated annealing, hybrid SPSA, genetic, gradient ascent, small angle, hedgehog) and of the shared
    δ-evaluation / trajectory-sampling pipeline.
    """

    GLOBAL_SEED: Optional[int] = field(
        default=42,
        metadata={"description": (
            "Master RNG seed for ALL samplers and search methods (see "
            "dreamer.utils.rand).  Every stochastic unit of work derives an "
            "independent, reproducible stream from (GLOBAL_SEED, shard_id, "
            "method[, constant]) via numpy.random.SeedSequence.  Set to None for "
            "nondeterministic (OS-entropy) runs.  Propagated to worker processes "
            "via config export, but randomness only ever runs in the main process."
        )},
    )

    PARALLEL_SEARCH: bool = field(default=True, metadata={"description": "Evaluate trajectories in a process pool in the hedgehog search (SerialSearcher) and the deprecated GeneticSearchMethod; the other search methods size their pools with their *_NUM_EVAL_WORKERS fields."})
    NUM_TRAJECTORIES_FROM_DIM: Callable = field(
        default=traj_from_dim,
        metadata={"description": "Callable mapping the shard dimension d to the number of trajectories the hedgehog search samples in the whole d-dimensional direction space; each shard samples that count times its cone-volume fraction (x 1.05), at least 5. Default 10 ** dim."},
    )
    DEPTH_FROM_TRAJECTORY_LEN: Callable = field(
        default=depth_from_len,
        metadata={"description": "Callable (trajectory norm, CMF dimension) -> walk depth of a trajectory (δ, limit). Default depth_from_len: between 1000 and 1500."},
    )
    DEPTH_CONVERGENCE_THRESHOLD: Tuple[float, ...] = field(
        default=(0.9, 0.95, 1.0),
        metadata={"description": "Fractions c of the walk depth D for the convergence check: the limit estimates at round(c*D) (and one step before) must agree within LIMIT_DIFF_ERROR_BOUND and not all be identical (a frozen walk)."},
    )
    DEFAULT_USES_INV_T: bool = field(
        default=True,
        metadata={"description": "Global walk type: True = type 1 (the inverse transpose W^-T of the walk, RD's default), False = type 2 (W itself). A CMF's own use_inv_t (True/False) overrides it for that CMF; use_inv_t=None follows this setting at walk time. A type-2 pFq / MeijerG is walked as type 1 on its formal-adjoint CMF (dreamer/loading/funcs/walk_type_conversion.py)."},
    )

    # ============================== Delta calculation and validation settings ==============================
    LIMIT_DIFF_ERROR_BOUND: float = field(
        default=1e-10,
        metadata={"description": "Largest difference between successive limit estimates (DEPTH_CONVERGENCE_THRESHOLD depths) for a walk to count as converging."},
    )
    MIN_ESTIMATE_DENOMINATOR: int = field(
        default=1e6,
        metadata={"description": "In the delta_sequence attribute (and the deprecated Searchable.calc_delta) a δ is -inf when the reduced denominator of the walk's estimate is at most this (too coarse an approximation)."},
    )
    CACHE_ACCEPTANCE_THRESHOLD: float = field(
        default=1e-12,
        metadata={"description": "Tolerance for accepting a cached (shard-level) p/q form for a new trajectory in the deprecated Searchable trajectory computation; part of the attribute fingerprints."},
    )
    IDENTIFY_CHECK_THRESHOLD: float = field(
        default=1e-10,
        metadata={"description": "Largest error for a LIReC form to count as identifying the constant in the deprecated Searchable trajectory computation; part of the attribute fingerprints."},
    )
    COMPUTE_EIGEN_VALUES: bool = field( # deprecated
        default=False,
        metadata={"description": "Deprecated: read only by the deprecated GeneticSearchMod (eigenvalue diagnostics per trajectory)."},
    )
    COMPUTE_GCD_SLOPE: bool = field( # deprecated
        default=False,
        metadata={"description": "Deprecated: read only by the deprecated GeneticSearchMod (gcd-slope per trajectory)."},
    )
    COMPUTE_LIMIT: bool = field( # deprecated
        default=False,
        metadata={"description": "Deprecated: read only by the deprecated GeneticSearchMod (explicit limit per trajectory)."},
    )

    # ============================== Attribute selection (new DTO pipeline) ==============================
    # Names listed here are resolved through
    # ``dreamer.utils.storage.attribute_registry.ATTRIBUTE_REGISTRY``.
    # Misspelled entries raise KeyError loudly.
    #
    # Tier model:
    #   Tier-1 — core DTO fields (delta, identified, p/q vectors, projection column).
    #            Computed by analysis and search for every new trajectory.
    #   Tier-2 — extras computed during search, in the same pool task as the
    #            trajectory's Tier-1 (or from its stored row when Tier-1 is reused).
    #   Tier-3 — expensive attributes computed by the post-process stage for the
    #            trajectories its predicates select (post_process.TIER3_ATTRIBUTES).
    TIER2_ATTRIBUTES: Tuple[str, ...] = field(
        default=(
            ("eigenvalues", "if_identified"), ("eigenvalue_errors", "if_identified"), ("spectral_gap", "if_identified"),
            #("companion_coboundary_rank", "if_identified"), #("asymptotics", "if_identified"),
            ("delta_prediction", "if_identified"),
            ("gcd_slope", "if_identified"), ("error_formula_ratio", "if_identified"),
            ("approximated_digits_per_step", "if_identified"), ("digits_approximation", "if_identified"),
            ("convergence_rate", "if_identified"),
        ),
        metadata={"description": "Attributes computed for every trajectory the search stage evaluates, in the same pool task as its Tier-1 walk (rows whose Tier-1 is already stored get only the missing / stale ones, from a handler seeded with the stored values). Reused across runs per attribute fingerprint (system.REUSE_POLICY)."},
    )

    # ============================== Genetic search settings ==============================
    # Number of evolutionary generations to run.
    GA_GENERATIONS: Callable[[int], int] | int = field(
        default=ga_generations,
        metadata={"description": "Genetic algorithm generation schedule as callable or fixed integer."},
    )
    # Number of individuals in each generation.
    GA_POPULATION_SIZE: Callable[[int], int] | int = field(
        default=ga_population,
        metadata={"description": "Genetic algorithm population-size schedule as callable or fixed integer."},
    )
    GA_ELITE_FRACTION: float = field(
        default=0.2,
        metadata={"description": "Fraction of top individuals carried unchanged between generations."},
    )
    GA_MUTATION_PROB: float = field(
        default=0.3,
        metadata={"description": "Per-child probability of applying mutation in genetic search."},
    )
    GA_MUTATION_STEP: int = field(
        default=1,
        metadata={"description": "Maximum coordinate perturbation magnitude for mutation steps."},
    )
    GA_CROSSOVER_PROB: float = field(
        default=0.5,
        metadata={"description": "Probability of crossover versus cloning during offspring creation."},
    )
    GA_MAX_RETRIES: int = field(
        default=3,
        metadata={"description": "Maximum retries when trajectory evaluation fails or produces invalid states."},
    )
    GA_REFINE_PROB: float = field(
        default=0.5,
        metadata={"description": "Probability of entering local-refinement mutation mode (used by legacy GeneticSearchMethod only; GeneticSearch uses GA_CHILD1_REFINE_PROB / GA_CHILD2_REFINE_PROB)."},
    )
    GA_CHILD1_REFINE_PROB: float = field(
        default=0.7,
        metadata={"description": "GeneticSearch: probability that the first child of a crossover is mutated in refine mode (z -> 2z +- 1) instead of coarse mode (reference value 0.7)."},
    )
    GA_CHILD2_REFINE_PROB: float = field(
        default=0.3,
        metadata={"description": "GeneticSearch: probability that the second child of a crossover is mutated in refine mode (reference value 0.3)."},
    )
    GA_REFINE_COORD_PROB: float = field(
        default=0.5,
        metadata={"description": "Per-coordinate probability for refinement perturbations."},
    )
    GA_MAX_NO_IMPROVEMENT_COUNT_RETRY: int = field(
        default=5,
        metadata={"description": "Retry budget before stopping when no GA improvement is observed."},
    )

    # ============================== Small Angle Search settings ==============================
    SA_MAX_DEPTH: int = field(
        default=50,
        metadata={"description": "Maximum number of small-angle hill-climb iterations (the search depth)."},
    )
    SA_IMPROVE_THRESHOLD: float = field(
        default=1e-3,
        metadata={"description": "Minimum delta gain counted as an improvement during the hill-climb."},
    )
    SA_PATIENCE: int = field(
        default=5,
        metadata={"description": "Consecutive non-improving iterations tolerated before early-stopping the climb."},
    )
    SA_MAX_DOUBLINGS: int = field(
        default=10,
        metadata={"description": "Cap on consecutive trajectory length-doublings when no perturbation stays inside the shard."},
    )
    SA_RESERVOIR_SIZE: int = field(
        default=10,
        metadata={"description": "Number of initial candidate trajectories sampled for small-angle seed selection."},
    )
    SA_NUM_EVAL_WORKERS: int = field(
        default=0,
        metadata={"description": "Worker cap for evaluating each hill-climb step's in-cone perturbation batch. 0/None = use the full core budget (search_worker_budget); a positive value caps at min(value, budget). A resolved count <= 1 runs serial."},
    )

    # ============================== Simulated Annealing settings ==============================
    ANNEAL_SCHEDULE: str = field(
        default="target",
        metadata={"description": "Cooling schedule. 'target' (default, R87): T = median |Δδ| of the last ANNEAL_TEMP_WINDOW worsening best-neighbour moves / ln(1/p), the target acceptance p of a typical worsening move falling from ANNEAL_P0 to ANNEAL_P_END (shape ANNEAL_P_POWER) over the walk budget (ANNEAL_WALK_BUDGET distinct rays evaluated); the run ends on the walk budget. Legacy: 'log' (T0/log(k+1)) or 'linear' (T0/(k+1)), k = accepted moves, ending on ANNEAL_MAX_ITERS / ANNEAL_TMIN (see LEGACY_ANNEAL_SETTINGS)."},
    )
    ANNEAL_T0: float = field(
        default=1.0,
        metadata={"description": "Initial temperature. 'target': only until the first worsening move is measured; 'log'/'linear': the schedule's scale."},
    )
    ANNEAL_TMIN: float = field(
        default=1e-4,
        metadata={"description": "Legacy schedules only: annealing stops when T drops below this (a safety net; never reached with 'log'). Ignored by 'target', whose T legitimately goes below 1e-4."},
    )
    ANNEAL_MAX_ITERS: int = field(
        default=500,
        metadata={"description": "Legacy schedules only: accepted moves after which the run stops (their primary stop). 'target' stops on ANNEAL_WALK_BUDGET."},
    )
    ANNEAL_WALK_BUDGET: int = field(
        default=0,
        metadata={"description": "'target' schedule: the run ends after this many distinct rays evaluated — the cooling clock and the stop. A ray counts once per run whether it is walked or served from a stored row (a resumed shard therefore takes the same path as an uninterrupted one), so it bounds the new walks from above (at most one neighbourhood, 2 d_flat walks, past it). 0 (default) = ANNEAL_BUDGET_STEPS x 2 d_flat (d_flat = the shard's flatland dimension), i.e. a fixed number of full neighbourhoods; kite (d_flat 6): 2400."},
    )
    ANNEAL_BUDGET_STEPS: int = field(
        default=200,
        metadata={"description": "'target' schedule with ANNEAL_WALK_BUDGET = 0: the budget in full neighbourhoods (2 d_flat walks each). 200 (user 2026-12-25: the better results): on the kite 200 >= 150 on every shard checked and better on 3; on the other families (Zeus 5058472 / 5058494, 5 pFq families + G4244) 200 equals 150 after the micro-climb at up to 3.6x the time. 150 is the cheaper choice when time matters more than the last δ."},
    )
    ANNEAL_P0: float = field(
        default=0.9,
        metadata={"description": "'target' schedule: acceptance probability of a typical (median) worsening move at the start of the walk budget. 0.9 (with ANNEAL_P_POWER 4): validated on the kite (Zeus 5063345, 200 neighbourhoods: better than the old schedule on 9 of 15 shards, worse on 3) and on 6 other families (150 and 200 neighbourhoods); 0.5 / power 1 cooled too fast on hard kite shards (R87 tuning README §5)."},
    )
    ANNEAL_P_END: float = field(
        default=0.01,
        metadata={"description": "'target' schedule: acceptance probability of a typical worsening move at the end of the walk budget."},
    )
    ANNEAL_P_POWER: float = field(
        default=4.0,
        metadata={"description": "'target' schedule: shape of the cooling, p = ANNEAL_P0 (ANNEAL_P_END/ANNEAL_P0)^((walks/budget)^ANNEAL_P_POWER); 1 = geometric, > 1 stays hot longer and cools at the end. Default 4 (with P0 0.9, P_END 0.01): p = 0.88 / 0.68 / 0.50 / 0.22 / 0.05 at 25 / 50 / 60 / 75 / 90 % of the budget."},
    )
    ANNEAL_TEMP_WINDOW: int = field(
        default=100,
        metadata={"description": "'target' schedule: how many of the latest worsening best-neighbour moves set the |Δδ| scale (it follows the current region and resolution)."},
    )
    ANNEAL_SCALE_MODE: str = field(
        default="next",
        metadata={"description": "Resolution step of a stuck direction (rejection or no valid neighbour): 'next' (default, R87) m·p -> (m+1)·p, so every resolution 1, 2, 3, ... is visited; 'double' (legacy) m·p -> 2m·p."},
    )
    ANNEAL_MAX_DOUBLINGS: int = field(
        default=3,
        metadata={"description": "Consecutive resolution steps (see ANNEAL_SCALE_MODE) on a stuck direction before a kick or a reseed. R87: 3 (legacy 50 kept a stuck run wandering in one region)."},
    )
    ANNEAL_KICKS: int = field(
        default=2,
        metadata={"description": "When a direction is stuck, restart this many times near the best point so far (a lattice point near its direction at a random resolution, see ANNEAL_KICK_MODE, plus ANNEAL_KICK_MOVES random ±1 moves) before reseeding; the count resets on a reseed. 0 = reseed directly (legacy)."},
    )
    ANNEAL_KICK_MODE: str = field(
        default="round",
        metadata={"description": "Where a kick starts: 'round' (default) = the best point's primitive vector scaled to a random length in [ANNEAL_KICK_LO x its length, SEARCH_MAX_TRAJ_LEN] and rounded (coarser and finer approximations of the best direction); 'scale' = the primitive vector times a value from ANNEAL_KICK_SCALES."},
    )
    ANNEAL_KICK_LO: float = field(
        default=0.25,
        metadata={"description": "'round' kicks: shortest kick length as a fraction of the best primitive ray's length."},
    )
    ANNEAL_KICK_MOVES: int = field(
        default=0,
        metadata={"description": "Random ±1 unit moves added to a kick point (R87 tuning: 0 and 1 did equally well with 'round' kicks; 'scale' kicks need some)."},
    )
    ANNEAL_KICK_SCALES: tuple = field(
        default=(1, 2, 3),
        metadata={"description": "'scale' kicks: resolutions (multiples of the best point's primitive flatland vector) a kick starts from."},
    )
    ANNEAL_MAX_TOTAL_STEPS: int = field(
        default=10_000,
        metadata={"description": "Hard ceiling on total while-loop iterations (accepted + rejected). Exists as a safety net for stalls; fires in seconds/minutes rather than hours so the shard is abandoned quickly when stuck."},
    )
    ANNEAL_MAX_RESEEDS: int = field(
        default=5,
        metadata={"description": "Hard cap on consecutive failed _try_reseed calls (returning None) per SA run. After this many consecutive failures the run terminates, preventing the PT sampler being called indefinitely."},
    )
    ANNEAL_TABU_SIZE: int = field(
        default=70,
        metadata={"description": "Maximum number of recent positions kept in the tabu list (reference: 14*5)."},
    )
    ANNEAL_RESERVOIR_SIZE: int = field(
        default=200,
        metadata={"description": "Fresh trajectories sampled for the SA seed queue once the stored rows are used up. R87: 200 (legacy 10 ran out with fast reseeding); the kite sampler takes ~0.5 s for 200."},
    )
    ANNEAL_CONCURRENT_SHARDS: int = field(
        default=0,
        metadata={"description": "Shards searched at the same time, each in its own process with its own eval pool. 0 = auto: min(#shards, cores // workers per shard, what memory allows); 1 = one shard after another. Every shard's search and rows are the same either way (shards are independent); only the wall time changes."},
    )
    ANNEAL_WORKERS_PER_SHARD: int = field(
        default=0,
        metadata={"description": "Workers per shard process when shards run concurrently. 0 = max(D+1, cores // #shards) (D = largest CMF dimension): many shards get small pools and more run at once — measured, a 5-D shard with D+1 = 6 workers was as fast as with 9 and did 1.7x more work per core than with 18; few shards share out all cores."},
    )
    ANNEAL_OVERSUBSCRIBE: float = field(
        default=1.25,
        metadata={"description": "Run up to cores x this factor workers in total when shards run concurrently (K = cores*factor // workers per shard). > 1 lets the extra workers use cores that one shard leaves idle (waiting for its slowest walk, start-up, seeding) — with look-ahead on, its speculative walks run there. Measured on Zeus (5-D, two rounds): 1.25 with look-ahead on was fastest (~16 % faster than look-ahead off, ~35 % faster than 1.0 with look-ahead on); 1.5 was slower; without look-ahead it gives nothing. Costs ~20 % more memory (each shard's pool still caps itself to its memory share). 1.0 = one worker per core."},
    )
    ANNEAL_ELASTIC_CORES: bool = field(
        default=True,
        metadata={"description": "Elastic cores for concurrent shards: once no shard is queued, the cores of a finished shard go to a spare budget, and the eval pools of the shards still running borrow them whenever they have more queued walks than workers (micro-climb batches, SA steps wider than the pool, consolidation). The total of workers never exceeds the shard plan's K x W, borrowed cores bring their share of memory and are kept only if they fit, and a shard that ends or dies (also SIGKILL) returns them. Rows are unchanged (up to the known (p, q) cache order effect). False = every shard keeps its own workers. Does nothing with system.POOL_START_METHOD='fork' (such pools cannot add workers mid-run; System.run warns); the default 'auto' uses forkserver/spawn."},
    )
    ANNEAL_NUM_EVAL_WORKERS: int = field(
        default=0,
        metadata={"description": "Worker cap for evaluating the neighbour batch in each SA step. 0/None = use the full core budget (search_worker_budget); a positive value caps at min(value, budget). A resolved count <= 1 runs serial."},
    )
    HANDLER_CACHE_SIZE: int = field(
        default=64,
        metadata={"description": (
            "Maximum number of trajectory handlers (each holding its walked matrices) the "
            "search methods keep per shard to reuse a walk for another constant. Least "
            "recently used handlers are evicted; a later request just walks again. Bounds "
            "the main process' memory on large CMFs. 0 = unbounded."
        )},
    )
    ANNEAL_LOOKAHEAD: str = field(
        default="auto",
        metadata={"description": (
            "Speculative one-step look-ahead for simulated annealing. While a step's "
            "neighbours are walked, idle eval workers already walk the neighbourhoods "
            "of the possible next centers (each neighbour = accept, the doubled "
            "current = reject), most likely first and re-ranked as the step's walks "
            "finish; the next step then often finds its walks done. Workers are idle "
            "both beyond the step's <= 2*d_flat walks and while the step waits for its "
            "slowest walk, and both are filled. The search path and the written rows "
            "are identical to the plain loop (results are committed only when the loop "
            "requests them); only idle workers are used. 'auto' enables it when the "
            "eval pool may run more than d_flat workers; 'on' whenever a multi-process "
            "pool exists; 'off' disables it. Unless 'off', the queued seed candidates of "
            "the initial seed and of every reseed are walked ahead on the pool too (one "
            "per other worker), and committed one at a time in queue order."
        )},
    )

    # ============================== Shared trajectory-length cap (all search methods) ==============================
    SEARCH_MAX_TRAJ_LEN: float = field(
        default=60.0,
        metadata={"description": "Maximum real-space trajectory norm applied by all search methods (SA, GA, Gradient Ascent). Trajectories/neighbours/genomes exceeding this bound are skipped or resampled. Bounding trajectory length directly bounds trajectory_matrix() symbolic cost. Interpretation controlled by SEARCH_TRAJ_NORM."},
    )
    SEARCH_TRAJ_NORM: str = field(
        default="l2",
        metadata={"description": "Norm used to measure trajectory length for the SEARCH_MAX_TRAJ_LEN cap, shared by all search methods. 'linf' = max absolute coordinate (tightest bound on trajectory_matrix cost), 'l1' = sum of abs coords (exact symbolic mult count), 'l2' = Euclidean norm."},
    )

    # ============================== Discrete Micro-Hill-Climb finalization (all search methods) ==============================
    # Optional post-search assurance endgame applied to the best-delta trajectory
    # (or trajectories, on a tie up to 2 decimal places) of EVERY search method
    # (Gradient Ascent, Hybrid SPSA, Simulated Annealing, Genetic, Small Angle).
    # Phase A is the existing 2*d_flat orthogonal +-1 lattice hill-climb (the
    # discrete local-maximum certificate); Phase B subdivides the angular
    # resolution by treating ``2^j z +- e_i`` (j = 1..K) as continuous directional
    # probes, re-snapping each into a primitive in-cone ray via snap_to_trajectory,
    # and re-climbing around any superior interstitial ray.  Doubling continues
    # purely until the max-length (SEARCH_MAX_TRAJ_LEN) resolution is reached
    # (K = ceil(log2(SEARCH_MAX_TRAJ_LEN / |primitive ray|))); the final level's
    # probe is projected back down to the nearest in-cone max-length ray by
    # snap_to_trajectory.  No round-count knob — the resolution IS the bound.
    CONSOLIDATE_SHARD_FORMS: bool = field(
        default=True,
        metadata={"description": "Shard consolidation pass (2026-11-26): after a shard's search every identified "
                  "trajectory is offered the shard's distinct forms; a form enters only if it passes every "
                  "identification check on that trajectory's own columns, and the highest δ replaces the row's form "
                  "only when it beats the row's own δ (a row's δ never drops). The result then does not depend on "
                  "the order trajectories were identified in (the shard cache shows a trajectory only the forms found "
                  "before it). Rows run on the searcher's process pool. Columns go to a temporary file per row "
                  "(<shard>.jsonl.consolidate/), removed after the pass; changed rows get a patch line."},
    )
    CONSOLIDATION_MAX_FORMS: int = field(
        default=0,
        metadata={"description": "Shard consolidation pass: at most this many forms per constant are offered to the "
                  "rows — the shard's forms with the best δ any of its rows reached. 0 (default): all forms (user "
                  "2026-12-05: 'No cap'). A pass costs ≈ rows × forms that pass the first checks: L2chi shard 567a, "
                  "114 forms, ≈ 2 h on 32 Zeus cores; with 10 forms ≈ 20 min, but smaller δ gains."},
    )

    # ----- end-of-shard deep re-walk of the finalists (R96) -----
    DEEP_REWALK: bool = field(
        default=False,
        metadata={"description": "End-of-shard deep re-walk of the finalists (R96, OFF by default): after a shard's "
                  "micro-climb and consolidation, the top DEEP_REWALK_FINALISTS distinct finalists are walked deeper "
                  "with their stored form (no LLL) through DEEP_REWALK_DEPTHS, as deep as the budget allows, and the "
                  "shard best is chosen by the mean δ over the depths walked (less noisy than one read: kite Σ gap "
                  "to the deep best 0.00384 -> 0.00115). The search row stays unchanged; the deep result is added to "
                  "it (deep_delta, deep_delta_depths, deep_delta_values, deep_rewalk_pick). A 'deep_rewalk' event "
                  "per shard and constant says what was re-walked or skipped and the budget used. See "
                  "context/investigations/search_speed/r96_deep_rewalk/."},
    )
    DEEP_REWALK_FINALISTS: int = field(
        default=5,
        metadata={"description": "Deep re-walk (R96): number K of finalists, the shard's best rows by search δ; "
                  "rows with the same δ (to DEEP_REWALK_DUPLICATE_TOL) and the same form count once (the 8F7 "
                  "permutation copies). An int >= 2."},
    )
    DEEP_REWALK_GATE_BAND: float = field(
        default=0.005,
        metadata={"description": "Deep re-walk (R96) gate: the shard is re-walked only when at least 2 distinct "
                  "finalists are within this δ of the best (inclusive), otherwise the winner is clear and nothing "
                  "is walked. 0.005 ≈ 2.5x the per-read δ noise (R92); it skipped 17 of 66 prototype shards and "
                  "never a shard whose pick changed. A finite number >= 0."},
    )
    DEEP_REWALK_DEPTHS: Tuple[int, ...] = field(
        default=(1000, 1250, 1600, 2000, 2500, 3200, 4000),
        metadata={"description": "Deep re-walk (R96): walk depths, ascending; each continues the previous depth's "
                  "walk. A finalist stops at the deepest depth its share of the budget allows; the choice uses the "
                  "depths every walked finalist reached. Strictly increasing positive ints."},
    )
    DEEP_REWALK_SHARD_BUDGET: float = field(
        default=0.01,
        metadata={"description": "Deep re-walk (R96) budget: this share of the shard's own search time (wall time "
                  "from the shard's start to the end of its consolidation). Relative, not absolute minutes (user "
                  "2026-12-24: absolute minutes add up over many shards). Prototype: 0.15 % of the run's search, "
                  "max shard 0.92 %, depth 4000 in most shards. A number in (0, 1]."},
    )
    DEEP_REWALK_RUN_BUDGET: float = field(
        default=0.01,
        metadata={"description": "Deep re-walk (R96) whole-run cap: the re-walks of all shards of the run together "
                  "use at most this share of the run's summed shard search time (read from the other shards' budget "
                  "records, EXPORT_SEARCH_RESULTS/deep_rewalk/, of the same system.RUN_ID). A number in (0, 1]."},
    )
    DEEP_REWALK_COST_EXPONENT: float = field(
        default=1.4,
        metadata={"description": "Deep re-walk (R96): the cost of walking a ray to depth D grows as D^alpha; the "
                  "next depth's cost is predicted from the ray's own measured cost so far, and a depth that would "
                  "pass the ray's budget is not walked (a measured overrun also stops the ray). Measured alpha "
                  "1.32-1.38 on small pFq, kite, G55 zeta(3), 8F7 zeta(5). A finite number >= 1."},
    )
    DEEP_REWALK_DUPLICATE_TOL: float = field(
        default=1e-12,
        metadata={"description": "Deep re-walk (R96): two finalists with the same form whose search δ differ by "
                  "at most this are one finalist (symmetric copies). A finite number >= 0."},
    )

    ENABLE_MICRO_HILL_CLIMB: bool = field(
        default=True,
        metadata={"description": "Enable the discrete micro-hill-climb finalization (resolution-doubling endgame) after every search method completes, run on the best-delta trajectory(ies) of each shard/constant. False => no finalization, byte-identical legacy behaviour."},
    )
    MICRO_CLIMB_MAX_TIES: int = field(
        default=50,
        metadata={"description": "Micro-hill-climb finalization: at most this many trajectories tied (to 2 dp) with "
                  "a shard's best score are climbed per constant — the top ones by exact score, then shorter "
                  "direction (SEARCH_TRAJ_NORM), then trajectory id; duplicates of a ray take no slot. A cut tie set "
                  "emits a 'micro_climb_ties_capped' event (ties, kept, cut, kept score range, best cut score). "
                  "0/None: climb every tie (a negative value is an error). Default 50 (user 2026-12-23, R84): the kite run's plateau shards had up "
                  "to 1038 ties (micro-climbs of 5-9 h) while its three big gains came from tie sets of 1, 4 and 5; "
                  "an offline replay of its 56 micro-climbs ended 2 plateau shards lower by <=1.8e-4 at cap 50 "
                  "(8 at cap 20). No minimum-δ gate: every shard is still climbed."},
    )
    MICRO_CLIMB_SCHEDULE: str = field(
        default="async",
        metadata={"description": "How the tied climbs of a shard share the eval pool during the micro-climb (R91). "
                  "'rounds': every round batches the candidates of all active climbs and waits for the slowest "
                  "walk of the round. 'async': each climb takes its next step as soon as its own candidates are "
                  "scored, so no climb waits for another climb's walks. Both give the same moves and results "
                  "(merged climbs included), walk each ray once and write byte-identical shard JSONLs (the micro-climb's "
                  "rows are written during the climb in deterministic chunks, one per virtual round, sorted by "
                  "trajectory id); only the wall time differs — as far as every walk has the same outcome: the shared (p, q) "
                  "form cache and failed walks (not cached, walked again; WalkError, worker death, matrix timeout) "
                  "can depend on timing, see the parallel_micro_climb docstring. Default 'async': "
                  "on a replay of the kite job's 56 micro-climbs (cap 50, simulated walk times) it cut the summed "
                  "micro-climb wall time by ~6 % on 7 workers per shard and ~20 % on 28 (more idle workers at the "
                  "end of each round), and was never slower in total."},
    )
    MICRO_CLIMB_TIE_BAND: Optional[float] = field(
        default=0.01,
        metadata={"description": "Micro-hill-climb finalization: a trajectory is tied with the shard's best when its "
                  "score >= best - MICRO_CLIMB_TIE_BAND (inclusive; a number >= 0, in the objective's units; 0 = "
                  "only equal scores). None: the rounding rule instead (MICRO_CLIMB_TIE_DECIMALS). Default 0.01 "
                  "(R94, 2026-12-24): it contains every tie of the old 2-dp rounding rule, also after the cap, and "
                  "has no rounding boundary (2 dp split 0.3451 / 0.3449 but tied 0.3449 / 0.3351, so the tie set "
                  "jumped with the ±0.002 depth wobble of δ). Kite job 5031402 replay: same final δ as 2 dp with the "
                  "job's ranking (+12% micro-climb walks); under the δ(1000) read noise model the worst shard loss "
                  "is 1.5e-3 vs 4.7e-2 for 2 dp; narrower bands (0.001-0.005) and 3 dp miss real climb gains "
                  "(up to 0.08). See context/investigations/search_speed/r94_tie_band/."},
    )
    MICRO_CLIMB_TIE_DECIMALS: int = field(
        default=2,
        metadata={"description": "Micro-hill-climb finalization, used only when MICRO_CLIMB_TIE_BAND is None: a "
                  "trajectory is tied with the shard's best when its score rounds to the same number of decimals "
                  "(int >= 0). 2 = the rule before R94; 3 = a 10x narrower bucket (still has rounding boundaries)."},
    )

    # ============================== Genetic search — parallelism ==============================
    GA_NUM_EVAL_WORKERS: int = field(
        default=0,
        metadata={"description": "Worker cap for evaluating GA population batches (initial population and per-generation children). 0/None = use the full core budget (search_worker_budget); a positive value caps at min(value, budget). A resolved count <= 1 runs serial."},
    )

    # ============================== Gradient Ascent settings ==============================
    # Gradient *Ascent* over the continuous trajectory-direction angle (larger delta is
    # better).  delta is continuous and generally smooth in the angle, so the optimizer
    # works in a real-valued direction space; each updated direction is realized as the
    # angle-best integer trajectory whose norm does not exceed SEARCH_MAX_TRAJ_LEN.
    GRAD_VARIANT: str = field(
        default="adam",
        metadata={"description": "Gradient-ascent optimizer variant: 'vanilla' | 'momentum' | 'rmsprop' | 'adam'."},
    )
    GRAD_LR: float = field(
        default=1.0,
        metadata={"description": "Learning rate (step scale) applied to the optimizer update before snapping to the lattice."},
    )
    GRAD_MOMENTUM: float = field(
        default=0.9,
        metadata={"description": "Momentum coefficient (beta) for the 'momentum' variant."},
    )
    GRAD_BETA1: float = field(
        default=0.9,
        metadata={"description": "First-moment decay (beta1) for the Adam variant."},
    )
    GRAD_BETA2: float = field(
        default=0.999,
        metadata={"description": "Second-moment decay (beta2) for the RMSprop / Adam variants."},
    )
    GRAD_EPSILON: float = field(
        default=1e-8,
        metadata={"description": "Numerical-stability epsilon in the RMSprop / Adam denominator."},
    )
    GRAD_MAX_STEPS: int = field(
        default=1000,
        metadata={"description": "Safety ceiling on gradient-ascent steps per constant. The ascent normally stops earlier when no improving lattice move exists (the snapped step cannot reach a new in-cone trajectory) or delta plateaus for GRAD_PATIENCE steps; this bound only guards against a pathologically long productive climb."},
    )
    GRAD_PATIENCE: int = field(
        default=3,
        metadata={"description": "Consecutive non-improving steps tolerated before early-stopping the ascent."},
    )
    GRAD_IMPROVE_THRESHOLD: float = field(
        default=1e-3,
        metadata={"description": "Minimum delta gain counted as an improvement during the ascent."},
    )
    GRAD_FD_ANGLE: float = field(
        default=0.1,
        metadata={"description": "Finite-difference rotation angle (radians) used to estimate the gradient by forward differences in angle space."},
    )
    GRAD_SKIP_LIMIT: int = field(
        default=3,
        metadata={"description": "Consecutive unproductive (non-identified) steps tolerated by 'skip' before the length-doubling fallback fires."},
    )
    GRAD_MAX_DOUBLINGS: int = field(
        default=2,
        metadata={"description": "Cap on consecutive length-doublings before falling back to diffraction off the unidentified wall."},
    )
    GRAD_DIFFRACT_TRIES: int = field(
        default=5,
        metadata={"description": "Number of random in-cone 'diffraction' directions tried from the last identified trajectory before the shard search is abandoned (SearchStalled)."},
    )
    GRAD_RESERVOIR_SIZE: int = field(
        default=10,
        metadata={"description": "Number of initial candidate trajectories sampled for gradient-ascent seed selection."},
    )
    GRAD_NUM_EVAL_WORKERS: int = field(
        default=0,
        metadata={"description": "Worker cap for evaluating the per-step forward-difference gradient probe batch. 0/None = use the full core budget (search_worker_budget); a positive value caps at min(value, budget). A resolved count <= 1 runs serial."},
    )

    # ===================== Hybrid SPSA + Adam Ascent settings =====================
    # SPSA (Simultaneous Perturbation Stochastic Approximation) macro-navigation over
    # the continuous flatland direction, fed into the same Adam optimizer used by
    # Gradient Ascent, with a discrete 2D-orthogonal-neighbour micro-navigation
    # fallback when the continuous search stalls on a lattice plateau / loops.
    # Only TWO δ-evaluations per macro step (d ± c_k·Δ) regardless of dimension,
    # versus D / 2D for forward / central differences.  See
    # dreamer/search/methods/gradient_ascent/spsa_adam_ascent.py.
    SPSA_C0: float = field(
        default=0.2,
        metadata={"description": "Initial SPSA perturbation magnitude c_0 (radians). Decays as c_k = c_0 / (k+1)^SPSA_GAMMA and is floored at the lattice min-angle (sin θ ≈ 1/L²) so the two probes never snap to the same integer trajectory (which would give a zero gradient)."},
    )
    SPSA_GAMMA: float = field(
        default=0.101,
        metadata={"description": "SPSA perturbation decay exponent γ in c_k = c_0 / (k+1)^γ (classic SPSA default 0.101). 0.0 keeps c_k constant at c_0 (still floored)."},
    )
    SPSA_LR: float = field(
        default=0.5,
        metadata={"description": "Learning rate (step scale) applied to the Adam update before it is added to the continuous direction and snapped to the lattice."},
    )
    SPSA_BETA1: float = field(
        default=0.9,
        metadata={"description": "Adam first-moment decay (beta1) for the SPSA macro-navigation. Adam momentum acts as a low-pass filter on the noisy SPSA gradient."},
    )
    SPSA_BETA2: float = field(
        default=0.999,
        metadata={"description": "Adam second-moment decay (beta2) for the SPSA macro-navigation."},
    )
    SPSA_EPSILON: float = field(
        default=1e-8,
        metadata={"description": "Numerical-stability epsilon in the Adam denominator for the SPSA macro-navigation."},
    )
    SPSA_MAX_STEPS: int = field(
        default=1000,
        metadata={"description": "Safety ceiling on SPSA macro-navigation steps per constant. The macro phase normally ends earlier on a resolution-derived stall (Adam step below the lattice min-angle, loop, out-of-cone, or unidentified probe); this bound only guards against a pathologically long productive climb. Either way the run always finishes with the discrete ±1-neighbour local-maximum certificate."},
    )
    SPSA_LOOP_WINDOW: int = field(
        default=10,
        metadata={"description": "Length of the visited-trajectory history window for loop detection. If Adam revisits an integer trajectory already in this window (momentum oscillating at a peak), a stall is forced and the discrete fallback fires."},
    )
    SPSA_PROBE_RETRIES: int = field(
        default=4,
        metadata={"description": "Number of fresh Rademacher Δ vectors tried when an SPSA probe (d ± c_k·Δ) cannot be realised in-cone or is not identified, before the macro step is treated as a stall and the discrete fallback fires."},
    )
    SPSA_IMPROVE_FALLBACK: float = field(
        default=1e-5,
        metadata={"description": "Minimum δ gain for an orthogonal neighbour to count as a *strict* improvement in the discrete fallback. A neighbour must beat the current δ by more than this to be accepted; otherwise the current point is declared the discrete local maximum."},
    )
    SPSA_RESERVOIR_SIZE: int = field(
        default=10,
        metadata={"description": "Number of initial candidate trajectories sampled for SPSA seed selection (shortest identified trajectory wins)."},
    )
    SPSA_NUM_EVAL_WORKERS: int = field(
        default=0,
        metadata={"description": "Worker cap for evaluating the 2D-orthogonal-neighbour batch in the discrete fallback. 0/None = use the full core budget (search_worker_budget); a positive value caps at min(value, budget). A resolved count <= 1 runs serial."},
    )
    SPSA_MODE: str = field(
        default="batched",
        metadata={"description": "Hybrid SPSA variant. 'batched' (R88): every step walks one batch of SPSA_BATCH_SIZE rays on the shard's eval pool (SPSA_PAIRS perturbation pairs for an averaged gradient + line-search points along the momentum direction), moves to the best identified ray of the batch, works at the current ray's length and doubles it when stuck, certifies each local maximum with the ±1 hill-climb and restarts from the stored rows (best first) and the reservoir until SPSA_WALK_BUDGET walks. 'classic': the original loop (one ray at a time, Adam step, one seed, ends at the first stall). 'envelope' (R88 (search optimizer)): multi-start search on the envelope of the walked rays (Sobol sample, start choice by multi-level single linkage, gradual local ascents, ±1 polishes), stopping by convergence instead of a walk budget; knobs ENVELOPE_*, see dreamer/search/methods/gradient_ascent/envelope.py."},
    )
    SPSA_BATCH_SIZE: int = field(
        default=0,
        metadata={"description": "Batched SPSA: rays walked per step (one parallel batch). 0 = 2*d_flat (the width of an SA step; fixed, so a run does not depend on the machine's core count)."},
    )
    SPSA_PAIRS: int = field(
        default=0,
        metadata={"description": "Batched SPSA: perturbation pairs per step (2 rays each); the rest of the batch are line-search points. 0 = a quarter of the batch (at least 1). The first step of a seed has no search direction yet and spends the whole batch on pairs."},
    )
    SPSA_PROBE_PIXELS: float = field(
        default=1.5,
        metadata={"description": "Batched SPSA: perturbation size in lattice pixels (one pixel = the angle 1/|z| of a ±1 step at the current ray length |z|)."},
    )
    SPSA_MOMENTUM: float = field(
        default=0.5,
        metadata={"description": "Batched SPSA: weight of the previous search direction when the new normalised gradient is averaged in (0 = the latest gradient only)."},
    )
    SPSA_BATCHED_UPDATE: str = field(
        default="ridge",
        metadata={"description": "Batched SPSA: how the line-search direction is formed from the averaged SPSA gradient. 'momentum' = normalised gradients averaged with weight SPSA_MOMENTUM; 'adam' = the gradient through Adam (SPSA_BETA1, SPSA_BETA2, SPSA_EPSILON), only its direction used, the step length staying the line search's radii in lattice pixels (1/|z|), so the first step cannot jump ~1 rad as in the classic loop; 'ridge' = the principal direction of the SPSA_RIDGE_TOP best rays found so far (a δ-ridge), searched both ways, falling back to 'momentum' until two such rays exist. Default 'ridge' (R88, user 2026-12-25; Zeus 5068966 real walks, kite 4 shards x 3 seeds + 5 families x 2 seeds: ridge reached the best δ found (tol 1e-3) in 18/22 runs at ~3500 core-s per run, SA (R87 schedule, 2400 walks) in 17/22 at ~8700)."},
    )
    SPSA_RIDGE_TOP: int = field(
        default=5,
        metadata={"description": "Batched SPSA, SPSA_BATCHED_UPDATE='ridge': number of best distinct rays whose principal direction is the ridge direction (at least 2)."},
    )
    SPSA_PATIENCE: int = field(
        default=2,
        metadata={"description": "Batched SPSA: steps without a gain at the smallest radius before the resolution is doubled (z -> 2z) or, at the length cap, the local maximum is certified and the search restarts."},
    )
    SPSA_WALK_BUDGET: int = field(
        default=1200,
        metadata={"description": "Batched SPSA: distinct rays walked per shard and constant (revisits are free), the reservoir's restart batches included (no restart batch is drawn once the budget is used up). Checked between steps, so a run may end up to one batch plus a ±1 certificate over it. 0 = no budget (ends when the seeds run out)."},
    )
    SPSA_KICKS: int = field(
        default=2,
        metadata={"description": "Batched SPSA: kick batches after a local search, before the next seed. A kick batch walks SPSA_BATCH_SIZE other rational approximations of the best direction: its primitive ray p scaled to a random length uniform in [SPSA_KICK_LO x |p|, SEARCH_MAX_TRAJ_LEN] and rounded (plus SPSA_KICK_MOVES random ±1 moves), and starts a local search from the best identified one, even when it is worse. On the kite the best rays lie on a narrow ridge that ±1 moves cannot follow (R87); other approximations of the best direction land on other ridge points. The count is reset whenever a local search raised the best δ. 0 = no kicks."},
    )
    SPSA_POLISH: int = field(
        default=3,
        metadata={"description": "Batched SPSA: after the run, steepest-ascent polish of the best ray over every move that changes 1..SPSA_POLISH flatland coordinates by ±1 (d = 6: 12 single moves + 60 pairs + 160 triples per round). The ±1 certificate and the micro-climb only try single-coordinate moves and cannot see a better ray 2–3 coordinates away. Its walks come on top of SPSA_WALK_BUDGET and count in the run's walks (diagnostics polish_walks). Default 3 (R88, Zeus 5068966: it closed the ridge runs' 0.4–6e-4 gaps to the best known ray on 2F1 log 2, 3F2 π/√3 and kite ecfc in 42–261 walks; a gap to a different peak, 3F2 log 3/2, it cannot close). 0 = off."},
    )
    SPSA_POLISH_ROUNDS: int = field(
        default=20,
        metadata={"description": "Batched SPSA polish (SPSA_POLISH): most moves; each round walks the current ray's whole neighbourhood as one batch."},
    )
    SPSA_KICK_LO: float = field(
        default=0.25,
        metadata={"description": "Batched SPSA: shortest kick length as a fraction of the best primitive ray's length (as ANNEAL_KICK_LO of the R87 SA schedule)."},
    )
    SPSA_KICK_MOVES: int = field(
        default=0,
        metadata={"description": "Batched SPSA: random ±1 moves added to each kick realisation."},
    )
    SPSA_CONCURRENT_SHARDS: int = field(
        default=0,
        metadata={"description": "Hybrid SPSA: shards searched at the same time, each in its own process with its own eval pool (the SA shard concurrency, see ANNEAL_CONCURRENT_SHARDS). 0 = auto: min(#shards, cores // workers per shard, what memory allows); 1 = one shard after another. Every shard's rows are the same either way."},
    )
    SPSA_WORKERS_PER_SHARD: int = field(
        default=0,
        metadata={"description": "Hybrid SPSA: workers per shard process when shards run concurrently. 0 = max(D+1, cores // #shards), as ANNEAL_WORKERS_PER_SHARD. A batched step walks SPSA_BATCH_SIZE (2*d_flat) rays, so more workers than that per shard idle."},
    )
    SPSA_MERGE_BASINS: bool = field(
        default=True,
        metadata={"description": "Batched SPSA: a local search that steps onto a ray an earlier local search went through ends there (its basin's maximum is known), without re-climbing or a ±1 certificate; the walks go to new seeds instead."},
    )
    SPSA_RESTART_RESERVOIR: int = field(
        default=200,
        metadata={"description": "Batched SPSA: sampler trajectories (shortest first) queued as restart seeds after the stored rows."},
    )

    # ===================== Envelope SPSA (SPSA_MODE='envelope') =====================
    # Port of the R88 (search optimizer) research run_env3; defaults = its final cfg (grad=1, plateau=3, lastlook=100,
    # lookahead=99, rows=1, min_gain=1e-4, short=3). See dreamer/search/methods/gradient_ascent/envelope.py.
    ENVELOPE_SAMPLE: int = field(
        default=300,
        metadata={"description": "Envelope SPSA (SPSA_MODE='envelope'): scrambled-Sobol directions in the cone walked first (the global sample)."},
    )
    ENVELOPE_MORE: int = field(
        default=100,
        metadata={"description": "Envelope SPSA: Sobol directions drawn when no start is left (and, with ENVELOPE_STORED_ROWS, while fewer than two rays identified, up to 10 times)."},
    )
    ENVELOPE_SAMPLE_RES_DEG: float = field(
        default=4.0,
        metadata={"description": "Envelope SPSA: angular resolution (degrees) of the global sample's rays: a direction is realised at flatland length 1/resolution (capped by SEARCH_MAX_TRAJ_LEN), so the sample's rays are short and cheap."},
    )
    ENVELOPE_WINDOW_DEG: float = field(
        default=3.0,
        metadata={"description": "Envelope SPSA: envelope window (degrees) of the start choice and of naming an optimum: the envelope of a direction is the best δ walked within this angle, its source ray the ray behind it."},
    )
    ENVELOPE_R_MULT: float = field(
        default=1.5,
        metadata={"description": "Envelope SPSA: critical angle of the start choice = this x the median nearest-neighbour angle of the sample; a start needs no better point and no earlier local-search end within it."},
    )
    ENVELOPE_STEP_DEG: float = field(
        default=6.0,
        metadata={"description": "Envelope SPSA: first (and largest) step angle a of a local ascent, in degrees."},
    )
    ENVELOPE_RHO: float = field(
        default=3.0,
        metadata={"description": "Envelope SPSA: a step's rays are realised at angular resolution a / ENVELOPE_RHO (finer as a shrinks, down to the finest the length cap allows)."},
    )
    ENVELOPE_GROW: float = field(
        default=1.5,
        metadata={"description": "Envelope SPSA: step angle factor after a move (capped at ENVELOPE_STEP_DEG)."},
    )
    ENVELOPE_SHRINK: float = field(
        default=0.7,
        metadata={"description": "Envelope SPSA: step angle factor after a step without a move; the ascent ends when a falls below the finest resolution at its ray."},
    )
    ENVELOPE_PROBES: int = field(
        default=0,
        metadata={"description": "Envelope SPSA: probes per step, at angle a in random tangent directions. 0 = 2*d_flat."},
    )
    ENVELOPE_IMPROVE: float = field(
        default=1e-9,
        metadata={"description": "Envelope SPSA: envelope gain needed to move (and the improvement threshold of its ±1 polishes)."},
    )
    ENVELOPE_MAX_STEPS: int = field(
        default=200,
        metadata={"description": "Envelope SPSA: safety cap on the steps of one local ascent."},
    )
    ENVELOPE_LOCAL_POLISH: int = field(
        default=2,
        metadata={"description": "Envelope SPSA: after a local ascent that did not end in a known basin, steepest-ascent polish of the best ray near its end over the moves changing 1..this many flatland coordinates by ±1 (0-3; 0 = off)."},
    )
    ENVELOPE_QUIET: int = field(
        default=5,
        metadata={"description": "Envelope SPSA: convergence: stop after this many local searches in a row that found an optimum but raised the best δ by at most ENVELOPE_CONV_TOL."},
    )
    ENVELOPE_BASIN_RUN: int = field(
        default=10,
        metadata={"description": "Envelope SPSA: convergence: stop after this many local searches in a row that ended in known basins (the starts are exhausted)."},
    )
    ENVELOPE_CONV_TOL: float = field(
        default=1e-4,
        metadata={"description": "Envelope SPSA: a local search raising the best δ by at most this counts as quiet (and a last look must raise the best by more for another one)."},
    )
    ENVELOPE_MAX_LOCAL: int = field(
        default=40,
        metadata={"description": "Envelope SPSA: safety cap on local searches per shard and constant."},
    )
    ENVELOPE_POLISH: int = field(
        default=3,
        metadata={"description": "Envelope SPSA: final steepest-ascent polish of the best ray over the moves changing 1..this many flatland coordinates by ±1 (0-3; 0 = off)."},
    )
    ENVELOPE_GRADIENT: bool = field(
        default=True,
        metadata={"description": "Envelope SPSA: fit a least-squares gradient of the envelope to a step's probes (blended with the last move, ENVELOPE_MOMENTUM) and walk three line points along it at angles a, 2a, 4a."},
    )
    ENVELOPE_MOMENTUM: float = field(
        default=0.5,
        metadata={"description": "Envelope SPSA: weight of the last move in the line direction (ENVELOPE_GRADIENT)."},
    )
    ENVELOPE_PLATEAU: int = field(
        default=3,
        metadata={"description": "Envelope SPSA: most plateau moves in a row: to a candidate whose envelope ties the current one (within ENVELOPE_TIE) but comes from another ray, or that gains at most ENVELOPE_MIN_GAIN; the step angle grows instead of shrinking. 0 = none."},
    )
    ENVELOPE_TIE: float = field(
        default=1e-4,
        metadata={"description": "Envelope SPSA: envelope difference that counts as a tie for a plateau move."},
    )
    ENVELOPE_LASTLOOK: int = field(
        default=100,
        metadata={"description": "Envelope SPSA: before stopping, draw this many more Sobol directions and go on; stop only when a last look brought no gain. 0 = off."},
    )
    ENVELOPE_LOOKAHEAD: int = field(
        default=99,
        metadata={"description": "Envelope SPSA: the line points' batch is filled up to this many rays with the predicted next step's rays (same decisions, fewer batch rounds; the next step's walks are then cache hits). 0 = off."},
    )
    ENVELOPE_STORED_ROWS: bool = field(
        default=True,
        metadata={"description": "Envelope SPSA: walk the shard's stored identified rows (and the injected seed) with the global sample, as the batched mode seeds from them."},
    )
    ENVELOPE_MIN_GAIN: float = field(
        default=1e-4,
        metadata={"description": "Envelope SPSA: a move that raises the envelope by at most this counts as a plateau move (ENVELOPE_PLATEAU), so the ascent does not creep by tiny gains. 0 = off."},
    )
    ENVELOPE_SHORT_RAYS: int = field(
        default=3,
        metadata={"description": "Envelope SPSA: short-ray fix (research short=K, R88): each local step also walks up to this many shortest primitive rays within its step angle of the centre (rint(c*s) on the ladder s = 1, 1.08, 1.08^2, ... up to the length cap, gcd-reduced); the step's own rays sit near the cap, so short exact rays (often the best on a hill) were otherwise missed. 0 = off."},
    )

    # ============================== Raycaster settings ==============================
    MAX_TRAJECTORY_LENGTH: int = field(
        default=60,
        metadata={"description": "Largest Euclidean norm (original coordinates) of the trajectories the trajectory samplers return (every SAMPLING_METHOD engine; analysis and hedgehog search)."},
    )

    MAX_SEARCH_RADIUS: int = field(
        default=10_000,
        metadata={"description": "SAMPLING_METHOD='raycast' only: the raycaster gives up a shard when its search radius would exceed this."},
    )

    SAMPLING_METHOD: str = field(
        default="pt",
        metadata={
            "description": (
                "Trajectory-sampling engine used by ShardSamplingOrchestrator: "
                "'raycast' (continuous guide-ray + raycast pipeline, "
                "RaycastPipelineSampler), 'discrete' (DiscreteMCMCSampler: a "
                "repulsive / PID-annealed discrete lattice walk), or 'pt' "
                "(default; ParallelTemperingSampler: replica-exchange lattice walk that "
                "beats the single chain in tightly constrained cones).  The "
                "'discrete' / 'pt' engines harvest primitive integer directions "
                "with original-space norm <= MAX_TRAJECTORY_LENGTH."
            )
        },
    )

    CONSTANT_NO_DIGITS_HIGH_RES: int = field(
        default=10_000,
        metadata={"description": "Number of digits to use for high-resolution constant values."},
    )

    CONSTANT_NO_DIGITS_LOW_RES: int = field(
        default=1000,
        metadata={"description": "Number of digits to use for low-resolution constant values."},
    )

    MAX_CONSTANT_RESOLUTION: int = field(
        default=1_000_000,
        metadata={"description": (
            "Maximum number of digits of the constant used in delta computation.  delta "
            "raises the precision (doubling from CONSTANT_NO_DIGITS_HIGH_RES) until "
            "|estimate - constant| is resolved beyond the constant's rounding; long "
            "trajectories need ~2-3x10^5 digits.  Cheap with the arb evaluator (zeta(3) at "
            "10^6 digits: ~0.4 s, ~20 MB); constants arb cannot evaluate fall back to "
            "sympy evalf, which is far more expensive at this size."
        )},
    )

    MAX_CONSTANT_CACHE_MB: float = field(
        default=50,
        metadata={"description": (
            "Approximate memory (MB) a constant may leave behind in mpmath's caches.  Only constants "
            "arb cannot evaluate use mpmath (sympy evalf); mpmath keeps ~0.42 MB x (digits/1000)^2 "
            "per precision (zeta(n), its largest cache), never freed.  From this budget RD derives the "
            "precision above which it frees mpmath's caches after such an evaluation: "
            "digits = 1000 x sqrt(MB / 0.42) (50 MB -> ~10 900 digits, 20 MB -> ~6 900; 0 = always). "
            "Above it a warning is logged; re-evaluating then costs one cold evaluation per precision. "
            "Bounds the memory kept after the call, not the peak during it.  Does not change any value."
        )},
    )

    # ----- joint (common-denominator) δ for JointConstant targets -----
    JOINT_PSLQ_MAX_COEFF: int = field(
        default=10 ** 6,
        metadata={"description": "PSLQ coefficient bound for joint-form recognition."},
    )
    JOINT_SERIES_FRACTIONS: Tuple[float, ...] = field(
        default=(0.125, 0.25, 0.5, 1.0),
        metadata={"description": (
            "Checkpoints (fractions of the walk depth) at which joint_series stores the "
            "finite joint delta, interval scores and the least-squares slope."
        )},
    )
    JOINT_REUSE_SHARD_FORMS: bool = field(
        default=True,
        metadata={"description": (
            "Reuse joint forms recognised on another trajectory of the same shard after a "
            "cheap per-trajectory check that they still hold; re-recognise only if the check "
            "fails. ASSUMPTION to verify with a mathematician: forms were identical across "
            "many directions from one start in the proof of concept. False = recognise per trajectory."
        )},
    )


    def config_warnings(self):
        """
        Valid but ineffective settings, logged at the start of ``System.run``.
        :return: A warning when ``ANNEAL_ELASTIC_CORES`` is on while ``system.POOL_START_METHOD`` is ``'fork'``
            (pools of that start method cannot add workers mid-run, so no core is ever lent).
        """
        from .system import sys_config
        method = str(getattr(sys_config, "POOL_START_METHOD", "auto") or "auto").lower()
        if self.ANNEAL_ELASTIC_CORES and method == "fork":
            return ["search.ANNEAL_ELASTIC_CORES=True does nothing with system.POOL_START_METHOD='fork' (fork pools "
                    "cannot add workers mid-run); use 'auto', 'forkserver' or 'spawn' for elastic cores, or set "
                    "ANNEAL_ELASTIC_CORES=False"]
        return []

    def validate(self) -> None:
        """
        Check the micro-climb knobs, whose bad values would otherwise show only after every shard's SA (the
        schedule, R91), silently climb every tie (a negative cap, R84) or show only at the first micro-climb (the
        tie rule, R94).
        :raises ValueError: For ``MICRO_CLIMB_SCHEDULE`` outside :data:`MICRO_CLIMB_SCHEDULE_CHOICES`,
            ``MICRO_CLIMB_MAX_TIES`` not an int >= 0 or None, or a bad tie rule (``MICRO_CLIMB_TIE_BAND`` /
            ``MICRO_CLIMB_TIE_DECIMALS``, :func:`validate_micro_climb_ties`), or a bad deep re-walk setting
            (``DEEP_REWALK*``, :func:`validate_deep_rewalk`, R96), ``SPSA_MODE`` outside :data:`SPSA_MODE_CHOICES`, or a
            bad envelope-search setting (``ENVELOPE_*``, :func:`validate_envelope`, R88 (search optimizer)).
        """
        require_choice("search", "MICRO_CLIMB_SCHEDULE", self.MICRO_CLIMB_SCHEDULE, MICRO_CLIMB_SCHEDULE_CHOICES)
        require_int("search", "MICRO_CLIMB_MAX_TIES", self.MICRO_CLIMB_MAX_TIES, minimum=0, allow_none=True)
        validate_micro_climb_ties(self)
        validate_deep_rewalk(self)
        require_choice("search", "SPSA_MODE", self.SPSA_MODE, SPSA_MODE_CHOICES)
        validate_envelope(self)
        self._validate_anneal_schedule()

    def _validate_anneal_schedule(self) -> None:
        """
        The SA schedule knobs (R87), part of :meth:`validate`: bad values would otherwise fail only inside a
        shard's SA run, or not at all (p = 1 divides by ln 1 = 0 in the temperature; a negative budget ends every
        run at once).
        :raises ValueError: For a schedule / scale / kick mode outside its choices, ``ANNEAL_P0`` / ``ANNEAL_P_END``
            not in (0, 1), ``ANNEAL_P_POWER`` or ``ANNEAL_T0`` not a finite number > 0, ``ANNEAL_KICK_LO`` not > 0, a budget, window
            or count of the wrong type or below its minimum, or ``ANNEAL_KICK_SCALES`` not increasing positive ints.
        """
        s = "search"
        require_choice(s, "ANNEAL_SCHEDULE", self.ANNEAL_SCHEDULE, ANNEAL_SCHEDULE_CHOICES)
        require_choice(s, "ANNEAL_SCALE_MODE", self.ANNEAL_SCALE_MODE, ("next", "double"))
        require_choice(s, "ANNEAL_KICK_MODE", self.ANNEAL_KICK_MODE, ("round", "scale"))
        require_int(s, "ANNEAL_WALK_BUDGET", self.ANNEAL_WALK_BUDGET, minimum=0)
        require_int(s, "ANNEAL_BUDGET_STEPS", self.ANNEAL_BUDGET_STEPS, minimum=1)
        require_number(s, "ANNEAL_P0", self.ANNEAL_P0, above=0, below=1)
        require_number(s, "ANNEAL_P_END", self.ANNEAL_P_END, above=0, below=1)
        require_number(s, "ANNEAL_P_POWER", self.ANNEAL_P_POWER, above=0, finite=True)
        require_number(s, "ANNEAL_T0", self.ANNEAL_T0, above=0, finite=True)   # exp(Δδ / T0): T0 = 0 divides by 0
        require_int(s, "ANNEAL_TEMP_WINDOW", self.ANNEAL_TEMP_WINDOW, minimum=1)
        for knob in ("ANNEAL_MAX_DOUBLINGS", "ANNEAL_KICKS", "ANNEAL_KICK_MOVES", "ANNEAL_RESERVOIR_SIZE"):
            require_int(s, knob, getattr(self, knob), minimum=0)
        require_number(s, "ANNEAL_KICK_LO", self.ANNEAL_KICK_LO, above=0, finite=True)
        require_increasing_ints(s, "ANNEAL_KICK_SCALES", self.ANNEAL_KICK_SCALES)


def validate_micro_climb_ties(cfg: "SearchConfig") -> None:
    """
    Check the micro-climb tie-rule settings (fail fast: called at the start of ``System.run`` and of every
    micro-climb finalization).

    :param cfg: The search section (``config.search``).
    :raises ValueError: Naming the knob, its value and what is allowed, when ``MICRO_CLIMB_TIE_BAND`` is not None
        or a finite number >= 0, or ``MICRO_CLIMB_TIE_DECIMALS`` is not an int >= 0.
    """
    band = getattr(cfg, "MICRO_CLIMB_TIE_BAND", 0.01)
    if band is not None:
        if isinstance(band, bool) or not isinstance(band, (int, float)):
            raise ValueError(f"bad setting search.MICRO_CLIMB_TIE_BAND = {band!r}; allowed: None or a number >= 0")
        if not math.isfinite(band) or band < 0:
            raise ValueError(f"bad setting search.MICRO_CLIMB_TIE_BAND = {band!r}; allowed: None or a finite "
                             f"number >= 0")
    decimals = getattr(cfg, "MICRO_CLIMB_TIE_DECIMALS", 2)
    if isinstance(decimals, bool) or not isinstance(decimals, int):
        raise ValueError(f"bad setting search.MICRO_CLIMB_TIE_DECIMALS = {decimals!r}; allowed: an int >= 0")
    if decimals < 0:
        raise ValueError(f"bad setting search.MICRO_CLIMB_TIE_DECIMALS = {decimals!r}; allowed: an int >= 0")


#: The simulated-annealing settings before R87 (log cooling on accepted moves, 500 moves, doubling, 50 doublings
#: before a reseed, 10 reservoir seeds, no kicks): ``config.configure(search=LEGACY_ANNEAL_SETTINGS)`` restores the
#: old schedule, e.g. to compare with or reproduce runs made before the change.
LEGACY_ANNEAL_SETTINGS = dict(ANNEAL_SCHEDULE="log", ANNEAL_T0=1.0, ANNEAL_MAX_ITERS=500, ANNEAL_SCALE_MODE="double",
                              ANNEAL_MAX_DOUBLINGS=50, ANNEAL_RESERVOIR_SIZE=10, ANNEAL_KICKS=0)

search_config: SearchConfig = SearchConfig()
