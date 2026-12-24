"""
Configuration of the search stage (``config.search``): the search methods (simulated annealing, SPSA, genetic,
gradient ascent, small angle, hedgehog), trajectory sampling, walk depth and walk type, Tier-2 attributes, the
numerical tolerances of δ / identification, and the shared seed.
"""
from dataclasses import dataclass, field
from typing import Callable, Optional
from .configurable import Configurable
from typing import Tuple
import math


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
    ANNEAL_T0: float = field(
        default=1.0,
        metadata={"description": "Initial temperature for simulated annealing cooling schedule."},
    )
    ANNEAL_TMIN: float = field(
        default=1e-4,
        metadata={"description": "Minimum temperature threshold; annealing stops when T drops below this. Lower than T0/(MAX_ITERS+1) means Tmin acts as a safety net rather than the primary stop condition."},
    )
    ANNEAL_SCHEDULE: str = field(
        default="log",
        metadata={"description": "Cooling schedule type: 'linear' (T0/(k+1)) or 'log' (T0/log(k+1))."},
    )
    ANNEAL_MAX_ITERS: int = field(
        default=500,
        metadata={"description": "Maximum number of accepted moves (primary stop condition). Primary termination criterion; Tmin is a secondary safety net."},
    )
    ANNEAL_MAX_DOUBLINGS: int = field(
        default=50,
        metadata={"description": "Cap on consecutive trajectory length-doublings on rejection before reseeding. Reference effectively uses infinity; 50 keeps reseeding rare while acting as a safety net."},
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
        default=10,
        metadata={"description": "Number of initial candidate trajectories sampled for the SA seed selection."},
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
            "pool exists; 'off' disables it."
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
                  "0/None: climb every tie. Default 50 (user 2026-12-23, R84): the kite run's plateau shards had up "
                  "to 1038 ties (micro-climbs of 5-9 h) while its three big gains came from tie sets of 1, 4 and 5; "
                  "an offline replay of its 56 micro-climbs ended 2 plateau shards lower by <=1.8e-4 at cap 50 "
                  "(8 at cap 20). No minimum-δ gate: every shard is still climbed."},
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
        metadata={"description": "Hybrid SPSA variant. 'batched' (R88): every step walks one batch of SPSA_BATCH_SIZE rays on the shard's eval pool (SPSA_PAIRS perturbation pairs for an averaged gradient + line-search points along the momentum direction), moves to the best identified ray of the batch, works at the current ray's length and doubles it when stuck, certifies each local maximum with the ±1 hill-climb and restarts from the stored rows (best first) and the reservoir until SPSA_WALK_BUDGET walks. 'classic': the original loop (one ray at a time, Adam step, one seed, ends at the first stall)."},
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
        default="momentum",
        metadata={"description": "Batched SPSA: how the line-search direction is formed from the averaged SPSA gradient. 'momentum' = normalised gradients averaged with weight SPSA_MOMENTUM; 'adam' = the gradient through Adam (SPSA_BETA1, SPSA_BETA2, SPSA_EPSILON), only its direction used, the step length staying the line search's radii in lattice pixels (1/|z|), so the first step cannot jump ~1 rad as in the classic loop; 'ridge' = the principal direction of the SPSA_RIDGE_TOP best rays found so far (a δ-ridge), searched both ways, falling back to 'momentum' until two such rays exist."},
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
        metadata={"description": "Batched SPSA: distinct rays walked per shard and constant (revisits are free). Checked between steps, so a run may end up to one batch plus a ±1 certificate over it. 0 = no budget (ends when the seeds run out)."},
    )
    SPSA_KICKS: int = field(
        default=2,
        metadata={"description": "Batched SPSA: kick batches after a local search, before the next seed. A kick batch walks SPSA_BATCH_SIZE other rational approximations of the best direction: its primitive ray p scaled to a random length uniform in [SPSA_KICK_LO x |p|, SEARCH_MAX_TRAJ_LEN] and rounded (plus SPSA_KICK_MOVES random ±1 moves), and starts a local search from the best identified one, even when it is worse. On the kite the best rays lie on a narrow ridge that ±1 moves cannot follow (R87); other approximations of the best direction land on other ridge points. The count is reset whenever a local search raised the best δ. 0 = no kicks."},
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

    SPSA_CHAINS: int = field(
        default=1,
        metadata={"description": "Batched SPSA: chains searched side by side on one shard (R88 robustness study). Each chain runs local searches from its own starts (the first K seeds, then kicks at the shared best and further seeds); every round the chains' steps are walked as ONE batch (K x SPSA_BATCH_SIZE rays), the walk budget, the best ray, the ridge rays and the basin-merge paths (also of running chains) are shared. 1 = the single sequential chain."},
    )
    SPSA_CHAIN_CULL: int = field(
        default=0,
        metadata={"description": "Batched SPSA with SPSA_CHAINS > 1: every this many rounds the chain with the lowest current δ (in a local search, below the best) is stopped and restarted from the next start (a kick at the best while kicks are left, else the next seed). 0 = never."},
    )
    SPSA_POLISH: int = field(
        default=0,
        metadata={"description": "Batched SPSA: after the run, steepest-ascent polish of the best ray in the neighbourhood of moves changing 1..SPSA_POLISH flatland coordinates by ±1 (d = 6: 12 / +60 pairs / +160 triples). The ±1 certificate cannot see a better ray 2–3 coordinates away (kite c4ce, R88). Its walks come on top of SPSA_WALK_BUDGET and are reported (polish_walks). 0 = off."},
    )
    SPSA_POLISH_DOUBLE: bool = field(
        default=False,
        metadata={"description": "Batched SPSA polish: also search the moves around 2z (the finer rays between z's neighbours), within SEARCH_MAX_TRAJ_LEN."},
    )
    SPSA_POLISH_ROUNDS: int = field(
        default=20,
        metadata={"description": "Batched SPSA polish: most moves (each round walks the whole neighbourhood as one batch)."},
    )
    SPSA_SEED_ORDER: str = field(
        default="best",
        metadata={"description": "Batched SPSA seed queue order. 'best': the stored rows best δ first, then the reservoir walked a batch at a time, best first. 'diverse': stored rows and reservoir together in farthest-point (max-min angle) order starting from the best stored row, walked a batch at a time in that order, so the first seeds (and the first starts of several chains) cover the cone rather than the analysis rows' region."},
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


search_config: SearchConfig = SearchConfig()
