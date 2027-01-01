"""
Identification of p/q forms by LLL (``dreamer/utils/identification/``): every knob of the pipeline in one place,
so a user can tune identification for their CMF without touching the search configuration.
"""
from dataclasses import dataclass, field
from typing import Optional, Tuple

import math
from numbers import Real

from .configurable import Configurable, require_choice, require_int, require_increasing_ints, _bad

#: Allowed values of ``ENGINE`` (``dreamer.utils.identification.pipeline.ENGINES`` is this tuple).
ENGINE_CHOICES: Tuple[str, ...] = ("lll", "lirec")
#: Allowed values of ``RANKING`` (``dreamer.utils.identification.pipeline.RANKINGS`` is this tuple).
RANKING_CHOICES: Tuple[str, ...] = ("level", "excess", "digits", "held_out_digits", "delta")
#: Allowed values of ``EIGEN`` (read by ``TrajectoryAttributes`` for the exact eigen data).
EIGEN_CHOICES: Tuple[str, ...] = ("auto", "off", "force")

#: Allowed values of ``REQUIRED_DIGITS_AT`` (and of ``analysis.IDENTIFICATION_REQUIRED_DIGITS_AT``).
REQUIRED_DIGITS_AT_CHOICES: Tuple[str, ...] = ("delta", "fit")

#: Allowed values of ``COMMON_FACTOR_SEARCH`` (R95; ``dreamer.utils.identification.common_factor.MODES`` is this tuple).
COMMON_FACTOR_SEARCH_CHOICES: Tuple[str, ...] = ("off", "cells")
#: Allowed values of ``LLL_BACKEND`` (``dreamer.utils.identification.lattice.LLL_BACKENDS`` is this tuple).
LLL_BACKEND_CHOICES: Tuple[str, ...] = ("flint", "fpylll")


@dataclass
class IdentificationConfig(Configurable):
    """
    Identification configuration (the module-level instance is ``identification_config``, also
    ``config.identification``).
    """
    ENGINE: str = field(
        default="lll",
        metadata={"description": "Identification engine for p/q forms. 'lll' (default): LLL-only pipeline "
                  "(dreamer/utils/identification/pipeline.py) — convergence first, LLL ladder + window search, "
                  "significance + rank safeguard + held-out checks, depth ladder, delta at the held-out depth. "
                  "'lirec': LIReC's identify called main's way (at REQUIRED_DIGITS digits, then once at "
                  "LIREC_RETRY_FRACTION x the walk's correct digits), delta at the fit depth (no held-out walk), "
                  "one depth deeper without a form only when the top eigen level is below what the call can see; "
                  "the same convergence, significance and required-digits checks."},
    )
    LIREC_RETRY_FRACTION: float = field(
        default=0.5,
        metadata={"description": "LIReC engine: when the call at REQUIRED_DIGITS finds nothing, one call at this "
                  "fraction of the walk's correct digits (main's IDENTIFY_LIREC_DIGITS_FRACTION) — a slow walk's form "
                  "seeds the next depth."},
    )
    LIREC_RETRY_MIN_DIGITS: int = field(
        default=30,
        metadata={"description": "LIReC engine: no retry for walks with fewer correct digits (main's "
                  "IDENTIFY_MIN_DIGITS)."},
    )
    REQUIRED_DIGITS: int = field(
        default=1000,
        metadata={"description": "the identified form must hold at least this many digits where "
                  "REQUIRED_DIGITS_AT counts them (default: at the delta depth); otherwise the walk goes deeper "
                  "(DEPTH_LADDER). No p, q or delta is stored from a less accurate approximation (reason 'low "
                  "precision identification'). Default 1000 = 1000 correct digits at depth 1000, where delta is read "
                  "with the default ladder (R85, user 2026-12-23: \"ensuring we have 1000 digits to work with for "
                  "now\"; lower it in the future if relevant). Used by the search and post-process stages, and by "
                  "the analysis stage unless analysis.IDENTIFICATION_REQUIRED_DIGITS is set (default None = this "
                  "value). Rows identified with at least this many digits on a ladder at least as deep stay fresh "
                  "(R85; attribute_fingerprints.depth_dominates; unidentified rows only with reason 'low precision "
                  "identification')."},
    )
    REQUIRED_DIGITS_AT: str = field(
        default="delta",
        metadata={"description": "where REQUIRED_DIGITS are counted (R85, user 2026-12-23: \"I approve you "
                  "recommendation (read at 1000). [...] this method should be configurable\"): 'delta' (default) — "
                  "at the delta depth DELTA_DEPTH_FACTOR x fit depth, on the held-out column where delta is read "
                  "(fit 800 -> 1000 digits at 1000); 'fit' — at the fit depth (the behaviour before R85). In 'delta' "
                  "mode a form must hold REQUIRED_DIGITS x fit/delta depth - DIGIT_MARGIN digits at the fit depth "
                  "before its held-out column is walked (that value is also the required-digits LLL weight). The "
                  "LIReC engine reads delta at the fit depth, so there both modes count at the fit depth. Rows "
                  "store the mode (tier1_depth); a row counted at the fit depth with as many digits stays fresh "
                  "under 'delta' (attribute_fingerprints.depth_dominates)."},
    )
    DEPTH_LADDER: Tuple[int, ...] = field(
        default=(800, 1600, 3200),
        metadata={"description": "fit depths tried in order until the form holds "
                  "REQUIRED_DIGITS. A walk continues from the previous depth (no re-walk). Default (800, 1600, "
                  "3200): delta is read at DELTA_DEPTH_FACTOR x 800 = 1000 (R85, user 2026-12-23: the search must "
                  "read an accurate delta; shallower walks oscillate). Used by the search and post-process stages, "
                  "and by the analysis stage unless analysis.IDENTIFICATION_DEPTH_LADDER is set (default None = "
                  "this ladder, so the search reuses analysis rows)."},
    )
    DELTA_DEPTH_FACTOR: float = field(
        default=1.25,
        metadata={"description": "delta is computed at this multiple of the fit depth, on a column "
                  "the form was not fitted to (held-out check; deeper delta is less noisy)."},
    )
    ALPHA: float = field(
        default=1e-6,
        metadata={"description": "accepted probability of one false identification among "
                  "MAX_LATTICES lattices (significance rule K·cap·M·10^-E < alpha)."},
    )
    MAX_LATTICES: int = field(
        default=10 ** 8,
        metadata={"description": "M, a fixed conservative bound on the LLL lattices of a run "
                  "(≈ 10^7 trajectories × ≤ 10 lattices each). Each factor 10 adds one digit to the bar."},
    )
    EIGEN: str = field(
        default="auto",
        metadata={"description": "Exact Poincaré eigenvalue data (identification.eigen): 'auto' (default) — for the "
                  "CMF families with the exact fast path (pFq and Meijer-G; R55); 'off' — never; 'force' — for any CMF "
                  "(generic exact path, may be slow for large matrices). Used for an exact eigenvalue-tie stop (no "
                  "tolerance), LLL rungs at each digit level (one per level, R43), and an early stop of the window "
                  "search at the top level."},
    )
    EIGEN_DEFAULT_FOR_LARGE: bool = field(
        default=False,
        metadata={"description": "Eigenvalue attributes (sorted_eigenvalues and those built on it) for CMFs without "
                  "the exact path (neither pFq nor Meijer-G) whose step matrices are larger than 6: False (default) "
                  "— skipped, with one warning event per CMF family and size, because ramanujantools' default "
                  "symbolic method can take hours per trajectory there; True — computed with that default method "
                  "(R55, user 2026-12-06)."},
    )
    RANKING: str = field(
        default="level",
        metadata={"description": "How accepted candidate forms are compared (shard cache and LLL candidates alike): "
                  "'level' (default) — a form independent of the fit depth: inside each convergence level (digits "
                  "gained per step N -> delta depth) the smallest reduced denominator (when smaller by > 10 digits), "
                  "then the smallest coefficients, as one fixed representative along the column dependences; across "
                  "the levels the best delta (R97; the smaller coefficients only break an exact tie; scalar targets; a "
                  "joint target uses 'excess'); 'excess' — digits beyond a chance relation of "
                  "the same coefficient size, so a form tuned to the fit depth along a column dependence (larger coefficients) does not beat the genuine one; "
                  "'digits' — correct digits at the fit depth; 'held_out_digits' — digits at the delta depth; "
                  "'delta' — delta at the delta depth. The chosen form must then hold REQUIRED_DIGITS where "
                  "REQUIRED_DIGITS_AT counts them, otherwise the next depth of DEPTH_LADDER is tried."},
    )

    LINE_MARGIN: Optional[float] = field(
        default=10.0,
        metadata={"description": "Held-out line rule (user 2026-11-26): a form must hold at least "
                  "DELTA_DEPTH_FACTOR * D(N) - (LINE_MARGIN + (DELTA_DEPTH_FACTOR - 1) * log10 H) digits at the delta "
                  "depth, D(N) = its digits at the fit depth (line through the origin), H = its largest coefficient "
                  "(a genuine form's constant digit offset grows with its coefficient size; 2026-11-28). One-sided: faster-than-linear growth (e.g. 1F1) passes; a fixed "
                  "margin in digits, since a genuine form misses at most ~4 digits at any depth while a form tuned "
                  "to N misses its tuning. The deficit is stored per row (identify_line_deficit). Default 10 (necessary in production: a "
                  "form with coefficients 10^471 tuned to N was chosen without it). None: report only."},
    )

    DIGIT_MARGIN: float = field(
        default=10.0,
        metadata={"description": "Noise margin in digits when the 'level' ranking compares forms: convergence levels "
                  "within it at the delta depth are one level, reduced denominators within it are equal, a "
                  "representative must keep the form's digits within it. The same 10 digits as LINE_MARGIN."},
    )

    MODULAR_LCM_FACTORS: Tuple[int, ...] = field(
        default=(),
        metadata={"description": "Congruence-constrained LLL calls of the 'level' ranking (LLL engine, scalar "
                  "targets): one call per k with p.a = q.a = 0 mod lcm(1..k*N) at the top level's weight. Finds "
                  "same-level forms whose P, Q share that factor (much better delta; 2026-11-28). () = off "
                  "(default): a heuristic tested on two shards only; the general common-factor structure per CMF is "
                  "open research (R37). Try (1, 2) to enable."},
    )

    COMMON_FACTOR_SEARCH: str = field(
        default="cells",
        metadata={"description": "Common-factor search of the 'level' ranking (LLL engine, scalar targets; R95): "
                  "'cells' (default, user 2026-12-24) or 'off' — the column's common-factor structure is measured from the walk column "
                  "itself (primes <= N/2 as lcm(1..N/2) and prime powers, larger primes in blocks of ~200 digits, each "
                  "tested for short kernel vectors that cannot be chance at ALPHA; blocks with one rational span "
                  "merge into a cell) and one relation LLL runs inside each cell's exact lattice {v : v.a = 0 mod "
                  "M_cell}, unless the level's best candidate already shares M_cell. Finds same-level forms with a "
                  "large gcd(P, Q) (much better delta) without assuming the pFq lcm structure of MODULAR_LCM_FACTORS. "
                  "Every form still passes the usual checks and level choice. Changing it does NOT recompute stored "
                  "rows (they keep their form until an explicit rerun, system.REUSE_POLICY='recompute'). Study: "
                  "context/investigations/search_speed/r95_highgcd_forms/."},
    )

    COMMON_FACTOR_LADDER: bool = field(
        default=False,
        metadata={"description": "COMMON_FACTOR_SEARCH='cells': run each cell's relation LLL first at small weights "
                  "2r*(h+30) digits (h = 20, 80, 320, ..., at most the level's weight / 8), stopping at the first that "
                  "returns an accepted form of the level, then at the level's weight (True: 3-70 % cheaper on "
                  "fast-converging columns, the same delta on every compared row, but no proof that a stop never "
                  "misses a better form) | False (default, user 2026-12-24: identification must not get worse in any "
                  "way): the level's weight only. Not part of the stored rows' fingerprint."},
    )

    COMMON_FACTOR_POWERS: bool = field(
        default=True,
        metadata={"description": "COMMON_FACTOR_SEARCH='cells': after the level choice, one relation LLL per plateau "
                  "end of each deep small-prime power (R95 'lampq'; primes 2, 3, 5, 7 and those dividing a column "
                  "entry): the tiny kernel vectors W of {v : v.a = 0 mod l^e} persist exactly up to "
                  "e = v_l(gcd(W.a)), and the exact lattice there holds the forms whose P, Q share l^e (e.g. kite "
                  "2^91193 against entries <= 2^43991). The stored form is replaced only by one with a higher delta "
                  "and a reduced denominator smaller by more than DIGIT_MARGIN, so a row's delta never drops. "
                  "True (default, user 2026-12-25) | False. Not part of the stored rows' fingerprint. Study: "
                  "context/investigations/search_speed/r97_form_choice/r95_prime_power/COST.md."},
    )

    LLL_BACKEND: str = field(
        default="fpylll",
        metadata={"description": "LLL implementation of every identification lattice reduction (R89): 'fpylll' "
                  "(fplll, the default) or 'flint' (python-flint fmpz_mat.lll; faster with python-flint 0.9 / "
                  "FLINT 3.6, slower with 0.8 / FLINT 3.3 as on Zeus). Both use delta=0.99, eta=0.51 and return an LLL-reduced basis of the same "
                  "lattice; the bases may differ, so a form can change in rare cases (parity: "
                  "context/investigations/search_speed/r89_parity)."},
    )

    def validate(self) -> None:
        """
        Check the knobs whose bad values would otherwise fail only inside the identification workers.
        :raises ValueError: For ``REQUIRED_DIGITS_AT`` outside :data:`REQUIRED_DIGITS_AT_CHOICES`, ``REQUIRED_DIGITS``
            not an int > 0, ``DEPTH_LADDER`` not a non-empty, strictly increasing tuple of positive ints (R85), an
            ``LLL_BACKEND`` outside :data:`LLL_BACKEND_CHOICES` (R89), ``COMMON_FACTOR_SEARCH`` outside
            :data:`COMMON_FACTOR_SEARCH_CHOICES` or ``COMMON_FACTOR_LADDER`` / ``COMMON_FACTOR_POWERS`` not a bool (R95), ``ENGINE``,
            ``RANKING`` or ``EIGEN`` outside :data:`ENGINE_CHOICES` / :data:`RANKING_CHOICES` / :data:`EIGEN_CHOICES`,
            ``MODULAR_LCM_FACTORS`` not a tuple (or list) of positive ints, or ``DELTA_DEPTH_FACTOR`` not a number
            > 1 (the delta depth must lie beyond the fit depth: the held-out column; audit R102 #10).
        """
        require_choice("identification", "ENGINE", self.ENGINE, ENGINE_CHOICES)
        require_choice("identification", "RANKING", self.RANKING, RANKING_CHOICES)
        require_choice("identification", "EIGEN", self.EIGEN, EIGEN_CHOICES)
        factors = self.MODULAR_LCM_FACTORS
        if not isinstance(factors, (tuple, list)) or not all(
                isinstance(k, int) and not isinstance(k, bool) and k > 0 for k in factors):
            raise _bad("identification", "MODULAR_LCM_FACTORS", factors, "a tuple of positive ints (() = off)")
        f = self.DELTA_DEPTH_FACTOR
        if isinstance(f, bool) or not isinstance(f, Real) or math.isnan(float(f)) or not f > 1:
            raise _bad("identification", "DELTA_DEPTH_FACTOR", f, "a number > 1")
        require_choice("identification", "REQUIRED_DIGITS_AT", self.REQUIRED_DIGITS_AT, REQUIRED_DIGITS_AT_CHOICES)
        require_int("identification", "REQUIRED_DIGITS", self.REQUIRED_DIGITS, minimum=1)
        require_increasing_ints("identification", "DEPTH_LADDER", self.DEPTH_LADDER)
        require_choice("identification", "COMMON_FACTOR_SEARCH", self.COMMON_FACTOR_SEARCH, COMMON_FACTOR_SEARCH_CHOICES)
        require_choice("identification", "COMMON_FACTOR_LADDER", self.COMMON_FACTOR_LADDER, (True, False))
        if not isinstance(self.COMMON_FACTOR_POWERS, bool):
            raise ValueError(f"identification.COMMON_FACTOR_POWERS must be True or False, got "
                             f"{self.COMMON_FACTOR_POWERS!r}")
        require_choice("identification", "LLL_BACKEND", self.LLL_BACKEND, LLL_BACKEND_CHOICES)


identification_config: IdentificationConfig = IdentificationConfig()
