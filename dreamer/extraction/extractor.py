"""
Shard extraction: computes a CMF's hyperplanes, finds its shards (by the v2 extractors, the legacy lattice scan,
the shard cache or the user's selected start points), checks user seeds, and builds the :class:`Shard` objects.
"""
from dreamer.configs import (
    sys_config,
    extraction_config
)
from dreamer.extraction.hyperplanes import Hyperplane
from dreamer.extraction.shard import Shard
from dreamer.utils.schemes.extraction_scheme import ExtractionScheme, ExtractionModScheme
from dreamer.utils.logger import Logger
from dreamer.utils.constants.constant import Constant
from dreamer.utils.schemes.searchable import Searchable
from dreamer.utils.storage.atlas_writer import (
    read_shard_records,
    update_cmf_hyperplanes,
    write_shard_records,
)
from dreamer.utils.ui.tqdm_config import SmartTQDM
from dreamer.configs import config
from dreamer.utils.rand import derive_seed
from dreamer.utils.types import CMFData
from .utils import initial_points as init_points
from .v2 import ExtractionManager, LrslibExtractor, RayShootingExtractor
from .v2 import symmetry_for_cmf
from .meijer_g_determinant import meijer_g_determinant

import os.path
import sympy as sp
import numpy as np
import math
from collections import defaultdict
from functools import partial
from ramanujantools.cmf import pFq as rt_pFq
from ramanujantools.cmf import MeijerG as rt_MeijerG
from ramanujantools import Position
from typing import Dict, List, Optional, Set, Tuple, Union


# TODO: remove this copy
# def extract_cmf_hyperplanes(cmf_data: CMFData) -> List[Hyperplane]:
#     """Compute and return the canonically-ordered hyperplanes of *cmf_data*.

#     Exposed at module level so callers (e.g. shard reconstruction from a
#     cached ``ShardDTO``) don't need a full ``ShardExtractor`` instance.

#     The ordering is deterministic (sorted by ``str(hp.expr)``) and matches
#     what ``ShardExtractor._extract_cmf_hps`` produces, so
#     ``shard_encoding[i]`` unambiguously labels ``hyperplanes[i]``.
#     """
#     cmf = cmf_data.cmf
#     shift = cmf_data.shift
#     symbols = list(cmf.matrices.keys())
#     hps: Set[Hyperplane] = set()

#     for s in symbols:
#         if isinstance(cmf, rt_pFq):
#             det = rt_pFq.determinant(cmf.p, cmf.q, cmf.z, s)
#         else:
#             det = cmf.matrices[s].det()
#         zeros = sp.solve(det)
#         zeros = [Hyperplane(lhs - rhs, symbols) for sol in zeros for lhs, rhs in sol.items()]
#         hps.update(zeros)

#         poles: Set[Hyperplane] = set()
#         for v in cmf.matrices[s].iter_values():
#             if (den := v.as_numer_denom()[1]) == 1:
#                 continue
#             solutions = {
#                 (sym, sol)
#                 for sym in den.free_symbols
#                 for sol in sp.solve(sp.simplify(den), sym)
#             }
#             for lhs, rhs in solutions:
#                 poles.add(Hyperplane(lhs - rhs, symbols))
#         hps.update(poles)

#     filtered = [hp for hp in hps if hp.apply_shift(shift).is_in_integer_shift()]
#     filtered.sort(key=lambda hp: str(hp.expr))
#     return filtered


def has_no_real_zeros(f: sp.Expr, symbols: List[sp.Symbol]) -> bool:
    """True when the polynomial *f* provably has no zero in R^n, so it is neither a shard wall nor a pole.

    Decided exactly (rational arithmetic) for quadratics: f = x^T A x + b^T x + c has no real zero iff, for f or -f,
    A is positive semidefinite, A x = -b/2 is solvable (otherwise f is unbounded along a null direction of A) and the
    minimum f(x*) is > 0. Every other case (constants, linear factors, real zeros, degree > 2) returns False, so the
    caller keeps its previous behaviour: the test is only ever used to skip a factor, never to add one.

    Example: Eskandari's Catalan CMF E(k, m) has 20k^2 + 72k + 65 (discriminant -16) in its determinant.

    :param f: A polynomial expression.
    :param symbols: The CMF symbols (only those present in *f* are used).
    :return: ``True`` only when *f* is a quadratic with no real zero.
    """
    f = sp.expand(f)
    xs = [x for x in symbols if f.has(x)]
    if not xs:
        return False
    poly = sp.Poly(f, *xs)
    if poly.total_degree() != 2:
        return False
    hess = sp.hessian(f, xs)                       # = 2A
    grad0 = sp.Matrix([sp.diff(f, x).subs({y: 0 for y in xs}) for x in xs])   # = b
    for sign in (1, -1):
        h = sign * hess
        if not h.is_positive_semidefinite:
            continue
        try:
            sol, params = h.gauss_jordan_solve(-sign * grad0)      # stationary point: 2A x = -b
        except ValueError:                                         # inconsistent: unbounded, so f has a zero
            return False
        point = {x: v for x, v in zip(xs, sol.subs({t: 0 for t in params}))}
        return bool(sign * f.subs(point) > 0)
    return False


def _real_zero_factors(expr: sp.Expr, symbols: List[sp.Symbol]) -> List[sp.Expr]:
    """The factors of *expr* (irreducible over Q) that can vanish at a real point.

    Factors that provably never vanish on R^n (``has_no_real_zeros``) are dropped: over C they split into linear
    factors with non-real coefficients, which are not hyperplanes of the real lattice (R51). The remaining factors are
    returned unchanged, so their walls are extracted exactly as before.

    :param expr: A rational expression (a determinant or a denominator); only its numerator is factored.
    :param symbols: The CMF symbols.
    :return: The kept factors.
    """
    numer = sp.fraction(sp.cancel(sp.together(expr)))[0]
    if not numer.free_symbols:
        return []
    factors = [f for f, _ in sp.factor_list(numer)[1] if f.free_symbols]
    kept = [f for f in factors if not has_no_real_zeros(f, symbols)]
    if len(kept) < len(factors):
        Logger(
            f'Extraction: skipped {len(factors) - len(kept)} factor(s) with no real zeros (no wall, no pole): '
            f'{[str(f) for f in factors if f not in kept]}', Logger.Levels.debug
        ).log()
    return kept


def extract_cmf_hyperplanes(cmf_data: CMFData) -> List[Hyperplane]:
    """Compute and return the canonically-ordered hyperplanes of *cmf_data*.

    This is the same computation as ``ShardExtractor._extract_cmf_hps`` but
    exposed as a module-level function so callers (e.g. shard reconstruction
    from a cached ShardDTO) don't need to construct a full ``ShardExtractor``.

    The hyperplanes are the real zero sets of every axis matrix's determinant
    (closed forms for pFq and MeijerG) and of every entry's denominator (poles),
    kept only when they contain points of the shifted integer lattice.
    The result is sorted by ``str(hp.expr)`` for determinism: the same CMF
    always produces the same hyperplane ordering, so ``shard_encoding[i]``
    unambiguously labels ``hyperplanes[i]`` across runs.

    :param cmf_data: The CMF data (CMF and shift).
    :return: The canonically ordered hyperplanes, in absolute (unshifted) coordinates.
    """
    cmf = cmf_data.cmf
    shift = cmf_data.shift
    symbols = list(cmf.matrices.keys())
    hps: Set[Hyperplane] = set()

    for s in symbols:
        if isinstance(cmf, rt_pFq):
            det = rt_pFq.determinant(cmf.p, cmf.q, cmf.z, s)
        elif isinstance(cmf, rt_MeijerG):
            # Closed form (a symbolic det() does not finish for MG55+); to move into RT.
            det = meijer_g_determinant(cmf.m, cmf.n, cmf.p, cmf.q, cmf.z, s)
        else:
            det = cmf.matrices[s].det()
        for factor in _real_zero_factors(det, symbols):
            zeros = sp.solve(factor, dict=True)
            hps.update(Hyperplane(lhs - rhs, symbols) for sol in zeros for lhs, rhs in sol.items())

        poles: Set[Hyperplane] = set()
        for v in cmf.matrices[s].iter_values():
            if (den := v.as_numer_denom()[1]) == 1:
                continue
            for factor in _real_zero_factors(sp.simplify(den), symbols):
                solutions = {
                    (sym, sol)
                    for sym in factor.free_symbols
                    for sol in sp.solve(factor, sym)
                }
                for lhs, rhs in solutions:
                    poles.add(Hyperplane(lhs - rhs, symbols))
        hps.update(poles)

    filtered = [hp for hp in hps if hp.apply_shift(shift).is_in_integer_shift()]
    filtered.sort(key=lambda hp: str(hp.expr))
    return filtered


class ShardExtractorMod(ExtractionModScheme):
    """
    Module for shard extraction
    """

    def __init__(self, cmf_data: Dict[Constant, List[CMFData]]):
        """
        Creates a shard extraction module
        :param cmf_data: A mapping from constants to a list of CMFs
        """
        super().__init__(
            cmf_data,
            name=self.__class__.__name__,
            desc='Shard extractor module',
            version='0.0.1'
        )

    def execute(self) -> Dict[Constant, List[Searchable]]:
        """
        Extract shards from CMFs.

        CMFs shared by multiple constants (same ``CMFData`` object appearing
        under several constant keys) are extracted *once* with all of their
        constants bundled into a single multi-constant ``Shard``.  The same
        ``Shard`` object is then placed under every one of its constants in
        the returned dict so that downstream stages can still iterate by
        constant when needed.
        :return: A mapping from constants to a list of shards
        """
        # ----------------------------------------------------------------
        # Group by CMFData identity: build a mapping
        #   cmf_data_id → (CMFData, [constants_that_share_it])
        # ----------------------------------------------------------------
        cmf_id_to_entry: Dict[int, tuple] = {}  # id(CMFData) → (CMFData, list[Constant])
        for const, cmf_data_list in self.cmf_data.items():
            for cmd_data in cmf_data_list:
                key = id(cmd_data)
                if key not in cmf_id_to_entry:
                    cmf_id_to_entry[key] = (cmd_data, [])
                cmf_id_to_entry[key][1].append(const)

        all_shards: Dict[Constant, List[Searchable]] = defaultdict(list)

        call_number = 0
        for cmd_data, consts in SmartTQDM(
                cmf_id_to_entry.values(),
                desc='Extracting shards',
                **sys_config.TQDM_CONFIG,
        ):
            call_number += 1
            extractor = ShardExtractor(consts, cmd_data)
            shards = extractor.extract(call_number=call_number)

            # Distribute the shared Shard objects to every constituent constant.
            for const in consts:
                all_shards[const] += shards

            # DB-ready ShardDTO records (flat file per CMF at root).  ``found_constants``
            # is written empty: a constant is recorded as found in a shard only after
            # the analysis stage identifies a converging trajectory there
            # (update_shard_found_constants).
            if sys_config.EXPORT_CMFS:
                write_shard_records(
                    sys_config.EXPORT_CMFS,
                    cmd_data.cmf_name,
                    shards,
                    found_constants=[],
                )
                update_cmf_hyperplanes(
                    sys_config.EXPORT_CMFS,
                    cmd_data.cmf_name,
                    extractor.hyperplanes,
                )

        return all_shards


class ShardExtractor(ExtractionScheme):
    """
    Shard extractor is a representation of a shard finding method.
    """

    def __init__(self, constants: Union[Constant, List[Constant]], cmf_data: CMFData):
        """
        Extracts the shards of a CMF
        :param constants: Constant or list of constants searched in this CMF
        :param cmf_data: CMF to extract shards from, more data for extraction and later usage
        """
        consts_list = constants if isinstance(constants, list) else [constants]
        # ExtractionScheme base stores a single const; pass the first one for compatibility.
        super().__init__(consts_list[0], cmf_data)
        self._constants: List[Constant] = consts_list
        # Populated by extract(); read by ShardExtractorMod.execute() so it
        # can backfill the CmfDTO row with the hyperplanes used to derive
        # the shards.
        self.hyperplanes: List[Hyperplane] = []   # extract() stores the ordered list here
        # self.pool = create_pool() if extraction_config.PARALLELIZE else None

    @property
    def symbols(self) -> List[sp.Symbol]:
        """
        :return: The CMF's symbols
        """
        return list(self.cmf_data.cmf.matrices.keys())

    def _extract_cmf_hps(self) -> List[Hyperplane]:
        """Delegate to the module-level ``extract_cmf_hyperplanes`` function."""
        return extract_cmf_hyperplanes(self.cmf_data)

    def extract(self, call_number=None) -> List[Shard]:
        """
        Extracts the shards from the CMF.

        The discovery method is chosen by
        ``extraction_config.STRATEGY``:

        * ``"auto" | "exact" | "heuristic"`` -- delegate to the v2
          :class:`~dreamer.extraction.v2.ExtractionManager` (cell
          enumeration + MILP witnesses, with a ray-shooting fallback).
          ``"auto"`` is the default and enables the wall-clock timeout
          protection.
        * ``"legacy"`` -- the original brute-force lattice scan in
          :mod:`dreamer.extraction.utils.initial_points` (kept for parity
          and benchmarking).

        With ``extraction.LOAD_SHARD_CACHE`` a usable shard cache replaces the
        discovery.  ``cmf_data.selected_points`` add shards (one per start
        point, encoded at the start or past the crossings of its trajectory),
        or are the only shards when ``cmf_data.only_selected``.  Shards whose
        cone admits no direction allowed by the trajectory constraints are
        dropped.
        :param call_number: Index of this CMF in the stage, for the log line.
        :raises ValueError: If ``only_selected`` has no start points, the
            trajectory list length does not match, the strategy is unknown, or
            a selected seed cannot be assigned to a shard.
        :raises SelectedSeedError: If a selected seed is frozen in an
            ``only_selected`` run (``extraction.CHECK_USER_START``).
        :return: The list of shards matching the CMF
        """
        # compute hyperplanes and prepare sample point
        hps = self._extract_cmf_hps()
        self.hyperplanes = hps

        if not hps:
            return [Shard.from_cmf_data(self.cmf_data, self._constants, [], [])]

        symbols = list(hps)[0].symbols
        shard_encodings: Dict[Tuple[int, ...], Position] = dict()
        # A user-supplied trajectory is kept (in-memory) on the shard so the analysis
        # and search stages can use it as their seed.  Paired 1:1 with the encoding
        # (last write wins, matching ``shard_encodings``); empty unless trajectories given.
        shard_trajectories: Dict[Tuple[int, ...], Optional[Position]] = dict()
        selected = [] if self.cmf_data.selected_points is None else self.cmf_data.selected_points

        if self.cmf_data.only_selected:
            if self.cmf_data.selected_points is None:
                raise ValueError('No start points were provided for extraction.')
        else:
            cached = None
            if config.extraction.LOAD_SHARD_CACHE:
                cached = self._load_cached_encodings(hps, symbols)
            if cached is not None:
                shard_encodings.update(cached)
                Logger(
                    f'Loaded {len(cached)} cached shards from shards.jsonl; '
                    'skipping extraction',
                    level=Logger.Levels.info,
                ).log()
            else:
                strategy = config.extraction.STRATEGY
                if strategy == 'legacy':
                    shard_encodings.update(self._discover_via_legacy(hps, symbols))
                elif strategy in ('auto', 'exact', 'heuristic'):
                    shard_encodings.update(
                        self._discover_via_v2(hps, symbols, strategy)
                    )
                else:
                    raise ValueError(
                        f"Unknown extraction strategy {strategy!r}; expected "
                        "'auto', 'exact', 'heuristic' or 'legacy'"
                    )

        if self.cmf_data.selected_points:
            # Trajectories pair 1:1 with the selected start points.  A None entry (or no
            # trajectories at all) means "use the start point as-is".  A provided trajectory
            # disambiguates a border start point by deriving the encoding one step along it.
            trajectories = self.cmf_data.selected_trajectories
            if trajectories is None:
                trajectories = [None] * len(selected)
            elif len(trajectories) != len(selected):
                raise ValueError(
                    f'selected_trajectories length ({len(trajectories)}) must match '
                    f'selected_start_points length ({len(selected)})'
                )
            shard_rays = getattr(self.cmf_data, 'selected_shard_rays', None) or [None] * len(selected)

            shift_vals = list(self.cmf_data.shift.values())

            # validate shards using the sampled points
            for p, traj, shard_ray in SmartTQDM(
                    list(zip(selected, trajectories, shard_rays)),
                    desc='Computing shard encodings', **sys_config.TQDM_CONFIG):
                # Absolute (unshifted) coordinates of the user's start point.
                abs_point = tuple(coord + shift for coord, shift in zip(p, shift_vals))
                point_dict = {sym: coord for sym, coord in zip(symbols, abs_point)}

                if traj is None:
                    # No trajectory: encode at the start point itself; a point lying on a
                    # shard border is ambiguous, so skip it (legacy behaviour).
                    enc, on_boundary = Shard.encoding_at(hps, point_dict)
                    if on_boundary:
                        continue
                else:
                    # Step along the trajectory (direction is shift-invariant) past the last hyperplane it
                    # crosses (usually one step; more when the ray crosses a wall at a later step, R61 —
                    # e.g. Marcovecchio's converted log 2 ray meets y1 = 0 at step 1).  A line crosses each
                    # hyperplane at most once, so from there on the ray stays in one shard.  The user's start
                    # is kept as the shard's start either way.
                    k = self._steps_past_crossings(hps, point_dict, traj, symbols)
                    stepped_dict = {
                        sym: coord + k * step
                        for sym, coord, step in zip(symbols, abs_point, traj)
                    }
                    enc, on_boundary = Shard.encoding_at(hps, stepped_dict)
                    contained = self._hyperplanes_containing(hps, point_dict, traj, on_boundary)
                    if on_boundary and len(contained) == len(on_boundary):
                        # Start AND trajectory inside these hyperplane(s): stepping never leaves them, so the
                        # shard is undetermined.  The seed is never dropped: the user's shard ray picks the side
                        # of each of them (R62); without one RD stops here, before any search, and asks for it.
                        enc = self._shard_ray_encoding(hps, enc, contained, p, traj, shard_ray, symbols)
                        self._check_shard_side(point_dict, Position(
                            {sym: sp.sympify(step) for sym, step in zip(symbols, shard_ray)}),
                            traj=traj, enc=enc, hps=hps, symbols=symbols)
                    elif on_boundary:
                        raise ValueError(
                            f'start point {p} + trajectory {traj} lies on hyperplane(s) '
                            f'{on_boundary} after stepping past its crossings — choose a different trajectory or '
                            'start point.'
                        )

                # Keep the user's start point verbatim as the shard's interior/start point.
                shard_encodings[tuple(enc)] = Position(point_dict)
                # Retain the trajectory (a shift-invariant direction) so the analysis
                # and search stages can use it as their seed.
                if traj is not None:
                    shard_trajectories[tuple(enc)] = Position(
                        {sym: sp.sympify(step) for sym, step in zip(symbols, traj)}
                    )
                    self._check_user_start(point_dict, shard_trajectories[tuple(enc)])

        Logger(
            f'In CMF no. {call_number}: found {len(hps)} hyperplanes and {len(shard_encodings)} shards ',
            level=Logger.Levels.info
        ).log()

        # Create shard objects.  The shift is identical for every shard,
        # so shift the hyperplanes ONCE here and reuse the result — this
        # avoids re-running the (sympy) per-hyperplane apply_shift inside
        # every Shard.__init__, which otherwise dominates this loop.
        shifted_hps = [hp.apply_shift(self.cmf_data.shift) for hp in hps]

        # Optional direction-constraint shard filter: when the extraction config pins the
        # trajectory ratio (e.g. {'x0': 12, 'y1': 28}), keep only shards whose recession
        # cone actually admits such a direction, so downstream stages never search a shard
        # that cannot contain a constrained trajectory.
        from dreamer.extraction.samplers.constraints import (
            constrained_cone_feasible,
            get_trajectory_constraints,
        )
        constraints = get_trajectory_constraints()

        shards = []
        dropped = 0
        for enc in SmartTQDM(shard_encodings.keys(), desc='Creating shard objects', **sys_config.TQDM_CONFIG):
            shard = Shard.from_cmf_data(
                self.cmf_data, self._constants, shifted_hps, enc, shard_encodings[enc],
                hyperplanes_already_shifted=True,
                selected_trajectory=shard_trajectories.get(enc),
            )
            if constraints and not shard.is_whole_space and not constrained_cone_feasible(
                shard.A, shard.symbols, constraints
            ):
                dropped += 1
                continue
            shards.append(shard)

        if constraints:
            Logger(
                f'Trajectory constraints {constraints}: kept {len(shards)} shard(s), '
                f'dropped {dropped} that admit no such direction.',
                level=Logger.Levels.info,
            ).log()
        return shards

    @staticmethod
    def _steps_past_crossings(hps, point_dict, traj, symbols) -> int:
        """Smallest step ``k ≥ 1`` beyond every hyperplane the ray ``start + n·traj`` meets at some ``n > 0``.

        Each hyperplane value is linear along the ray, ``f(n) = f(0) + n·(f(1) − f(0))``; a hyperplane that is not
        parallel to the ray is met once, at ``n* = −f(0) / (f(1) − f(0))``.  Returns ``max(1, ⌊max n*⌋ + 1)`` over
        the ``n* > 0`` — the first lattice step strictly past all of them.  Hyperplanes met at the start (``n* = 0``)
        or containing the whole ray are left to the caller's boundary logic.

        :param hps: The CMF hyperplanes (absolute coordinates).
        :param point_dict: ``{symbol: coordinate}`` of the absolute start.
        :param traj: Trajectory steps, in ``symbols`` order.
        :param symbols: The CMF symbols.
        :return: The step ``k``.
        """
        start = {sym: point_dict[sym] for sym in symbols}
        one = {sym: point_dict[sym] + step for sym, step in zip(symbols, traj)}
        last = sp.Integer(0)
        for hp in hps:
            f0 = sp.sympify(hp.expr.subs({s: start[s] for s in hp.symbols}))
            f1 = sp.sympify(hp.expr.subs({s: one[s] for s in hp.symbols}))
            slope = f1 - f0
            if slope != 0:
                cross = -f0 / slope
                if cross > last:
                    last = cross
        return max(1, int(sp.floor(last)) + 1)

    @staticmethod
    def _hyperplanes_containing(hps, point_dict, traj, on_boundary) -> List[sp.Expr]:
        """Hyperplanes (among *on_boundary*) that contain the whole trajectory.

        A hyperplane contains the trajectory iff the start lies on it and the direction
        is parallel to it (its linear part vanishes on the direction).  Such a trajectory
        never leaves the hyperplane, so stepping cannot assign it to a shard.

        :param hps: The CMF hyperplanes (absolute coordinates).
        :param point_dict: ``{symbol: coordinate}`` of the absolute start.
        :param traj: Trajectory steps, in the hyperplanes' symbol order.
        :param on_boundary: Expressions of the hyperplanes the stepped point lies on.
        :return: The expressions of the hyperplanes containing the whole trajectory.
        """
        if not on_boundary:
            return []
        boundary = set(on_boundary)
        out = []
        for hp in hps:
            if hp.expr not in boundary:
                continue
            at_start = sp.sympify(hp.expr.subs({s: point_dict[s] for s in hp.symbols}))
            zero = {s: 0 for s in hp.symbols}
            linear = hp.expr - hp.expr.subs(zero)
            along = sp.sympify(linear.subs({s: step for s, step in zip(hp.symbols, traj)}))
            if at_start == 0 and along == 0:
                out.append(hp.expr)
        return out

    def _shard_ray_encoding(self, hps, stepped_enc, contained, start, traj, shard_ray, symbols) -> Tuple[int, ...]:
        """Encoding of the shard a seed refers to when its start AND trajectory lie inside hyperplanes (R62).

        Stepping along the trajectory fixes the side of every other hyperplane; on the *contained* ones it never
        leaves them, so the user's shard ray (a direction from the start into the intended shard,
        ``selected_shard_rays``) gives the side: the sign of each contained hyperplane's linear part along the ray.

        :param hps: The CMF hyperplanes (absolute coordinates).
        :param stepped_enc: Encoding past the trajectory's crossings (0 on *contained*).
        :param contained: Hyperplane expressions containing the whole trajectory.
        :param start: The user's start point (relative to the shift), for messages.
        :param traj: The trajectory, for messages.
        :param shard_ray: The user's shard ray for this seed, or ``None``.
        :param symbols: The CMF symbols (order of ``shard_ray``).
        :raises ValueError: No shard ray given (RD asks for one); the shard ray also lies inside a contained
            hyperplane; or the shard it picks holds no lattice point.
        :return: The shard's encoding.
        """
        from .v2.base import BaseExtractor as _V2Base
        from .v2.milp import find_integer_point

        planes = ', '.join(str(e) for e in contained)
        if shard_ray is None:
            raise ValueError(
                f'start point {start} + trajectory {traj} lies inside hyperplane(s) [{planes}]: stepping along the '
                f'trajectory never leaves them, so its shard cannot be determined. Give a second ray that points '
                f'from the start into the intended shard: selected_shard_rays=[...] (one entry per selected start '
                f'point, None where not needed). The seed itself is kept and walked in that shard.'
            )
        ray = {sym: sp.sympify(v) for sym, v in zip(symbols, shard_ray)}
        enc = list(stepped_enc)
        inside = []
        for i, hp in enumerate(hps):
            if hp.expr not in contained:
                continue
            linear = hp.expr - hp.expr.subs({s: 0 for s in hp.expr.free_symbols})
            along = sp.sympify(linear.subs(ray))
            if along == 0:
                inside.append(str(hp.expr))
            else:
                enc[i] = 1 if along > 0 else -1
        if inside:
            raise ValueError(
                f'start point {start} + trajectory {traj}: the shard ray {tuple(shard_ray)} in selected_shard_rays '
                f'also lies inside hyperplane(s) [{", ".join(inside)}], so it does not pick a shard either; give a '
                f'ray that leaves every one of [{planes}].'
            )
        shifted = [hp.apply_shift(self.cmf_data.shift) for hp in hps]
        A, c = _V2Base.hyperplanes_to_matrix(shifted)
        if find_integer_point(A, c, enc) is None:
            raise ValueError(
                f'start point {start} + trajectory {traj}: the shard picked by the shard ray {tuple(shard_ray)} '
                f'(sides {[s for s in enc]}) holds no lattice point; give a ray into another side of [{planes}].'
            )
        Logger(
            f'Start point {start} + trajectory {traj} lies inside hyperplane(s) [{planes}]; the shard ray '
            f'{tuple(shard_ray)} picks shard {tuple(enc)} (R62).',
            level=Logger.Levels.info,
        ).log()
        return tuple(enc)

    #: Longest a start check may take (the matrix build of a long direction can run for minutes, R58).
    WALK_PROBE_SECONDS = 120

    def _start_check(self, start: Position, traj: Position):
        """Exact first-step check of the ray ``start + n·traj`` (R59, R64), see :mod:`dreamer.utils.walk_start`.

        Builds the trajectory matrix once and returns the exact rank of what the walk can read from the start
        (``start_rank``: the walk's first factors through its bad steps, as limits along the ray).  No walk of a fixed
        number of steps is involved (R64).  ``None`` when the check could not run (matrix build or rank over
        :attr:`WALK_PROBE_SECONDS`, unsubstituted parameters, ...): callers then report nothing.

        :param start: The absolute start point.
        :param traj: The direction walked.
        :return: A :class:`~dreamer.utils.walk_start.StartCheck`, or ``None``.
        """
        from dreamer.utils.storage.trajectory_attributes import TrajectoryAttributesHandler
        from dreamer.utils.time_limit import time_limit
        from dreamer.utils.walk_start import StartCheck, start_rank
        from dreamer.utils.walk_type import resolve_walk_type
        walk_type = resolve_walk_type(self.cmf_data.use_inv_t)
        try:
            with time_limit(self.WALK_PROBE_SECONDS):
                handler = TrajectoryAttributesHandler.from_cmf(self.cmf_data.cmf, traj, start, walk_type=walk_type)
                return StartCheck(rank=start_rank(handler._traj, walk_type))
        except BaseException as e:  # noqa: BLE001 — a check that cannot run (time limit, ...) must not break extraction
            if isinstance(e, (KeyboardInterrupt, SystemExit)):
                raise
            return None

    def _check_user_start(self, point_dict, traj: Position) -> None:
        """Warn when the user's own start + seed ray is frozen; the user's start is never moved (R59).

        ``user_start_frozen``: the walk keeps rank ≤ 1 through its first steps — every depth gives the same rational
        point.  When the check cannot run, only an ``only_selected`` run gets a ``start_check_unfinished`` warning.
        Does nothing unless ``extraction.CHECK_USER_START``.

        :param point_dict: ``{symbol: coordinate}`` of the absolute start.
        :param traj: The user's trajectory.
        :raises SelectedSeedError: When the start is frozen and the CMF is ``only_selected`` (R65).
        """
        if not config.extraction.CHECK_USER_START:
            return
        start = Position(point_dict)
        got = self._start_check(start, traj)
        if got is None:
            self._report_unfinished_check(start, traj)
            return
        if got.usable:
            return
        msg = (f'The given start {dict(start)} with trajectory {dict(traj)} is frozen: the walk keeps rank {got.rank} '
               f'through its first steps, so every depth gives the same rational point. The start is not moved (a '
               f'given start is kept as is); choose another start or trajectory, or a step along it.')
        Logger.event('user_start_frozen', msg, Logger.Levels.warning, start=str(start), direction=str(traj),
                     rank=got.rank)
        self._stop_if_only_selected(msg)

    def _stop_if_only_selected(self, msg: str) -> None:
        """Stop the run when only the given seeds are searched and one of them cannot be walked (R65).

        :param msg: What is wrong with the seed (the warning event's text).
        :raises SelectedSeedError: When the CMF is ``only_selected``.
        """
        from dreamer.utils.walk_start import ONLY_SELECTED_HINT, SelectedSeedError
        if self.cmf_data.only_selected:
            raise SelectedSeedError(f'{msg}\n{ONLY_SELECTED_HINT}')

    def _report_unfinished_check(self, start: Position, ray: Position) -> None:
        """Warn, in an ``only_selected`` run, that a seed's start check could not finish; the run goes on (R65).

        Without ``only_selected`` nothing is reported (the other shards are searched anyway).

        :param start: The absolute start point.
        :param ray: The direction whose check did not finish.
        """
        if not self.cmf_data.only_selected:
            return
        Logger.event(
            'start_check_unfinished',
            f'The start check of the given start {dict(start)} with ray {dict(ray)} could not finish (time limit of '
            f'{self.WALK_PROBE_SECONDS} s, the matrix could not be built, or its exact limit at a pole cannot be '
            f'decided), so RD cannot tell whether this seed is '
            f'frozen. The run goes on with it; check the seed if its results look constant.',
            Logger.Levels.warning, start=str(start), direction=str(ray))

    #: Largest ``c`` tried for the side direction ``c·seed + shard ray`` (:meth:`_side_direction`).
    SIDE_DIRECTION_MAX_SCALE = 64

    def _side_direction(self, point_dict, traj, shard_ray, enc, hps, symbols) -> Optional[Position]:
        """A direction the seed takes into the side the shard ray picks: ``c·seed + shard ray`` for the smallest
        ``c = 1, 2, 4, …`` whose ray, past its crossings, lies in the shard ``enc`` (R76).

        The seed lies inside the contained hyperplanes, so adding the shard ray gives their side; a large enough ``c``
        keeps the seed's side of every other hyperplane.

        :param point_dict: ``{symbol: coordinate}`` of the absolute start.
        :param traj: The seed trajectory (one step per symbol).
        :param shard_ray: The user's shard ray (one step per symbol).
        :param enc: The shard encoding the shard ray picked.
        :param hps: The CMF hyperplanes.
        :param symbols: The CMF symbols.
        :return: The direction as a :class:`Position`, or ``None`` when no ``c ≤`` :attr:`SIDE_DIRECTION_MAX_SCALE`
            works.
        """
        c = 1
        while c <= self.SIDE_DIRECTION_MAX_SCALE:
            d = [c * sp.sympify(t) + sp.sympify(r) for t, r in zip(traj, shard_ray)]
            k = self._steps_past_crossings(hps, point_dict, d, symbols)
            got, on_boundary = Shard.encoding_at(
                hps, {sym: point_dict[sym] + k * step for sym, step in zip(symbols, d)})
            if not on_boundary and tuple(got) == tuple(enc):
                return Position({sym: step for sym, step in zip(symbols, d)})
            c *= 2
        return None

    def _check_shard_side(self, point_dict, shard_ray: Position, traj=None, enc=None, hps=None,
                          symbols=None) -> None:
        """Warn when the shard a user's shard ray picks is frozen from the given start (R62 + R59, R76).

        The side is judged by the direction the seed takes into it, ``c·seed + shard ray``
        (:meth:`_side_direction`): one frozen ray does not make a shard frozen (the MG55 joint example: −a0 alone has
        rank 1, seed − a0 has rank 4).  Exact rank from the given start (:meth:`_start_check`, R64).  Rank ≤ 1: a
        ``shard_side_frozen`` warning event, and an ``only_selected`` run stops (R65).  Without a seed direction into
        the side (no ``traj``/``enc``/``hps``, or none found) the shard ray alone is checked and only warns, never
        stops.  The start is not moved.  Does nothing unless ``extraction.CHECK_USER_START``.

        :param point_dict: ``{symbol: coordinate}`` of the absolute start.
        :param shard_ray: The user's shard ray.
        :param traj: The seed trajectory, or ``None``.
        :param enc: The shard encoding the shard ray picked, or ``None``.
        :param hps: The CMF hyperplanes, or ``None``.
        :param symbols: The CMF symbols (order of ``traj``), or ``None``.
        :raises SelectedSeedError: When the seed's direction into the side is frozen and the CMF is
            ``only_selected`` (R65).
        """
        if not config.extraction.CHECK_USER_START:
            return
        start = Position(point_dict)
        direction = None
        if traj is not None and enc is not None and hps is not None and symbols is not None:
            ray_steps = [shard_ray[sym] for sym in symbols]
            direction = self._side_direction(point_dict, traj, ray_steps, enc, hps, symbols)
        checked = direction if direction is not None else shard_ray
        got = self._start_check(start, checked)
        if got is None:
            self._report_unfinished_check(start, checked)
            return
        if got.usable:
            return
        if direction is not None:
            msg = (f'The shard picked by the shard ray {dict(shard_ray)} is frozen from the given start {dict(start)}: '
                   f'the seed\'s walk into it (direction {dict(direction)}) keeps rank {got.rank}. The start is not '
                   f'moved; walks of this shard from it will be frozen — choose another start, or another side.')
        else:
            msg = (f'The walk along the shard ray {dict(shard_ray)} from the given start {dict(start)} keeps rank '
                   f'{got.rank}; other directions into this shard may still walk. The start is not moved.')
        Logger.event('shard_side_frozen', msg, Logger.Levels.warning, start=str(start), shard_ray=str(shard_ray),
                     direction=str(checked), rank=got.rank)
        if direction is not None:
            self._stop_if_only_selected(msg)

    def _load_cached_encodings(
        self, hps: List[Hyperplane], symbols: List[sp.Symbol]
    ) -> Optional[Dict[Tuple[int, ...], Position]]:
        """
        Load previously-computed shards from the ``<cmf>__shards.jsonl``
        cache so extraction can be skipped.

        Returns a mapping ``{sign-encoding: interior-point}`` rebuilt
        from the cached :class:`ShardDTO` records, or :data:`None` when
        there is no usable cache (no ``EXPORT_CMFS`` configured, missing
        / empty file, or a stale cache whose encodings no longer match
        the current hyperplane count).

        Hyperplanes are recomputed by the caller and passed in:
        ``_extract_cmf_hps`` returns them in a canonical, deterministic
        order, so ``encoding[i]`` still labels ``hps[i]`` exactly as it
        did when the cache was written.

        :param hps: The CMF hyperplanes, canonically ordered.
        :param symbols: The CMF symbols (order of the stored interior points).
        :return: ``{encoding: interior point (or None)}``, or ``None`` without a usable cache.
        """
        if not sys_config.EXPORT_CMFS:
            return None

        dtos = read_shard_records(
            sys_config.EXPORT_CMFS, self.cmf_data.cmf_name
        )
        if not dtos:
            return None

        n = len(hps)
        out: Dict[Tuple[int, ...], Position] = {}
        for dto in dtos:
            enc = tuple(int(v) for v in dto.shard_encoding)
            if len(enc) != n:
                # Cache was written for a different hyperplane set — the
                # CMF or its hyperplanes changed.  Treat as stale and
                # force a fresh extraction rather than mis-aligning signs.
                Logger(
                    f'Ignoring stale shard cache (encoding length {len(enc)} '
                    f'!= {n} hyperplanes) for "{self.cmf_data.cmf_name}"',
                    level=Logger.Levels.warning,
                ).log()
                return None
            point = None
            if dto.interior_point is not None:
                # ``sympify`` (not ``int``) so a stored rational coordinate like
                # "7/2" (from a rational shift) is restored to its exact value;
                # plain ints round-trip unchanged.
                point = Position(
                    {sym: sp.sympify(v) for sym, v in zip(symbols, dto.interior_point)}
                )
            out[enc] = point
        return out

    def _discover_via_legacy(
        self, hps: List[Hyperplane], symbols: List[sp.Symbol]
    ) -> Dict[Tuple[int, ...], Position]:
        """
        Original brute-force lattice scan in
        :mod:`dreamer.extraction.utils.initial_points`.

        Enumerates the centred hypercube of half-width
        ``extraction.INIT_POINT_MAX_COORD`` in the shifted lattice and keeps
        the point nearest the origin per shard (pFq symmetric duplicates
        removed when ``extraction.IGNORE_DUPLICATE_SEARCHABLES``).

        :param hps: The CMF hyperplanes, canonically ordered.
        :param symbols: The CMF symbols.
        :return: ``{encoding: absolute interior point}``.
        """
        hps_list = list(hps)
        shifted_hps = [hp.apply_shift(self.cmf_data.shift) for hp in hps_list]
        A = np.array([hp.vectors[0] for hp in shifted_hps], dtype=np.int64)
        b = np.array([hp.vectors[1] for hp in shifted_hps], dtype=np.int64)
        S = config.extraction.INIT_POINT_MAX_COORD * 2 + 1
        from dreamer.utils.allocation import available_cores
        cpus = available_cores()
        prefix_dims = max(min(int(round(math.log(cpus, S))), cpus - 1), 1)

        symmetries_func = None
        if issubclass(self.cmf_data.cmf.__class__, rt_pFq) and config.extraction.IGNORE_DUPLICATE_SEARCHABLES:
            symmetries_func = partial(init_points.filter_symmetrical_cones,
                                      p=self.cmf_data.cmf.p,
                                      q=self.cmf_data.cmf.q,
                                      shift=list(self.cmf_data.shift.values()))
        final_results = init_points.compute_mapping(
            self.cmf_data.cmf.dim(), S, A, b, prefix_dims, symmetries_func
        )
        unique_sigs = list(final_results.keys())
        decoded_vectors = init_points.decode_signatures(unique_sigs, len(hps))
        out: Dict[Tuple[int, ...], Position] = {}
        for i, sig in enumerate(unique_sigs):
            sign_vector = decoded_vectors[i]
            if 0 in sign_vector:
                continue
            actual_point = final_results[sig]
            out[tuple(sign_vector)] = Position(
                {sym: int(v) + self.cmf_data.shift[sym] for sym, v in zip(symbols, actual_point)}
            )
        return out

    def _discover_via_v2(
        self,
        hps: List[Hyperplane],
        symbols: List[sp.Symbol],
        strategy: str,
    ) -> Dict[Tuple[int, ...], Position]:
        """
        Route through the v2 :class:`ExtractionManager`.

        The v2 module works on the *shifted* hyperplanes (so that the
        integer point it returns lives in the shifted lattice) and
        labels each shard by a ``+/-1`` sign tuple ordered identically
        to the input list -- matching how :class:`Shard.encoding` is
        interpreted downstream.  Integer witnesses are translated back
        to absolute coordinates by adding the shift.

        :param hps: The CMF hyperplanes, canonically ordered.
        :param symbols: The CMF symbols.
        :param strategy: One of ``"auto" | "exact" | "heuristic"``.
        :raises RuntimeError: If the ``"exact"`` strategy passes its time limit.
        :return: ``{encoding: absolute interior point}``.
        """
        # Build the CMF family's symmetry strategy (canonical teleportation)
        # when symmetry reduction is requested.  The strategy operates in the
        # *shifted* lattice coordinates the v2 module uses (column order =
        # cmf.matrices.keys()), so it carries the per-coordinate shift.
        symmetry = None
        if config.extraction.IGNORE_DUPLICATE_SEARCHABLES:
            symmetry = symmetry_for_cmf(
                self.cmf_data.cmf, list(self.cmf_data.shift.values())
            )

        hps_list = list(hps)
        shifted_hps = [hp.apply_shift(self.cmf_data.shift) for hp in hps_list]

        manager = ExtractionManager(
            strategy=strategy,
            timeout_seconds=config.extraction.EXACT_TIMEOUT_SECONDS,
            exact_unbounded_check=config.extraction.EXACT_UNBOUNDED_CHECK,
            exact_num_workers=config.extraction.EXACT_NUM_WORKERS,
            heuristic_refine=config.extraction.HEURISTIC_REFINE_WITNESSES,
            heuristic_refine_threshold=config.extraction.HEURISTIC_REFINE_L1_THRESHOLD,
            heuristic_refine_workers=config.extraction.HEURISTIC_REFINE_WORKERS,
            heuristic_num_rays=config.extraction.HEURISTIC_NUM_RAYS,
            heuristic_max_seconds=config.extraction.HEURISTIC_TIMEOUT_SECONDS,
            heuristic_missing_mass=config.extraction.HEURISTIC_MISSING_MASS,
            heuristic_face_aligned=config.extraction.HEURISTIC_FACE_ALIGNED,
            heuristic_face_subsets=config.extraction.HEURISTIC_FACE_SUBSETS,
            heuristic_face_offsets=config.extraction.HEURISTIC_FACE_OFFSETS,
            heuristic_workers=config.extraction.HEURISTIC_WORKERS,
            heuristic_parallel_after_seconds=config.extraction.HEURISTIC_PARALLEL_AFTER_SECONDS,
            # Reproducible per-CMF seed from GLOBAL_SEED (None => nondeterministic).
            heuristic_seed=(
                derive_seed("heuristic-extraction", self.cmf_data.cmf_name)
                if config.search.GLOBAL_SEED is not None else None
            ),
            symmetry=symmetry,
        )
        mapping = manager.extract(shifted_hps)

        out: Dict[Tuple[int, ...], Position] = {}
        for sig, point in mapping.items():
            out[tuple(sig)] = Position(
                {sym: int(v) + self.cmf_data.shift[sym] for sym, v in zip(symbols, point)}
            )
        return out
