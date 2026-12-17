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


def extract_cmf_hyperplanes(cmf_data: CMFData) -> List[Hyperplane]:
    """Compute and return the canonically-ordered hyperplanes of *cmf_data*.

    This is the same computation as ``ShardExtractor._extract_cmf_hps`` but
    exposed as a module-level function so callers (e.g. shard reconstruction
    from a cached ShardDTO) don't need to construct a full ``ShardExtractor``.

    The result is sorted by ``str(hp.expr)`` for determinism: the same CMF
    always produces the same hyperplane ordering, so ``shard_encoding[i]``
    unambiguously labels ``hyperplanes[i]`` across runs.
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
        zeros = sp.solve(det)
        zeros = [Hyperplane(lhs - rhs, symbols) for sol in zeros for lhs, rhs in sol.items()]
        hps.update(zeros)

        poles: Set[Hyperplane] = set()
        for v in cmf.matrices[s].iter_values():
            if (den := v.as_numer_denom()[1]) == 1:
                continue
            solutions = {
                (sym, sol)
                for sym in den.free_symbols
                for sol in sp.solve(sp.simplify(den), sym)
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
        self.hyperplanes: Set[Hyperplane] = set()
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
          :class:`~dreamer.extraction.v2.ExtractionManager` (lrs + MILP
          with a ray-shooting fallback).  ``"auto"`` is the default and
          enables the wall-clock timeout protection.
        * ``"legacy"`` -- the original brute-force lattice scan in
          :mod:`dreamer.extraction.utils.initial_points` (kept verbatim
          for parity and benchmarking).

        Either path may be supplemented or fully driven by
        ``cmf_data.selected_points`` exactly as before.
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

            shift_vals = list(self.cmf_data.shift.values())

            # validate shards using the sampled points
            for p, traj in SmartTQDM(
                    list(zip(selected, trajectories)),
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
                    if on_boundary and len(contained) == len(on_boundary) \
                            and config.extraction.ON_HYPERPLANE_TRAJECTORY == 'touching_shards':
                        traj_pos = Position({sym: sp.sympify(step) for sym, step in zip(symbols, traj)})
                        self._check_user_start(point_dict, traj_pos)
                        for touching in self._touching_shard_encodings(hps, enc, contained, p, traj):
                            start_pos, shard_traj = Position(point_dict), traj_pos
                            if config.extraction.TOUCHING_SHARDS_NEW_START:
                                start_pos, shard_traj = self._walkable_touching_seed(
                                    hps, touching, point_dict, traj_pos, contained, symbols)
                            shard_encodings[touching] = start_pos
                            shard_trajectories[touching] = shard_traj
                        continue
                    if on_boundary:
                        hint = (
                            ' The whole trajectory lies inside these hyperplane(s); set '
                            "extraction.ON_HYPERPLANE_TRAJECTORY = 'touching_shards' to search "
                            'the shards it touches.' if contained else ''
                        )
                        raise ValueError(
                            f'start point {p} + trajectory {traj} lies on hyperplane(s) '
                            f'{on_boundary}; one step does not reach a legal interior point '
                            'of a shard — choose a different trajectory or start point.' + hint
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

    def _touching_shard_encodings(self, hps, stepped_enc, contained, start, traj) -> List[Tuple[int, ...]]:
        """Encodings of the shards whose boundary contains a hyperplane-bound trajectory.

        One shard per sign choice on the containing hyperplanes (the other signs are fixed
        by stepping along the trajectory past its crossings); a side whose shard has no lattice point (e.g. a
        slab of width < 1 between two parallel hyperplanes) is dropped.  Every decision is
        logged, since searching several shards for one trajectory is not the default.

        :param stepped_enc: Encoding past the last crossing along the trajectory (0 on *contained*).
        :param contained: Hyperplane expressions containing the whole trajectory.
        :param start: The user's start point (relative to the shift), for the log.
        :param traj: The trajectory, for the log.
        :return: Encodings of the kept touching shards.
        """
        import itertools
        from .v2.base import BaseExtractor as _V2Base
        from .v2.milp import find_integer_point

        max_planes = 4
        if len(contained) > max_planes:
            raise ValueError(
                f'start point {start} + trajectory {traj} lies inside {len(contained)} hyperplanes '
                f'(> {max_planes}); too many touching shards ({2 ** len(contained)}) to search.'
            )
        shifted = [hp.apply_shift(self.cmf_data.shift) for hp in hps]
        A, c = _V2Base.hyperplanes_to_matrix(shifted)
        zero_idx = [i for i, e in enumerate(stepped_enc) if e == 0]
        kept, dropped = [], []
        for signs in itertools.product((1, -1), repeat=len(zero_idx)):
            enc = list(stepped_enc)
            for i, sgn in zip(zero_idx, signs):
                enc[i] = sgn
            side = ', '.join(f"{'>' if sgn > 0 else '<'} 0 on [{hps[i].expr}]" for i, sgn in zip(zero_idx, signs))
            if find_integer_point(A, c, enc) is None:
                dropped.append(side)
            else:
                kept.append((tuple(enc), side))
        Logger(
            f'Start point {start} + trajectory {traj} lies inside hyperplane(s) {contained} '
            f'(ON_HYPERPLANE_TRAJECTORY=touching_shards): it belongs to no single shard, so the '
            f'{len(kept)} touching shard(s) with lattice points are searched, each seeded with this '
            f'trajectory: {[s for _, s in kept]}'
            + (f'; dropped side(s) without lattice points: {dropped}' if dropped else ''),
            level=Logger.Levels.info,
        ).log()
        if not kept:
            Logger(
                f'No touching shard of trajectory {traj} from {start} contains lattice points; skipped.',
                level=Logger.Levels.warning,
            ).log()
        return [enc for enc, _ in kept]

    #: Longest a start check may take (the matrix build of a long direction can run for minutes, R58).
    WALK_PROBE_SECONDS = 60

    def _start_check(self, start: Position, traj: Position):
        """Exact first-step check of the ray ``start + n·traj`` (R59), see :mod:`dreamer.utils.walk_start`.

        Builds the trajectory matrix once (the same handler the analysis and search stages use) and reports the rank
        of the walk's exact first factor and whether RD's walk runs from this start today.  ``None`` when the check
        could not run (matrix build over :attr:`WALK_PROBE_SECONDS`, unsubstituted parameters, ...): callers then
        keep what they had.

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
                rank = start_rank(handler._traj, walk_type)
                return StartCheck(rank=rank, rd_walks=handler._walked_matrix(4) is not None)
        except BaseException as e:  # noqa: BLE001 — a check that cannot run (time limit, ...) must not break extraction
            if isinstance(e, (KeyboardInterrupt, SystemExit)):
                raise
            return None

    def _check_user_start(self, point_dict, traj: Position) -> None:
        """Warn when the user's own start + seed ray cannot be walked; the user's start is never moved (R59).

        ``user_start_frozen``: the walk's first factor has rank ≤ 1 — every depth gives the same rational point.
        ``user_start_unwalkable``: the start is informative (rank ≥ 2) but RD's walk still fails on it, even with
        the exact prefix through its bad steps (R61; e.g. a bad step beyond the prefix limit).  Nothing is reported
        when the check cannot run.
        """
        if not config.extraction.CHECK_USER_START:
            return
        start = Position(point_dict)
        got = self._start_check(start, traj)
        if got is None or got.usable:
            return
        fields = dict(start=str(start), direction=str(traj), rank=got.rank, rd_walks=got.rd_walks)
        if got.frozen:
            Logger.event(
                'user_start_frozen',
                f'The given start {dict(start)} with trajectory {dict(traj)} is frozen: the first factor of the walk '
                f'has rank {got.rank} at the start, so every depth gives the same rational point. The start is not '
                f'moved (a given start is kept as is); choose another start or trajectory, or a step along it.',
                Logger.Levels.warning, **fields)
        else:
            Logger.event(
                'user_start_unwalkable',
                f'The given start {dict(start)} with trajectory {dict(traj)} is informative (first factor of rank '
                f'{got.rank}), but RD\'s walk fails on it even through the exact prefix of its bad steps (R61). '
                f'The start is not moved; its walks fail.',
                Logger.Levels.warning, **fields)

    def _walkable_touching_seed(self, hps, enc, point_dict, seed: Position, contained, symbols
                                ) -> Tuple[Position, Position]:
        """Start and seed direction of one touching shard, so that it can actually be walked (R59).

        The user's start lies on the shard's boundary wall.  Whether the shard can be walked from it is decided by
        the exact first-step check (:meth:`_start_check`) of ``d = seed + p`` — ``p`` an interior lattice vector of
        the shard's cone, so ``d`` is the seed plus the smallest push into the shard (the seed itself lies inside
        the wall and is not a direction of the shard).  Informative and walkable → the shard keeps the user's start
        and seed.  Frozen (rank ≤ 1), or informative but RD's walk still fails (R61) → the shard is **not
        dropped**: it gets its own start ``start + k·d`` (``k = 1, 2, 3``, the first strictly inside the shard that
        passes the check), or else its own minimal lattice point, with a ``touching_shard_new_start`` warning event.
        The user's start itself is not moved: it stays the start of every shard it can be walked into.  A check that
        cannot run keeps the user's start.  If nothing passes, the user's start is kept with a warning.

        :param enc: The touching shard's sign encoding.
        :param point_dict: The user's start (absolute coordinates) by symbol.
        :param seed: The user's trajectory.
        :param contained: The hyperplanes containing the whole trajectory (for the log).
        :return: ``(start, direction)`` to build the shard with.
        """
        import numpy as np
        from .v2.base import BaseExtractor as _V2Base
        from .v2.milp import find_integer_point

        wall_start = Position(point_dict)
        shift_vals = list(self.cmf_data.shift.values())
        shifted = [hp.apply_shift(self.cmf_data.shift) for hp in hps]
        A, c = _V2Base.hyperplanes_to_matrix(shifted)
        base = [point_dict[sym] for sym in symbols]
        seed_vals = [sp.sympify(seed[sym]) for sym in symbols]
        push = find_integer_point(A, np.zeros(A.shape[0], dtype=np.int64), enc)
        d_vals = None if push is None else [sv + int(pv) for sv, pv in zip(seed_vals, push)]
        d_pos = None if d_vals is None else Position({sym: dv for sym, dv in zip(symbols, d_vals)})
        probe = None if d_pos is None else self._start_check(wall_start, d_pos)
        if probe is None or probe.usable:
            if d_pos is not None or probe is not None:
                return wall_start, seed                 # usable from the user's start, or the check could not run
            probe = self._start_check(wall_start, seed)  # thin shard without a cone vector: the seed decides
            if probe is None or probe.usable:
                return wall_start, seed
        if d_vals is not None:
            for k in (1, 2, 3):
                pt = {sym: b + k * dv for sym, b, dv in zip(symbols, base, d_vals)}
                got, on_boundary = Shard.encoding_at(hps, pt)
                if on_boundary or tuple(got) != tuple(enc):
                    continue
                start = Position(pt)
                here = self._start_check(start, d_pos)
                if here is not None and not here.usable:
                    continue
                self._log_new_start(enc, wall_start, start, d_pos, k, contained, probe)
                return start, d_pos
        inside = find_integer_point(A, c, enc)
        if inside is not None:
            pt = {sym: sp.Integer(int(v)) + sh for sym, v, sh in zip(symbols, inside, shift_vals)}
            start = Position(pt)
            here = self._start_check(start, seed)
            if here is None or here.usable:
                self._log_new_start(enc, wall_start, start, seed, 0, contained, probe)
                return start, seed
        Logger(
            f'Touching shard {tuple(enc)} cannot be walked from the given start {point_dict}, and no start inside it '
            f'passes the check; it is kept with the given start (its walks are frozen or fail).',
            level=Logger.Levels.warning,
        ).log()
        return wall_start, seed

    @staticmethod
    def _log_new_start(enc, wall_start: Position, start: Position, direction: Position, k: int, contained,
                       probe) -> None:
        """The warning event for a touching shard that gets its own start (R59)."""
        reason = 'frozen' if probe.frozen else 'pole'
        why = (f'the walk into it from there is frozen (first factor of rank {probe.rank})' if probe.frozen else
               f'the walk into it from there is informative (rank {probe.rank}) but RD\'s walk fails on it (R61)')
        what = (f'its own start {k} step(s) along d' if k else "its own minimal lattice point as the start")
        Logger.event(
            'touching_shard_new_start',
            f'Touching shard {tuple(enc)} of the given start {dict(wall_start)} (hyperplane(s) {list(contained)}): '
            f'{why}; the shard gets {what}: start {dict(start)}, direction {dict(direction)}. '
            f'The given start is kept for the other shards.',
            Logger.Levels.warning,
            enc=list(enc), start=str(start), direction=str(direction), k=k, wall_start=str(wall_start),
            hyperplanes=[str(h) for h in contained], reason=reason, rank=probe.rank,
        )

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

        Preserved verbatim from the pre-v2 implementation so the
        ``legacy`` strategy remains a byte-for-byte fallback.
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

        :param strategy: One of ``"auto" | "exact" | "heuristic"``.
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
