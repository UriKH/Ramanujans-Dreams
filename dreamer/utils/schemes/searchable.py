from abc import ABC, abstractmethod

import numpy as np
import sympy as sp
from LIReC.db.access import db
from dreamer.utils.constants import lirec_pslq_bound  # noqa: F401  (bounds LIReC's PSLQ)
import mpmath as mp
import ramanujantools as rt
from ramanujantools import Limit, Position
from ramanujantools.cmf import CMF
from typing import Tuple, Optional, List, Union

from dreamer.utils.constants.constant import Constant
from dreamer.utils.walk_type import searchable_walk_type
from dreamer.utils.constants.high_precision import delta_from_error, high_precision, resolved_error
from dreamer.utils.logger import Logger
from dreamer.utils.deprecation import warn_deprecated
from dreamer.utils.storage.storage_objects import SearchData, SearchVector
from dreamer.configs import config
from dreamer.utils.storage.frequency_list import FrequencyList
from dreamer.utils.types import CMFData

search_config = config.search

n = sp.symbols('n')

class Searchable(ABC):
    """
    A template for a general searchable object (e.g., a shard): a region of a CMF's lattice in which the search
    looks for trajectories that approximate one or more constants.
    """

    def __init__(self, cmf: CMF, constants: Union[Constant, List[Constant]], shift: Position, use_inv_t: Optional[bool], cmf_name: str):
        """
        Stores the CMF, its constants and its walk type, and creates the per-searchable caches.
        :param cmf: The CMF to search in.
        :param constants: A constant or list of constants to search for (the first one is the primary constant).
        :param shift: The shift in the starting point of the CMF.
        :param use_inv_t: Per-CMF walk type: ``True`` = type 1 (inverse transpose of the walk),
            ``False`` = type 2, ``None`` = follow ``search.DEFAULT_USES_INV_T`` at walk time.
        :param cmf_name: The name of the CMF.
        """
        self.cache = FrequencyList(max_size=100)
        # Joint forms recognised on this searchable's trajectories, keyed by the
        # tuple of member labels (reused after a per-trajectory check; see
        # ``TrajectoryAttributesHandler.joint_forms``).  Process-local.
        self.joint_forms_cache: dict = {}
        self.cmf = cmf
        self.consts: List[Constant] = constants if isinstance(constants, list) else [constants]
        self.shift = shift
        self.use_inv_t = use_inv_t
        self.symbols = list(self.shift.keys())
        self.cmf_name = cmf_name

    @property
    def const(self) -> Constant:
        """
        Backward-compatible accessor — returns the first (primary) constant.
        """
        return self.consts[0]

    @classmethod
    @abstractmethod
    def from_cmf_data(cls, cmf_data: CMFData, constants: Union[Constant, List[Constant]], *args, **kwargs):
        """
        Builds a searchable from a ``CMFData`` record. Subclasses must override it (it is abstract); the base
        implementation passes the record's CMF, shift, walk type and name to the constructor.
        :param cmf_data: The CMF record (CMF, start-point shift, walk type, name).
        :param constants: A constant or list of constants to search for.
        :param args: Extra positional arguments for subclasses (ignored here).
        :param kwargs: Extra keyword arguments for subclasses (ignored here).
        :return: The new searchable.
        """
        return cls(cmf_data.cmf, constants, cmf_data.shift, cmf_data.use_inv_t, cmf_data.cmf_name)

    def is_unconstrained(self) -> bool:
        """
        Tells whether the searchable is unconstrained, i.e., it is the whole space. Subclasses override it.
        :raises NotImplementedError: Always, in the base class.
        :return: True if the searchable is the whole space.
        """
        raise NotImplementedError()

    @abstractmethod
    def in_space(self, point: Position) -> bool:
        """
        Checks if a point is inside the searchable object.
        :param point: A point to check if it is inside the searchable object
        :return: True if the point is inside the searchable object, false otherwise.
        """
        raise NotImplementedError()

    @abstractmethod
    def is_valid_trajectory(self, trajectory: Position) -> bool:
        """
        Checks if a trajectory ray remains inside the space as it scales.
        :param trajectory: The trajectory (direction) to check.
        :return: True if the ray stays inside the searchable, false otherwise.
        """
        raise NotImplementedError()

    @property
    def dim(self):
        """
        The dimension of the space.
        :return: Space (CMF) dimension.
        """
        return self.cmf.dim()

    def calc_delta(self, trajectory_matrix, trajectory: Position, start: Position, constant: sp.Expr, traj_len: float) \
            -> Tuple[Optional[float], Optional[rt.Matrix], Optional[float]]:
        """
        Deprecated (use ``TrajectoryAttributesHandler.delta``): computes delta for a given trajectory, start point
        and constant. The LIReC identification step is disabled (R41), so a form is found only on a hit in
        ``self.cache``; since the cache is filled only after a LIReC identification, this returns
        ``(None, None, None)`` in practice.
        :param trajectory_matrix: The trajectory matrix.
        :param trajectory: Trajectory of the trajectory matrix
        :param start: Start of the trajectory matrix
        :param constant: The constant to compute delta for.
        :param traj_len: The length of the trajectory vector.
        :return: The triple (delta, ``rt.Matrix([p, q])`` of the identified form, limit as a float), or
            ``(None, None, None)`` when the trajectory is skipped.
        """
        warn_deprecated("Searchable.calc_delta", "TrajectoryAttributesHandler.delta")
        # Do walk
        try:
            with Logger.simple_timer('Initial walk and inverse'):
                walked = trajectory_matrix.walk(
                    {n: 1}, search_config.DEPTH_FROM_TRAJECTORY_LEN(traj_len, self.dim), {n: 0}
                )
                if searchable_walk_type(self) == 1:
                    walked = walked.inv().T
        except Exception as e:
            Logger(
                f'Unexpected exception "{e}" when trying to walk, ignoring trajectory', Logger.Levels.warning
            ).log()
            return None, None, None

        valid_col = None
        walk_col = None
        walk_col_ind = 0

        for col_ind in range(sp.shape(walked)[1]):
            if walked[0, col_ind].is_zero:
                continue

            col = (walked / walked[0, col_ind]).col(col_ind)
            if walk_col is None:
                walk_col = col

            if all([not v.is_zero for v in col]):
                valid_col = col
                walk_col_ind = col_ind
                if col_ind != 0:
                    Logger(
                        f'Defaults to using {col_ind} instead of 0 in walk matrix of '
                        f'[start={start}, trajectory={trajectory}]',
                        Logger.Levels.warning
                    ).log()
                break

        if walk_col is None:
            Logger(
                f'Could not normalize any walk matrix column [start={start}, trajectory={trajectory}]. '
                'Skipping trajectory...', Logger.Levels.warning
            ).log()
            return None, None, None

        if valid_col is not None:
            walk_col = valid_col

        # initial values
        p, q = None, None
        values = [item for item in walk_col]
        with Logger.simple_timer('constant heavy evalf'):
            high_res_constant = high_precision(constant, search_config.CONSTANT_NO_DIGITS_HIGH_RES)
            low_res_constant = high_precision(constant, search_config.CONSTANT_NO_DIGITS_LOW_RES)
        cache_hit = False
        values_vec = sp.Matrix(values)
        estimated = None
        err = None

        # Cache lookup
        with Logger.simple_timer('cache lookup'):
            def matcher(v):
                """
                Tells whether a cached (p, q) form approximates the constant on this walk column.
                :param v: A cached pair of coefficient tuples (p, q).
                :return: True if |p·v / q·v - constant| is below ``CACHE_ACCEPTANCE_THRESHOLD``.
                """
                v1, v2 = v
                v1 = sp.Matrix(v1).T
                v2 = sp.Matrix(v2).T
                numerator = v1.dot(values_vec)
                denom = v2.dot(values_vec)
                err = sp.Abs(sp.Rational(numerator, denom) - low_res_constant)
                return sp.N(err, 25) < search_config.CACHE_ACCEPTANCE_THRESHOLD

            matched = self.cache.find(matcher)
            if matched:
                p, q = matched
                cache_hit = True

        # If cache misses - use LIReC
        if not cache_hit:
            if walk_col is None:
                Logger(
                    'All walk matrix columns have a 0 therefore LIReC could not be used. Skipping trajectory...',
                    Logger.Levels.warning
                ).log()
                return None, None, None

            # R41 (user 2026-11-30): the deprecated LIReC call is commented out — unused, and it left mpmath's global
            # precision at LIReC's input precision (R39).  Identification is TrajectoryAttributesHandler's pipeline.
            # try:
            #     with Logger.simple_timer('LIReC identify'):
            #         res = db.identify([low_res_constant] + walk_col[1:])
            # except Exception as e:
            #     Logger(f'LIReC failed with: "{e}"', Logger.Levels.exception).log()
            #     return None, None, None
            Logger('Searchable.calc_delta: the deprecated LIReC identification is disabled (R41); no form.',
                   Logger.Levels.warning).log()
            res = None

            # if LIReC failed to identify the constant
            if not res:
                return None, None, None

            # extract p,q vectors
            with (Logger.simple_timer('LIReC identify - postprocessing')):
                res = res[0]
                res.include_isolated = 0
                estimated_expr = sp.nsimplify(str(res).rsplit(' ', 1)[0], rational=True)
                numerator, denom = sp.fraction(estimated_expr)
                p_dict = numerator.as_coefficients_dict()
                q_dict = denom.as_coefficients_dict()
                syms = sp.symbols(f'c:{trajectory_matrix.shape[0]}')[1:]
                ext_syms = [1] + list(syms)
                p, q = [p_dict[sym] for sym in ext_syms], [q_dict[sym] for sym in ext_syms]

                # check convergence to constant
                estimated = estimated_expr.subs({sym: v for sym, v in zip(ext_syms, list(values_vec))})
                err = sp.Abs(estimated - high_res_constant)
                if sp.N(err, 15) > search_config.IDENTIFY_CHECK_THRESHOLD:
                    return None, None, None

        # Check path convergence
        try:
            with Logger.simple_timer('convergence check'):
                converge, (_, limit, _) = self._does_converge(trajectory_matrix, traj_len, p, q, self.dim, walk_col_ind)
        except Exception as e:
            Logger(f'convergence exception: {e}', Logger.Levels.exception).log(
                add_stack_trace=config.logging.EXCEPTION_SHOW_TRACE
            )
            converge = False
        if not converge:
            return None, None, None

        # Add p,q vectors to the cache
        if not cache_hit:
            self.cache.append((tuple(p), tuple(q)))

        # Estimate constant
        with Logger.simple_timer('estimate constant and delta compute'):
            p = sp.Matrix(p).T
            q = sp.Matrix(q).T
            if not estimated or not err:
                numerator = p.dot(values_vec)
                denom = q.dot(values_vec)
                estimated = sp.Rational(numerator, denom)
            # The error must be resolved beyond the constant's own rounding;
            # raise the precision until it is (see ``resolved_error``).
            err, _, _ = resolved_error(
                estimated, constant, search_config.CONSTANT_NO_DIGITS_HIGH_RES,
                search_config.MAX_CONSTANT_RESOLUTION,
            )
            if err is None:
                Logger(
                    f'Estimate agrees with the constant beyond MAX_CONSTANT_RESOLUTION='
                    f'{search_config.MAX_CONSTANT_RESOLUTION} digits; skipping trajectory',
                    Logger.Levels.warning,
                ).log()
                return None, None, None

            # check abnormal denominator and compute delta
            denom = sp.denom(estimated)
            if abs(denom) <= search_config.MIN_ESTIMATE_DENOMINATOR:
                # probably didn't converge for some reason
                return None, None, None

            delta = delta_from_error(err, denom)

            # This part is not supposed to be reached at all, these are the final guardrails
            if delta == sp.oo or delta == sp.zoo:
                if err == 0:
                    Logger(f'delta guardrails failed, got delta={delta} with: error=0',
                           Logger.Levels.warning).log()
                if denom == 0:
                    Logger(f'delta guardrails failed, got delta={delta} with: denom=0',
                           Logger.Levels.warning).log()
                if denom != 0 and err != 0:
                    Logger(
                        f'delta guardrails failed, got delta={delta} with:\nerror={err}\ndenom = {denom}',
                        Logger.Levels.warning
                    ).log()
                return None, None, None

        return float(delta.evalf(10)), rt.Matrix([p, q]), float(limit.as_float())

    def compute_trajectory_data(self, traj: Position, start: Position,
                                *, find_limit: bool = False,
                                find_eigen_values: bool = False,
                                find_gcd_slope: bool = False,
                                use_LIReC: bool = True) -> SearchData:
        """
        Deprecated (use ``TrajectoryAttributesHandler``): computes delta search results for a given trajectory and
        start point, against the primary constant ``self.const``.
        :param traj: The trajectory to search for.
        :param start: Start point of search.
        :param find_limit: Compute the limit of the trajectory matrix (depth 2000).
        :param find_eigen_values: Compute the eigenvalues of the trajectory matrix.
        :param find_gcd_slope: Compute the GCD slope.
        :param use_LIReC: Compute delta with ``calc_delta`` (default). When False and ``find_limit`` is set, delta
            comes from ``ramanujantools`` ``Limit.identify`` / ``Limit.delta`` instead; when False without
            ``find_limit``, it falls back to ``calc_delta``.
        :return: SearchData object containing the results of the search (only the search vector if the trajectory
            matrix could not be computed).
        """
        warn_deprecated("Searchable.compute_trajectory_data", "TrajectoryAttributesHandler")
        # with Logger.simple_timer('compute_trajectory_matrix'):
        sd = SearchData(SearchVector(start, traj))
        try:
            traj_m = self.cmf.trajectory_matrix(
                trajectory=traj,
                start=start
            )

            import sympy as sp
            if hasattr(traj_m, 'applyfunc'):
                traj_m = traj_m.applyfunc(sp.cancel)
            elif hasattr(traj_m, 'matrix'):  # If traj_m wraps a sympy matrix
                traj_m.matrix = traj_m.matrix.applyfunc(sp.cancel)
        except Exception as e:
            Logger(
                f'In trajectory matrix computation of start={start}, trajectory={traj}: {e} ',
                Logger.Levels.exception
            ).log()
            return sd

        if find_limit:
            limit = traj_m.limit({n: 1}, 2000, {n: 0})
            sd.limit = float(limit.as_float())
        if find_eigen_values:
            sd.ev = traj_m.eigenvals()
        if find_gcd_slope:
            sd.gcd_slope = traj_m.gcd_slope()
            sd.gcd_slope = float(sd.gcd_slope)

        if not use_LIReC and find_limit:
            # with Logger.simple_timer('compute_limit - no LIReC'):
            sd.initial_values = limit.identify(self.const.value_mpmath)
            sd.delta = limit.delta(self.const.value_mpmath)
            if sd.delta in (mp.mpf("inf"), mp.mpf("-inf")):  # TODO: delta is a float!
                sd.delta = str(sd.delta)
        else:
            # with Logger.simple_timer('compute_limit - LIReC'):
            if not use_LIReC and not find_limit:
                print('in order to compute delta must find limit - defaulting to using LIReC')
            sd.delta, sd.initial_values, sd.limit = self.calc_delta(
                traj_m, traj, start, self.const.value_sympy,
                np.sqrt(np.sum(np.array(list(traj.values()), dtype=np.float64) ** 2)).astype(float)
            )
            if sd.delta is not None:
                sd.LIReC_identify = True
        return sd

    def compute_trajectory_data_from_tup(self, tup: Tuple[Position, Position],
                                *, find_limit: bool = False,
                                find_eigen_values: bool = False,
                                find_gcd_slope: bool = False,
                                use_LIReC: bool = True) -> SearchData:
        """
        Deprecated: ``compute_trajectory_data`` with the (trajectory, start) pair given as one tuple.
        :param tup: The pair (trajectory, start), passed positionally to ``compute_trajectory_data``.
        :param find_limit: See ``compute_trajectory_data``.
        :param find_eigen_values: See ``compute_trajectory_data``.
        :param find_gcd_slope: See ``compute_trajectory_data``.
        :param use_LIReC: See ``compute_trajectory_data``.
        :return: The ``SearchData`` of the trajectory.
        """
        return self.compute_trajectory_data(
            *tup,
            find_limit=find_limit, find_eigen_values=find_eigen_values,
            find_gcd_slope=find_gcd_slope, use_LIReC=use_LIReC
        )

    def _does_converge(self, t_mat: rt.Matrix, traj_len: float, p, q, dim: int, walk_col_ind: int = 0)\
            -> Tuple[bool, Tuple[Limit, Limit, Limit]]:
        """
        Checks if the trajectory matrix converges, using the p, q form: the estimate p·v / q·v is computed at three
        depths (``DEPTH_CONVERGENCE_THRESHOLD`` times the trajectory depth); it converges when both consecutive
        differences are below ``LIMIT_DIFF_ERROR_BOUND`` and the three estimates are not all equal (a frozen walk).
        :param t_mat: The trajectory matrix to compute limits for.
        :param traj_len: The length of the trajectory vector.
        :param p: p vector
        :param q: q vector
        :param dim: Dimension of the searchable.
        :param walk_col_ind: Walk matrix column index to extract the limit from.
        :return: The pair (True if the trajectory matrix converges, the three ``Limit`` objects).
        """
        # compute limits
        depth = search_config.DEPTH_FROM_TRAJECTORY_LEN(traj_len, dim)
        lim1, lim2, lim3 = t_mat.limit(
            {n: 1},
            [round(coef * depth) for coef in search_config.DEPTH_CONVERGENCE_THRESHOLD],
            {n: 0}
        )
        floats = []
        limits = [lim1, lim2, lim3]

        # transform to floats
        for lim in limits:
            mat = lim.current
            if searchable_walk_type(self) == 1:
                mat = mat.inv().T
            t1_col = (mat / mat[0, walk_col_ind]).col(walk_col_ind)
            values = [item for item in t1_col]
            values_vec = sp.Matrix(values)
            p = sp.Matrix(p).T
            q = sp.Matrix(q).T
            numerator = p.dot(values_vec)
            denom = q.dot(values_vec)
            estimated = sp.Rational(numerator, denom)
            floats.append(estimated)

        f1, f2, f3 = floats
        diff1 = abs(f1 - f2)
        diff2 = abs(f3 - f2)

        # Exact rationals that never move mean a frozen walk (normalised column
        # constant in depth) — not a converging trajectory; see
        # TrajectoryAttributesHandler._convergence_sanity_check.
        if f1 == f2 == f3:
            return False, (lim1, lim2, lim3)

        # check diffs
        if diff1 < search_config.LIMIT_DIFF_ERROR_BOUND and diff2 < search_config.LIMIT_DIFF_ERROR_BOUND:
            return True, (lim1, lim2, lim3)
        return False, (lim1, lim2, lim3)

    @abstractmethod
    def get_interior_point(self) -> Position:
        """
        Finds a point inside the searchable.
        :return: A point inside the searchable
        """
        raise NotImplementedError()
