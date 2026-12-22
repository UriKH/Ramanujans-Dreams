"""Formatter of the ramanujantools ``pFq(p, q, z)`` CMF."""
import json
from ramanujantools.cmf import pFq as rt_pFq
from dreamer.utils.constants.constant import Constant
from dreamer.loading.funcs.formatter import Formatter
from dreamer.utils.types import CMFData
from dreamer.utils.walk_type import resolve_walk_type
from typing import Optional, List, Tuple, Union
import sympy as sp
from ramanujantools import Position


class pFq(Formatter):
    """
    A formatter for the ``pFq(p, q, z)`` CMF (axes ``x0 … x{p-1}``, ``y0 … y{q-1}``). A type-2 request is
    converted to a type-1 request on the formal-adjoint CMF by ``to_cmf`` (``walk_type_conversion``).
    """
    def __init__(self,
                 const: Union[str, Constant, List[Union[str, Constant]]],
                 p: int, q: int, z: sp.Expr | int, shifts: Optional[list] = None,
                 selected_start_points: Optional[List[Tuple[Union[int, sp.Rational], ...]]] = None,
                 only_selected: bool = False,
                 use_inv_t: Optional[bool] = None,
                 selected_trajectories: Optional[List[Optional[Tuple[Union[int, sp.Rational], ...]]]] = None,
                 selected_shard_rays: Optional[List[Optional[Tuple[Union[int, sp.Rational], ...]]]] = None
                 ):
        """
        Represents a pFq and its CMF + allows conversion to and from JSON.
        :param const: The constant(s) this CMF is searched for (name or ``Constant``, or a list of them).
        :param p: The p value of the pFq (number of numerator parameters).
        :param q: The q value of the pFq (number of denominator parameters).
        :param z: The z value of the pFq.
        :param shifts: The shift of the start points, one rational per axis (an ``sp.Rational`` shifts the
            lattice, 0 = no shift); ``None`` = all zeros. Length ``p + q``.
        :param selected_start_points: Optional list of start points (offsets from the shift) to extract shards from.
        :param only_selected: If True, only extract shards from the selected start points.
        :param use_inv_t: Walk type of this CMF: ``True`` = type 1 (``W^-T``), ``False`` = type 2
            (``W``); overrides ``config.search.DEFAULT_USES_INV_T``. ``None`` = follow that
            global setting at walk time.
        :param selected_trajectories: Optional list of trajectories paired 1:1 with
            ``selected_start_points``.  A non-None trajectory lets a border start point
            resolve to the correct shard via one step; a None entry uses the start point
            as-is (must be a strict interior point).
        :param selected_shard_rays: Optional list of directions paired 1:1 with ``selected_start_points`` (R62),
            needed only when a start AND its trajectory lie inside a hyperplane (the shard is then undetermined):
            a direction from the start into the intended shard.  ``None`` entries = not given.
        :raises ValueError: If ``p`` or ``q`` is not positive, the shifts are not a list/``Position`` of length
            ``p + q``, or a seed list is inconsistent (see ``Formatter.__init__``).
        """
        self.p = p
        self.q = q
        self.z = z
        self.shifts = shifts
        if self.shifts is None:
            self.shifts = [0] * (self.p + self.q)

        super().__init__(const, self.shifts, selected_start_points, only_selected, use_inv_t,
                         [[self.__class__.__name__, self.p, self.q, self.z]],
                         selected_trajectories=selected_trajectories, selected_shard_rays=selected_shard_rays)

        if self.p <= 0 or self.q <= 0:
            raise ValueError("p and q should be positive integers")
        if not isinstance(self.shifts, list) and not isinstance(self.shifts, Position):
            raise ValueError("Shifts should be a list or Position")
        if self.p + self.q != len(self.shifts):
            raise ValueError("Shifts should be of length p + q")

    @classmethod
    def _from_json_obj(cls, data: dict | list) -> "pFq":
        """
        Converts the JSON data dictionary to a pFq.
        :param data: The ``"data"`` part of the pFq's JSON object.
        :return: A pFq object.
        """
        data = dict(data)
        # Normalise to a list under the 'const' key (pFq.__init__ param name).
        # Old format: {'const': "log2", ...}  → const=["log2"]
        # New format: {'consts': ["log2", "pi"], ...} → const=["log2", "pi"]
        if 'consts' in data:
            data['const'] = data.pop('consts')
        # 'const' stays as-is (may be str or list).
        data['z'] = sp.sympify(data['z']) if isinstance(data['z'], str) else data['z']
        data['shifts'] = cls._shift_from_json(data['shifts'])
        data['selected_start_points'] = cls._selected_start_points_from_json(data['selected_start_points'])
        data['selected_trajectories'] = cls._selected_trajectories_from_json(data.get('selected_trajectories'))
        data['selected_shard_rays'] = cls._selected_trajectories_from_json(data.get('selected_shard_rays'))
        return cls(**data)

    def _to_json_obj(self) -> dict:
        """
        Converts the pFq to a JSON-safe dictionary (i.e., convert sp.Expr to str)
        :return: A dictionary representation of the pFq matching the JSON format.
        """
        return {
            **super()._to_json_obj(),
            "p": self.p,
            "q": self.q,
            "z": str(self.z) if isinstance(self.z, sp.Expr) else self.z
        }

    def to_cmf(self) -> CMFData:
        """
        Converts the pFq to a CMF. A request whose walk type resolves to 2 returns the type-1 formal-adjoint
        CMF instead (``convert_type2_request``).
        :return: The ``CMFData`` of the CMF to walk.
        """
        if resolve_walk_type(self.use_inv_t) == 2:
            # A type-2 request is walked as type 1 on the formal-adjoint CMF (REQUESTS R1).
            from dreamer.loading.funcs.walk_type_conversion import convert_type2_request
            return convert_type2_request(self)
        cmf = rt_pFq(self.p, self.q, self.z)
        shifts = Position({k: v for k, v in zip(cmf.matrices.keys(), self.shifts)})
        return CMFData(cmf, shifts, self.selected_start_points, self.only_selected, self.use_inv_t, self.cmf_name,
                       selected_trajectories=self.selected_trajectories,
                       selected_shard_rays=self.selected_shard_rays)

    def __repr__(self):
        """The JSON string of the formatter's data (``_to_json_obj``)."""
        return json.dumps(self._to_json_obj())

    def __str__(self):
        """``<ClassName: JSON data>``."""
        return f'<{self.__class__.__name__}: {self.__repr__()}>'

    def __hash__(self):
        """Hash of the CMF parameters together with the common formatter fields."""
        return hash((self.p, self.q, str(self.z), super().__hash__()))
