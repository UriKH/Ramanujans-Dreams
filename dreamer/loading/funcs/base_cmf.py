"""Formatter of a general CMF given by its matrices."""
import json

from ramanujantools import Matrix
from dreamer.utils.constants.constant import Constant
from dreamer.utils.types import CMFData
from dreamer.loading.funcs.formatter import Formatter
from typing import Optional, List, Tuple, Union
from ramanujantools.cmf import CMF
from ramanujantools import Position
import sympy as sp


class BaseCMF(Formatter):
    """
    A formatter for an arbitrary ramanujantools CMF, stored by its matrices (``srepr``) and a user-given name.
    It is always walked with its own ``use_inv_t`` (no walk-type conversion).
    """
    def __init__(self,
                 const: Union[str, Constant, List[Union[str, Constant]]],
                 cmf_name: str, cmf: CMF, shifts: Optional[list] = None,
                 selected_start_points: Optional[List[Tuple[Union[int, sp.Rational], ...]]] = None,
                 only_selected: bool = False,
                 use_inv_t: Optional[bool] = None,
                 selected_trajectories: Optional[List[Optional[Tuple[Union[int, sp.Rational], ...]]]] = None,
                 selected_shard_rays: Optional[List[Optional[Tuple[Union[int, sp.Rational], ...]]]] = None
                 ):
        """
        Represents a general CMF and allows conversion to and from JSON.
        :param const: The constant(s) this CMF is searched for (name or ``Constant``, or a list of them).
        :param cmf_name: The name of the CMF (the first segment of ``self.cmf_name``).
        :param cmf: The CMF.
        :param shifts: The shift of the start points, one rational per axis (an ``sp.Rational`` shifts the
            lattice, 0 = no shift); ``None`` = all zeros.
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
        :raises ValueError: If the shifts are not a list or ``Position``, or a seed list is inconsistent
            (see ``Formatter.__init__``).
        """
        self.cmf = cmf
        # The user-given name (``self.cmf_name`` also carries the shift segment);
        # kept so the JSON round-trip rebuilds the identical cmf_name / cmf_id.
        self.base_name = cmf_name

        self.shifts = shifts
        if self.shifts is None:
            self.shifts = [0] * self.cmf.dim()

        super().__init__(const, self.shifts, selected_start_points, only_selected, use_inv_t, [[cmf_name]],
                         selected_trajectories=selected_trajectories, selected_shard_rays=selected_shard_rays)

        if not isinstance(self.shifts, list) and not isinstance(self.shifts, Position):
            raise ValueError("Shifts should be a list or Position")

    @classmethod
    def _from_json_obj(cls, data: dict | list) -> "BaseCMF":
        """
        Converts the JSON data dictionary to a BaseCMF.
        :param data: The ``"data"`` part of the JSON object (with ``cmf_name`` and ``cmf``: axis -> matrix).
        :raises ValueError: If ``cmf_name`` or ``cmf`` is missing (old export layout).
        :return: A BaseCMF object.
        """
        data = dict(data)
        # Normalise: new 'consts' list → 'const' param; old 'const' str stays.
        if 'consts' in data:
            data['const'] = data.pop('consts')
        if 'cmf' not in data or 'cmf_name' not in data:
            raise ValueError(
                "BaseCMF JSON must contain 'cmf_name' and 'cmf' (axis -> matrix); this looks like "
                "the old export layout (matrices as top-level keys, no cmf_name), from which the "
                "cmf_name / cmf_id cannot be reconstructed. Re-export the CMF."
            )
        data['cmf'] = CMF(
            matrices={sp.sympify(k): Matrix(sp.sympify(v)) for k, v in data['cmf'].items()},
            validate=False
        )
        data['shifts'] = cls._shift_from_json(data['shifts'])
        data['selected_start_points'] = cls._selected_start_points_from_json(data['selected_start_points'])
        data['selected_trajectories'] = cls._selected_trajectories_from_json(data.get('selected_trajectories'))
        data['selected_shard_rays'] = cls._selected_trajectories_from_json(data.get('selected_shard_rays'))
        return cls(**data)

    def _to_json_obj(self) -> dict:
        """
        Converts the BaseCMF to a JSON-safe dictionary (matrices and axes as ``sp.srepr`` strings).
        :return: A dictionary representation of the BaseCMF matching the JSON format.
        """
        return {
            **super()._to_json_obj(),
            "cmf_name": self.base_name,
            # Insertion order = axis order, which shard encodings depend on.
            "cmf": {sp.srepr(sym): sp.srepr(matrix) for sym, matrix in self.cmf.matrices.items()},
        }

    def to_cmf(self) -> CMFData:
        """
        Converts the formatter to ``CMFData``.
        :return: The ``CMFData`` of the CMF with its shift ``Position`` and seeds.
        """
        shifts = Position({k: v for k, v in zip(self.cmf.matrices.keys(), self.shifts)})
        return CMFData(self.cmf, shifts, self.selected_start_points, self.only_selected, self.use_inv_t, self.cmf_name,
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
        return hash((hash(self.cmf), super().__hash__()))
