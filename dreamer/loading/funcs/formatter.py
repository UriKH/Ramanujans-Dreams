"""Base class and registry of the formatters: JSON-serializable descriptions of a CMF and its seeds."""
from abc import ABC, abstractmethod
from dreamer.loading.config import DATA_ANNOTATE, TYPE_ANNOTATE
from dreamer.utils.caching import cached_property
from dreamer.utils.constants.constant import Constant
from dreamer.utils.types import CMFData
from dreamer.configs import config
import json
from typing import Dict, Any, Type, Optional, List, Tuple, Union
import sympy as sp


class Formatter(ABC):
    """
    This class defines the bridge between a CMF in Ramanujan Tools and a JSON representation of it.
    Every subclass is registered under its class name (``Formatter.registry``), which is the ``"type"`` of its
    JSON object, so ``from_json_obj`` can rebuild any formatter.
    """
    registry: Dict[str, Type['Formatter']] = dict()

    def __init__(self, const: Union[str, Constant, List[Union[str, Constant]]], shifts: list,
                 selected_start_points: Optional[List[Tuple[Union[int, sp.Rational], ...]]] = None,
                 only_selected: bool = False,
                 use_inv_t: Optional[bool] = None,
                 cmf_name_segments: Optional[List[List[Union[str, sp.Expr, int]]]] = None,
                 selected_trajectories: Optional[List[Optional[Tuple[Union[int, sp.Rational], ...]]]] = None,
                 selected_shard_rays: Optional[List[Optional[Tuple[Union[int, sp.Rational], ...]]]] = None):
        """
        Stores the common fields and builds ``cmf_name`` from the name segments plus the shifts.
        :param const: The constant(s) this CMF is searched for (name or ``Constant``, or a list of them).
        :param shifts: The shift of the start points, one rational per axis (or a ``Position``).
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
        :param cmf_name_segments: Segments of the CMF name (each a list of str / sympy expression / int); default
            ``[[class name]]``. The shifts are appended as the last segment; components are joined by ``_``,
            segments by ``__``.
        :raises ValueError: If ``selected_trajectories`` or ``selected_shard_rays`` is given without
            ``selected_start_points`` or with a different length, or if a shift is not rational.
        """
        # Per-CMF walk type: True = type 1 (W^-T), False = type 2 (W).  None follows the
        # global search.DEFAULT_USES_INV_T at walk time (dreamer.utils.walk_type) — it
        # is deliberately not resolved here, so a saved CMF keeps following the global.

        # Trajectories pair 1:1 with selected_start_points.  A None entry (or an entirely
        # omitted list) means "use the start point as-is" (must be a strict interior point);
        # a provided trajectory lets a border start point resolve to the correct shard by
        # taking one step along it.  See ShardExtractor.extract / Shard.encoding_at.
        # Shard rays pair 1:1 with selected_start_points (R62).  Needed only for a seed whose start AND trajectory
        # lie inside a hyperplane: stepping along the trajectory never leaves the hyperplane, so the shard is
        # undetermined; the shard ray points from the start into the intended shard.  None entries = not given.
        if selected_shard_rays is not None:
            if selected_start_points is None:
                raise ValueError('selected_shard_rays requires selected_start_points')
            if len(selected_shard_rays) != len(selected_start_points):
                raise ValueError(
                    f'selected_shard_rays length ({len(selected_shard_rays)}) must match '
                    f'selected_start_points length ({len(selected_start_points)})'
                )
        if selected_trajectories is not None:
            if selected_start_points is None:
                raise ValueError('selected_trajectories requires selected_start_points')
            if len(selected_trajectories) != len(selected_start_points):
                raise ValueError(
                    f'selected_trajectories length ({len(selected_trajectories)}) must match '
                    f'selected_start_points length ({len(selected_start_points)})'
                )

        # Normalise to a list of name strings; accept single constant or list.
        if isinstance(const, list):
            self.consts: List[str] = [
                c.name if isinstance(c, Constant) else c for c in const
            ]
        else:
            self.consts = [const.name if isinstance(const, Constant) else const]

        self.shifts = self._normalize_shifts(shifts)
        self.selected_start_points = selected_start_points
        self.selected_trajectories = selected_trajectories
        self.selected_shard_rays = selected_shard_rays
        self.only_selected = only_selected
        self.use_inv_t = use_inv_t

        cmf_name_segments = cmf_name_segments if cmf_name_segments is not None else [[self.__class__.__name__]]
        cmf_name_segments: List[List[Union[str, sp.Expr, int]]]

        # The constant is intentionally *not* appended to the name: a CMF
        # may later be searched for additional constants, and we want the
        # cmf_id (= cmf_name) to remain stable across those re-runs.  The
        # parent constant directory (EXPORT_CMFS/<const>/...) still
        # disambiguates files by constant.
        cmf_name_segments += [shifts]

        name_segments_concat = []

        for segment in cmf_name_segments:
            segment_components = []

            for component in segment:
                match component:
                    case str():
                        segment_components.append(component)
                    case sp.Expr():
                        canonized_expr = sp.sympify(component)
                        expr_str = str(canonized_expr).replace(" ", "")
                        expr_str = expr_str.replace("**", "p")
                        expr_str = expr_str.replace("*", "x")
                        expr_str = expr_str.replace("/", ".")
                        segment_components.append(expr_str)
                    case int():
                        segment_components.append(str(component))
            segment_str = '_'.join(segment_components)
            name_segments_concat.append(segment_str)
        self.cmf_name = '__'.join(name_segments_concat)

    @staticmethod
    def _normalize_shifts(shifts):
        """Validate and coerce shifts to exact rational sympy numbers.

        A coordinate shift must be a rational (an integer or an ``sp.Rational``):
        a Python ``float`` (e.g. ``0.5``) is inexact and would leak floats into the
        start-point coordinates, while an irrational/symbolic shift is meaningless
        for a lattice walk.  Both raise a clear, user-facing error.

        Integers (Python ``int`` or ``sp.Integer``) and ``sp.Rational`` pass through
        as their sympy form — name-stable (the serialized ``cmf_name`` is unchanged)
        and consistent for downstream coordinate arithmetic.

        :param shifts: The raw ``shifts`` argument (list, ``Position``, or ``None``).
        :return: The normalised shifts (a list of sympy rationals when a list was
            given; otherwise the input is returned unchanged).
        :raises ValueError: If any list entry is not a rational number.
        """
        if not isinstance(shifts, list):
            return shifts
        normalized = []
        for s in shifts:
            val = sp.sympify(s)
            if val.is_Float or not val.is_rational:
                raise ValueError(
                    f"Invalid shift {s!r}: shifts must be rational numbers "
                    f"(an integer or sp.Rational). Pass e.g. sp.Rational(1, 2) "
                    f"instead of a float like 0.5 or an irrational value."
                )
            normalized.append(val)
        return normalized

    @property
    def const(self) -> str:
        """Backward-compatible accessor — returns the first (primary) constant name."""
        return self.consts[0]

    def __init_subclass__(cls, **kwargs):
        """Registers every subclass in ``Formatter.registry`` under its class name."""
        super().__init_subclass__(**kwargs)
        Formatter.registry[cls.__name__] = cls

    @abstractmethod
    def __repr__(self):
        """The JSON string of the formatter's data (``_to_json_obj``)."""
        return json.dumps(self._to_json_obj())

    @abstractmethod
    def __str__(self):
        """``<ClassName: JSON data>``."""
        return f'<{self.__class__.__name__}: {self.__repr__()}>'

    @abstractmethod
    def __hash__(self):
        """Hash of the common fields (constants, shifts, seeds, ``only_selected``, ``use_inv_t``)."""
        return hash((
            tuple(self.consts),
            tuple(self.shifts if self.shifts else []),
            frozenset(self.selected_start_points if self.selected_start_points else []),
            tuple(self.selected_trajectories) if self.selected_trajectories else (),
            tuple(self.selected_shard_rays) if self.selected_shard_rays else (),
            self.only_selected,
            self.use_inv_t
        ))

    @abstractmethod
    def to_cmf(self) -> CMFData:
        """
        Converts the Formatter to a CMF.
        :return: The ``CMFData`` (CMF, shift ``Position``, seeds, walk type and ``cmf_name``).
        """
        raise NotImplementedError

    def _to_json_obj(self) -> dict:
        """
        The common fields as JSON-safe values (sympy numbers become strings); subclasses add their own.
        :return: ``{'consts', 'use_inv_t', 'shifts', 'selected_start_points', 'selected_trajectories',
            'selected_shard_rays', 'only_selected'}``.
        """
        # Prepare shifts
        shifts = self.shifts
        if shifts:
            shifts = [str(shift) if isinstance(shift, sp.Expr) else shift for shift in self.shifts]

        # Prepare start points
        points = self.selected_start_points
        if points:
            points = [[v if isinstance(v, int) else str(v) for v in p] for p in self.selected_start_points]

        # Prepare trajectories (paired 1:1 with start points; entries may be None)
        trajectories = self.selected_trajectories
        if trajectories:
            trajectories = [
                None if t is None else [v if isinstance(v, int) else str(v) for v in t]
                for t in self.selected_trajectories
            ]

        shard_rays = self.selected_shard_rays
        if shard_rays:
            shard_rays = [
                None if t is None else [v if isinstance(v, int) else str(v) for v in t]
                for t in self.selected_shard_rays
            ]

        return {
            'consts': self.consts,
            'use_inv_t': self.use_inv_t,
            'shifts': shifts,
            'selected_start_points': points,
            'selected_trajectories': trajectories,
            'selected_shard_rays': shard_rays,
            'only_selected': self.only_selected
        }

    @classmethod
    @abstractmethod
    def _from_json_obj(cls, obj: dict | list) -> object:
        """
        Builds the formatter from the ``"data"`` part of its JSON object (inverse of ``_to_json_obj``).
        :param obj: The data dictionary.
        :return: The formatter.
        """
        raise NotImplementedError

    @staticmethod
    def _shift_from_json(data):
        """Deserialize shifts: string entries are sympified, numbers kept."""
        return [sp.sympify(shift) if isinstance(shift, str) else shift for shift in data]

    @staticmethod
    def _selected_start_points_from_json(data):
        """Deserialize selected start points into tuples (string entries sympified); ``None``/empty → ``[]``."""
        points = []
        if not data:
            return points

        for point_list in data:
            points.append(tuple(sp.sympify(v) if isinstance(v, str) else v for v in point_list))
        return points

    @staticmethod
    def _selected_trajectories_from_json(data):
        """Deserialize selected_trajectories (entries may be ``None``); ``None``/empty → ``None``."""
        if not data:
            return None

        trajectories = []
        for traj in data:
            if traj is None:
                trajectories.append(None)
            else:
                trajectories.append(tuple(sp.sympify(v) if isinstance(v, str) else v for v in traj))
        return trajectories

    @classmethod
    def fetch_from_registry(cls, name: str) -> Type['Formatter']:
        """
        Checks if a formatter is registered and returns it
        :param name: The name of the formatter class
        :raises KeyError: If no formatter has this name.
        :return: The formatter class
        """
        if name in cls.registry:
            return Formatter.registry[name]
        raise KeyError(f'{name} is not registered as a Formatter')

    def to_json_obj(self) -> Dict[str, Any]:
        """
        Converts the Formatter to a JSON object
        :raises TypeError: If the object is not a Formatter.
        :return: ``{"type": <class name>, "data": <_to_json_obj()>}``.
        """
        if not issubclass(self.__class__, Formatter):
            raise TypeError(f'Not a Formatter subclass: {type(self)}')
        return {TYPE_ANNOTATE: self.__class__.__name__, DATA_ANNOTATE: self._to_json_obj()}

    @classmethod
    def from_json_obj(cls, src: dict) -> 'Formatter':
        """
        Converts from a JSON object to the relevant Formatter
        :param src: The source JSON like object ``{"type": ..., "data": ...}``.
        :raises NotImplementedError: If the type is not a registered formatter or cannot be built from the data.
        :return: The Formatter object
        """
        try:
            if src[TYPE_ANNOTATE] not in cls.registry:
                raise NotImplementedError(f'Not a Formatter subclass: {src[TYPE_ANNOTATE]}')
            return cls.registry[src[TYPE_ANNOTATE]]._from_json_obj(src[DATA_ANNOTATE])
        except AttributeError:
            raise NotImplementedError(f'constructor for {src[TYPE_ANNOTATE]} is not implemented.'
                                      f' Make sure that the name of the file is the same as the class')
        except TypeError:
            raise NotImplementedError(f'All formatters must inherit from {cls.__name__} and be in registry')
