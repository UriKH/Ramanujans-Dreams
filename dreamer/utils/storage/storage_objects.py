from dataclasses import dataclass, field
from ramanujantools import Matrix, Position
from collections import UserDict
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

from dreamer.utils.schemes.jsonable import JSONable

if TYPE_CHECKING:  # pandas is imported lazily in as_df (heavy import)
    import pandas as pd


def _serialize_jsonable(value: Any) -> Any:
    """
    Serializes nested JSONable payloads for JSON export (dict keys become strings, tuples become lists).
    :param value: Value to serialize.
    :return: The JSON-ready value.
    """
    if isinstance(value, JSONable):
        return value.to_json()
    if isinstance(value, dict):
        return {str(k): _serialize_jsonable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_serialize_jsonable(v) for v in value]
    if isinstance(value, tuple):
        return [_serialize_jsonable(v) for v in value]
    return value


def _deserialize_jsonable(value: Any) -> Any:
    """
    Deserializes nested JSON payloads into known runtime objects (currently ``Shard``) when possible.
    :param value: Parsed JSON value.
    :return: The value with known objects rebuilt.
    """
    if isinstance(value, dict):
        class_name = value.get("__class__")
        if class_name == "Shard":
            from dreamer.extraction.shard import Shard
            return Shard.from_json_obj(value)
        return {k: _deserialize_jsonable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_deserialize_jsonable(v) for v in value]
    return value


@dataclass(frozen=True)
class SearchVector:
    """
    A search vector in a specific space: a start point and a trajectory (direction). Hashable, used as the key of
    :class:`DataManager`.
    :ivar start: Start point of the walk.
    :ivar trajectory: Direction of the walk.
    """
    start: Position
    trajectory: Position

    def __hash__(self):
        """
        :return: Hash of ``(start, trajectory)``.
        """
        return hash((self.start, self.trajectory))

    def __eq__(self, other):
        """
        :param other: Search vector to compare with.
        :return: Whether both start and trajectory are equal.
        """
        return self.start == other.start and self.trajectory == other.trajectory


@dataclass
class SearchData:
    """
    Results of evaluating one search vector (filled by the deprecated ``Searchable.compute_trajectory_data``).
    :ivar sv: The evaluated search vector.
    :ivar limit: Limit of the walk, if computed.
    :ivar delta: Irrationality measure delta (a float, or its string form when infinite).
    :ivar eigen_values: Eigenvalues of the walk matrix (eigenvalue -> multiplicity).
    :ivar gcd_slope: Growth slope of the gcd of the walk's numerator and denominator.
    :ivar initial_values: Result of identifying the limit against the constant, or None when not identified.
    :ivar LIReC_identify: Whether LIReC identified the limit.
    :ivar errors: Errors raised while computing each field, keyed by field name.
    """
    sv: SearchVector
    limit: float = None
    delta: float | str = None
    eigen_values: Dict = field(default_factory=dict)
    gcd_slope: float | None = None
    initial_values: Matrix = None
    LIReC_identify: bool = False
    errors: Dict[str, Exception | None] = field(default_factory=dict)

    # def to_hdf5(self, filename):
    #     ...
    # def


class DataManager(UserDict[SearchVector, SearchData], JSONable):
    """
    DataManager represents a set of results found in a specific search in a CMF
    """

    def __init__(self, use_LIReC: bool, searchable_space: Optional[Any] = None):
        """
        Creates an empty result set.
        :param use_LIReC: If true, LIReC will be used to identify constants within the searchable spaces.
        :param searchable_space: The searchable object whose trajectories are evaluated by this manager.
        """
        super().__init__()
        self.use_LIReC = use_LIReC
        self.searchable_space = searchable_space

    @property
    def identified_percentage(self) -> float:
        """
        Computes the fraction of search vectors whose limit was identified: by the ``LIReC_identify`` flag when
        LIReC is used, otherwise by ``initial_values`` being set.
        :return: The identified fraction, a number in [0, 1].
        """
        df = self.as_df()
        if df is None:
            return 1
        if self.use_LIReC:
            frac = df['LIReC_identify'].sum() / len(df['LIReC_identify'])
        else:
            frac = 1 - df['initial_values'].isna().sum() / len(df['initial_values'])
        return frac

    @property
    def best_delta(self) -> Tuple[Optional[float], Optional[SearchVector]]:
        """
        The largest delta found.
        :return: A tuple of the delta value and the search vector it was found in; ``(None, None)`` when there is
            no delta.
        """
        df = self.as_df()
        if df.empty:
            return None, None

        deltas = df['delta'].dropna()
        if deltas.empty:
            return None, None

        row = df.loc[deltas.idxmax()]
        return row['delta'], row['sv']

    def get_data(self) -> List[SearchData]:
        """
        Gather all search data in the manager into a list
        :return: The data collected as a list
        """
        return list(self.values())

    def to_json(self) -> Dict:
        """
        Converts the DataManager to a JSON-serializable dictionary, tagged ``"__class__": "DataManager"``.
        Errors are stored as their message strings.
        :return: The JSON-ready dictionary.
        """
        data_list = []
        for sv, sd in self.items():
            errs = {str(k): str(v) for k, v in sd.errors.items()} if sd.errors else {}
            item = {
                "sv": {
                    "start": {str(k): int(v) for k, v in sv.start.items()},
                    "trajectory": {str(k): int(v) for k, v in sv.trajectory.items()}
                },
                "limit": float(sd.limit) if sd.limit is not None else None,
                "delta": (float(sd.delta) if isinstance(sd.delta, (int, float)) else str(sd.delta)) if sd.delta is not None else None,
                "eigen_values": {str(k): float(v) if isinstance(v, (int, float)) else str(v) for k, v in sd.eigen_values.items()} if sd.eigen_values else {},
                "gcd_slope": float(sd.gcd_slope) if sd.gcd_slope is not None else None,
                "initial_values": [[str(cell) for cell in row] for row in sd.initial_values.tolist()] if sd.initial_values is not None else None,
                "LIReC_identify": bool(sd.LIReC_identify),
                "errors": errs
            }
            data_list.append(item)

        return {
            "__class__": "DataManager",
            "use_LIReC": bool(self.use_LIReC),
            "searchable_space": _serialize_jsonable(self.searchable_space),
            "data": data_list
        }

    def to_json_obj(self) -> Dict:
        """
        Alias of :meth:`to_json`, used by the exporter and importer.
        :return: The JSON-ready dictionary.
        """
        return self.to_json()

    @classmethod
    def from_json_obj(cls, obj: Dict) -> "DataManager":
        """
        Rebuilds a DataManager from the dictionary written by :meth:`to_json`. Errors come back as plain
        ``Exception`` objects holding the stored message.
        :param obj: Dictionary written by :meth:`to_json`.
        :return: The rebuilt DataManager.
        """
        use_LIReC = obj.get("use_LIReC", False)
        searchable_space = _deserialize_jsonable(obj.get("searchable_space"))
        manager = cls(use_LIReC=use_LIReC, searchable_space=searchable_space)
        for item in obj.get("data", []):
            start = Position(item["sv"]["start"])
            trajectory = Position(item["sv"]["trajectory"])
            sv = SearchVector(start, trajectory)

            init_vals = None
            if item.get("initial_values") is not None:
                import sympy as sp
                from ramanujantools import Matrix
                init_vals = Matrix([[sp.sympify(c) for c in row] for row in item["initial_values"]])

            sd = SearchData(
                sv=sv,
                limit=item.get("limit"),
                delta=item.get("delta"),
                eigen_values=item.get("eigen_values", {}),
                gcd_slope=item.get("gcd_slope"),
                initial_values=init_vals,
                LIReC_identify=item.get("LIReC_identify", False),
                errors={k: Exception(v) for k, v in item.get("errors", {}).items()}
            )
            manager[sv] = sd
        return manager

    def as_df(self) -> "pd.DataFrame":
        """
        Converts the data into a dataframe, one row per search vector.
        :return: The pandas dataframe (columns are absent when there is no data).
        """
        rows = [
            {
                "sv": sv,
                "delta": data.delta,
                "limit": data.limit,
                "eigen_values": data.eigen_values,
                "gcd_slope": data.gcd_slope,
                "initial_values": data.initial_values,
                "LIReC_identify": data.LIReC_identify,
                "errors": data.errors,
            }
            for sv, data in self.items()
        ]
        import pandas as pd  # local: pandas (~30 MB) is only needed here
        return pd.DataFrame(rows)
