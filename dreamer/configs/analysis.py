"""
Configuration of the analysis stage (``config.analysis``): trajectory sampling per shard, the identification
threshold that decides which constants a shard is prioritised for, and analysis logging.
"""
from dataclasses import dataclass, field
from .configurable import Configurable
from typing import Callable


def traj_from_dim(dim: int) -> int:
    """
    Default number of trajectories the analysis stage samples per shard.
    :param dim: Dimension of the searchable (shard).
    :return: ``10 ** dim``.
    """
    return 10 ** dim


@dataclass
class AnalysisConfig(Configurable):
    """
    Analysis-stage configuration (the module-level instance is ``analysis_config``, also ``config.analysis``).
    """
    # ============================= Parallelism and efficiency =============================
    USE_CACHING: bool = field(
        default=True,
        metadata={"description": "Not read by any code at present (no effect)."},
    )

    NUM_TRAJECTORIES_FROM_DIM: Callable = field(
        default=traj_from_dim,
        metadata={"description": "Callable mapping the shard (searchable) dimension to the number of trajectories the analysis stage samples per shard. Default 10 ** dim."},
    )
    SAMPLING_METHOD: str = field(
        default="pt",
        metadata={
            "description": (
                "Trajectory-sampling engine used during the analysis stage: "
                "'pt' (ParallelTemperingSampler, default), 'raycast', or 'discrete' "
                "(DiscreteMCMCSampler).  Mirrors search.SAMPLING_METHOD but is "
                "independent, so analysis and search can use different samplers.  See "
                "that knob for the engine descriptions."
            )
        },
    )
    IDENTIFY_THRESHOLD: float = field(
        default=-1,
        metadata={"description": "Minimum fraction (0-1) of a shard's sampled trajectories that must identify a constant for the shard to be prioritised for that constant (and the constant to have a best score); -1 (default) keeps every shard with a best score."},
    )
    STORE_TRAJECTORIES_SEPARATELY: bool = field(
        default=False,
        metadata={
            "description": (
                "When True, the analysis stage writes its per-trajectory JSONL "
                "records to a separate per-shard store under "
                "sys_config.EXPORT_ANALYSIS_RESULTS (one <shard_id>.jsonl per "
                "shard) instead of co-mingling them with the search results in "
                "EXPORT_SEARCH_RESULTS. Cross-stage cache reuse is preserved: the "
                "search stage still seeds its cache from the analysis store and "
                "copies any reused record into EXPORT_SEARCH_RESULTS so the search "
                "file stays self-contained. Default False: analysis and search share "
                "EXPORT_SEARCH_RESULTS."
            )
        },
    )

    # ============================= Printing and error management =============================
    PRINT_FOR_EVERY_SEARCHABLE: bool = field(
        default=True,
        metadata={"description": "Log a per-constant, per-shard analysis summary."},
    )
    SHOW_START_POINT: bool = field(
        default=True,
        metadata={"description": "Log each shard's start point. Only read by the deprecated analysis_methods.serial_scan_analyzer.Analyzer."},
    )
    SHOW_SEARCHABLE: bool = field(
        default=False,
        metadata={"description": "Log each full shard object. Only read by the deprecated analysis_methods.serial_scan_analyzer.Analyzer."},
    )

    # ============================= Analysis features =============================
    USE_LIReC: bool = field(
        default=True,
        metadata={"description": "Identify constants with LIReC. Only read by the deprecated analysis_methods.serial_scan_analyzer.Analyzer (AnalyzerModV1 ignores it; identification is configured in config.identification)."},
    )


analysis_config: AnalysisConfig = AnalysisConfig()
