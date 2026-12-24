"""
Configuration of the analysis stage (``config.analysis``): trajectory sampling per shard, the identification depth of
the stage (:func:`analysis_identification_depth`), the identification threshold that decides which constants a shard is
prioritised for, and analysis logging.
"""
from contextlib import contextmanager
from dataclasses import dataclass, field
from .configurable import Configurable, require_choice, require_int, require_increasing_ints
from .identification import identification_config, REQUIRED_DIGITS_AT_CHOICES
from typing import Callable, Iterator, Optional, Tuple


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
    NUM_TRAJECTORIES_FROM_DIM: Callable = field(
        default=traj_from_dim,
        metadata={"description": "Callable mapping the shard (searchable) dimension d to the number of trajectories the analysis stage samples in the whole d-dimensional direction space; each shard samples that count times its cone-volume fraction (x 1.05), at least 5. Default 10 ** dim."},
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
    IDENTIFICATION_DEPTH_LADDER: Optional[Tuple[int, ...]] = field(
        default=None,
        metadata={"description": "Fit depths of the identification ladder during the analysis stage only. Default "
                  "None = the search's identification.DEPTH_LADDER (fit 800, delta at 1000), so the search reuses the "
                  "analysis rows (R85, user 2026-12-23). A tuple replaces identification.DEPTH_LADDER while the "
                  "analysis runs (the search and post-process stages keep identification.DEPTH_LADDER); rows written "
                  "at a depth other than the search's carry another Tier-1 fingerprint, so the search recomputes them "
                  "instead of reusing them."},
    )
    IDENTIFICATION_REQUIRED_DIGITS: Optional[int] = field(
        default=None,
        metadata={"description": "Digits the identified form must hold at the fit depth during the analysis stage "
                  "only. Default None = the search's identification.REQUIRED_DIGITS. A value replaces "
                  "identification.REQUIRED_DIGITS while the analysis runs (and, like the ladder, gives the analysis "
                  "rows another Tier-1 fingerprint)."},
    )
    IDENTIFICATION_REQUIRED_DIGITS_AT: Optional[str] = field(
        default=None,
        metadata={"description": "Where the required digits are counted during the analysis stage only: 'delta' (at "
                  "the delta depth) or 'fit' (at the fit depth). Default None = the search's "
                  "identification.REQUIRED_DIGITS_AT (R85, user 2026-12-23). A value replaces it while the analysis "
                  "runs (and, like the ladder, gives the analysis rows another Tier-1 fingerprint)."},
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

    def validate(self) -> None:
        """
        Check the analysis depth overrides (R85): each is None (= the identification section's value) or valid.
        :raises ValueError: For a bad ``IDENTIFICATION_REQUIRED_DIGITS_AT`` / ``IDENTIFICATION_REQUIRED_DIGITS`` /
            ``IDENTIFICATION_DEPTH_LADDER`` (same rules as ``identification.REQUIRED_DIGITS_AT`` / ``REQUIRED_DIGITS``
            / ``DEPTH_LADDER``).
        """
        if self.IDENTIFICATION_REQUIRED_DIGITS_AT is not None:
            require_choice("analysis", "IDENTIFICATION_REQUIRED_DIGITS_AT", self.IDENTIFICATION_REQUIRED_DIGITS_AT,
                           REQUIRED_DIGITS_AT_CHOICES)
        require_int("analysis", "IDENTIFICATION_REQUIRED_DIGITS", self.IDENTIFICATION_REQUIRED_DIGITS, minimum=1,
                    allow_none=True)
        if self.IDENTIFICATION_DEPTH_LADDER is not None:
            require_increasing_ints("analysis", "IDENTIFICATION_DEPTH_LADDER", self.IDENTIFICATION_DEPTH_LADDER)


analysis_config: AnalysisConfig = AnalysisConfig()


def _analysis_depth_values() -> Tuple[Tuple[int, ...], int, str]:
    """
    The identification ladder, required digits and where they are counted, as the analysis stage uses them, validated.
    :return: ``(depth ladder, required digits, required digits at)`` — ``analysis.IDENTIFICATION_*``, or the
        identification section's value where that is None.
    :raises ValueError: When the ladder is empty, not strictly increasing or has a non-positive depth, the digit
        count is not positive, or the counting place is not 'fit' / 'delta'.
    """
    ladder = analysis_config.IDENTIFICATION_DEPTH_LADDER
    digits = analysis_config.IDENTIFICATION_REQUIRED_DIGITS
    at = analysis_config.IDENTIFICATION_REQUIRED_DIGITS_AT
    ladder = tuple(int(d) for d in (identification_config.DEPTH_LADDER if ladder is None else ladder))
    digits = int(identification_config.REQUIRED_DIGITS if digits is None else digits)
    at = str(identification_config.REQUIRED_DIGITS_AT if at is None else at)
    if at not in ("fit", "delta"):
        raise ValueError(f"analysis identification required digits must be counted at 'fit' or 'delta', got {at!r}")
    if not ladder or ladder[0] <= 0 or any(b <= a for a, b in zip(ladder, ladder[1:])):
        raise ValueError(f"analysis identification depth ladder must be non-empty, positive and strictly increasing, "
                         f"got {ladder}")
    if digits <= 0:
        raise ValueError(f"analysis identification required digits must be positive, got {digits}")
    return ladder, digits, at


@contextmanager
def analysis_identification_depth() -> Iterator[None]:
    """
    Run a block at the analysis stage's identification depth: ``identification.DEPTH_LADDER``,
    ``identification.REQUIRED_DIGITS`` and ``identification.REQUIRED_DIGITS_AT`` are set to
    ``analysis.IDENTIFICATION_DEPTH_LADDER`` / ``analysis.IDENTIFICATION_REQUIRED_DIGITS`` /
    ``analysis.IDENTIFICATION_REQUIRED_DIGITS_AT`` (each only when not None) and restored on exit, also after an
    exception, so the search stage that follows identifies at its own depth (R85).

    Everything the handler and the fingerprints read comes from the identification section, so inside the block walks,
    δ depth and the Tier-1 fingerprint follow the analysis depth with no other change. Pool workers created inside the
    block get it too: they replay ``config.export_configurations()`` of the parent at start. Nesting is harmless (the
    inner block restores the outer values).

    :raises ValueError: When the analysis values are invalid (see :func:`_analysis_depth_values`); nothing is changed.
    """
    ic = identification_config
    values = _analysis_depth_values()
    saved = (ic.DEPTH_LADDER, ic.REQUIRED_DIGITS, ic.REQUIRED_DIGITS_AT)
    ic.DEPTH_LADDER, ic.REQUIRED_DIGITS, ic.REQUIRED_DIGITS_AT = values
    try:
        yield
    finally:
        ic.DEPTH_LADDER, ic.REQUIRED_DIGITS, ic.REQUIRED_DIGITS_AT = saved
