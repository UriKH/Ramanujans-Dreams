"""
Configuration of the post-process stage (``config.post_process``): Tier-3 attributes and the self-check of
identified forms.
"""
from dataclasses import dataclass, field
from typing import Tuple

from .configurable import Configurable


@dataclass
class PostProcessConfig(Configurable):
    """Configuration for the post-process stage (instance ``post_process_config``, also ``config.post_process``).

    Runs once after the Search stage finishes.  Reads existing per-shard
    JSONL files, reconstructs ``TrajectoryAttributesHandler`` for every
    trajectory missing the configured attributes, and appends patch records
    that the merge-on-read reader folds in transparently.

    Empty ``TIER3_ATTRIBUTES`` (the default) skips the Tier-3 attribute part
    (no JSONL files read for it, no subprocesses spawned); the form self-check
    (``VERIFY_FORMS``) and the graphs (``config.graph``) are controlled separately.
    """

    TIER3_ATTRIBUTES: Tuple[str, ...] = field(
        default=(
            # ("precision_at", "if_identified"), #("delta_sequence", "if_identified"),
            # ("digits_per_step", "if_identified"),
        ),
        metadata={
            "description": (
                "Expensive symbolic attributes (e.g. 'asymptotics', 'kamidelta') "
                "computed in the post-process stage after Search has finished. "
                "Empty = skip the Tier-3 attribute part.\n\n"
                "Each entry is a bare attribute name (always compute) or a "
                "(name, predicate) tuple. The predicate gates the computation and "
                "may be:\n"
                "  * a registered name — 'if_identified', 'if_has_degree_2', "
                "'if_top_n_delta';\n"
                "  * 'max_degree below N' / 'max_degree above N' — the recurrence's "
                "polynomial degree (max over coefficient degrees) is under/over N;\n"
                "  * 'top N highest <metric> in shard' / '... lowest ... in cmf' — "
                "keep the N trajectories with the highest/lowest stored <metric> "
                "within their shard or whole CMF. <metric> is read from already-"
                "stored values (no re-walk): delta, convergence_rate (normalised "
                "eigenvalue-error gap), approximated_digits_per_step, digits_approximation, "
                "spectral_gap, "
                "gcd_slope, precision_at. To rank on a metric that isn't stored yet, "
                "add it to the TIER2/TIER3 attribute lists first.\n\n"
                "Example: ('asymptotics', 'top 3 highest convergence_rate in cmf')."
            )
        },
    )

    VERIFY_FORMS: bool = field(
        default=True,
        metadata={"description": (
            "Deep-walk self-check of identified forms (R36; on by default, user 2026-12-22): for each distinct form "
            "per shard and constant, its best-δ trajectory is walked to VERIFY_DEPTH_FACTOR × its δ depth; the form "
            "must reproduce its stored digits and stay on its digit line. A failure is a warning event and "
            "verified=False on the row (never deleted). Costs one deeper walk per distinct form. "
            "See dreamer/post_process/verify_forms.py.")},
    )
    VERIFY_DEPTH_FACTOR: float = field(
        default=2.0,
        metadata={"description": "Depth of the self-check, as a multiple of the δ depth (user 2026-11-26: "
                                 "'double or 1.5'). Default 2."},
    )
    VERIFY_MARGIN_DIGITS: float = field(
        default=10.0,
        metadata={"description": "Digits a genuine form may miss in the self-check, on top of its coefficient-size "
                                 "offset (k − 1)·log10 H (as the identification's LINE_MARGIN). Default 10."},
    )


post_process_config: PostProcessConfig = PostProcessConfig()
