r"""
Declarative grammar for Tier-3 attribute *predicates* (selectors).

A predicate gates whether an attribute is computed for a trajectory.  Config
entries stay plain data (strings); this module parses the user-facing grammar
into callables that :func:`dreamer.utils.storage.attribute_registry.compute_attributes`
can dispatch (it inspects each callable's arity to decide whether to pass the
shard/CMF ``context``).

Grammar
-------
Two parameterised forms plus named predicates:

* ``"max_degree below N"`` / ``"max_degree above N"`` — handler-only.
  ``below N`` ⇔ ``max(coeff_degrees) < N`` (the recurrence's polynomial degree is
  under N); ``above N`` ⇔ ``max(coeff_degrees) > N``.

* ``"top N highest <metric> in <scope>"`` / ``"... lowest ..."`` — a
  :class:`TopNSelector`, a *shard/CMF-level* gate.  ``<metric>`` must be a key in
  :data:`dreamer.utils.storage.record_metrics.METRIC_EXTRACTORS`; ``<scope>`` is
  ``shard`` or ``cmf``.  The trajectory passes iff it is among the top-N by that
  stored metric within its scope.  The producer precomputes the qualifying id-set
  and threads it through ``context["top_n_sets"][selector.key]``.

* Anything else — looked up in
  :data:`dreamer.utils.storage.attribute_registry.PREDICATES` (``if_identified``,
  ``if_has_degree_2``, ``if_top_n_delta``, ...).

All parse failures (unknown metric, a non-positive count, an unknown predicate
name — a malformed grammar string is an unknown name) raise loudly so a
misspelled config fails fast rather than silently skipping an attribute.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Optional

from dreamer.utils.storage.record_metrics import METRIC_EXTRACTORS

Predicate = Callable[..., bool]

_TOP_N_RE = re.compile(
    r"^top\s+(?P<n>\d+)\s+(?P<dir>highest|lowest)\s+(?P<metric>\w+)\s+in\s+(?P<scope>shard|cmf)$",
    re.IGNORECASE,
)
_MAX_DEGREE_RE = re.compile(
    r"^max_degree\s+(?P<op>below|above)\s+(?P<n>\d+)$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class TopNSelector:
    """
    A shard/CMF-scoped "top-N by metric" gate.
    Instances are *callable* with the two-argument predicate signature
    ``(handler, context) -> bool`` so they slot straight into
    ``compute_attributes`` arity dispatch.  The actual ranking is done once per
    scope by the producer, which fills ``context["top_n_sets"][self.key]`` with
    the set of qualifying ``trajectory_id``s; here we merely test membership.

    :ivar metric: key into :data:`record_metrics.METRIC_EXTRACTORS`.
    :ivar n: how many trajectories to keep.
    :ivar highest: ``True`` → keep the N largest metric values, ``False`` → the N smallest.
    :ivar scope: ``"shard"`` or ``"cmf"`` — the population the ranking is over.
    """

    metric: str
    n: int
    highest: bool
    scope: str

    @property
    def key(self) -> str:
        """
        Stable canonical id, shared by the producer (when building the id-set) and the predicate (when reading it
        back from ``context``).
        :return: ``"top_<n>_<highest|lowest>_<metric>_in_<scope>"``.
        """
        direction = "highest" if self.highest else "lowest"
        return f"top_{self.n}_{direction}_{self.metric}_in_{self.scope}"

    def __call__(self, _handler, context: Optional[dict] = None) -> bool:
        """
        Tests membership of the context's trajectory in the precomputed top-N set.
        :param _handler: Ignored.
        :param context: Predicate context with ``trajectory_id`` and ``top_n_sets``.
        :return: True iff the set for :attr:`key` exists and contains the trajectory id.
        """
        if not context:
            return False
        ids = (context.get("top_n_sets") or {}).get(self.key)
        if ids is None:
            return False
        return context.get("trajectory_id") in ids


def _make_max_degree_predicate(op: str, n: int) -> Predicate:
    """
    Builds a handler-only predicate on the recurrence's polynomial degree.
    :param op: ``"below"`` (max degree < n) or ``"above"`` (max degree > n).
    :param n: The degree bound.
    :return: The predicate; False when the recurrence has no coefficient degrees.
    """
    def _pred(handler) -> bool:
        """Compares the recurrence's maximal coefficient degree with ``n``."""
        degrees = handler.coeff_degrees()
        if not degrees:
            return False
        top = max(int(d) for d in degrees)
        return top < n if op == "below" else top > n
    return _pred


def parse_predicate_spec(spec) -> Predicate:
    """
    Resolves a predicate reference to a callable.
    * Callables are returned unchanged.
    * Strings (stripped) are matched against the grammar (``max_degree`` / ``top N``); on no match they fall back to
      the named-predicate registry.
    :param spec: Callable or string.
    :raises KeyError: Unknown metric, or unknown predicate name (including a malformed grammar string).
    :raises ValueError: A top-N count that is not positive.
    :raises TypeError: When ``spec`` is neither a string nor callable.
    :return: The predicate.
    """
    if callable(spec):
        return spec
    if not isinstance(spec, str):
        raise TypeError(f"Predicate spec must be a string or callable, got {type(spec)!r}")

    text = spec.strip()

    m = _MAX_DEGREE_RE.match(text)
    if m:
        return _make_max_degree_predicate(m.group("op").lower(), int(m.group("n")))

    m = _TOP_N_RE.match(text)
    if m:
        metric = m.group("metric").lower()
        if metric not in METRIC_EXTRACTORS:
            raise KeyError(
                f"Unknown ranking metric '{metric}' in predicate '{spec}'. "
                f"Registered: {sorted(METRIC_EXTRACTORS)}"
            )
        n = int(m.group("n"))
        if n <= 0:
            raise ValueError(f"top-N count must be positive, got {n} in '{spec}'")
        return TopNSelector(
            metric=metric,
            n=n,
            highest=m.group("dir").lower() == "highest",
            scope=m.group("scope").lower(),
        )

    # Fall back to the named-predicate registry (if_identified, ...).
    from dreamer.utils.storage.attribute_registry import PREDICATES
    if text in PREDICATES:
        return PREDICATES[text]
    raise KeyError(
        f"Unknown predicate '{spec}'. Expected the grammar "
        f"('max_degree below/above N', 'top N highest/lowest <metric> in shard/cmf') "
        f"or a registered name: {sorted(PREDICATES)}"
    )


def iter_top_n_selectors(specs) -> list["TopNSelector"]:
    """
    Returns the :class:`TopNSelector` instances referenced by an attribute-spec list.
    Used by the producer to discover which rankings it must precompute. Bare strings are skipped; predicates that
    fail to resolve or are not top-N are ignored.
    :param specs: Attribute specs (names or ``(name, predicate)`` tuples).
    :return: The selectors, in spec order.
    """
    selectors: list[TopNSelector] = []
    for spec in specs:
        if isinstance(spec, str):
            continue
        _name, pred_ref = spec
        try:
            resolved = parse_predicate_spec(pred_ref)
        except (KeyError, ValueError, TypeError):
            # Resolution errors surface later in compute_attributes; the producer
            # only needs the well-formed top-N selectors here.
            continue
        if isinstance(resolved, TopNSelector):
            selectors.append(resolved)
    return selectors
