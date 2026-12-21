"""Tests for the Tier-3 predicate grammar (predicate_specs) and ranking metrics."""
import pytest

from dreamer.utils.storage.predicate_specs import (
    TopNSelector,
    iter_top_n_selectors,
    parse_predicate_spec,
)
from dreamer.utils.storage.record_metrics import (
    METRIC_EXTRACTORS,
    delta_metric,
)
from dreamer.utils.storage.attribute_registry import (
    compute_attributes,
    register_attribute,
)


class _FakeHandler:
    """Minimal handler exposing just what the grammar predicates touch."""

    def __init__(self, degrees):
        self._degrees = degrees

    def coeff_degrees(self):
        return self._degrees


# ---------------------------------------------------------------------------
# Grammar parsing
# ---------------------------------------------------------------------------

class TestTopNGrammar:
    def test_parses_all_template_forms(self):
        """``top N highest|lowest <metric> in shard|cmf`` parses (case-insensitively) to the right selector."""
        p = parse_predicate_spec("top 3 highest convergence_rate in shard")
        assert isinstance(p, TopNSelector)
        assert (p.metric, p.n, p.highest, p.scope) == ("convergence_rate", 3, True, "shard")
        q = parse_predicate_spec("top 5 lowest delta in cmf")
        assert (q.metric, q.n, q.highest, q.scope) == ("delta", 5, False, "cmf")
        r = parse_predicate_spec("TOP 2 HIGHEST DELTA IN CMF")
        assert isinstance(r, TopNSelector) and r.metric == "delta" and r.scope == "cmf"

    def test_key_is_stable_and_descriptive(self):
        """Equal selectors get the same descriptive key (used to look up the same id-set)."""
        p = parse_predicate_spec("top 3 highest convergence_rate in shard")
        assert p.key == "top_3_highest_convergence_rate_in_shard"
        assert parse_predicate_spec("top 3 highest convergence_rate in shard").key == p.key

    def test_invalid_spec_raises(self):
        """An unknown metric raises KeyError; N = 0 raises ValueError."""
        with pytest.raises(KeyError):
            parse_predicate_spec("top 3 highest nonsense in shard")
        with pytest.raises(ValueError):
            parse_predicate_spec("top 0 highest delta in shard")

    def test_membership_via_context(self):
        """A trajectory qualifies iff its id is in the context's id-set for the key; no context → never (fail closed)."""
        sel = parse_predicate_spec("top 2 highest delta in shard")
        ctx_in = {"trajectory_id": "t1", "top_n_sets": {sel.key: {"t1", "t2"}}}
        ctx_out = {"trajectory_id": "t9", "top_n_sets": {sel.key: {"t1", "t2"}}}
        assert sel(None, ctx_in) is True
        assert sel(None, ctx_out) is False
        assert sel(None, None) is False
        assert sel(None, {"trajectory_id": "t1", "top_n_sets": {}}) is False


def test_max_degree_grammar():
    """``max_degree below|above k`` compares the largest coefficient degree strictly; no degrees → False."""
    below = parse_predicate_spec("max_degree below 5")
    assert below(_FakeHandler([1, 2, 3])) is True
    assert below(_FakeHandler([1, 5, 2])) is False  # max 5 is not < 5
    assert below(_FakeHandler([])) is False
    above = parse_predicate_spec("max_degree above 2")
    assert above(_FakeHandler([1, 2, 3])) is True
    assert above(_FakeHandler([0, 1, 2])) is False


def test_named_and_callable_predicates():
    """A registered name resolves to its callable, a callable passes through, an unknown name raises KeyError."""
    assert callable(parse_predicate_spec("if_identified"))
    f = lambda h: True
    assert parse_predicate_spec(f) is f
    with pytest.raises(KeyError):
        parse_predicate_spec("totally_unknown_predicate")


def test_iter_top_n_selectors_collects_only_top_n():
    """Only top-N specs are collected from a mixed spec list."""
    specs = [
        ("asymptotics", "top 3 highest delta in shard"),
        ("relation", "if_identified"),
        ("order", "max_degree below 4"),
        "bare_attribute",
    ]
    assert [s.key for s in iter_top_n_selectors(specs)] == ["top_3_highest_delta_in_shard"]


# ---------------------------------------------------------------------------
# Metric extractors
# ---------------------------------------------------------------------------

class TestMetricExtractors:
    def test_delta_metric(self):
        """δ is read from the flat ``delta`` column; missing or non-finite δ gives None."""
        assert delta_metric({"constant": "pi", "delta": 0.5}, "pi") == 0.5
        assert delta_metric({}, "pi") is None
        assert delta_metric({"constant": "pi", "delta": float("-inf")}, "pi") is None

    def test_stored_column_extractors(self):
        """All ranking metrics are registered; convergence_rate is read from its stored column (not recomputed),
        missing or non-finite → None."""
        for name in ("delta", "convergence_rate", "approximated_digits_per_step",
                     "spectral_gap", "gcd_slope", "precision_at"):
            assert name in METRIC_EXTRACTORS
        extractor = METRIC_EXTRACTORS["convergence_rate"]
        assert extractor({"convergence_rate": 1.25}, None) == 1.25
        assert extractor({"direction": [1, 0]}, None) is None
        assert extractor({"convergence_rate": float("inf")}, None) is None


# ---------------------------------------------------------------------------
# compute_attributes honours the top-N context gate
# ---------------------------------------------------------------------------

class TestComputeAttributesTopNGate:
    def test_gate_passes_and_blocks(self):
        """A top-N gated attribute is computed for a trajectory in the id-set and skipped for one outside it."""
        from dreamer.utils.storage.attribute_registry import ATTRIBUTE_REGISTRY
        register_attribute("_dummy_one", lambda h: 1)
        try:
            self._check_gate()
        finally:
            del ATTRIBUTE_REGISTRY["_dummy_one"]

    def _check_gate(self):
        spec = ("_dummy_one", "top 1 highest delta in shard")
        key = "top_1_highest_delta_in_shard"

        passing = compute_attributes(
            _FakeHandler([1]), [spec],
            context={"trajectory_id": "t1", "top_n_sets": {key: {"t1"}}},
        )
        assert passing.get("_dummy_one") == 1

        blocked = compute_attributes(
            _FakeHandler([1]), [spec],
            context={"trajectory_id": "t9", "top_n_sets": {key: {"t1"}}},
        )
        assert "_dummy_one" not in blocked
