"""Tests for per-attribute fingerprints and the reuse policy.

The central guarantee is the **dependency test**: the declared dependencies in
``attribute_fingerprints.ATTRIBUTE_META`` must cover everything the code
actually reads.  It works statically:

1. Parse ``TrajectoryAttributesHandler``: per method, collect the config knobs
   read (``search_config.X`` / ``config.<section>.X``), the instance state read
   (``self._depth``, ``self._walk_type``, ...) and the methods called
   (``self.m(...)``).
2. Parse ``ATTRIBUTE_REGISTRY``: per attribute, the handler members its lambda
   touches (``h.method(...)``, ``h._depth``).
3. Close transitively and map state to knobs (walk depth → ``@depth``, walk
   type → ``DEFAULT_USES_INV_T``, constant resolution →
   ``CONSTANT_NO_DIGITS_HIGH_RES``).
4. Fail if a knob the code reads (minus the justified ``EXEMPT_KNOBS``) is not
   declared by the attribute or one of its (transitive) dependencies, or if an
   attribute calls another registered attribute's method without declaring it
   as a dependency.

A missing dependency would silently reuse a stale value — the one failure mode
fine-grained fingerprints must never have.  The remaining tests pin the
fingerprint semantics (each declared knob invalidates exactly its dependents)
and the three reuse policies.
"""

import ast
import inspect

import pytest

from dreamer.configs import config
from dreamer.utils.storage import attribute_fingerprints as af
from dreamer.utils.storage import attribute_registry as ar
from dreamer.utils.storage import trajectory_attributes as ta
from dreamer.utils.storage.attribute_fingerprints import (
    ATTRIBUTE_META,
    EXEMPT_KNOBS,
    TIER1,
    TIER1_ATTRIBUTES,
    attribute_fingerprint,
    stale_attributes,
    tier1_fingerprint,
    tier1_is_fresh,
)

#: Instance state that stands for a config knob / per-trajectory input.
STATE_KNOBS = {
    "_depth": "@depth",
    "_walk_type": af.WALK_TYPE_KNOB,
    "_constant_resolution": "search.CONSTANT_NO_DIGITS_HIGH_RES",
    "_high_res_constant": "search.CONSTANT_NO_DIGITS_HIGH_RES",
}


# ---------------------------------------------------------------------------
# Static scan
# ---------------------------------------------------------------------------

def _scan_handler():
    """``{method: (knobs, state_knobs, called_members)}`` for the handler class."""
    cls = ast.parse(inspect.getsource(ta.TrajectoryAttributesHandler)).body[0]
    out = {}
    for fn in cls.body:
        if not isinstance(fn, ast.FunctionDef):
            continue
        knobs, state, calls = set(), set(), set()
        for node in ast.walk(fn):
            if not isinstance(node, ast.Attribute):
                continue
            v = node.value
            if isinstance(v, ast.Name) and v.id.endswith("_config"):
                knobs.add(f"{v.id[: -len('_config')]}.{node.attr}")
            elif isinstance(v, ast.Attribute) and isinstance(v.value, ast.Name) and v.value.id == "config":
                knobs.add(f"{v.attr}.{node.attr}")
            elif isinstance(v, ast.Name) and v.id == "self":
                calls.add(node.attr)
                if node.attr in STATE_KNOBS:
                    state.add(STATE_KNOBS[node.attr])
        out[fn.name] = (knobs, state, calls)
    return out


def _scan_registry():
    """``{attribute: set of handler members its registry lambda touches}``."""
    tree = ast.parse(inspect.getsource(ar))
    for node in ast.walk(tree):
        if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", None) == "ATTRIBUTE_REGISTRY":
            mapping = node.value
            break
    else:
        raise AssertionError("ATTRIBUTE_REGISTRY not found")
    out = {}
    for key, value in zip(mapping.keys, mapping.values):
        members = {
            n.attr for n in ast.walk(value)
            if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "h"
        }
        out[key.value] = members
    return out


HANDLER = _scan_handler()
REGISTRY = _scan_registry()
# Mangled private helpers (``self.__get``) appear as ``__get`` in source.
METHODS = set(HANDLER)


def _closure(members):
    """Transitive (knobs, members) reached from *members*."""
    knobs, seen, stack = set(), set(), list(members)
    while stack:
        m = stack.pop()
        if m in STATE_KNOBS:
            knobs.add(STATE_KNOBS[m])
        if m in seen or m not in METHODS:
            continue
        seen.add(m)
        k, s, calls = HANDLER[m]
        knobs |= k | s
        stack.extend(calls)
    # Built in __init__ / from_cmf: walk type and depth come from config there.
    return knobs, seen


def _declared(name, _seen=None):
    """Knobs + attributes covered by *name*'s declaration, transitively."""
    _seen = _seen or set()
    meta = ATTRIBUTE_META[name]
    knobs = set(meta.config) | ({"@depth"} if meta.uses_depth else set())
    attrs = {name}
    for d in meta.deps:
        if d in _seen:
            continue
        _seen.add(d)
        k, a = _declared(d, _seen)
        knobs |= k
        attrs |= a
    if name == TIER1:
        attrs |= set(TIER1_ATTRIBUTES)
    return knobs, attrs


#: Public handler method that "is" each registry attribute (for dependency checks).
PRIMARY_METHOD = {
    name: sorted(m for m in members if m in METHODS and not m.startswith("_"))[0]
    for name, members in REGISTRY.items()
    if any(m in METHODS and not m.startswith("_") for m in members)
}


# ---------------------------------------------------------------------------
# 1. The dependency test
# ---------------------------------------------------------------------------

class TestDependencyDeclarations:
    def test_every_registry_attribute_is_declared(self):
        missing = sorted(set(ar.ATTRIBUTE_REGISTRY) - set(ATTRIBUTE_META))
        assert not missing, f"attributes without a dependency declaration: {missing}"

    def test_declared_dependencies_exist(self):
        for name, meta in ATTRIBUTE_META.items():
            for d in meta.deps:
                assert d in ATTRIBUTE_META, f"{name} depends on unknown {d!r}"

    def test_code_reads_are_declared(self):
        """Every knob / depth / walk-type read reachable from an attribute is declared by it or one of its dependencies
        (minus justified exemptions); else a stale value is reused.  One loop over all attributes, all offenders listed."""
        problems = {}
        for name in sorted(REGISTRY):
            code_knobs, _ = _closure(REGISTRY[name])
            declared, _ = _declared(name)
            undeclared = sorted(k for k in code_knobs - declared if k not in EXEMPT_KNOBS)
            if undeclared:
                problems[name] = undeclared
        assert not problems, (
            f"attributes read knobs they do not declare (directly or via deps) in "
            f"attribute_fingerprints.ATTRIBUTE_META — a stale value would be reused: {problems}"
        )

    def test_attribute_calls_are_declared_dependencies(self):
        """An attribute whose code calls another registered attribute's method declares it as a (transitive) dependency,
        unless a declared dependency's own code already runs that method (e.g. ``delta()`` via ``tier1``)."""
        problems = []
        for name in sorted(REGISTRY):
            _, reached = _closure(REGISTRY[name])
            _, declared_attrs = _declared(name)
            covered = set()
            for dep in declared_attrs - {name}:
                covered |= _closure(REGISTRY.get(dep, set()))[1]
            own = PRIMARY_METHOD.get(name)
            for other, method in PRIMARY_METHOD.items():
                if other == name or method == own or method not in reached or method in covered:
                    continue
                if other not in declared_attrs:
                    problems.append(f"{name!r} uses {other!r} (via {method}()) but does not depend on it")
        assert not problems, problems

    def test_exemptions_are_justified(self):
        for knob, why in EXEMPT_KNOBS.items():
            assert len(why) > 40, f"exemption for {knob} needs a real justification"

    def test_scan_sees_known_reads(self):
        """Guard the scanner itself: known reads must be detected (else every
        other test here passes vacuously)."""
        knobs, reached = _closure(REGISTRY["delta"])
        assert "search.LIMIT_DIFF_ERROR_BOUND" in knobs and "@depth" in knobs
        assert "search.MAX_CONSTANT_RESOLUTION" in knobs
        _, reached = _closure(REGISTRY["delta_prediction"])
        assert {"gcd_slope", "sorted_eigenvalues"} <= reached


# ---------------------------------------------------------------------------
# 2. Fingerprint semantics
# ---------------------------------------------------------------------------

def _bump(monkeypatch, knob):
    section, name = knob.split(".", 1)
    sec = getattr(config, section)
    cur = getattr(sec, name)
    if isinstance(cur, bool):
        new = not cur
    elif isinstance(cur, (int, float)):
        new = cur * 2 + 1
    elif isinstance(cur, tuple):
        new = tuple(x * 2 + 1 for x in cur) if cur else (1,)       # an empty tuple (a knob that is off) gets a value
    else:
        new = f"{cur}-changed"
    monkeypatch.setattr(sec, name, new)


class TestFingerprints:
    def test_tier1_knob_invalidates_tier1_and_dependents_only(self, monkeypatch):
        """Each Tier-1 knob changes the fingerprint of tier1 and its dependents, and (except walk type) leaves the
        spectral / recurrence attributes untouched.  One loop over all Tier-1 knobs, each bumped in isolation."""
        base = {n: attribute_fingerprint(n, 1000) for n in ATTRIBUTE_META}
        for knob in ATTRIBUTE_META[TIER1].config:
            with monkeypatch.context() as m:
                _bump(m, knob)
                after = {n: attribute_fingerprint(n, 1000) for n in ATTRIBUTE_META}
            changed = {n for n in base if base[n] != after[n]}
            if knob in af.KEEP_STORED_KNOBS:          # by design: stored rows are kept (only an explicit rerun)
                assert not changed, knob
                continue
            assert TIER1 in changed and "delta_prediction" in changed, knob
            if knob != af.WALK_TYPE_KNOB:
                assert "eigenvalues" not in changed and "order" not in changed, knob

    def test_dependency_change_propagates_through_a_chain(self, monkeypatch):
        """If (b)'s inputs change while (a)'s own inputs do not, (a) is still
        recomputed: fp(a) contains fp(b).  Checked along the full chain
        tier1 → gcd_slope → delta_prediction → approximated_digits_per_step →
        convergence_rate, and via stale_attributes on a stored row."""
        monkeypatch.setattr(config.system, "REUSE_POLICY", "strict")
        chain = ["gcd_slope", "delta_prediction", "approximated_digits_per_step", "convergence_rate"]
        row = {n: 1.0 for n in chain}
        row["fingerprints"] = {n: attribute_fingerprint(n, 1000) for n in chain}
        assert stale_attributes(row, chain, 1000) == []
        # convergence_rate declares no knob of its own; only tier1 (at the root) changes.
        assert ATTRIBUTE_META["convergence_rate"].config == ()
        _bump(monkeypatch, "search.DEPTH_CONVERGENCE_THRESHOLD")
        assert stale_attributes(row, chain, 1000) == chain

    def test_analysis_stage_depth_invalidates_tier1_rows(self, monkeypatch):
        """R85: with a separate analysis depth (``analysis.IDENTIFICATION_*`` set, applied to the identification
        knobs by ``analysis_identification_depth``) the analysis rows carry another Tier-1 fingerprint and are
        recomputed — never reused — by the search; with the defaults (None = the search's depth) they are fresh for the
        search. The analysis knobs are not Tier-1 knobs themselves (the search's rows must not depend on them)."""
        from dreamer.configs.analysis import analysis_identification_depth
        monkeypatch.setattr(config.system, "REUSE_POLICY", "strict")
        with analysis_identification_depth():
            row = {"delta": 0.1, "config_fingerprint": tier1_fingerprint(1000)}
        assert tier1_is_fresh(row, 1000)
        monkeypatch.setattr(config.analysis, "IDENTIFICATION_DEPTH_LADDER", (600, 1200, 2400))
        monkeypatch.setattr(config.analysis, "IDENTIFICATION_REQUIRED_DIGITS", 600)
        with analysis_identification_depth():
            row = {"delta": 0.1, "config_fingerprint": tier1_fingerprint(1000)}
        assert not tier1_is_fresh(row, 1000)
        assert not any(k.startswith("analysis.") for k in ATTRIBUTE_META[TIER1].config)
        base = tier1_fingerprint(1000)
        monkeypatch.setattr(config.analysis, "IDENTIFICATION_DEPTH_LADDER", (100, 200))
        assert tier1_fingerprint(1000) == base

    def test_walk_type_invalidates_spectral(self, monkeypatch):
        before = attribute_fingerprint("eigenvalues", 1000)
        _bump(monkeypatch, af.WALK_TYPE_KNOB)
        assert attribute_fingerprint("eigenvalues", 1000) != before

    def test_depth_only_matters_where_used(self):
        assert tier1_fingerprint(1000) != tier1_fingerprint(800)
        assert attribute_fingerprint("eigenvalues", 1000) == attribute_fingerprint("eigenvalues", 800)
        assert attribute_fingerprint("delta_prediction", 1000) != attribute_fingerprint("delta_prediction", 800)

    def test_exempt_knob_changes_nothing(self, monkeypatch):
        from dreamer.utils.storage.attribute_fingerprints import EXEMPT_KNOBS
        before = {n: attribute_fingerprint(n, 1000) for n in ATTRIBUTE_META}
        for knob in EXEMPT_KNOBS:
            _bump(monkeypatch, knob)
        assert before == {n: attribute_fingerprint(n, 1000) for n in ATTRIBUTE_META}

    def test_version_bump_invalidates_dependents(self, monkeypatch):
        before_ep = attribute_fingerprint("eigenvalue_errors", 1000)
        before_gcd = attribute_fingerprint("gcd_slope", 1000)
        meta = ATTRIBUTE_META["eigenvalues"]
        monkeypatch.setitem(ATTRIBUTE_META, "eigenvalues", af.AttributeMeta(
            config=meta.config, deps=meta.deps, uses_depth=meta.uses_depth, version=meta.version + 1,
        ))
        assert attribute_fingerprint("eigenvalue_errors", 1000) != before_ep
        assert attribute_fingerprint("gcd_slope", 1000) == before_gcd

    def test_undeclared_attribute_depends_on_everything(self, monkeypatch):
        before = attribute_fingerprint("my_runtime_attr", 1000)
        monkeypatch.setattr(config.search, "SA_PATIENCE", config.search.SA_PATIENCE + 1)
        assert attribute_fingerprint("my_runtime_attr", 1000) != before


# ---------------------------------------------------------------------------
# 3. Reuse policy
# ---------------------------------------------------------------------------

def _row(depth=1000, **extra):
    fps = {n: attribute_fingerprint(n, depth) for n in ("eigenvalues", "gcd_slope")}
    return {"delta": 1.0, "config_fingerprint": tier1_fingerprint(depth),
            "eigenvalues": ["1"], "gcd_slope": 0.5, "fingerprints": fps, **extra}


class TestReusePolicy:
    def test_strict(self, monkeypatch):
        monkeypatch.setattr(config.system, "REUSE_POLICY", "strict")
        row = _row()
        assert tier1_is_fresh(row, 1000) and not tier1_is_fresh(row, 900)
        assert stale_attributes(row, ["eigenvalues", "gcd_slope", "spectral_gap"], 1000) == ["spectral_gap"]
        _bump(monkeypatch, "search.LIMIT_DIFF_ERROR_BOUND")
        assert not tier1_is_fresh(row, 1000)
        # gcd_slope depends on tier1 → stale; eigenvalues does not → reused.
        assert stale_attributes(row, ["eigenvalues", "gcd_slope"], 1000) == ["gcd_slope"]

    def test_keep(self, monkeypatch):
        monkeypatch.setattr(config.system, "REUSE_POLICY", "keep")
        row = _row()
        _bump(monkeypatch, "search.LIMIT_DIFF_ERROR_BOUND")
        assert tier1_is_fresh(row, 1000)
        assert stale_attributes(row, ["eigenvalues", "gcd_slope", "spectral_gap"], 1000) == ["spectral_gap"]

    def test_recompute_ignores_earlier_runs_only(self, monkeypatch):
        """'recompute' folds the run id into every fingerprint: rows written in an
        earlier run are stale, rows written in this run (same id) are reused."""
        monkeypatch.setattr(config.system, "REUSE_POLICY", "strict")
        old_row = _row()                                  # written by an earlier run
        monkeypatch.setattr(config.system, "REUSE_POLICY", "recompute")
        monkeypatch.setattr(config.system, "RUN_ID", "run-B")
        assert not tier1_is_fresh(old_row, 1000)
        assert stale_attributes(old_row, ["eigenvalues"], 1000) == ["eigenvalues"]
        this_run = _row()                                 # written during run-B
        assert tier1_is_fresh(this_run, 1000)
        assert stale_attributes(this_run, ["eigenvalues"], 1000) == []
        monkeypatch.setattr(config.system, "RUN_ID", "run-C")
        assert not tier1_is_fresh(this_run, 1000)         # next run: stale again

    def test_missing_record_and_error_entries(self, monkeypatch):
        monkeypatch.setattr(config.system, "REUSE_POLICY", "strict")
        assert not tier1_is_fresh(None, 1000)
        assert stale_attributes(None, ["eigenvalues"], 1000) == ["eigenvalues"]
        row = _row()
        row.pop("gcd_slope")
        row["gcd_slope_error"] = "boom"
        assert stale_attributes(row, ["gcd_slope"], 1000) == []  # same fp → error is final

    def test_invalid_policy(self, monkeypatch):
        monkeypatch.setattr(config.system, "REUSE_POLICY", "sometimes")
        with pytest.raises(ValueError):
            tier1_is_fresh({}, 1000)


def test_exact_eigenvalues_outdate_main_v2_rows():
    """Rows written by main's numeric pFq eigenvalues (v2, PR #23) differ from the exact-polynomial ones of R2 (v3), and
    Meijer-G rows of the symbolic default differ from its exact ones (v4, R55), so the spectral attributes carry a newer
    version and those rows are recomputed."""
    from dreamer.utils.storage.attribute_fingerprints import ATTRIBUTE_META
    assert ATTRIBUTE_META["eigenvalues"].version == 4


# ---------------------------------------------------------------------------
# 4. Rows identified deeper than the current settings stay fresh (R85 scope 3)
# ---------------------------------------------------------------------------
#
# User 2026-12-23: "REQUIRED_DIGITS should not make rows invalidated if they were computed for a deeper depth than what
# will be computed now: bigger delta = more accuracy."

OLD_LADDER, OLD_DIGITS = (1000, 2000, 4000), 1000      # the kite job of 2026-12-15 (δ at 1250, digits at the fit depth)
NEW_LADDER, NEW_DIGITS = (800, 1600, 3200), 800        # R85 scope 1–3 (δ at 1000, digits at the fit depth)


LOW_PRECISION = "low precision identification"


def _depth_row(monkeypatch, ladder, digits, identified=True, depth=1000, walk_type=None, at="fit", reason=None):
    """A stored Tier-1 row written under ``DEPTH_LADDER = ladder`` / ``REQUIRED_DIGITS = digits`` /
    ``REQUIRED_DIGITS_AT = at`` (config restored).  ``identify_reason``: *reason*, by default 'identified' for an
    identified row and 'low precision identification' (the only unidentified reason the dominance rule covers) for
    an unidentified one."""
    if reason is None:
        reason = "identified" if identified else LOW_PRECISION
    with monkeypatch.context() as m:
        m.setattr(config.identification, "DEPTH_LADDER", tuple(ladder))
        m.setattr(config.identification, "REQUIRED_DIGITS", digits)
        m.setattr(config.identification, "REQUIRED_DIGITS_AT", at)
        fp = tier1_fingerprint(depth, walk_type)
        return {"delta": 0.2 if identified else float("-inf"), "identified": identified, "identify_reason": reason,
                "config_fingerprint": str(fp), "tier1_depth": fp.depth_record()}


@pytest.fixture
def new_depth(monkeypatch):
    """Strict policy, current settings = R85 scope 1–3 (digits counted at the fit depth)."""
    monkeypatch.setattr(config.system, "REUSE_POLICY", "strict")
    monkeypatch.setattr(config.identification, "DEPTH_LADDER", NEW_LADDER)
    monkeypatch.setattr(config.identification, "REQUIRED_DIGITS", NEW_DIGITS)
    monkeypatch.setattr(config.identification, "REQUIRED_DIGITS_AT", "fit")


class TestDeeperRowsStayFresh:
    def test_row_records_its_depth_knobs(self, monkeypatch, new_depth):
        """The Tier-1 fingerprint carries the knob values a row needs to be compared later: the ladder, the required
        digits and the fingerprint of every other Tier-1 input (the base)."""
        rec = tier1_fingerprint(1000).depth_record()
        assert rec["depth_ladder"] == list(NEW_LADDER) and rec["required_digits"] == NEW_DIGITS
        assert rec["required_digits_at"] == "fit"
        assert isinstance(rec["base_fingerprint"], str) and len(rec["base_fingerprint"]) == 16

    def test_base_ignores_only_the_depth_knobs(self, monkeypatch, new_depth):
        """The base fingerprint does not change with the ladder / required digits, and does change with every other
        Tier-1 knob and with the walk depth."""
        base = tier1_fingerprint(1000).base
        for knob, value in (("identification.DEPTH_LADDER", OLD_LADDER), ("identification.REQUIRED_DIGITS", 1000),
                            ("identification.REQUIRED_DIGITS_AT", "delta")):
            with monkeypatch.context() as m:
                m.setattr(config.identification, knob.split(".")[1], value)
                assert tier1_fingerprint(1000).base == base
        for knob in ATTRIBUTE_META[TIER1].config:
            if knob in af.DEPTH_KNOBS or knob in af.KEEP_STORED_KNOBS:
                continue
            with monkeypatch.context() as m:
                _bump(m, knob)
                assert tier1_fingerprint(1000).base != base, knob
        assert tier1_fingerprint(900).base != base

    def test_fingerprint_is_still_a_plain_string(self, new_depth):
        """It compares, hashes and serialises like the stored hex string, and survives pickling (pool workers)."""
        import json
        import pickle
        fp = tier1_fingerprint(1000)
        assert fp == str(fp) and hash(fp) == hash(str(fp))
        assert json.loads(json.dumps({"fp": fp}))["fp"] == str(fp)
        back = pickle.loads(pickle.dumps(fp))
        assert back == fp and back.base == fp.base and back.depth_record() == fp.depth_record()

    def test_kite_rows_are_fresh_under_the_new_defaults(self, monkeypatch, new_depth):
        """(1000, 2000, 4000) / 1000 rows — identified and not — are fresh under (800, 1600, 3200) / 800."""
        for identified in (True, False):
            row = _depth_row(monkeypatch, OLD_LADDER, OLD_DIGITS, identified=identified)
            assert row["config_fingerprint"] != tier1_fingerprint(1000)
            assert tier1_is_fresh(row, 1000), identified

    def test_shallower_rows_stay_stale(self, monkeypatch, new_depth):
        """A shallower ladder (any rung) or fewer required digits → stale."""
        for ladder, digits in (((600, 1200, 2400), 600), ((800, 1600, 3200), 600), ((600, 1600, 3200), 800),
                               ((800, 1600, 3000), 800), ((1000, 2000, 4000), 700)):
            row = _depth_row(monkeypatch, ladder, digits)
            assert not tier1_is_fresh(row, 1000), (ladder, digits)

    def test_more_digits_on_the_same_ladder(self, monkeypatch, new_depth):
        """Same ladder, more required digits: an identified row holds more digits (fresh); an unidentified one may
        have missed a form that holds the current, lower bar (stale)."""
        assert tier1_is_fresh(_depth_row(monkeypatch, NEW_LADDER, 1000, identified=True), 1000)
        assert not tier1_is_fresh(_depth_row(monkeypatch, NEW_LADDER, 1000, identified=False), 1000)

    def test_unidentified_needs_a_bar_no_stricter_per_step(self, monkeypatch, new_depth):
        """An unidentified row is fresh only when its required digits per fit step are ≤ the current ones at every
        rung (then a form passing the current bar would have passed the row's bar too)."""
        assert tier1_is_fresh(_depth_row(monkeypatch, (1000, 2000, 4000), 900, identified=False), 1000)
        assert tier1_is_fresh(_depth_row(monkeypatch, (1000, 2000, 4000), 1000, identified=False), 1000)
        assert not tier1_is_fresh(_depth_row(monkeypatch, (1000, 2000, 4000), 1100, identified=False), 1000)
        assert tier1_is_fresh(_depth_row(monkeypatch, (1000, 2000, 4000), 1100, identified=True), 1000)

    def test_rung_count(self, monkeypatch, new_depth):
        """More rungs (each of the current rungs matched) → fresh; fewer rungs → stale."""
        assert tier1_is_fresh(_depth_row(monkeypatch, (800, 1600, 3200, 6400), 800, identified=False), 1000)
        assert not tier1_is_fresh(_depth_row(monkeypatch, (800, 1600), 800), 1000)

    def test_any_other_difference_keeps_it_stale(self, monkeypatch, new_depth):
        """A deeper row is stale when any other Tier-1 input differs: another knob, the walk depth, the walk type,
        DELTA_DEPTH_FACTOR, or the Tier-1 code version."""
        row = _depth_row(monkeypatch, OLD_LADDER, OLD_DIGITS)
        assert tier1_is_fresh(row, 1000)
        assert not tier1_is_fresh(row, 900)
        assert not tier1_is_fresh(_depth_row(monkeypatch, OLD_LADDER, OLD_DIGITS, walk_type=2), 1000, walk_type=1)
        for knob in ("identification.DELTA_DEPTH_FACTOR", "search.LIMIT_DIFF_ERROR_BOUND"):
            with monkeypatch.context() as m:
                _bump(m, knob)
                assert not tier1_is_fresh(row, 1000), knob
        meta = ATTRIBUTE_META[TIER1]
        monkeypatch.setitem(ATTRIBUTE_META, TIER1, af.AttributeMeta(
            config=meta.config, deps=meta.deps, uses_depth=meta.uses_depth, version=meta.version + 1))
        assert not tier1_is_fresh(row, 1000)

    def test_rows_without_recorded_knobs_stay_strict(self, monkeypatch, new_depth):
        """Rows written before the knob values were stored carry only the hash: compared strictly."""
        row = _depth_row(monkeypatch, OLD_LADDER, OLD_DIGITS)
        row.pop("tier1_depth")
        assert not tier1_is_fresh(row, 1000)
        row["tier1_depth"] = {"depth_ladder": None}                  # malformed → strict, no crash
        assert not tier1_is_fresh(row, 1000)

    def test_plain_string_current_fingerprint_is_strict(self, monkeypatch, new_depth):
        """A caller passing a bare hex string (no knob values) gets the strict comparison."""
        row = _depth_row(monkeypatch, OLD_LADDER, OLD_DIGITS)
        assert not af.tier1_record_fresh(row, str(tier1_fingerprint(1000)))
        assert af.tier1_record_fresh(row, tier1_fingerprint(1000))

    def test_policies(self, monkeypatch, new_depth):
        """'keep' unchanged; 'recompute' still ignores rows of earlier runs, deeper or not, and reuses this run's
        deeper rows."""
        old = _depth_row(monkeypatch, OLD_LADDER, OLD_DIGITS)
        monkeypatch.setattr(config.system, "REUSE_POLICY", "recompute")
        monkeypatch.setattr(config.system, "RUN_ID", "run-B")
        assert not tier1_is_fresh(old, 1000)
        this_run = _depth_row(monkeypatch, OLD_LADDER, OLD_DIGITS)
        assert tier1_is_fresh(this_run, 1000)
        monkeypatch.setattr(config.system, "REUSE_POLICY", "keep")
        assert tier1_is_fresh({"delta": 0.1}, 1000)

    def test_attribute_report_counts_deeper_rows_fresh(self, monkeypatch, new_depth, tmp_path):
        """The stored-attribute report applies the same rule."""
        import json
        from dreamer.utils.storage.attribute_report import attribute_report
        row = _depth_row(monkeypatch, OLD_LADDER, OLD_DIGITS)
        row.update(trajectory_id="t", constant="pi", walk_depth=1000, walk_type=1)
        shallow = _depth_row(monkeypatch, (600, 1200, 2400), 600)
        shallow.update(trajectory_id="u", constant="pi", walk_depth=1000, walk_type=1)
        (tmp_path / "s.jsonl").write_text(json.dumps(row) + "\n" + json.dumps(shallow) + "\n")
        rep = attribute_report(str(tmp_path), attributes=[])
        assert rep[TIER1]["fresh"] == 1 and rep[TIER1]["stale"] == 1


DEFAULT_LADDER, DEFAULT_DIGITS = (800, 1600, 3200), 1000     # R85 scope 4 defaults: 1000 digits at the δ depth 1000


@pytest.fixture
def delta_defaults(monkeypatch):
    """Strict policy, current settings = the R85 defaults (digits counted at the δ depth)."""
    monkeypatch.setattr(config.system, "REUSE_POLICY", "strict")
    monkeypatch.setattr(config.identification, "DEPTH_LADDER", DEFAULT_LADDER)
    monkeypatch.setattr(config.identification, "REQUIRED_DIGITS", DEFAULT_DIGITS)
    monkeypatch.setattr(config.identification, "REQUIRED_DIGITS_AT", "delta")


class TestWhereDigitsAreCounted:
    """R85 scope 4 (user 2026-12-23: "I approve you recommendation (read at 1000). [...] this method should be
    configurable"): ``REQUIRED_DIGITS_AT`` ('fit' = at the fit depth N, 'delta' = at the δ depth round(1.25·N)) is a
    depth knob: stored in ``tier1_depth``, outside the base, and compared by :func:`depth_dominates`:

    * identified row — the form holds R' at the row's counting depth, and its digits at the δ depth exceed those at N
      (held-out gain check), so a 'fit' row with R' ≥ R satisfies a 'delta' bar R; a 'delta' row says nothing about
      its digits at N → stale under a 'fit' bar (strict);
    * unidentified row — at every current rung i the row counted at a depth C'_i ≥ C_i and its bar per counted step is
      not stricter, R'·C_i ≤ R·C'_i (the rule of scope 3 with the counting depths in place of the fit depths)."""

    def test_default_records_delta(self, delta_defaults):
        rec = tier1_fingerprint(1000).depth_record()
        assert rec["required_digits_at"] == "delta" and rec["required_digits"] == 1000

    def test_kite_rows_are_fresh_under_the_defaults(self, monkeypatch, delta_defaults):
        """(1000, 2000, 4000) / 1000 at the fit depth (the kite job): 1000 digits at depth 1000 ≥ 1000 digits at the
        δ depth 1000 — fresh, identified or not."""
        for identified in (True, False):
            row = _depth_row(monkeypatch, OLD_LADDER, OLD_DIGITS, identified=identified, at="fit")
            assert tier1_is_fresh(row, 1000), identified

    def test_scope3_rows_under_the_defaults(self, monkeypatch, delta_defaults):
        """(800, …) / 800 at the fit depth (written by scope 3): too few digits for an identified row (800 < 1000);
        an unidentified one counted at 800 < 1000 → stale."""
        for identified in (True, False):
            assert not tier1_is_fresh(_depth_row(monkeypatch, NEW_LADDER, 800, identified=identified), 1000)

    def test_fit_row_with_enough_digits(self, monkeypatch, delta_defaults):
        """(800, …) / 1000 at the fit depth: identified → fresh (1000 at 800 ⇒ more at 1000); unidentified → stale
        (its bar was counted at 800, shallower than the current 1000: a form with 1000 digits at 1000 but fewer at
        800 is identified now)."""
        assert tier1_is_fresh(_depth_row(monkeypatch, NEW_LADDER, 1000, identified=True), 1000)
        assert not tier1_is_fresh(_depth_row(monkeypatch, NEW_LADDER, 1000, identified=False), 1000)

    def test_delta_rows(self, monkeypatch, delta_defaults):
        """Same mode: the rule of scope 3 (deeper ladder, R' ≥ R; unidentified: bar per step not stricter)."""
        for identified in (True, False):
            assert tier1_is_fresh(_depth_row(monkeypatch, DEFAULT_LADDER, 1000, identified, at="delta"), 1000)
            assert tier1_is_fresh(_depth_row(monkeypatch, OLD_LADDER, 1250, identified, at="delta"), 1000)
            assert not tier1_is_fresh(_depth_row(monkeypatch, DEFAULT_LADDER, 900, identified, at="delta"), 1000)
        assert tier1_is_fresh(_depth_row(monkeypatch, DEFAULT_LADDER, 1100, True, at="delta"), 1000)
        assert not tier1_is_fresh(_depth_row(monkeypatch, DEFAULT_LADDER, 1100, False, at="delta"), 1000)

    def test_delta_row_under_a_fit_bar(self, monkeypatch, new_depth):
        """Current (800, …) / 800 at the fit depth: an identified 'delta' row (1000 at 1000) may hold < 800 at 800 →
        stale; unidentified (bar 1000 at 1000 vs 800 at 800: the same per step, counted deeper) → fresh."""
        assert not tier1_is_fresh(_depth_row(monkeypatch, DEFAULT_LADDER, 1000, True, at="delta"), 1000)
        assert tier1_is_fresh(_depth_row(monkeypatch, DEFAULT_LADDER, 1000, False, at="delta"), 1000)

    def test_rows_without_the_mode_were_counted_at_the_fit_depth(self, monkeypatch, delta_defaults):
        """Rows written by scope 3 (34a697e) store no mode: they were counted at the fit depth."""
        row = _depth_row(monkeypatch, OLD_LADDER, OLD_DIGITS, identified=False)
        row["tier1_depth"].pop("required_digits_at")
        assert tier1_is_fresh(row, 1000)
        row = _depth_row(monkeypatch, NEW_LADDER, 1000, identified=False)
        row["tier1_depth"].pop("required_digits_at")
        assert not tier1_is_fresh(row, 1000)

    def test_unknown_mode_is_strict(self, monkeypatch, delta_defaults):
        row = _depth_row(monkeypatch, OLD_LADDER, OLD_DIGITS)
        row["tier1_depth"]["required_digits_at"] = "elsewhere"
        assert not tier1_is_fresh(row, 1000)

    def test_counting_depths_follow_the_delta_factor(self):
        """depth_dominates uses round(factor·N) as the pipeline does."""
        stored = {"depth_ladder": [1000], "required_digits": 1000, "required_digits_at": "fit"}
        assert af.depth_dominates(stored, (800,), 1000, False, required_digits_at="delta", delta_depth_factor=1.25,
                                  identify_reason=LOW_PRECISION)
        assert not af.depth_dominates(stored, (800,), 1000, False, required_digits_at="delta",
                                      delta_depth_factor=1.5, identify_reason=LOW_PRECISION)
        assert af.depth_dominates(stored, (800,), 1000, True, required_digits_at="delta", delta_depth_factor=1.5)


def test_dto_round_trips_tier1_depth():
    """``TrajectoryDTO`` keeps the recorded knob values as a core field (JSON line and back)."""
    import json
    from dreamer.utils.storage.dtos import TrajectoryDTO
    rec = {"base_fingerprint": "0123456789abcdef", "depth_ladder": [800, 1600, 3200], "required_digits": 800}
    dto = TrajectoryDTO(trajectory_id="t", cmf_id="c", shard_id="s", constant="pi", start_point=(0,),
                        direction=(1,), config_fingerprint="f", tier1_depth=rec)
    back = TrajectoryDTO.from_dict(json.loads(dto.to_json_line()))
    assert back.tier1_depth == rec and "tier1_depth" not in back.extra


class TestOnlyLowPrecisionRowsDominate:
    """Review 2026-12-23, finding 4: the digit-bar argument of :func:`depth_dominates` for an unidentified row covers
    only ``low precision identification`` (no form held the bar).  Other unidentified outcomes (a singular step between
    the current δ depth and the row's deeper walk, a held-out failure, no convergence, no form, a frozen walk…) do not
    improve steadily with depth: such rows are compared strictly.  Cases from the review's ``r85_dominance.py``."""

    OTHER_REASONS = ("walk failed", "frozen walk", "held-out check failed", "not converging", "no form",
                     "sub-exponential convergence (top eigenvalue tie)", None)

    def test_reason_constant_matches_the_pipeline(self):
        from dreamer.utils.identification.pipeline import Reason
        assert af.LOW_PRECISION_REASON == Reason.LOW_PRECISION.value == LOW_PRECISION

    @pytest.mark.parametrize("ladder, at", [((1600, 3200, 6400), "delta"), (OLD_LADDER, "fit")])
    def test_low_precision_rows_of_a_deeper_ladder_stay_fresh(self, monkeypatch, delta_defaults, ladder, at):
        row = _depth_row(monkeypatch, ladder, 1000, identified=False, at=at, reason=LOW_PRECISION)
        assert tier1_is_fresh(row, 1000)

    @pytest.mark.parametrize("reason", OTHER_REASONS)
    @pytest.mark.parametrize("ladder, at", [((1600, 3200, 6400), "delta"), (OLD_LADDER, "fit")])
    def test_other_unidentified_rows_are_strict(self, monkeypatch, delta_defaults, ladder, at, reason):
        row = _depth_row(monkeypatch, ladder, 1000, identified=False, at=at, reason=reason)
        if reason is None:
            row.pop("identify_reason")
        assert not tier1_is_fresh(row, 1000), reason
        stored = row["tier1_depth"]
        assert not af.depth_dominates(stored, DEFAULT_LADDER, 1000, False, required_digits_at="delta",
                                      identify_reason=reason)

    @pytest.mark.parametrize("reason", OTHER_REASONS)
    def test_same_fingerprint_is_still_fresh(self, monkeypatch, delta_defaults, reason):
        """The strict comparison is unchanged: a row written under the current settings is fresh whatever its
        reason."""
        row = _depth_row(monkeypatch, DEFAULT_LADDER, DEFAULT_DIGITS, identified=False, at="delta", reason=reason)
        assert tier1_is_fresh(row, 1000)

    @pytest.mark.parametrize("ladder, at", [((1600, 3200, 6400), "delta"), (OLD_LADDER, "fit")])
    def test_identified_rows_of_a_deeper_ladder_stay_fresh(self, monkeypatch, delta_defaults, ladder, at):
        """An identified row: its form held ≥ R digits and its δ was read deeper (user 2026-12-23: "bigger delta =
        more accuracy")."""
        assert tier1_is_fresh(_depth_row(monkeypatch, ladder, 1000, identified=True, at=at), 1000)
