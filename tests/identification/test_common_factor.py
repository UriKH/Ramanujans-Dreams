"""Common-factor cells (``dreamer.utils.identification.common_factor``, ledger R95).

Same-level forms whose P = p·a and Q = q·a share a large factor have a much smaller reduced denominator, so a better δ;
the plain relation lattice returns the short members of the level and finds them only by chance.  The cells measure
the common-factor structure from the walk column itself (no CMF assumption) and run one relation LLL inside each
cell's lattice Λ = {v : v·a ≡ 0 (mod M_cell)}.  Investigation: ``context/investigations/search_speed/
r95_highgcd_forms/README.md`` ("Follow-up … part 2", arm ``lampc``).

Tests: the structure test (Lemma 1), the exact cell lattice (Lemma 2), the gate, the guard against Λ vectors that are
exact column dependences (the ZeroDivisionError of R37's branch 08b0e76), the setting off (identical rows, never
called, the fingerprint unchanged) and on (fingerprint changes), and a known trajectory whose better form is found.
"""
import math
import random

import pytest
import sympy as sp

from dreamer.utils.identification import common_factor as cf
from dreamer.utils.identification import lattice as lt
from dreamer.utils.identification import pipeline as pl
from dreamer.utils.identification.scoring import IntegerColumn


def _primes(lo, hi):
    return list(sp.primerange(lo, hi))


def _block(lo, digits=200):
    """Product of consecutive primes from ``lo`` with at least ``digits`` digits."""
    M, p, d = 1, lo, 0.0
    while d < digits:
        p = sp.nextprime(p)
        M *= p
        d += math.log10(p)
    return M


def _planted(k, vecs, M, rng, size=3000):
    """A content-free column a (entries ≈ 10^size) with v·a ≡ 0 (mod M) for each v in ``vecs`` (first r coordinates of
    the vecs form an identity, so the system is solved for a_1 … a_r).  Every other entry is random."""
    r = len(vecs)
    while True:
        tail = [rng.randrange(M) for _ in range(k - r)]
        head = [(-sum(v[r + j] * tail[j] for j in range(k - r))) % M for v in vecs]
        res = head + tail
        a = [x + M * rng.randrange(10 ** size // M) for x in res]
        if math.gcd(*a) == 1:
            return a


class TestStructureTest:
    """Lemma 1: short kernel vectors of a mod M that cannot be chance (expected count < α under 'a mod M uniform')."""

    def test_planted_structure_is_found(self):
        rng = random.Random(1)
        M = _block(1000)
        vecs = [[1, 0, 2, -1, 3], [0, 1, -1, 2, 1]]
        a = _planted(5, vecs, M, rng)
        kept = cf.structure_vectors([x % M for x in a], M, 1e-6)
        assert kept is not None and len(kept) == 2
        assert sp.Matrix(kept).rref()[0] == sp.Matrix(vecs).rref()[0]          # the same rational span
        assert all(sum(c * x for c, x in zip(v, a)) % M == 0 for v in kept)

    def test_random_column_has_no_structure(self):
        rng = random.Random(2)
        M = _block(1000)
        a = [rng.randrange(10 ** 3000) for _ in range(5)]
        assert cf.structure_vectors([x % M for x in a], M, 1e-6) is None

    def test_short_columns_are_skipped(self):
        """k ≤ 2: Λ would have rank ≤ 1 and cannot hold p ∦ q."""
        M = _block(1000)
        assert cf.structure_vectors([3, 5], M, 1e-6) is None

    def test_chance_bound_is_lemma_1(self):
        """log10 of ζ(k−1)·V_k·((1 + √k/2)·B)^k / M, B = ‖v‖."""
        k, B, M = 5, 10.0, 10 ** 50
        v_k = math.pi ** (k / 2) / math.gamma(k / 2 + 1)
        want = math.log10(float(sp.zeta(k - 1)) * v_k * ((1 + math.sqrt(k) / 2) * B) ** k) - 50
        assert cf.chance_log10(k, 2 * math.log10(B), M) == pytest.approx(want, abs=1e-6)


class TestExactCellLattice:
    """Lemma 2: the cell's Λ is built exactly, so every form of the call has content·M_cell | gcd(P, Q)."""

    def test_every_basis_vector_meets_the_cell_modulus(self):
        rng = random.Random(3)
        M1, M2 = _block(1000), _block(5000)
        vecs = [[1, 0, 2, -1, 3, 1], [0, 1, -1, 2, 1, -2]]
        a = _planted(6, vecs, M1 * M2, rng)
        span = cf.structure_vectors([x % M1 for x in a], M1, 1e-6) + cf.structure_vectors([x % M2 for x in a], M2, 1e-6)
        basis = cf.exact_cell_basis(span, a, M1 * M2)
        assert basis is not None and len(basis) == 2
        assert all(sum(c * x for c, x in zip(v, a)) % (M1 * M2) == 0 for v in basis)

    def test_merged_cells_share_one_span(self):
        """Blocks with the same rational Λ span merge into one cell whose modulus is their lcm."""
        rng = random.Random(4)
        M1, M2 = _block(1000), _block(5000)
        vecs = [[1, 0, 2, -1, 3], [0, 1, -1, 2, 1]]
        a = _planted(5, vecs, M1 * M2, rng)
        cells = cf.build_cells(a, [("b1", M1, 1.0), ("b2", M2, 0.5)], 1e-6)
        assert len(cells) == 1 and cells[0].modulus == M1 * M2


class TestGate:
    def test_call_skipped_when_the_best_candidate_already_shares_the_modulus(self):
        """c* (smallest reduced denominator at N) already has M_cell | gcd(P*, Q*): the call adds nothing it was built
        for, so it is skipped."""
        M = 7 * 11 * 13
        assert cf.gated((M * 5, M * 3), M)
        assert not cf.gated((M * 5, 3), M)
        assert not cf.gated(None, M)


class TestDependenceGuard:
    """A Λ vector that is an exact column dependence (v·a = 0) gives a zero entry of the projected column; R37's branch
    raised ZeroDivisionError there (5 of 181 rows).  Such vectors are dropped before the call."""

    def test_all_zero_projection_raises_in_the_relation_lattice(self):
        """The hazard: a projected column of zeros cannot be scaled (max|b| = 0)."""
        with pytest.raises((ZeroDivisionError, ValueError)):
            lt.relations(IntegerColumn([0, 0], 1), [10 ** 21], 21, 20)

    def test_dependence_vectors_are_dropped(self):
        a = [6, 10, 15, 7]
        dep = [5, -3, 0, 0]                                                    # 30 − 30 = 0
        assert sum(x * y for x, y in zip(dep, a)) == 0
        assert cf.drop_dependences([dep, [1, 0, 0, 0], [0, 1, 0, 0]], a) == [[1, 0, 0, 0], [0, 1, 0, 0]]
        assert cf.drop_dependences([dep], a) == []

    def test_cell_relations_never_project_a_dependence(self):
        """A basis made only of exact dependences runs no relation LLL (no error, no forms)."""
        ic = IntegerColumn([6, 10, 15, 7], 1)
        assert cf.cell_relations(ic, [[5, -3, 0, 0], [0, 3, -2, 0]], [10 ** 21], 21, 20) == []

    def test_cell_relations_use_the_configured_lll_backend(self, monkeypatch):
        """The cell's relation LLL follows ``LLL_BACKEND`` (R89) like every other identification reduction."""
        seen = []

        def fake(column, lints, precision, weight, backend=None):
            seen.append(backend)
            return []

        monkeypatch.setattr(lt, "relations", fake)
        ic = IntegerColumn([6, 10, 15, 7], 1)
        cf.cell_relations(ic, [[1, 0, 0, 0], [0, 1, 0, 0]], [10 ** 21], 21, 20, backend="flint")
        assert seen == ["flint"]


class TestCost:
    """The cheaper pieces must give the same answers as the plain ones."""

    def test_valuation_by_doubling(self):
        from flint import fmpz
        rng = random.Random(5)
        for p in (2, 3, 7, 397):
            for v in (1, 31, 32, 33, 100, 4399):
                x = fmpz(p) ** v * fmpz(rng.randrange(1, 10 ** 50) * p + 1)
                for E in (5, 32, 64, 10 ** 6):
                    assert cf._valuation(x, p, E) == min(v, E)

    def test_cell_weights_ascend_to_the_level_weight(self):
        assert cf.cell_weights(100, 2, ladder=True) == [100]
        assert cf.cell_weights(1599, 2, ladder=True) == [1599]                  # rungs only up to w / LADDER_RATIO
        ws = cf.cell_weights(60000, 2, ladder=True)
        assert ws == sorted(ws) and ws[-1] == 60000 and ws[0] == 200 and len(ws) >= 3
        assert all(w * cf.LADDER_RATIO <= 60000 for w in ws[:-1])

    def test_too_small_modulus_skipped_without_lll(self, monkeypatch):
        """A modulus where even a norm-1 vector could be chance cannot pass: no kernel LLL runs."""
        monkeypatch.setattr(cf, "kernel_vectors", lambda *a: (_ for _ in ()).throw(AssertionError("LLL ran")))
        assert cf.structure_vectors([1, 2, 3, 4], 2 ** 10, 1e-6) is None


def _f3(start, direction, walk_type=2):
    from identification_cases import walk_column

    cache = {}

    def source(depths):
        for d in depths:
            if d not in cache:
                cache[d] = walk_column(start, direction, d, walk_type=walk_type)
        return {d: cache[d] for d in depths}
    return source


#: 3F2(½) log 2, well-poised set row #3 (``r89_parity/samples_k/log2_3f2_wp.jsonl``, walk type 2): plain LLL returns
#: δ 0.059 through the usual route; the better form of the same level (gcd(P, Q) from primes ≤ 8N) has δ 0.391.
ROW3 = ((6, 5, 7, 3, 0), (5, 4, 6, 1, -1))


class TestSetting:
    def test_modes_validated(self):
        cf.validate_mode("off")
        cf.validate_mode("cells")
        with pytest.raises(ValueError, match="COMMON_FACTOR_SEARCH"):
            cf.validate_mode("on")
        with pytest.raises(ValueError, match="common_factor_search"):
            pl.identify(lambda d: {}, sp.log(2), pl.IdentifySettings(common_factor_search="bad"))

    @pytest.mark.parametrize("bad", ["on", "Cells", "", None, True])
    def test_configure_rejects_a_bad_value(self, bad):
        """Fail fast (``Configurable.validate``, R90 mechanism): configure() raises, names the knob, keeps the value."""
        from dreamer.configs import config, identification_config
        before = identification_config.COMMON_FACTOR_SEARCH
        with pytest.raises(ValueError) as err:
            config.configure(identification={"COMMON_FACTOR_SEARCH": bad})
        assert "identification.COMMON_FACTOR_SEARCH" in str(err.value) and "'cells'" in str(err.value)
        assert identification_config.COMMON_FACTOR_SEARCH == before

    @pytest.mark.parametrize("mode", ["off", "cells"])
    def test_configure_accepts_both_modes(self, mode):
        from dreamer.configs import config, identification_config
        before = identification_config.COMMON_FACTOR_SEARCH
        try:
            config.configure(identification={"COMMON_FACTOR_SEARCH": mode})
            assert identification_config.COMMON_FACTOR_SEARCH == mode
        finally:
            config.configure(identification={"COMMON_FACTOR_SEARCH": before})

    def test_cells_by_default_for_new_rows(self):
        """User 2026-12-24 (option b): 'cells' is the config default; the pure pipeline's dataclass default stays 'off'."""
        from dreamer.configs import config
        assert config.identification.COMMON_FACTOR_SEARCH == "cells"
        assert pl.IdentifySettings().common_factor_search == "off"

    def test_ladder_off_by_default(self):
        """User 2026-12-24: "I don't want to make the LLL identification worse in any way!" — no stop rule of the
        weight ladder is provably safe (README Part 3), so the cell call runs at the level's weight only by default."""
        from dreamer.configs import config
        assert config.identification.COMMON_FACTOR_LADDER is False
        assert pl.IdentifySettings().common_factor_ladder is False
        assert cf.cell_weights(60000, 2) == [60000]

    def test_off_never_calls_the_module(self, monkeypatch):
        def boom(*a, **k):
            raise AssertionError("common-factor cells called with the setting off")
        monkeypatch.setattr(cf, "search_cells", boom)
        r = pl.identify(_f3(*ROW3), sp.log(2), pl.IdentifySettings(depth_ladder=(800,), common_factor_search="off"))
        assert r.reason == pl.Reason.IDENTIFIED

    @pytest.mark.parametrize("knob, value", [("COMMON_FACTOR_SEARCH", "off"), ("COMMON_FACTOR_SEARCH", "cells"),
                                             ("COMMON_FACTOR_LADDER", False), ("COMMON_FACTOR_LADDER", True)])
    def test_stored_rows_stay_fresh_whatever_the_value(self, knob, value, monkeypatch):
        """User 2026-12-24: stored rows are NOT recomputed when these knobs change (only an explicit rerun,
        system.REUSE_POLICY = 'recompute', recomputes them): the knobs are declared Tier-1 inputs but in
        KEEP_STORED_KNOBS, so the Tier-1 fingerprint is the one rows had before the knobs existed."""
        from dreamer.configs import config
        from dreamer.utils.storage import attribute_fingerprints as af
        meta = af.ATTRIBUTE_META[af.TIER1]
        assert f"identification.{knob}" in meta.config and f"identification.{knob}" in af.KEEP_STORED_KNOBS
        monkeypatch.setattr(config.identification, knob, value)
        af._fingerprint_for.cache_clear()
        now = af.attribute_fingerprint(af.TIER1, 1000, 1)
        without = af.AttributeMeta(config=tuple(k for k in meta.config if k not in af.KEEP_STORED_KNOBS),
                                   deps=meta.deps, uses_depth=meta.uses_depth, version=meta.version)
        monkeypatch.setitem(af.ATTRIBUTE_META, af.TIER1, without)
        af._fingerprint_for.cache_clear()
        assert now == af.attribute_fingerprint(af.TIER1, 1000, 1)

    def test_explicit_rerun_recomputes(self, monkeypatch):
        """REUSE_POLICY = 'recompute' (the rerun switch) still changes every fingerprint."""
        from dreamer.configs import config
        from dreamer.utils.storage import attribute_fingerprints as af
        strict = af.attribute_fingerprint(af.TIER1, 1000, 1)
        monkeypatch.setattr(config.system, "REUSE_POLICY", "recompute")
        monkeypatch.setattr(config.system, "RUN_ID", "r95-test-run")
        af._fingerprint_for.cache_clear()
        assert af.attribute_fingerprint(af.TIER1, 1000, 1) != strict

    def test_ladder_knob_flips_the_ladder(self, monkeypatch):
        """COMMON_FACTOR_LADDER (for the Zeus ladder on/off check, R99): False = the level's weight only."""
        assert cf.cell_weights(60000, 2, ladder=False) == [60000]
        assert len(cf.cell_weights(60000, 2, ladder=True)) >= 3
        from dreamer.configs import config
        from dreamer.utils.storage.trajectory_attributes import TrajectoryAttributesHandler
        monkeypatch.setattr(config.identification, "COMMON_FACTOR_LADDER", False)
        assert TrajectoryAttributesHandler._identify_settings(None).common_factor_ladder is False

    def test_handler_passes_the_setting(self, monkeypatch):
        from dreamer.configs import config
        from dreamer.utils.storage.trajectory_attributes import TrajectoryAttributesHandler
        monkeypatch.setattr(config.identification, "COMMON_FACTOR_SEARCH", "cells")
        assert TrajectoryAttributesHandler._identify_settings(None).common_factor_search == "cells"


def _row3_identification(mode, monkeypatch):
    """Row #3 through the usual route (handler ``_identification`` with the config defaults: fit 800, δ at 1000, exact
    eigen data), with ``COMMON_FACTOR_SEARCH`` = ``mode``."""
    from ramanujantools import Position
    from ramanujantools.cmf import pFq as rt_pFq
    from dreamer.configs import config
    from dreamer.utils.storage.trajectory_attributes import TrajectoryAttributesHandler
    monkeypatch.setattr(config.identification, "COMMON_FACTOR_SEARCH", mode)
    cmf = rt_pFq(3, 2, sp.Rational(1, 2))
    syms = list(cmf.matrices.keys())
    start, direction = ROW3
    h = TrajectoryAttributesHandler.from_cmf(cmf, Position(dict(zip(syms, map(sp.Integer, direction)))),
                                             Position(dict(zip(syms, map(sp.Integer, start)))), constant=sp.log(2),
                                             walk_type=2)
    return h._identification()


class TestKnownCase:
    """Rows through the usual route; the setting is set explicitly (the config default is 'cells')."""
    @pytest.mark.timeout(900)
    def test_better_form_found_with_cells(self, monkeypatch):
        """Row #3 (usual route): off → δ 0.059; cells → the δ 0.391 form of the same level (RD's own checks and level
        choice still decide)."""
        off = _row3_identification("off", monkeypatch)
        on = _row3_identification("cells", monkeypatch)
        assert off.reason == on.reason == pl.Reason.IDENTIFIED
        assert off.delta == pytest.approx(0.0594, abs=2e-3)
        assert on.delta == pytest.approx(0.391, abs=2e-3)
        assert on.digits_per_step == pytest.approx(off.digits_per_step, abs=0.01)    # the same convergence level

    @pytest.mark.timeout(900)
    def test_off_rows_identical_to_main(self, monkeypatch):
        """With the setting off the identification is main's (main's form on this row: δ 0.059)."""
        off = _row3_identification("off", monkeypatch)
        assert off.delta == pytest.approx(0.0594, abs=2e-3)
