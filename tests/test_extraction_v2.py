"""
Tests for ``dreamer.extraction.v2`` (shard extraction: exact reverse search + MILP, ray-shooting heuristic,
the manager that combines them, and symmetry reduction).

Validity checks first: every cell found is a real cell with a witness inside it, no cell is lost (brute force,
serial vs parallel, exact vs heuristic), bounded cells are dropped, and the symmetry reduction keeps exactly one
shard per true orbit on real pFq / Meijer-G arrangements.  The lrs binary is optional; lrs-only tests skip.
"""
from __future__ import annotations

import itertools
import subprocess
import time
from unittest.mock import patch

import numpy as np
import pytest
import sympy as sp

from dreamer.extraction.hyperplanes import Hyperplane
from dreamer.extraction.v2 import (
    BaseExtractor,
    BlockSortSymmetry,
    ExtractionManager,
    LrslibExtractor,
    RayShootingExtractor,
)
from dreamer.extraction.v2 import cells, lrs_io, milp


x, y, z = sp.symbols("x y z")


# ----------------------------------------------------------------------
# Fixtures
# ----------------------------------------------------------------------


def _hps_axes_2d():
    """Two coordinate axes in the plane -> four open quadrant cells, all unbounded."""
    return [
        Hyperplane(x, symbols=[x, y]),
        Hyperplane(y, symbols=[x, y]),
    ]


def _hps_strip_2d():
    """Two parallel lines y = -1 and y = 1 -> three unbounded cells (below, between, above)."""
    return [
        Hyperplane(y - 1, symbols=[x, y]),
        Hyperplane(y + 1, symbols=[x, y]),
    ]


def _hps_triangle_2d():
    """Three lines forming a (bounded) triangle plus six unbounded cells."""
    return [
        Hyperplane(y, symbols=[x, y]),                       # y = 0
        Hyperplane(x, symbols=[x, y]),                       # x = 0
        Hyperplane(x + y - 4, symbols=[x, y]),               # x+y = 4
    ]


def _random_arrangement(m=7, d=3, seed=11):
    """A small random integer arrangement (63 cells) where 2^m brute force is cheap."""
    rng = np.random.default_rng(seed)
    A = rng.integers(-2, 3, size=(m, d)).astype(np.int64)
    c = rng.integers(-2, 3, size=m).astype(np.int64)
    return A, c


def _sign(A, c, point):
    return tuple(np.where(A @ point + c > 0, 1, -1).tolist())


# ----------------------------------------------------------------------
# BaseExtractor helpers
# ----------------------------------------------------------------------


class TestHyperplanesToMatrix:
    def test_packs_coefficients(self):
        """(A, c) rows are the hyperplane coefficients and constants in symbol order."""
        A, c = BaseExtractor.hyperplanes_to_matrix(_hps_axes_2d())
        assert A.tolist() == [[1, 0], [0, 1]]
        assert c.tolist() == [0, 0]

    def test_rejects_mismatched_symbols(self):
        """Hyperplanes with different symbol orders would mix up columns: rejected."""
        hp1 = Hyperplane(x, symbols=[x, y])
        hp2 = Hyperplane(y, symbols=[y, x])  # different order
        with pytest.raises(ValueError, match="symbol order"):
            BaseExtractor.hyperplanes_to_matrix([hp1, hp2])


# ----------------------------------------------------------------------
# MILP feasibility
# ----------------------------------------------------------------------


class TestFindIntegerPoint:
    def test_witness_is_strictly_inside(self):
        """The witness satisfies the strict inequalities (x > 0 never returns x = 0)."""
        A = np.array([[1, 0], [0, 1]], dtype=np.int64)
        c = np.array([0, 0], dtype=np.int64)
        pt = milp.find_integer_point(A, c, [1, 1])
        assert pt is not None and (A @ pt + c > 0).all()

    def test_empty_and_lattice_free_cells_return_none(self):
        """x > 0 and x < 0 is empty; 0 < x < 1 holds no integer: both give None."""
        A = np.array([[1], [1]], dtype=np.int64)
        assert milp.find_integer_point(A, np.array([0, 0], dtype=np.int64), [1, -1]) is None
        assert milp.find_integer_point(A, np.array([0, -1], dtype=np.int64), [1, -1]) is None

    def test_l1_minimal_witness_of_shape_d(self):
        """The witness is the L1-minimal point (1, 1, 1) of the open orthant and has shape (D,), not (2D,)."""
        A = np.eye(3, dtype=np.int64)
        c = np.zeros(3, dtype=np.int64)
        pt = milp.find_integer_point(A, c, [1, 1, 1])
        assert pt.shape == (3,)
        assert pt.tolist() == [1, 1, 1]

    def test_every_call_has_a_time_limit(self, monkeypatch):
        """HiGHS has no limit of its own; RD's deadlines are checked only between calls, so one hard instance could
        hang a stage.  Every call carries ``MILP_TIME_LIMIT_SECONDS`` (15 s, user 2026-12-21)."""
        seen = {}
        real = milp.milp

        def spy(*args, **kwargs):
            seen.update(kwargs.get("options") or {})
            return real(*args, **kwargs)

        monkeypatch.setattr(milp, "milp", spy)
        milp.find_integer_point(np.eye(2, dtype=np.int64), np.zeros(2, dtype=np.int64), [1, 1])
        assert milp.MILP_TIME_LIMIT_SECONDS == 15
        assert seen.get("time_limit") == 15

    def _time_limit_result(self, x):
        from scipy.optimize import OptimizeResult
        return OptimizeResult(status=1, success=False, x=x, message="Time limit reached.")

    def test_time_limit_with_a_point_keeps_it(self, monkeypatch):
        """Out of time with a feasible point found (not proven L1-minimal): the point is still a valid witness."""
        monkeypatch.setattr(milp, "milp", lambda *a, **k: self._time_limit_result(np.array([2.0, 3.0, 2.0, 3.0])))
        pt = milp.find_integer_point(np.eye(2, dtype=np.int64), np.zeros(2, dtype=np.int64), [1, 1])
        assert pt.tolist() == [2, 3]

    def test_time_limit_without_a_point_warns(self, monkeypatch):
        """Out of time with no point: the cell cannot be witnessed; RD says so (``milp_time_limit`` warning) instead
        of dropping it silently as if it were empty."""
        events = []
        monkeypatch.setattr(milp, "milp", lambda *a, **k: self._time_limit_result(None))
        monkeypatch.setattr("dreamer.utils.logger.Logger.event",
                            classmethod(lambda cls, kind, msg, level=None, **f: events.append((kind, msg))))
        assert milp.find_integer_point(np.eye(2, dtype=np.int64), np.zeros(2, dtype=np.int64), [1, 1]) is None
        assert [k for k, _ in events] == ["milp_time_limit"]


# ----------------------------------------------------------------------
# lrs format + parser (no binary needed)
# ----------------------------------------------------------------------


class TestLrsIo:
    def test_format_hrep(self):
        """H-representation rows encode sign * (c + A x) >= 0 in lrs's column order."""
        A = np.array([[1, 0], [0, 1]], dtype=np.int64)
        c = np.array([0, 0], dtype=np.int64)
        lines = lrs_io.format_hrep(A, c, [1, -1], name="demo").splitlines()
        assert lines[:4] == ["demo", "H-representation", "begin", "2 3 integer"]
        assert lines[4].split() == ["0", "1", "0"]
        assert lines[5].split() == ["0", "0", "-1"]
        assert lines[6] == "end"

    def test_parse_vrep_ray_vs_bounded(self):
        """A V-representation with a ray (leading 0) is unbounded; vertices only is bounded."""
        with_ray = "* c\nV-representation\nbegin\n2 3 rational\n 1 0 0\n 0 1 1\nend\n"
        vertices = "V-representation\nbegin\n3 3 rational\n 1 0 0\n 1 1 0\n 1 0 1\nend\n"
        assert lrs_io.parse_vrep_unbounded(with_ray) is True
        assert lrs_io.parse_vrep_unbounded(vertices) is False


# ----------------------------------------------------------------------
# Cell enumeration
# ----------------------------------------------------------------------


class TestEnumerateCells:
    def test_known_cell_sets(self):
        """Axes -> 4 quadrants, two parallel lines -> 3 strips, a triangle -> 7 cells."""
        A, c = BaseExtractor.hyperplanes_to_matrix(_hps_axes_2d())
        assert sorted(cells.enumerate_cells(A, c, seed=0)) == sorted([(1, 1), (1, -1), (-1, 1), (-1, -1)])
        A, c = BaseExtractor.hyperplanes_to_matrix(_hps_strip_2d())
        assert sorted(cells.enumerate_cells(A, c, seed=0)) == sorted([(-1, -1), (-1, 1), (1, 1)])
        A, c = BaseExtractor.hyperplanes_to_matrix(_hps_triangle_2d())
        assert len(cells.enumerate_cells(A, c, seed=0)) == 7

    def test_reverse_search_serial_and_parallel_match_bruteforce(self):
        """No cell is lost: reverse search (serial and 2 workers) finds exactly the 2^m brute-force cell set."""
        A, c = _random_arrangement()
        checker = cells._make_feasibility_checker(A, c, epsilon=1e-6)
        truth = {s for s in itertools.product((-1, 1), repeat=len(c)) if checker(np.array(s, dtype=np.int64))}
        assert set(cells.enumerate_cells(A, c, seed=0, num_workers=1)) == truth
        assert set(cells.enumerate_cells(A, c, seed=0, num_workers=2)) == truth

    def test_scipy_fallback_matches_mip(self, monkeypatch):
        """Without python-mip the scipy LP fallback yields the identical cell set."""
        A, c = BaseExtractor.hyperplanes_to_matrix(_hps_triangle_2d())
        mip_result = cells.enumerate_cells(A, c, seed=0)
        monkeypatch.setattr(cells, "_HAS_MIP", False)
        assert sorted(cells.enumerate_cells(A, c, seed=0)) == sorted(mip_result)

    def test_stateful_solver_rejects_empty_cell(self):
        """The bound-swapping MIP solver answers feasibility correctly, including an empty sign pattern."""
        if not cells._HAS_MIP:
            pytest.skip("python-mip not installed in this environment")
        # x0 = 0 and x0 = 1: (-1, +1) means x0 < 0 AND x0 > 1 -> empty.
        A = np.array([[1, 0], [1, 0]], dtype=np.int64)
        c = np.array([0, -1], dtype=np.int64)
        solver = cells._StatefulFeasibilitySolver(A, c, epsilon=1e-6)
        got = {s: solver.feasible(np.array(s, dtype=np.int64)) for s in [(1, 1), (1, -1), (-1, 1), (-1, -1)]}
        assert got == {(1, 1): True, (1, -1): True, (-1, 1): False, (-1, -1): True}

    def test_find_start_cell_widens_when_tight_box_unusable(self):
        """If every lattice point near the origin lies on a hyperplane, the start search widens instead of failing."""
        ks = list(range(-3, 4))  # hyperplanes x = -3, ..., 3
        A = np.array([[1]] * len(ks), dtype=np.int64)
        c = np.array([-k for k in ks], dtype=np.int64)
        base = cells._find_start_cell(A, c, rng=np.random.default_rng(0))
        assert base.shape == (len(ks),) and 0 not in base.tolist()

    def test_max_cells_and_deadline_abort(self):
        """max_cells raises RuntimeError; a past deadline raises ExtractionTimeout."""
        A, c = BaseExtractor.hyperplanes_to_matrix(_hps_triangle_2d())
        with pytest.raises(RuntimeError, match="max_cells"):
            cells.enumerate_cells(A, c, seed=0, max_cells=2)
        with pytest.raises(cells.ExtractionTimeout):
            cells.enumerate_cells(A, c, seed=0, deadline=time.time() - 1.0)


# ----------------------------------------------------------------------
# Recession-cone unbounded check
# ----------------------------------------------------------------------


class TestUnboundedChecker:
    def test_triangle_has_exactly_one_bounded_cell_with_mip_and_scipy(self, monkeypatch):
        """Only the inner triangle is bounded (6 of 7 cells unbounded), with both LP backends."""
        A, c = BaseExtractor.hyperplanes_to_matrix(_hps_triangle_2d())
        all_cells = cells.enumerate_cells(A, c, seed=0)
        mip_check = cells.make_unbounded_checker(A)
        mip_unb = {s for s in all_cells if mip_check(np.array(s, dtype=np.int64))}
        monkeypatch.setattr(cells, "_HAS_MIP", False)
        scipy_check = cells.make_unbounded_checker(A)
        scipy_unb = {s for s in all_cells if scipy_check(np.array(s, dtype=np.int64))}
        assert mip_unb == scipy_unb
        assert len(mip_unb) == 6


# ----------------------------------------------------------------------
# RayShootingExtractor
# ----------------------------------------------------------------------


class TestRayShootingExtractor:
    def test_finds_all_quadrants_with_witnesses_inside(self):
        """Every quadrant is found and each witness lies in the cell its signature names."""
        result = RayShootingExtractor(num_rays=200, max_coord=3, seed=0).extract(_hps_axes_2d())
        A, c = BaseExtractor.hyperplanes_to_matrix(_hps_axes_2d())
        assert len(result) == 4
        for sig, point in result.items():
            assert _sign(A, c, point) == sig

    def test_finds_most_cells_in_higher_dim(self):
        """6-D axes (64 cells): a moderate ray budget covers at least half of them."""
        syms = list(sp.symbols("a b c d e f"))
        result = RayShootingExtractor(num_rays=4096, max_coord=3, seed=0).extract([Hyperplane(s, syms) for s in syms])
        assert len(result) >= 32

    def test_degenerate_rays_do_not_crash_or_land_on_a_plane(self):
        """Rays parallel to or inside a hyperplane are dropped: no division by zero, no witness on a plane."""
        hps = [Hyperplane(x, [x, y]), Hyperplane(y, [x, y])]
        result = RayShootingExtractor(num_rays=64, max_coord=1, seed=42).extract(hps)
        assert result and all(0 not in sig for sig in result)
        result = RayShootingExtractor(num_rays=32, max_coord=1, seed=0).extract([Hyperplane(y, [x, y])])
        for sig, point in result.items():
            assert sig[0] in (-1, 1) and int(point[1]) != 0

    def test_collision_keeps_nearest_witness(self):
        """When two rays land in one cell the min-L1 witness is kept, whatever the arrival order."""
        ext = RayShootingExtractor()
        A, c = BaseExtractor.hyperplanes_to_matrix(_hps_axes_2d())
        for order in ([[3, 3], [1, 1]], [[1, 1], [3, 3]]):
            out = {}
            ext._collect_unique_cells_into(np.array(order, dtype=np.int64), A, c, out)
            assert out[(1, 1)].tolist() == [1, 1]

    def test_refine_witnesses_returns_milp_minimal(self):
        """refine_witnesses replaces each witness by the cell's MILP L1-minimal point; the cell set is unchanged."""
        hps = _hps_axes_2d()
        A, c = BaseExtractor.hyperplanes_to_matrix(hps)
        raw = RayShootingExtractor(num_rays=500, max_coord=5, seed=0).extract(hps)
        refined = RayShootingExtractor(
            num_rays=500, max_coord=5, seed=0, refine_witnesses=True, refine_l1_threshold=0,
        ).extract(hps)
        assert set(raw) == set(refined)
        for sig, pt in refined.items():
            assert pt.tolist() == milp.find_integer_point(A, c, np.asarray(sig, dtype=np.int64)).tolist()
            assert np.abs(pt).sum() <= np.abs(raw[sig]).sum()

    def test_refine_threshold_and_parallel_refine(self):
        """Only witnesses above refine_l1_threshold are refined; parallel refinement equals serial refinement."""
        A, c = BaseExtractor.hyperplanes_to_matrix(_hps_axes_2d())
        ext = RayShootingExtractor(refine_witnesses=True, refine_l1_threshold=50)
        far = {(1, 1): np.array([100, 100], dtype=np.int64)}
        ext._refine_witnesses(A, c, far)
        assert far[(1, 1)].tolist() == [1, 1]
        near = {(1, 1): np.array([3, 3], dtype=np.int64)}
        ext._refine_witnesses(A, c, near)
        assert near[(1, 1)].tolist() == [3, 3]

        big = {s: 90 * np.array(s, dtype=np.int64) for s in [(1, 1), (1, -1), (-1, 1), (-1, -1)]}
        serial = {k: v.copy() for k, v in big.items()}
        RayShootingExtractor(refine_witnesses=True, refine_l1_threshold=0)._refine_witnesses(A, c, serial)
        par = {k: v.copy() for k, v in big.items()}
        RayShootingExtractor(
            refine_witnesses=True, refine_l1_threshold=0, refine_workers=2
        )._refine_parallel(A, c, par, list(par.keys()))
        assert {k: v.tolist() for k, v in serial.items()} == {k: v.tolist() for k, v in par.items()}
        assert all(par[k].tolist() == list(k) for k in par)

    def test_parallel_refine_honours_a_passed_deadline(self):
        """With the deadline already passed, the parallel refinement (like the serial one) changes no witness."""
        A, c = BaseExtractor.hyperplanes_to_matrix(_hps_axes_2d())
        big = {s: 90 * np.array(s, dtype=np.int64) for s in [(1, 1), (1, -1), (-1, 1), (-1, -1)]}
        ext = RayShootingExtractor(refine_witnesses=True, refine_l1_threshold=0, refine_workers=2)
        ext._PARALLEL_MIN = 1
        out = {k: v.copy() for k, v in big.items()}
        t0 = time.time()
        ext._refine_witnesses(A, c, out, deadline=t0 - 1.0)
        assert {k: v.tolist() for k, v in out.items()} == {k: v.tolist() for k, v in big.items()}
        par = {k: v.copy() for k, v in big.items()}
        ext._refine_parallel(A, c, par, list(par.keys()), deadline=t0 - 1.0)
        assert {k: v.tolist() for k, v in par.items()} == {k: v.tolist() for k, v in big.items()}

    def test_plateau_stop_fires_before_a_huge_ray_cap(self):
        """The Good-Turing plateau stop ends a saturated run (finite huge cap or num_rays=None) with all 4 cells."""
        hps = _hps_axes_2d()
        for num_rays in (10_000_000, None):
            t0 = time.perf_counter()
            out = RayShootingExtractor(num_rays=num_rays, batch_size=1_000, missing_mass=1e-2, seed=0).extract(hps)
            assert len(out) == 4
            assert time.perf_counter() - t0 < 5.0

    def test_plateau_patience_never_finds_fewer_cells(self):
        """patience > 1 does not stop on one low-yield batch, so it finds at least as many cells as patience = 1."""
        syms = list(sp.symbols("a b c d"))
        hps = [Hyperplane(s, syms) for s in syms]
        kw = dict(num_rays=200_000, batch_size=2_000, missing_mass=1e-2, seed=0)
        eager = RayShootingExtractor(plateau_patience=1, **kw).extract(hps)
        patient = RayShootingExtractor(plateau_patience=5, **kw).extract(hps)
        assert len(patient) >= len(eager)

    def test_max_seconds_and_deadline_stop_the_shoot(self):
        """max_seconds and an expired deadline both stop a run with an unbounded budget promptly."""
        syms = list(sp.symbols("a b c d e"))
        hps = [Hyperplane(s, syms) for s in syms]
        t0 = time.perf_counter()
        out = RayShootingExtractor(
            num_rays=10_000_000, batch_size=1_000, missing_mass=0.0, max_seconds=0.2, seed=0,
        ).extract(hps)
        assert time.perf_counter() - t0 < 2.0 and isinstance(out, dict)
        t0 = time.perf_counter()
        out = RayShootingExtractor(num_rays=10_000_000, batch_size=1_000).extract(
            _hps_axes_2d(), deadline=time.time() - 1.0)
        assert time.perf_counter() - t0 < 2.0 and isinstance(out, dict)

    def test_integer_nullspace_primitive(self):
        """integer_nullspace returns primitive integer vectors annihilating A."""
        from dreamer.extraction.v2.ray_extractor import integer_nullspace
        A_sub = np.array([[1, 0, 0]], dtype=np.int64)
        basis = integer_nullspace(A_sub)
        assert len(basis) == 2
        for v in basis:
            assert (A_sub @ v == 0).all()
            assert int(np.gcd.reduce(np.abs(v))) == 1

    def test_face_aligned_shooting_finds_the_tube_cell(self):
        """The tube {0 < x < 3} (lower-dim recession cone, unreachable from the origin) is found by face-aligned
        shooting with its own plateau tracker, also when the generic phase plateaus at once (missing_mass 0.5)."""
        hps = [Hyperplane(x, [x, y]), Hyperplane(x - 3, [x, y])]
        A, c = BaseExtractor.hyperplanes_to_matrix(hps)
        tube = tuple(np.sign(A @ np.array([1, 0]) + c).astype(int).tolist())
        for kw in (dict(missing_mass=1e-2), dict(missing_mass=0.5, plateau_patience=1)):
            fa = RayShootingExtractor(
                num_rays=None, max_coord=5, seed=0, face_aligned=True, face_subsets=40, face_offsets=25, **kw,
            ).extract(hps)
            assert tube in fa
            assert tuple(np.sign(A @ fa[tube] + c).astype(int).tolist()) == tube


# ----------------------------------------------------------------------
# LrslibExtractor (skip when binary missing)
# ----------------------------------------------------------------------


lrs_required = pytest.mark.skipif(
    not lrs_io.lrs_available(), reason="lrs binary not available"
)


class TestLrslibExtractor:
    def test_backend_selection(self):
        """Default 'lp' needs no lrs binary; 'lrs' without the binary and unknown backends raise."""
        with patch("dreamer.extraction.v2.lrs_extractor.lrs_available", return_value=False):
            assert LrslibExtractor().unbounded_check == "lp"
            with pytest.raises(FileNotFoundError, match="lrs"):
                LrslibExtractor(unbounded_check="lrs")
        with pytest.raises(ValueError, match="lp.*lrs"):
            LrslibExtractor(unbounded_check="bogus")

    def test_end_to_end_lp_keeps_unbounded_cells_only(self):
        """Axes: all 4 quadrants with witnesses inside; triangle: the bounded inner cell is dropped (6 of 7)."""
        result = LrslibExtractor().extract(_hps_axes_2d())
        A, c = BaseExtractor.hyperplanes_to_matrix(_hps_axes_2d())
        assert len(result) == 4
        for sig, pt in result.items():
            assert _sign(A, c, pt) == sig
        assert len(LrslibExtractor().extract(_hps_triangle_2d())) == 6

    @lrs_required
    def test_lp_matches_lrs_end_to_end(self):
        """The LP and lrs backends agree on which cells are unbounded."""
        for hps in (_hps_axes_2d(), _hps_triangle_2d(), _hps_strip_2d()):
            lp = set(LrslibExtractor(unbounded_check="lp").extract(hps).keys())
            lrs = set(LrslibExtractor(unbounded_check="lrs").extract(hps).keys())
            assert lp == lrs

    def test_parallel_matches_serial(self):
        """Parallel workers find the same shards and the same witness points as the serial sweep."""
        syms = list(sp.symbols("a b c d"))
        hps = [Hyperplane(s, syms) for s in syms] + [
            Hyperplane(syms[0] - syms[1], syms),
            Hyperplane(syms[2] - syms[3], syms),
        ]
        serial = LrslibExtractor(num_workers=1).extract(hps)
        parallel = LrslibExtractor(num_workers=4).extract(hps)
        assert set(parallel.keys()) == set(serial.keys())
        for k in serial:
            assert np.array_equal(parallel[k], serial[k])

    def test_serial_timeout_salvages_partial(self, monkeypatch):
        """A timeout mid-enumeration re-raises ExtractionTimeout carrying the shards classified so far."""
        def fake_iter(A, c, **kwargs):
            yield (1, 1)
            yield (-1, -1)
            raise cells.ExtractionTimeout("enumeration deadline")

        monkeypatch.setattr("dreamer.extraction.v2.lrs_extractor.iter_cells", fake_iter)
        monkeypatch.setattr("dreamer.extraction.v2.lrs_extractor.make_unbounded_checker", lambda A: (lambda s: True))
        monkeypatch.setattr("dreamer.extraction.v2.lrs_extractor.find_integer_point",
                            lambda A, c, s, bound: np.asarray(s))
        with pytest.raises(cells.ExtractionTimeout) as ei:
            LrslibExtractor(num_workers=1).extract(_hps_axes_2d(), deadline=time.time() + 100)
        assert set(ei.value.partial.keys()) == {(1, 1), (-1, -1)}

    def test_parallel_timeout_salvages_partial(self):
        """An expired deadline in parallel mode raises ExtractionTimeout with a (possibly empty) partial dict."""
        syms = list(sp.symbols("a b c d"))
        hps = [Hyperplane(s, syms) for s in syms] + [Hyperplane(syms[0] - syms[1], syms)]
        with pytest.raises(cells.ExtractionTimeout) as ei:
            LrslibExtractor(num_workers=4).extract(hps, deadline=time.time() - 1.0)
        assert isinstance(ei.value.partial, dict)

    def test_lrs_backend_parses_output_and_wraps_timeout(self):
        """The lrs path reads bounded/unbounded from lrs output and turns an lrs timeout into RuntimeError."""
        with patch("dreamer.extraction.v2.lrs_extractor.lrs_available", return_value=True):
            extractor = LrslibExtractor(unbounded_check="lrs", per_call_timeout=0.1)
        A = np.array([[1, 0]], dtype=np.int64)
        c = np.array([0], dtype=np.int64)
        for vrep, expected in (("V-representation\nbegin\n1 3 rational\n 1 0 0\nend\n", False),
                               ("V-representation\nbegin\n1 3 rational\n 0 1 0\nend\n", True)):
            with patch("dreamer.extraction.v2.lrs_extractor.run_lrs", return_value=vrep):
                assert extractor._is_unbounded_lrs(A, c, np.array([1])) is expected
        with patch("dreamer.extraction.v2.lrs_extractor.run_lrs",
                   side_effect=subprocess.TimeoutExpired(cmd="lrs", timeout=0.1)):
            with pytest.raises(RuntimeError, match="timed out"):
                extractor._is_unbounded_lrs(A, c, np.array([1]))


def test_face_aligned_phase_shoots_both_ways_along_a_face():
    """Walls x = 0, x = 2, y = 0: the slab 0 < x < 2 has two unbounded cells, y > 0 and y < 0, sharing the face
    direction ±(0, 1).  A ray along the nullspace vector v reaches only one end of the slab; the other end needs
    −v (BEHAVIOR_BUGS #4; on pFq(3,2,1/2) +v alone missed 4–6 of 330 shards, ±v 0–1)."""
    x, y = sp.symbols("x y")
    hps = [Hyperplane(e, [x, y]) for e in (x, x - 2, y)]
    exact = set(LrslibExtractor().extract(hps))
    for seed in range(3):
        found = set(RayShootingExtractor(seed=seed, face_aligned=True, workers=1).extract(hps))
        assert found == exact


def test_heuristic_finds_the_exact_shards_of_a_real_cmf():
    """On the real walls of 2F1(z=-1) the ray shooter finds exactly the exact extractor's 18 unbounded shards, each
    with a witness strictly inside its own cell."""
    from ramanujantools import Position
    from ramanujantools.cmf import pFq
    from dreamer.extraction.extractor import extract_cmf_hyperplanes
    from dreamer.utils.types import CMFData

    cmf = pFq(2, 1, -1)
    hps = extract_cmf_hyperplanes(CMFData(cmf=cmf, shift=Position({s: 0 for s in cmf.matrices})))
    A, c = BaseExtractor.hyperplanes_to_matrix(hps)
    exact = LrslibExtractor().extract(hps)
    heuristic = RayShootingExtractor(seed=0).extract(hps)
    assert len(exact) == 18
    assert set(heuristic) == set(exact)
    for found in (exact, heuristic):
        for sig, pt in found.items():
            assert _sign(A, c, pt) == sig and np.all(A @ pt + c != 0)


# ----------------------------------------------------------------------
# ExtractionManager
# ----------------------------------------------------------------------


class _FakeExact(BaseExtractor):
    name = "exact"

    def __init__(self, returns=None, raises=None):
        self._returns = returns or {}
        self._raises = raises

    def extract(self, hyperplanes, *, deadline=None):
        self.seen_deadline = deadline
        if self._raises:
            raise self._raises
        return self._returns


class _FakeHeuristic(BaseExtractor):
    name = "heuristic"

    def __init__(self, returns=None):
        self._returns = returns or {}

    def extract(self, hyperplanes, *, deadline=None):
        return self._returns


class TestExtractionManager:
    def test_heuristic_knobs_and_symmetry_forwarded(self):
        """Heuristic refine / budget knobs and the symmetry reach the lazily built extractors."""
        swap = BlockSortSymmetry([[0, 1]])
        built = ExtractionManager(
            strategy="heuristic",
            heuristic_refine=True,
            heuristic_refine_threshold=80.0,
            heuristic_refine_workers=4,
            heuristic_num_rays=123_456,
            heuristic_max_seconds=99.0,
            heuristic_missing_mass=1e-3,
            symmetry=swap,
        )._get_heuristic()
        assert isinstance(built, RayShootingExtractor)
        assert (built.refine_witnesses, built.refine_l1_threshold, built.refine_workers) == (True, 80.0, 4)
        assert (built.num_rays, built.max_seconds, built.missing_mass) == (123_456, 99.0, 1e-3)
        assert built.symmetry is swap
        assert ExtractionManager(strategy="heuristic")._get_heuristic().refine_witnesses is False
        with patch("dreamer.extraction.v2.manager.LrslibExtractor") as mock_cls:
            mock_cls.return_value = object()
            ExtractionManager(strategy="exact", symmetry=swap)._get_exact()
        assert mock_cls.call_args[1]["symmetry"] is swap

    def test_exact_only_propagates_error(self):
        """strategy='exact' never falls back: the exact extractor's error reaches the caller."""
        mgr = ExtractionManager(strategy="exact", exact=_FakeExact(raises=RuntimeError("nope")))  # type: ignore[arg-type]
        with pytest.raises(RuntimeError, match="nope"):
            mgr.extract([])

    def test_exact_only_has_a_deadline_and_stops_on_it(self):
        """strategy='exact' gets the same deadline (EXACT_TIMEOUT_SECONDS, default 1 h, user 2026-12-21: "exact
        progresses too slowly hangs so a timeout is needed"); on it the run stops with a clear error — no fallback."""
        exact = _FakeExact(returns={(1,): np.array([1])})
        t_before = time.time()
        ExtractionManager(strategy="exact", exact=exact, timeout_seconds=30.0).extract([])  # type: ignore[arg-type]
        assert exact.seen_deadline is not None and t_before + 29 <= exact.seen_deadline <= t_before + 31
        mgr = ExtractionManager(strategy="exact", exact=_FakeExact(raises=cells.ExtractionTimeout("deadline")),
                                timeout_seconds=0.01)  # type: ignore[arg-type]
        with pytest.raises(RuntimeError, match="EXACT_TIMEOUT_SECONDS"):
            mgr.extract([])

    def test_auto_uses_exact_with_an_absolute_deadline(self):
        """auto returns the exact result and hands exact a deadline of now + timeout (cooperative abort)."""
        exact = _FakeExact(returns={(1,): np.array([1])})
        mgr = ExtractionManager(
            strategy="auto", exact=exact, heuristic=_FakeHeuristic({(-1,): np.array([-1])}), timeout_seconds=30.0,
        )  # type: ignore[arg-type]
        t_before = time.time()
        assert (1,) in mgr.extract([])
        assert t_before + 29 <= exact.seen_deadline <= t_before + 31

    def test_auto_falls_back_promptly_on_timeout(self):
        """On ExtractionTimeout the heuristic runs at once (regression: the old thread pool stalled on exact)."""
        mgr = ExtractionManager(
            strategy="auto", exact=_FakeExact(raises=cells.ExtractionTimeout("deadline")),
            heuristic=_FakeHeuristic(returns={(-1,): np.array([-1])}), timeout_seconds=0.01,
        )  # type: ignore[arg-type]
        t0 = time.perf_counter()
        assert (-1,) in mgr.extract([])
        assert time.perf_counter() - t0 < 1.0

    def test_auto_unions_partial_exact_with_heuristic(self):
        """On exact timeout the salvaged exact shards are united with the heuristic's; exact's point wins."""
        exact_pt = np.array([2, 2], dtype=np.int64)
        heur_other = np.array([-1, -1], dtype=np.int64)
        exact = _FakeExact(raises=cells.ExtractionTimeout("deadline", partial={(1, 1): exact_pt}))
        heur = _FakeHeuristic(returns={(1, 1): np.array([9, 9], dtype=np.int64), (-1, -1): heur_other})
        out = ExtractionManager(
            strategy="auto", exact=exact, heuristic=heur, timeout_seconds=0.01
        ).extract([])  # type: ignore[arg-type]
        assert set(out.keys()) == {(1, 1), (-1, -1)}
        assert np.array_equal(out[(1, 1)], exact_pt)
        assert np.array_equal(out[(-1, -1)], heur_other)

    def test_auto_falls_back_on_error_or_missing_binary(self):
        """auto falls back to the heuristic when exact raises or cannot be built."""
        heur = _FakeHeuristic(returns={(-1,): np.array([-1])})
        mgr = ExtractionManager(
            strategy="auto", exact=_FakeExact(raises=RuntimeError("explode")), heuristic=heur, timeout_seconds=2.0,
        )  # type: ignore[arg-type]
        assert (-1,) in mgr.extract([])
        with patch("dreamer.extraction.v2.manager.LrslibExtractor", side_effect=FileNotFoundError("lrs")):
            mgr = ExtractionManager(strategy="auto", heuristic=heur, timeout_seconds=1.0)  # type: ignore[arg-type]
            assert (-1,) in mgr.extract([])


# ----------------------------------------------------------------------
# Symmetry reduction — canonical teleportation (S_p x S_q)
# ----------------------------------------------------------------------


def _induced_row_perm(A, c, col_perm):
    """Row permutation induced by permuting coordinate columns by ``col_perm``.

    Requires the (A | c) row set to be closed under the column permutation
    (i.e. the arrangement is invariant); raises KeyError otherwise.
    """
    rowmap = {tuple(a.tolist() + [int(cc)]): i for i, (a, cc) in enumerate(zip(A, c))}
    return np.array(
        [rowmap[tuple(a[list(col_perm)].tolist() + [int(cc)])] for a, cc in zip(A, c)]
    )


def _true_orbit_count(A, c, col_perms):
    """Ground-truth orbit count: group the full cell set by the unambiguous
    sign-vector group action (min over induced row permutations)."""
    sigmas = [_induced_row_perm(A, c, cp) for cp in col_perms]
    full = cells.enumerate_cells(A, c, seed=0)
    canon = {min(tuple(np.asarray(s)[sig].tolist()) for sig in sigmas) for s in full}
    return len(canon)


class TestBlockSortSymmetry:
    """Unit tests for the :class:`BlockSortSymmetry` canonical transform."""

    def test_sorts_each_block_independently(self):
        """Each block is sorted ascending on its own; integers stay integers."""
        sym = BlockSortSymmetry([[0, 1], [2, 3]])
        out = sym.apply(np.array([[1, 5, 9, 2]]))
        assert out.tolist() == [[1, 5, 2, 9]]
        assert out.dtype.kind in "iu" or np.allclose(out, np.rint(out))

    def test_orbit_members_share_canonical_point_and_singletons_are_noops(self):
        """Permutations inside a block map to one canonical point; singleton / empty groups change nothing."""
        sym = BlockSortSymmetry([[0, 1, 2]])
        assert sym.canonical_point(np.array([3, 1, 2])).tolist() == sym.canonical_point(np.array([2, 3, 1])).tolist()
        P = np.array([[7, 3, 1]])
        assert BlockSortSymmetry([[0], []]).apply(P).tolist() == P.tolist()


class TestSymmetryReduction:
    """
    Canonical teleportation keeps exactly one representative per symmetry orbit.  On the 2-D axes under x <-> y,
    (+1,-1) and (-1,+1) form one orbit; (+1,+1) and (-1,-1) are their own -> 3 orbits.
    """

    SWAP = BlockSortSymmetry([[0, 1]])

    def test_canonical_enumeration_keeps_one_cell_per_orbit(self):
        """Exact canonical BFS: 3 of the 4 quadrants, one of the symmetric pair, a subset of the full set."""
        A, c = BaseExtractor.hyperplanes_to_matrix(_hps_axes_2d())
        found = cells.enumerate_cells_canonical(A, c, self.SWAP, seed=0)
        assert len(found) == 3
        assert ((1, -1) in found) ^ ((-1, 1) in found)
        assert set(found) <= set(cells.enumerate_cells(A, c, seed=0))

    def test_canonical_matches_true_orbit_count(self):
        """On an invariant arrangement the canonical count equals the ground-truth sign-vector orbit count."""
        hps = [
            Hyperplane(x, symbols=[x, y]),
            Hyperplane(y, symbols=[x, y]),
            Hyperplane(x - 2, symbols=[x, y]),
            Hyperplane(y - 2, symbols=[x, y]),
            Hyperplane(x + y - 3, symbols=[x, y]),  # self-symmetric
        ]
        A, c = BaseExtractor.hyperplanes_to_matrix(hps)
        true = _true_orbit_count(A, c, [(0, 1), (1, 0)])
        assert len(cells.enumerate_cells_canonical(A, c, self.SWAP, seed=0)) == true

    def test_ray_shooter_keeps_one_canonical_cell_per_orbit(self):
        """Heuristic: 3 cells, one of the symmetric pair, and every witness already in canonical (sorted) form."""
        result = RayShootingExtractor(seed=0, num_rays=50_000, symmetry=self.SWAP).extract(_hps_axes_2d())
        assert len(result) == 3
        assert ((1, -1) in result) ^ ((-1, 1) in result)
        for point in result.values():
            assert point[0] <= point[1]


# ----------------------------------------------------------------------
# Family symmetry groupings on real CMFs — "never lose a shard"
# ----------------------------------------------------------------------
#
# Ground truth here is computed independently of ``symmetry.py``: a coordinate
# transposition is a true shard symmetry iff (a) both coordinates share the same
# fractional shift (so the swap maps the shifted integer lattice onto itself) and
# (b) it is an exact symmetry of the CMF matrices, M_{s(k)}(s(x)) == M_k(x) for
# every axis k (checked by exact substitution at a generic rational point).


def _exact_transpositions(cmf, shift):
    """All coordinate pairs (i, j) whose swap is a true symmetry (see header)."""
    axes = list(cmf.matrices.keys())
    frac = [sp.Rational(s) - sp.floor(sp.Rational(s)) for s in shift]
    point = {ax: sp.Rational(7 * t + 3, 11 + 2 * t) for t, ax in enumerate(axes)}
    found = []
    for i, j in itertools.combinations(range(len(axes)), 2):
        if frac[i] != frac[j]:
            continue
        swap = [(axes[i], axes[j]), (axes[j], axes[i])]
        target = {axes[i]: axes[j], axes[j]: axes[i]}
        if all(
            sp.simplify(
                sp.Matrix(cmf.matrices[k]).subs(point)
                - sp.Matrix(cmf.matrices[target.get(k, k)]).subs(swap, simultaneous=True).subs(point)
            ).is_zero_matrix
            for k in axes
        ):
            found.append((i, j))
    return found


def _true_permutations(dim, transpositions):
    """Every permutation of the group generated by ``transpositions``.

    Transpositions generate the full symmetric group on each connected
    component of their graph, so the group is a product of S_k factors.
    """
    parent = list(range(dim))

    def root(a):
        while parent[a] != a:
            a = parent[a]
        return a

    for i, j in transpositions:
        parent[root(i)] = root(j)
    comps = {}
    for i in range(dim):
        comps.setdefault(root(i), []).append(i)
    comps = [cmp for cmp in comps.values() if len(cmp) > 1]
    perms = []
    for images in itertools.product(*[list(itertools.permutations(cmp)) for cmp in comps]):
        perm = list(range(dim))
        for cmp, img in zip(comps, images):
            for a, b in zip(cmp, img):
                perm[a] = b
        perms.append(perm)
    return perms


def _cmf_arrangement(cmf, shift):
    """The CMF's shifted hyperplane arrangement ``(A, c)`` as extraction uses it."""
    from ramanujantools import Position
    from dreamer.extraction.extractor import extract_cmf_hyperplanes
    from dreamer.utils.types import CMFData

    pos = Position(dict(zip(cmf.matrices.keys(), [sp.sympify(s) for s in shift])))
    hps = extract_cmf_hyperplanes(CMFData(cmf, pos))
    return BaseExtractor.hyperplanes_to_matrix([hp.apply_shift(pos) for hp in hps])


def _orbit_audit(cmf, shift):
    """Compare the code's symmetry reduction against the ground-truth orbits.

    :return: ``(n_true_orbits, n_merged, n_missing, n_representatives)`` where
        ``n_merged`` counts canonical signatures shared by cells of *different*
        true orbits (each one can drop a shard), and ``n_missing`` counts true
        orbits with no representative in the canonical enumeration.
    """
    from dreamer.extraction.v2 import symmetry_for_cmf

    A, c = _cmf_arrangement(cmf, shift)
    shift_arr = np.array([float(sp.Rational(s)) for s in shift])
    perms = _true_permutations(len(shift), _exact_transpositions(cmf, shift))
    finder = cells._make_interior_point_finder(A, c, epsilon=1e-6)

    def sign_of(z):
        return tuple(np.sign(A @ z + c).astype(np.int64).tolist())

    symmetry = symmetry_for_cmf(cmf, list(shift))
    orbit_of, sig_orbits = {}, {}
    for cell in cells.enumerate_cells(A, c, seed=0):
        z = finder(np.array(cell))
        if z is None:  # numerically thin cell: no deep-interior point to test
            continue
        x_abs = z + shift_arr
        orbit = frozenset(sign_of(x_abs[perm] - shift_arr) for perm in perms)
        orbit_of[cell] = orbit
        sig_orbits.setdefault(cells._canonical_signature(A, c, z, symmetry), set()).add(orbit)

    true_orbits = set(orbit_of.values())
    reps = cells.enumerate_cells_canonical(A, c, symmetry, seed=0)
    covered = {orbit_of[tuple(r)] for r in reps if tuple(r) in orbit_of}
    n_merged = sum(1 for orbits in sig_orbits.values() if len(orbits) > 1)
    return len(true_orbits), n_merged, len(true_orbits - covered), len(reps)


def _rt_pfq(p, q):
    from ramanujantools.cmf import pFq as rt_pFq
    return rt_pFq(p, q, -1)


def _rt_mg(m, n, p, q):
    from ramanujantools.cmf.meijer_g import MeijerG as rt_MeijerG
    return rt_MeijerG(m, n, p, q, -1)


_HALF = sp.Rational(1, 2)


class TestFamilyGroupings:
    """``symmetry_for_cmf`` must return absolute column groups that are true symmetries (fixed bug: groups used
    block-relative indices, and Meijer-G blocks were ordered b-first)."""

    @pytest.mark.parametrize("p, q, shift, expected", [
        (2, 2, [0, 0, 0, 0], [[0, 1], [2, 3]]),
        (3, 2, [0, _HALF, 1, 0, 3 * _HALF], [[0, 2]]),
        (2, 3, [0, 0, _HALF, 0, 3 * _HALF], [[0, 1], [2, 4]]),
        # negative shifts: the fractional part is v - floor(v), so -1/2 ~ 1/2 and -2/3 ~ 1/3 (not 2/3)
        (2, 1, [-_HALF, _HALF, 0], [[0, 1]]),
        (3, 1, [sp.Rational(1, 3), sp.Rational(2, 3), sp.Rational(-2, 3), 0], [[0, 2]]),
    ])
    def test_pfq_groups_are_absolute_column_indices(self, p, q, shift, expected):
        """pFq groups are absolute columns and split by fractional shift (mixed shifts are the regression cases)."""
        from dreamer.extraction.v2 import symmetry_for_cmf

        strat = symmetry_for_cmf(_rt_pfq(p, q), shift)
        assert sorted(sorted(int(i) for i in g) for g in strat.groups) == expected

    @pytest.mark.parametrize("m, n, p, q, expected", [
        # axes are a0..a_{p-1}, b0..b_{q-1}; blocks a[:n], a[n:], b[:m], b[m:]
        (2, 1, 3, 3, [[1, 2], [3, 4]]),
        (1, 1, 2, 2, []),
    ])
    def test_meijerg_groups_follow_a_then_b_axis_order(self, m, n, p, q, expected):
        """Meijer-G groups index a-axes first, then b-axes."""
        from dreamer.extraction.v2 import symmetry_for_cmf

        strat = symmetry_for_cmf(_rt_mg(m, n, p, q), [0] * (p + q))
        assert sorted(sorted(int(i) for i in g) for g in strat.groups) == expected

    def test_non_pfq_family_gets_no_symmetry(self):
        """A CMF of an unknown family gets no symmetry reduction (never a guessed one)."""
        from dreamer.extraction.v2 import symmetry_for_cmf

        class NotACMF:
            pass

        assert symmetry_for_cmf(NotACMF(), [0, 0]) is None

    @pytest.mark.parametrize("cmf_factory, shift", [
        (lambda: _rt_pfq(3, 2), [0, _HALF, 1, 0, 3 * _HALF]),
        (lambda: _rt_mg(2, 1, 3, 3), [0] * 6),
        (lambda: _rt_mg(2, 0, 1, 2), [0] * 3),
    ])
    def test_every_grouped_swap_is_a_true_symmetry(self, cmf_factory, shift):
        """Soundness: every pair inside a returned group is an exact symmetry of the CMF matrices."""
        from dreamer.extraction.v2 import symmetry_for_cmf

        cmf = cmf_factory()
        true_pairs = set(_exact_transpositions(cmf, shift))
        for g in symmetry_for_cmf(cmf, shift).groups:
            for i, j in itertools.combinations(sorted(int(v) for v in g), 2):
                assert (i, j) in true_pairs, f"columns {i},{j} grouped but not a symmetry"


class TestNoLostShards:
    """End to end on real CMF arrangements: canonical teleportation keeps exactly one shard of every true orbit."""

    @pytest.mark.parametrize("cmf_factory, shift, label, reference_orbits", [
        (lambda: _rt_pfq(3, 1), [0, 0, 0, 0], "pFq(3,1)", 50),
        (lambda: _rt_pfq(2, 2), [0, 0, 0, 0], "pFq(2,2)", 100),
        (lambda: _rt_pfq(2, 2), [0, _HALF, 0, 0], "pFq(2,2) mixed shift", None),
        (lambda: _rt_pfq(2, 2), [-_HALF, _HALF, 0, 0], "pFq(2,2) negative shift", None),
        (lambda: _rt_mg(2, 1, 2, 2), [0, 0, 0, 0], "MeijerG(2,1,2,2)", None),
    ])
    def test_every_true_orbit_is_represented_exactly_once(self, cmf_factory, shift, label, reference_orbits):
        """No canonical signature merges two orbits, no orbit lacks a shard, and the orbit counts match the ones
        recorded in context/shard_symmetries/SYMMETRIES.md (z = -1)."""
        n_orbits, n_merged, n_missing, n_reps = _orbit_audit(cmf_factory(), shift)
        assert n_merged == 0, f"{label}: {n_merged} canonical signatures merge distinct orbits"
        assert n_missing == 0, f"{label}: {n_missing}/{n_orbits} true orbits have no shard"
        assert n_reps == n_orbits, f"{label}: {n_reps} representatives for {n_orbits} orbits"
        if reference_orbits is not None:
            assert n_orbits == reference_orbits


class TestVerifySymmetryGroups:
    """The safety net drops any declared group that is not an exact symmetry."""

    def test_keeps_true_groups_unchanged(self):
        """Correct pFq groups pass the verifier unchanged."""
        from dreamer.extraction.v2 import verify_symmetry_groups

        kept = verify_symmetry_groups(_rt_pfq(3, 3), [[0, 1, 2], [3, 4, 5]], [0] * 6)
        assert [list(map(int, g)) for g in kept] == [[0, 1, 2], [3, 4, 5]]

    def test_drops_non_symmetries(self):
        """A planted non-symmetry (a0<->a1 of G^{2,1}_{3,3}), a mixed-fractional-shift group and singletons drop."""
        from dreamer.extraction.v2 import verify_symmetry_groups

        kept = verify_symmetry_groups(_rt_mg(2, 1, 3, 3), [[0, 1], [3, 4]], [0] * 6)
        assert [list(map(int, g)) for g in kept] == [[3, 4]]
        kept = verify_symmetry_groups(_rt_pfq(2, 2), [[0, 1], [2, 3]], [0, _HALF, 0, 0])
        assert [list(map(int, g)) for g in kept] == [[2, 3]]
        assert verify_symmetry_groups(_rt_pfq(2, 1), [[0], []], [0, 0, 0]) == []

    def test_factory_guards_against_a_wrong_family_grouping(self, monkeypatch):
        """Re-introduce the old b-first MeijerG blocks: the verifier must still prevent any shard from being lost."""
        from dreamer.extraction.v2 import symmetry as symmetry_mod

        def old_b_first_blocks(self, shift):
            return [(0, self.m), (self.m, self.q), (self.q, self.q + self.n), (self.q + self.n, None)]

        monkeypatch.setattr(symmetry_mod.MeijerGGrouping, "groups", old_b_first_blocks)
        n_orbits, n_merged, n_missing, _ = _orbit_audit(_rt_mg(2, 1, 2, 2), [0, 0, 0, 0])
        assert n_merged == 0
        assert n_missing == 0
