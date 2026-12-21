"""
Tests for the δ-vs-depth graphing script (``graphs/delta_vs_depth.py``).

Scope is the pure input-parsing / grid / tail-error-bound layer (the δ /
kamidelta computation itself exercises the production attribute handler + LIReC
and is covered by the attribute-management tests; the error-bound statistics are
tested here against a fake handler).  The Agg backend is forced so no display is
needed.
"""

import importlib.util
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import numpy as np
import pytest

_MOD_PATH = Path(__file__).resolve().parents[1] / "graphs" / "delta_vs_depth.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("delta_vs_depth", _MOD_PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


dvd = _load_module()


def test_parse_point_and_trajectories():
    """Points parse with brackets/spaces, integer floats and exact rationals (sympy, not floats); junk is refused."""
    import sympy as sp
    assert dvd.parse_point("(-3, 1, -1)") == (-3, 1, -1)
    assert dvd.parse_point("-3,1,-1") == (-3, 1, -1)
    assert dvd.parse_point("[2, 0, 0, 5]") == (2, 0, 0, 5)
    assert dvd.parse_point("(1.0, 2.0, -3.0)") == (1, 2, -3)
    out = dvd.parse_point("(0, 1, 3, -1/2, 5, 7, 7/2)")
    assert out == (0, 1, 3, sp.Rational(-1, 2), 5, 7, sp.Rational(7, 2))
    assert out[3] == sp.Rational(-1, 2) and out[3].q == 2
    for bad in ("(abc, 2, 3)", "()"):
        with pytest.raises(ValueError):
            dvd.parse_point(bad)
    assert dvd.parse_trajectories(["(-1, 3, 0)", "(-1, 2, -1)"]) == [(-1, 3, 0), (-1, 2, -1)]


def test_depth_grid():
    """The depth grid is sorted, unique, within [2, max_depth] (also when it must dedupe); max_depth < 2 is refused."""
    for max_depth in (200, 5):
        g = dvd.depth_grid(max_depth, 20)
        assert g == sorted(set(g)) and g[0] >= 2 and g[-1] == max_depth
    with pytest.raises(ValueError):
        dvd.depth_grid(1, 10)


def test_resolve_constant():
    """Registered names, sympy expressions and the log-2 shortcut resolve to the right value; unknowns exit."""
    import sympy as sp
    assert dvd._resolve_constant("pi", None).name == "pi"
    c = dvd._resolve_constant("zeta(2)", None)
    assert c.name == "zeta(2)" and sp.simplify(c.value_sympy - sp.pi**2 / 6) == 0
    assert sp.simplify(dvd._resolve_constant("log-2", None).value_sympy - sp.log(2)) == 0
    with pytest.raises(SystemExit):
        dvd._resolve_constant("not_a_constant_xyz", None)


def test_build_cmf_from_expr():
    """``pFq(p, q, z)`` builds a (p+q)-axis CMF with zero shift and the inv-T flag; malformed input is refused."""
    cd = dvd.build_cmf_from_expr("pFq(2, 1, -1)", use_inv_t=False)
    assert len(cd.cmf.matrices) == 3  # p + q
    assert cd.use_inv_t is False and cd.cmf_name == "pFq(2, 1, -1)"
    assert all(int(v) == 0 for v in cd.shift.values())
    assert dvd.build_cmf_from_expr("pFq(2, 1, 1)", use_inv_t=True).use_inv_t is True
    for bad in ("pFq 2 1 -1", "pFq(2, 1)", "MeijerG(1, 2)"):
        with pytest.raises(ValueError):
            dvd.build_cmf_from_expr(bad, use_inv_t=False)


class _FakeHandler:
    """Minimal handler exposing ``delta_sequence`` / ``delta`` for the tail
    error-bound layer — returns a preset δ per depth via a callable."""

    def __init__(self, fn):
        self._fn = fn

    def delta_sequence(self, depths):
        return [self._fn(d) for d in depths]

    def delta(self, d):
        return self._fn(d)


class TestComputeErrorBound:
    def test_matches_numpy_on_converged_tail(self):
        """mean / std / SEM of the last `window` depths equal numpy's, and a flat tail is marked converged."""
        # A flat tail with small zero-mean noise: mean/std/sem must equal the
        # numpy reference over exactly the last-`window` integer depths.
        rng = np.random.default_rng(0)
        noise = {d: float(rng.normal(0, 0.01)) for d in range(1, 501)}
        h = _FakeHandler(lambda d: 0.30 + noise[d])
        eb = dvd.compute_error_bound(h, 500, 100)
        tail = np.array([0.30 + noise[d] for d in range(401, 501)])
        assert eb["n"] == 100
        assert eb["depth_lo"] == 401 and eb["depth_hi"] == 500
        assert eb["mean"] == pytest.approx(float(tail.mean()))
        assert eb["std"] == pytest.approx(float(tail.std(ddof=1)))
        assert eb["sem"] == pytest.approx(float(tail.std(ddof=1)) / np.sqrt(100))
        assert eb["converged"] is True

    def test_trending_tail_flagged_not_converged(self):
        """A drifting tail (drift > scatter) is reported but marked not converged."""
        # A strong linear drift makes total drift exceed the scatter → the
        # bound is reported but marked not-converged.
        rng = np.random.default_rng(1)
        h = _FakeHandler(lambda d: 0.30 + 0.002 * d + float(rng.normal(0, 0.001)))
        eb = dvd.compute_error_bound(h, 500, 100)
        assert eb["drift"] > eb["std"]
        assert eb["converged"] is False

    def test_edges(self):
        """window < 2 disables the bound; non-finite δ are dropped from n; the tail starts at depth 2, not 1."""
        h = _FakeHandler(lambda d: 0.3)
        assert dvd.compute_error_bound(h, 500, 0) is None
        assert dvd.compute_error_bound(h, 500, 1) is None
        eb = dvd.compute_error_bound(h, 10, 100)
        assert eb["depth_lo"] == 2 and eb["depth_hi"] == 10
        h = _FakeHandler(lambda d: float("-inf") if d % 2 == 0 else 0.3)
        assert dvd.compute_error_bound(h, 500, 100)["n"] == sum(1 for d in range(401, 501) if d % 2 == 1)


def _eb(mean, std, converged=True):
    """A minimal error-bound dict for summary / render tests."""
    return {"mean": mean, "std": std, "sem": std / 10.0, "slope": 0.0,
            "drift": 0.0 if converged else 10 * std, "last": mean, "n": 100,
            "depth_lo": 3901, "depth_hi": 4000, "converged": converged}


def test_error_summary_lines():
    """One summary line per trajectory and kind (δ, kamiδ) with SEM and depth range; missing bounds skipped;
    unconverged bounds flagged."""
    results = [((1, 2), None, None, _eb(0.3, 0.01), _eb(0.29, 0.02))]
    lines = dvd._error_summary_lines(results, [dvd._KIND_DELTA, dvd._KIND_KAMI])
    assert len(lines) == 2
    assert "δ" in lines[0] and "kamiδ" in lines[1]
    assert "SEM" in lines[0] and "depths 3901–4000" in lines[0]
    results = [((1, 2), None, None, _eb(0.3, 0.01), None)]
    lines = dvd._error_summary_lines(results, [dvd._KIND_DELTA, dvd._KIND_KAMI])
    assert len(lines) == 1 and "kamiδ" not in lines[0]
    results = [((1, 2), None, None, _eb(0.3, 0.01, converged=False), None)]
    assert "not converged" in dvd._error_summary_lines(results, [dvd._KIND_DELTA])[0]


def test_plot_curves_renders():
    """Overlay and separate modes render with a footer legend; the SEM footer text appears only when enabled."""
    import matplotlib.pyplot as plt
    depths = dvd.depth_grid(500, 8, 2)
    delta = np.linspace(0.30, 0.31, len(depths))
    results = [((11, 13, 2), delta, delta - 0.05, _eb(0.305, 0.01), _eb(0.255, 0.01))]
    fig = dvd.plot_curves(depths, results, constant_name="zeta(2)", title="t", show_error_bound=True)
    assert fig.legends, "expected a figure-level footer legend"
    assert any("SEM" in t.get_text() and "±" in t.get_text() for t in fig.texts)
    plt.close(fig)
    fig = dvd.plot_curves(depths, results, constant_name="zeta(2)", separate=True, show_error_bound=True)
    assert len(fig.axes) >= 2 and fig.legends      # δ axis + kamidelta axis (+ colorbar)
    plt.close(fig)
    fig = dvd.plot_curves(depths, results, constant_name="zeta(2)", show_error_bound=False)
    assert not any("SEM" in t.get_text() for t in fig.texts)
    plt.close(fig)


class TestFastKamideltaMatchesProduction:
    """The graph's fast kamidelta (single-walk prefix fits) must match the
    production ``delta_prediction`` (per-depth slow path) — same eigenvalue-pair
    selection and the same δ-consistent ``gcd_slope`` walk.  Uses a real handler
    (LIReC + walk) on a small, quick-to-identify log(2) trajectory."""

    def test_fast_matches_slow(self):
        """Fast kamiδ equals the production ``delta_prediction`` to 1e-6 at three depths of a log(2) ray; an
        unidentified δ (NaN) short-circuits to all-NaN without touching the handler."""
        out = dvd._fast_kamidelta(None, [2, 5, 10], float("nan"))
        assert out.shape == (3,) and np.all(np.isnan(out))

        import sympy as sp
        from ramanujantools import Position
        from ramanujantools.cmf import pFq
        from dreamer.utils.storage.trajectory_attributes import TrajectoryAttributesHandler

        cmf = pFq(2, 1, -1)
        syms = list(cmf.matrices.keys())
        start = Position({s: sp.Rational(v) for s, v in zip(syms, (-1, 2, 1))})
        direction = Position({s: sp.Rational(v) for s, v in zip(syms, (-4, 8, 5))})
        h = TrajectoryAttributesHandler.from_cmf(
            cmf, direction, start, sp.log(2), walk_depth=280, walk_type=1)

        depths = [200, 240, 280]
        fast = dvd._fast_kamidelta(h, depths, h.delta(280))
        assert fast is not None
        for d, kf in zip(depths, fast):
            slow = h.delta_prediction(d)
            assert slow is not None
            assert abs(float(kf) - float(slow["predicted_delta"])) < 1e-6


class TestMain:
    def test_runs_with_the_identification_config(self, monkeypatch, tmp_path):
        """``main`` reads only existing config knobs (``search.IDENTIFY_DEPTH`` was replaced by the identification
        pipeline's ``identification.DEPTH_LADDER``); the heavy δ computation is stubbed."""
        nan = np.full(3, np.nan)
        monkeypatch.setattr(dvd, "compute_curves", lambda *a, **k: (nan, nan, None, None))
        rc = dvd.main(["--cmf", "pFq(2,1,-1)", "--start", "(1,1,1)", "--trajectories", "(1,1,1)",
                       "--max-depth", "20", "--num-points", "3", "--no-show", "--save", str(tmp_path / "f.png")])
        assert rc in (0, 1, None)
