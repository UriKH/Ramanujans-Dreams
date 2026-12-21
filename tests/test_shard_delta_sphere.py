"""
Tests for the JSONL δ-on-sphere graphing script
(``graphs/shard_delta_sphere_jsonl.py``).

Scope is the data layer that decides what is drawn where (Agg backend, no display): the projection of
directions onto the sphere, the value read per record (right constant, right column), and the JSONL loaders
(merge without data loss, non-finite / missing values).  Pure plotting cosmetics are not tested.
"""

import importlib.util
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")  # no display needed

import numpy as np
import pytest
import sympy as sp

from dreamer.utils.constants.constant import Constant


# ---------------------------------------------------------------------------
# Import the script as a module.  It uses ``from __future__ import annotations``
# + dataclasses, so it must be registered in sys.modules *before* exec for the
# dataclass field-type resolution to succeed.
# ---------------------------------------------------------------------------

_MOD_PATH = Path(__file__).resolve().parents[1] / "graphs" / "shard_delta_sphere_jsonl.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("shard_delta_sphere_jsonl", _MOD_PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


sds = _load_module()


@pytest.fixture(scope="module")
def const():
    """A registered log(2) constant matching the example data's key."""
    return Constant.registry.get("log-2") or Constant("log-2", sp.log(2))


# ===========================================================================
# ProjectionSpec
# ===========================================================================

class TestProjectionSpec:
    def test_from_layout_embeds_dependent_coordinate(self):
        """A layout (x, y, z, d = x - y) maps free axes and embeds the dependent coordinate; bad layouts raise."""
        spec = sds.ProjectionSpec.from_layout(["x", "y", "z", (1, -1, 0)])
        assert spec.axes == (0, 1, 2) and spec.dependent == {3: (1.0, -1.0, 0.0)}
        np.testing.assert_allclose(spec.free_to_full(np.array([[0.3, 0.4, 0.5]]))[0], [0.3, 0.4, 0.5, -0.1])
        spec = sds.ProjectionSpec.from_layout([(2, 0, 0), "x", "y", "z"])
        assert spec.axes == (1, 2, 3) and spec.dependent == {0: (2.0, 0.0, 0.0)}
        with pytest.raises(ValueError):
            sds.ProjectionSpec.from_layout(["x", "x", "z"])          # no y
        with pytest.raises(ValueError):
            sds.ProjectionSpec.from_layout(["x", "y", "z", (1, -1)])  # bad coeffs
        with pytest.raises(ValueError):
            sds.ProjectionSpec.identity(2)

    def test_project_filters_off_subspace_and_normalises(self):
        """Directions off the layout's subspace are masked out; kept ones are unit vectors of the free coords."""
        spec = sds.ProjectionSpec.from_layout(["x", "y", "z", (1, 0, 0)])
        unit, mask = spec.project(np.array([[3.0, 0.0, 4.0, 3.0], [3.0, 0.0, 4.0, 99.0]]), tol=1e-6)
        assert mask.tolist() == [True, False]
        np.testing.assert_allclose(unit[0], [0.6, 0.0, 0.8])

    def test_ignoring_drops_coordinates(self):
        """ignoring(5, [0, 4]) projects onto coords 1..3 only, embeds back with zeros, and flags ignores_coords."""
        spec = sds.ProjectionSpec.ignoring(5, [0, 4])
        assert spec.axes == (1, 2, 3) and spec.ignores_coords is True
        unit, mask = spec.project(np.array([[3.0, 2.0, 0.0, 4.0, 7.0]]), tol=1e-6)
        assert mask.all()
        np.testing.assert_allclose(unit[0], np.array([2.0, 0.0, 4.0]) / np.linalg.norm([2.0, 0.0, 4.0]))
        np.testing.assert_allclose(spec.free_to_full(np.array([[0.6, 0.0, 0.8]]))[0], [0.0, 0.6, 0.0, 0.8, 0.0])
        assert sds.ProjectionSpec.identity(3).ignores_coords is False
        with pytest.raises(ValueError):
            sds.ProjectionSpec.ignoring(5, [0])      # leaves 4

    def test_from_constraints_folds_ratio_coordinates(self):
        """Fixed-ratio coords (x0:x1:y1 = 12:14:28) become dependents of the anchor x0 in the embedding."""
        syms = ["x0", "x1", "x2", "y0", "y1"]
        spec = sds.ProjectionSpec.from_constraints(5, syms, {"x0": 12, "x1": 14, "y1": 28})
        assert spec.axes == (0, 2, 3) and spec.ignores_coords is False
        emb = spec.free_to_full(np.eye(3))
        np.testing.assert_allclose(emb[0], [1.0, 14 / 12, 0.0, 0.0, 28 / 12])
        np.testing.assert_allclose(emb[1], [0.0, 0.0, 1.0, 0.0, 0.0])
        with pytest.raises(ValueError):          # only 2 fixed -> 4 effective axes
            sds.ProjectionSpec.from_constraints(5, syms, {"x0": 12, "y1": 28})


# ===========================================================================
# Value extractors
# ===========================================================================

class TestValueExtractors:
    def test_delta_value_reads_only_its_constant(self, const):
        """δ is read only from rows of the requested constant; missing δ gives None."""
        fn = sds.delta_value(const)
        assert fn({"constant": const.name, "delta": 0.28}) == pytest.approx(0.28)
        assert fn({"constant": const.name}) is None
        assert fn({"constant": "other", "delta": 0.28}) is None

    def test_eigenvalue_lognorm_value(self):
        """log|λ_k| / ||direction|| per eigenvalue index; λ = 0, zero direction or a missing λ_k give None."""
        rec = {"direction": [3, 4, 0], "eigenvalues": ["2.0", "0.5"]}
        assert sds.eigenvalue_lognorm_value(0)(rec) == pytest.approx(math.log(2.0) / 5.0)
        assert sds.eigenvalue_lognorm_value(1)(rec) == pytest.approx(math.log(0.5) / 5.0)
        fn0 = sds.eigenvalue_lognorm_value(0)
        assert fn0({"direction": [1, 0, 0], "eigenvalues": ["-2"]}) == pytest.approx(math.log(2.0))
        assert sds.eigenvalue_lognorm_value(1)({"direction": [1, 0, 0], "eigenvalues": ["2"]}) is None
        assert fn0({"direction": [0, 0, 0], "eigenvalues": ["2"]}) is None
        assert fn0({"direction": [1, 0, 0], "eigenvalues": ["0"]}) is None

    def test_resolve_value_fn_picks_the_requested_column(self):
        """CLI value selection: default δ, a plain field, a sympy attribute at the given subs, an eigenvalue."""
        def args(**kw):
            base = dict(field=None, metric=None, sympy_attr=None, eigen_lognorm=None, subs=None, value_label=None,
                        numeric_convergence_rate=None, neg_numeric_convergence_rate=None)
            base.update(kw)
            return SimpleNamespace(**base)

        assert sds._resolve_value_fn(args()) == (None, None)
        fn, label = sds._resolve_value_fn(args(field="limit_value"))
        assert label == "limit_value" and fn({"limit_value": 1.0}) == 1.0
        fn, label = sds._resolve_value_fn(args(sympy_attr="asymptotics", subs="n=10", value_label="asy"))
        assert label == "asy" and fn({"asymptotics": "n+5"}) == pytest.approx(15.0)
        assert fn({"asymptotics": "sqrt(-1) + n"}) is None                    # complex -> skipped
        fn, label = sds._resolve_value_fn(args(eigen_lognorm=1))
        assert "lambda_1" in label


# ===========================================================================
# JSONL loaders (temp shard file)
# ===========================================================================

def _fake_shard(symbols=("x", "y", "z")):
    """A minimal shard-like object accepted by the loaders' id derivation."""
    return SimpleNamespace(
        cmf_name="testcmf",
        encoding=(1, -1, 1),
        symbols=list(symbols),
        A=None,
    )


def _write_shard_jsonl(root: Path, shard, records):
    """Write shard trajectory records, flattening any legacy per-constant dicts
    (``delta_estimate`` / ``identified`` / ``extended_metrics``) into the current
    flat per-(trajectory, constant) schema (constant ``"log-2"``)."""
    _, shard_id, _ = sds.derive_cmf_and_shard_ids(shard)
    path = root / f"{shard_id}.jsonl"
    with open(path, "w") as f:
        for i, rec in enumerate(records):
            rec = dict(rec)
            rec.setdefault("trajectory_id", f"{shard_id}__t{i}")
            de = rec.pop("delta_estimate", None)
            idd = rec.pop("identified", None)
            em = rec.pop("extended_metrics", None)
            rec["constant"] = "log-2"
            if isinstance(de, dict) and "log-2" in de:
                rec["delta"] = de["log-2"]
            if isinstance(idd, dict):
                rec["identified"] = bool(idd.get("log-2", False))
            if isinstance(em, dict):
                rec.update(em)   # flatten metric columns to top level
            f.write(json.dumps(rec) + "\n")
    return path


class TestJsonlLoaders:
    def test_merge_keeps_flat_metric_columns(self, tmp_path):
        """A base row and a later Tier-2 patch of the same (trajectory, constant) merge without losing columns."""
        path = tmp_path / "s.jsonl"
        with open(path, "w") as f:
            f.write(json.dumps({"trajectory_id": "t1", "constant": "log-2",
                                "direction": [1, 0, 0], "gcd_slope": 14.5}) + "\n")
            f.write(json.dumps({"trajectory_id": "t1", "constant": "log-2",
                                "direction": [1, 0, 0]}) + "\n")
        merged = sds._merge_jsonl(path)
        assert merged[("t1", "log-2")]["gcd_slope"] == pytest.approx(14.5)

    def test_load_shard_trajectories_drops_unusable_rows(self, tmp_path, const):
        """Non-finite δ and rows without a direction are dropped; a missing file gives empty arrays."""
        shard = _fake_shard()
        _write_shard_jsonl(tmp_path, shard, [
            {"direction": [0, 0, 1], "delta_estimate": {"log-2": 0.2}},
            {"direction": [0, 1, 1], "delta_estimate": {"log-2": 0.3}},
            {"direction": [1, 1, 1], "delta_estimate": {"log-2": float("-inf")}},
            {"delta_estimate": {"log-2": 0.5}},
        ])
        dirs, vals = sds.load_shard_trajectories(shard, sds.delta_value(const), str(tmp_path))
        assert dirs.shape == (2, 3)
        np.testing.assert_allclose(sorted(vals), [0.2, 0.3])
        dirs, vals = sds.load_shard_trajectories(shard, sds.delta_value(const), str(tmp_path / "nope"))
        assert dirs.shape == (0, 3) and vals.shape == (0,)

    def test_load_shard_samples_keeps_all_rows(self, tmp_path, const):
        """Samples keep every row with its identified flag; unusable values are NaN; the value comes from value_fn."""
        shard = _fake_shard()
        _write_shard_jsonl(tmp_path, shard, [
            {"direction": [0, 0, 1], "delta_estimate": {"log-2": 0.3}, "identified": {"log-2": True},
             "extended_metrics": {"digits_per_step": 19.0}},
            {"direction": [0, 1, 1], "delta_estimate": {"log-2": float("-inf")}, "identified": {"log-2": False}},
            {"direction": [1, 1, 1], "identified": {"log-2": False}},
        ])
        dirs, vals, ident = sds.load_shard_samples(shard, sds.delta_value(const), const, str(tmp_path))
        assert dirs.shape == (3, 3) and ident.tolist() == [True, False, False]
        assert vals[0] == pytest.approx(0.3) and np.isnan(vals[1]) and np.isnan(vals[2])
        _, vals, _ = sds.load_shard_samples(shard, sds.extended_metric_value("digits_per_step"), const,
                                            str(tmp_path))
        assert vals[0] == pytest.approx(19.0)

    def test_shard_has_identified_and_path_order(self, tmp_path, const):
        """shard_has_identified is True only with an identified row (False for an absent file); path keeps order."""
        shard = _fake_shard()
        _write_shard_jsonl(tmp_path, shard, [
            {"direction": [1, 0, 0], "identified": {"log-2": False}},
            {"direction": [2, 0, 0], "identified": {"log-2": True}},
            {"direction": [3, 0, 0], "identified": {"log-2": False}},
        ])
        assert sds.shard_has_identified(shard, const, str(tmp_path)) is True
        assert sds.shard_has_identified(_fake_shard(("a", "b")), const, str(tmp_path / "x")) is False
        np.testing.assert_allclose(sds.load_path_directions(shard, str(tmp_path))[:, 0], [1, 2, 3])


# ===========================================================================
# Colorbar norm helpers
# ===========================================================================

def test_make_norm_snaps_and_widens():
    """The colorbar range covers the data, snaps to the step, and a constant field is widened to a valid range."""
    _, vmin, vmax, step = sds._make_norm(np.array([-0.55, 0.31]), 0.2)
    assert step == 0.2 and vmin == pytest.approx(-0.6) and vmax == pytest.approx(0.4)
    _, vmin, vmax, _ = sds._make_norm(np.array([2.0, 2.0, 2.0]), None)
    assert vmin < vmax
