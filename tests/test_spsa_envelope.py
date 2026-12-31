"""
Tests for the envelope mode of HybridSPSASearch (``SPSA_MODE='envelope'``, R88 (search optimizer)).

The envelope search is a port of the R88 research optimizer ``run_env3`` (cfg
``grad=1;plateau=3;lastlook=100;lookahead=99;rows=1;min_gain=0.0001;short=3``, in
``context/investigations/search_speed/r88_optimizer/mlsl.py``).

Coverage, by category:
  - Parity (regression against the research code): on a synthetic δ landscape the RD port walks the same rays in
    the same order, and ends on the same best ray and δ, as the research ``run_env3`` (frozen trace, 2 seeds).
  - Contract: every ray asked for is in the cone and within the length cap; every walked ray goes through the
    run's evaluators (and so the sink); nothing identifying raises ``NoInitialIdentification``; mpmath's precision
    is left unchanged.
  - Reproducibility: the same GLOBAL_SEED gives the same run; another seed gives another sample.
  - Dispatch: ``SPSA_MODE='envelope'`` runs the envelope search and sets the method's result fields; an unknown
    mode still raises.
  - Configuration: the shipped defaults are the final research version; bad ``ENVELOPE_*`` values are rejected.
  - Integration: one small run through the usual route (formatter → loader → extraction → HybridSPSAMod) with real
    walks.
"""

import hashlib
import math

import mpmath
import numpy as np
import pytest
import sympy as sp

from ramanujantools import Position
from ramanujantools.cmf import pFq as rt_pFq

from dreamer import e
from dreamer.configs import config
from dreamer.extraction.hyperplanes import Hyperplane
from dreamer.extraction.shard import Shard
from dreamer.search.methods.flatland.geometry import FlatlandGeometry
import dreamer.search.methods.gradient_ascent.spsa_adam_ascent as spsa

search_config = config.search

#: The synthetic landscape's peaks in real coordinates (x0, x1, y0) of the cone x0 >= 0, x1 >= 0: (direction,
#: height, width in radians).  Three hills of different heights, so the multi-start part matters.
PEAKS = (((3.3, 1.0, 2.1), 0.30, 0.20), ((1.0, 4.2, -2.3), 0.29, 0.15), ((2.1, 1.7, -5.0), 0.25, 0.12))


def synthetic_delta(key):
    """
    The synthetic δ of a primitive real ray (a deterministic function of the ray only): the highest of three
    quadratic hills in the ray angle, plus a small lattice ripple (plateaus and tiny gains for the plateau /
    min-gain rules); rays within ~25° of +y0 do not identify.  Shared with the fixture generator
    ``context/investigations/search_speed/r88_optimizer/make_env3_parity_fixture.py``.
    :param key: Primitive real ray (tuple of ints).
    :return: ``(δ, identified)``; ``(-inf, False)`` when not identified.
    """
    v = np.asarray(key, dtype=np.float64)
    n = float(np.linalg.norm(v))
    if n == 0:
        return float("-inf"), False
    u = v / n
    if u[2] > 0.9:
        return float("-inf"), False
    best = -math.inf
    for p, h, w in PEAKS:
        q = np.asarray(p) / np.linalg.norm(p)
        ang = math.acos(max(-1.0, min(1.0, float(u @ q))))
        best = max(best, h - 0.1 * (ang / w) ** 2)
    ripple = 3e-4 * math.sin(3 * key[0] + 5 * key[1] + 7 * key[2])
    return float(best + ripple), True


#: The stored rows given to both implementations (flatland = real coordinates on this shard), best first.
ROWS = ((2, 1, 1), (1, 3, 0))

#: Frozen trace of the research ``run_env3`` on :func:`synthetic_delta` (shard below, L2 cap 30, the final cfg,
#: short=3,
#: rows :data:`ROWS`), made by ``make_env3_parity_fixture.py`` from mlsl.py as of 2026-12-31.  ``walks``: distinct
#: rays in the order first asked for; ``sha256``: of that sequence (one ``x,y,z`` line per ray).
PARITY_TRACE = {
    1: {"walks": 527, "sha256": "13072c8710c3866414dc241a6023a3e1fc324f23e092e89b58c0ff2e92489830", "head": [[2, 9, 11], [14, 2, -1], [2, 0, -3], [8, 12, 1], [0, 11, 9], [7, 5, -11], [3, 14, -3], [7, 3, 12], [11, 8, -4], [8, 11, 3], [7, 12, 3], [9, 5, -10], [1, 10, -11], [13, 1, 5], [4, 4, 13], [9, 8, -7], [2, 3, -14], [13, 5, 4], [4, 10, 9], [13, 1, -5]], "best": 0.3000047860909374, "best_dir": [23, 7, 15], "starts": 22, "local_steps": 40, "stop": "starts_exhausted", "end_reasons": {"resolution": 2, "basin": 20}, "short_rays": 120},  # noqa: E501
    2: {"walks": 471, "sha256": "a3b510e5e16b93055515cbeebf88f06c245c8d1b6f24834994a791a4fb71b87b", "head": [[4, 9, -10], [13, 4, 4], [3, 1, 14], [5, 13, -3], [11, 9, -1], [8, 7, 10], [1, 14, 0], [7, 1, -13], [5, 3, 4], [11, 7, -5], [4, 13, -4], [8, 4, 11], [3, 11, 9], [14, 1, -3], [1, 5, -14], [11, 8, 3], [2, 4, 13], [14, 4, -1], [1, 9, -11], [14, 0, 1]], "best": 0.3000047860909374, "best_dir": [23, 7, 15], "starts": 21, "local_steps": 30, "stop": "starts_exhausted", "end_reasons": {"resolution": 1, "basin": 20}, "short_rays": 90},  # noqa: E501
}


def _shard():
    """The 3-D cone x0 >= 0, x1 >= 0 (y0 free) of pFq(2, 1, 1); flatland = real coordinates, integer cone rows."""
    cmf = rt_pFq(2, 1, sp.Integer(1))
    syms = list(cmf.matrices.keys())
    zero = Position({s: sp.Integer(0) for s in syms})
    hps = [Hyperplane(syms[0], syms), Hyperplane(syms[1], syms)]
    interior = Position({syms[0]: sp.Integer(1), syms[1]: sp.Integer(1), syms[2]: sp.Integer(0)})
    return Shard(cmf, e, hps, [1, 1], zero, interior)


@pytest.fixture
def shard():
    return _shard()


class Recorder:
    """Stands in for the evaluators: δ from :func:`synthetic_delta`, every request recorded, a sink row per ray."""

    def __init__(self, geom, delta_fn=synthetic_delta):
        self.geom = geom
        self.delta_fn = delta_fn
        self.order = []           # distinct primitive rays, in the order first asked for
        self.seen = set()
        self.asked = []           # every flatland vector asked for
        self.sunk = set()

    def _one(self, z, ctx):
        z = np.asarray(z, dtype=np.int64)
        self.asked.append(z.copy())
        k = tuple(int(x) for x in self.geom.lift_primitive(z))
        if k not in self.seen:
            self.seen.add(k)
            self.order.append(k)
        if ctx is not None and ctx.get("sink") is not None:
            ctx["sink"](("row", k))
        return self.delta_fn(k)

    def single(self, z, **ctx):
        return self._one(z, ctx)

    def batch(self, z_list, *, eval_ctx=None, pool=None, valid_fn=None, prefetcher=None, speculate=None):
        return [self._one(z, eval_ctx) for z in z_list]


def _install(monkeypatch, rec):
    import dreamer.search.methods.gradient_ascent.envelope as env_mod
    for mod in (spsa, env_mod):
        if hasattr(mod, "evaluate_in_flatland"):
            monkeypatch.setattr(mod, "evaluate_in_flatland", rec.single)
        if hasattr(mod, "evaluate_batch"):
            monkeypatch.setattr(mod, "evaluate_batch", rec.batch)


def _cfg(monkeypatch, **kw):
    base = dict(SPSA_MODE="envelope", SEARCH_MAX_TRAJ_LEN=30.0, SEARCH_TRAJ_NORM="l2", GLOBAL_SEED=7)
    base.update(kw)
    for k, v in base.items():
        monkeypatch.setattr(search_config, k, v, raising=False)


def _ctx(geom, shard, sink):
    return dict(geom=geom, shard=shard, start=shard.get_interior_point(), constant=e, cmf_id="", shard_id="sid",
                shard_encoding_str="", sink=sink, seen_trajectories={}, handler_cache={}, stats=None)


def _sha(order):
    return hashlib.sha256("\n".join(",".join(str(x) for x in k) for k in order).encode()).hexdigest()


def _run_method(shard, sink=None, seed_rows=None):
    m = spsa.HybridSPSASearch(shard, e, use_LIReC=False)
    m.run(constant=e, cmf_id="", shard_id="sid", shard_encoding_str="", sink=sink or (lambda x: None),
          seen_trajectories={}, seed_trajectories=seed_rows)
    return m


# ----------------------------------------------------------------------------------------------------------------
# Parity with the research code
# ----------------------------------------------------------------------------------------------------------------
class TestParity:
    @pytest.mark.parametrize("seed", [1, 2])
    def test_same_walks_and_best_as_research_run_env3(self, seed, shard, monkeypatch):
        """Same δ values → same decisions: the port asks for the same rays in the same order (count and sha256 of
        the sequence) and ends on the same best ray and δ, with the same number of local searches and steps."""
        from dreamer.search.methods.gradient_ascent.envelope import envelope_search
        _cfg(monkeypatch)
        geom = FlatlandGeometry(shard)
        rec = Recorder(geom)
        _install(monkeypatch, rec)
        res = envelope_search(geom=geom, eval_ctx=_ctx(geom, shard, None),
                              rows=[np.array(r, dtype=np.int64) for r in ROWS], seed=seed)
        ref = PARITY_TRACE[seed]
        assert rec.order[:len(ref["head"])] == [tuple(k) for k in ref["head"]]
        assert len(rec.order) == ref["walks"]
        assert _sha(rec.order) == ref["sha256"]
        assert [int(x) for x in geom.lift_primitive(res.best_z)] == ref["best_dir"]
        assert res.best_delta == pytest.approx(ref["best"], abs=0, rel=0)
        assert res.starts == ref["starts"]
        assert res.local_steps == ref["local_steps"]
        assert res.stop == ref["stop"]
        assert res.end_reasons == ref["end_reasons"]
        assert res.short_rays == ref["short_rays"] > 0


# ----------------------------------------------------------------------------------------------------------------
# Contract
# ----------------------------------------------------------------------------------------------------------------
class TestContract:
    @pytest.mark.parametrize("norm,cap", [("l2", 30.0), ("l1", 40.0)])
    def test_every_ray_is_in_the_cone_and_within_the_cap(self, norm, cap, shard, monkeypatch):
        """No ray outside the cone or longer than SEARCH_MAX_TRAJ_LEN (in SEARCH_TRAJ_NORM, primitive ray) is
        ever asked for."""
        _cfg(monkeypatch, SEARCH_TRAJ_NORM=norm, SEARCH_MAX_TRAJ_LEN=cap)
        geom = FlatlandGeometry(shard)
        rec = Recorder(geom)
        _install(monkeypatch, rec)
        _run_method(shard)
        Z = np.array(rec.asked)
        assert len(Z) > 100
        assert geom.is_inside_many(Z).all()
        assert (geom.traj_norm_many(Z, norm) <= cap).all()

    def test_every_walked_ray_reaches_the_sink(self, shard, monkeypatch):
        """Every ray goes through the run's evaluators with the run's eval_ctx, whose sink writes the row; the
        reported walks are the distinct rays asked for."""
        _cfg(monkeypatch)
        geom = FlatlandGeometry(shard)
        rec = Recorder(geom)
        _install(monkeypatch, rec)
        sunk = set()
        m = _run_method(shard, sink=lambda item: sunk.add(item[1]))
        assert sunk == set(rec.order)
        assert m.diagnostics["walks"] == len(rec.order)

    def test_nothing_identifying_raises(self, shard, monkeypatch):
        """A shard where no ray identifies raises NoInitialIdentification (as the batched mode)."""
        _cfg(monkeypatch, ENVELOPE_SAMPLE=20, ENVELOPE_MORE=10)
        geom = FlatlandGeometry(shard)
        rec = Recorder(geom, delta_fn=lambda k: (float("-inf"), False))
        _install(monkeypatch, rec)
        with pytest.raises(spsa.NoInitialIdentification):
            _run_method(shard)

    def test_short_rays_are_the_shortest_primitive_rays_within_the_step_angle(self):
        """The short-ray ladder (s = 1, 1.08, 1.08², … up to the cap): rint(c·s) reduced by its gcd, first
        occurrences, kept within angle a of c; at most k, shortest first."""
        from dreamer.search.methods.gradient_ascent.envelope import short_rays
        c = np.array([3.02, 1.0, 1.99])
        c /= np.linalg.norm(c)
        got = [tuple(int(x) for x in z) for z in short_rays(c, math.radians(6), 3, 30.0)]
        assert got[0] == (3, 1, 2)
        assert len(got) == 3
        for z in got:
            u = np.asarray(z, float) / np.linalg.norm(z)
            assert float(u @ c) >= math.cos(math.radians(6))
            assert math.gcd(*z) == 1
        assert short_rays(c, math.radians(6), 0, 30.0) == []
        assert short_rays(c, math.radians(6), 3, 0.5) == []      # cap below the first rung

    def test_a_short_ray_within_the_step_angle_is_walked(self, shard, monkeypatch):
        """A short exact ray near a local ascent's centre is walked with the step's batch (ENVELOPE_SHORT_RAYS);
        with the fix off a run with the same seed never walks it."""
        walked = {}
        for k in (3, 0):
            _cfg(monkeypatch, ENVELOPE_SHORT_RAYS=k)
            geom = FlatlandGeometry(shard)
            rec = Recorder(geom)
            _install(monkeypatch, rec)
            m = _run_method(shard)
            walked[k] = (set(rec.order), m.diagnostics["short_rays"])
        assert walked[3][1] > 0 and walked[0][1] == 0
        short_only = {r for r in walked[3][0] - walked[0][0] if np.linalg.norm(r) < 6}
        assert short_only, "no short ray walked only with the fix — test is vacuous"

    def test_mpmath_precision_unchanged(self, shard, monkeypatch):
        _cfg(monkeypatch)
        geom = FlatlandGeometry(shard)
        _install(monkeypatch, Recorder(geom))
        dps = mpmath.mp.dps
        _run_method(shard)
        assert mpmath.mp.dps == dps


# ----------------------------------------------------------------------------------------------------------------
# Reproducibility
# ----------------------------------------------------------------------------------------------------------------
class TestReproducibility:
    def test_same_global_seed_same_run(self, shard, monkeypatch):
        """Same GLOBAL_SEED (and shard, constant) → the same rays in the same order and the same result."""
        runs = []
        for _ in range(2):
            _cfg(monkeypatch, GLOBAL_SEED=11)
            geom = FlatlandGeometry(shard)
            rec = Recorder(geom)
            _install(monkeypatch, rec)
            m = _run_method(shard)
            runs.append((rec.order, m.best_delta, tuple(int(x) for x in m.best_trajectory), m.diagnostics))
        assert runs[0] == runs[1]

    def test_other_global_seed_other_sample(self, shard, monkeypatch):
        orders = []
        for s in (11, 12):
            _cfg(monkeypatch, GLOBAL_SEED=s)
            geom = FlatlandGeometry(shard)
            rec = Recorder(geom)
            _install(monkeypatch, rec)
            _run_method(shard)
            orders.append(rec.order)
        assert orders[0] != orders[1]


# ----------------------------------------------------------------------------------------------------------------
# Dispatch
# ----------------------------------------------------------------------------------------------------------------
class TestDispatch:
    def test_envelope_mode_runs_envelope_search(self, shard, monkeypatch):
        """SPSA_MODE='envelope' runs envelope_search and sets best_delta / best_trajectory / diagnostics."""
        _cfg(monkeypatch)
        geom = FlatlandGeometry(shard)
        rec = Recorder(geom)
        _install(monkeypatch, rec)
        import dreamer.search.methods.gradient_ascent.envelope as env_mod
        calls = []
        real = env_mod.envelope_search

        def spy(**kw):
            calls.append(kw)
            return real(**kw)
        monkeypatch.setattr(spsa, "envelope_search", spy)
        m = _run_method(shard)
        assert len(calls) == 1
        assert math.isfinite(m.best_delta)
        assert m.best_delta == synthetic_delta(tuple(int(x) for x in geom.lift_primitive(m.best_trajectory)))[0]
        assert m.best_delta == max(synthetic_delta(k)[0] for k in rec.order)
        for key in ("walks", "starts", "local_steps", "stop", "end_reasons", "phase_walks", "optima", "boender",
                    "short_rays"):
            assert key in m.diagnostics
        assert m.macro_steps == m.diagnostics["local_steps"]

    def test_stored_rows_are_walked(self, shard, monkeypatch):
        """With ENVELOPE_STORED_ROWS the identified stored rows (seed_trajectories) are walked with the sample."""
        from dreamer.search.methods.flatland.evaluator import flatland_trajectory_key
        _cfg(monkeypatch)
        geom = FlatlandGeometry(shard)
        rec = Recorder(geom)
        _install(monkeypatch, rec)
        syms = geom.symbols

        def row(direction, delta):
            z = geom.to_flatland(Position(dict(zip(syms, direction))))
            _, tid, _ = flatland_trajectory_key(z, geom=geom, shard=shard, start=shard.get_interior_point(),
                                                shard_id="sid", shard_encoding_str="")
            return tid, {"e": {"direction": direction, "delta": delta, "identified": True,
                               "start_point": ["1", "1", "0"]}}
        rows = dict([row([5, 3, 1], 0.2), row([1, 6, -1], 0.1)])
        _run_method(shard, seed_rows=rows)
        assert (5, 3, 1) in rec.seen and (1, 6, -1) in rec.seen

    def test_unknown_mode_raises(self, shard, monkeypatch):
        _cfg(monkeypatch, SPSA_MODE="envelop")
        with pytest.raises(ValueError, match="envelope"):
            _run_method(shard)


# ----------------------------------------------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------------------------------------------
class TestConfig:
    def test_defaults_are_the_final_research_version(self):
        """grad=1; plateau=3; lastlook=100; lookahead=99; rows=1; min_gain=1e-4; short=3, and the v3 core values."""
        from dataclasses import fields
        d = {f.name: f.default for f in fields(type(search_config))}
        assert d["SPSA_MODE"] == "batched"
        expected = dict(ENVELOPE_SAMPLE=300, ENVELOPE_MORE=100, ENVELOPE_SAMPLE_RES_DEG=4.0, ENVELOPE_WINDOW_DEG=3.0,
                        ENVELOPE_R_MULT=1.5, ENVELOPE_STEP_DEG=6.0, ENVELOPE_RHO=3.0, ENVELOPE_GROW=1.5,
                        ENVELOPE_SHRINK=0.7, ENVELOPE_PROBES=0, ENVELOPE_IMPROVE=1e-9, ENVELOPE_MAX_STEPS=200,
                        ENVELOPE_LOCAL_POLISH=2, ENVELOPE_QUIET=5, ENVELOPE_BASIN_RUN=10, ENVELOPE_CONV_TOL=1e-4,
                        ENVELOPE_MAX_LOCAL=40, ENVELOPE_POLISH=3, ENVELOPE_GRADIENT=True, ENVELOPE_MOMENTUM=0.5,
                        ENVELOPE_PLATEAU=3, ENVELOPE_TIE=1e-4, ENVELOPE_LASTLOOK=100, ENVELOPE_LOOKAHEAD=99,
                        ENVELOPE_STORED_ROWS=True, ENVELOPE_MIN_GAIN=1e-4, ENVELOPE_SHORT_RAYS=3)
        assert {k: d[k] for k in expected} == expected

    @pytest.mark.parametrize("knob,value", [("ENVELOPE_SHRINK", 1.0), ("ENVELOPE_GROW", 0.9),
                                            ("ENVELOPE_SAMPLE", 1), ("ENVELOPE_LOOKAHEAD", -1),
                                            ("ENVELOPE_POLISH", 4), ("ENVELOPE_STEP_DEG", 0.0),
                                            ("ENVELOPE_GRADIENT", 1), ("ENVELOPE_MAX_LOCAL", 0),
                                            ("ENVELOPE_SHORT_RAYS", -1), ("ENVELOPE_SHORT_RAYS", 1.5)])
    def test_bad_values_are_rejected(self, knob, value, monkeypatch):
        monkeypatch.setattr(search_config, knob, value)
        with pytest.raises(ValueError, match=knob):
            search_config.validate()

    def test_bad_value_fails_the_run_at_once(self, shard, monkeypatch):
        _cfg(monkeypatch, ENVELOPE_RHO=0.0)
        _install(monkeypatch, Recorder(FlatlandGeometry(shard)))
        with pytest.raises(ValueError, match="ENVELOPE_RHO"):
            _run_method(shard)

    def test_unknown_mode_rejected_by_validate(self, monkeypatch):
        monkeypatch.setattr(search_config, "SPSA_MODE", "envelop")
        with pytest.raises(ValueError, match="SPSA_MODE"):
            search_config.validate()


# ----------------------------------------------------------------------------------------------------------------
# Integration (usual route, real walks)
# ----------------------------------------------------------------------------------------------------------------
class TestIntegration:
    def test_module_runs_envelope_on_real_shards(self, tmp_path, monkeypatch):
        """HybridSPSAMod with SPSA_MODE='envelope' on 2F1(-1) log 2 shards (extraction → module, real walks at
        depth 200, a small envelope): rows are written, and a second run gives byte-identical files."""
        from dreamer.configs.system import sys_config
        from dreamer.search.searchers.spsa_adam_mod import HybridSPSAMod
        from test_sa_concurrent_shards import _log2_shards  # noqa: E402  (pytest puts tests/ on sys.path)

        monkeypatch.setattr(config.identification, "DEPTH_LADDER", (200,))
        monkeypatch.setattr(config.identification, "REQUIRED_DIGITS", 30)
        monkeypatch.setattr(config.search, "TIER2_ATTRIBUTES", ())
        monkeypatch.setattr(config.search, "ENABLE_MICRO_HILL_CLIMB", False)
        monkeypatch.setattr(config.analysis, "STORE_TRAJECTORIES_SEPARATELY", False)
        monkeypatch.setattr(sys_config, "TOTAL_CORES", 2)
        monkeypatch.setattr(config.search, "SPSA_CONCURRENT_SHARDS", 1)
        for k, v in dict(SPSA_MODE="envelope", SEARCH_MAX_TRAJ_LEN=12.0, SEARCH_TRAJ_NORM="l2",
                         ENVELOPE_SAMPLE=12, ENVELOPE_MORE=6, ENVELOPE_MAX_LOCAL=2, ENVELOPE_MAX_STEPS=3,
                         ENVELOPE_LASTLOOK=0, ENVELOPE_LOCAL_POLISH=0, ENVELOPE_POLISH=1).items():
            monkeypatch.setattr(config.search, k, v)
        texts = []
        for i in range(2):
            out = tmp_path / f"run{i}"
            monkeypatch.setattr(sys_config, "EXPORT_SEARCH_RESULTS", str(out))
            l2, shards = _log2_shards(monkeypatch)
            HybridSPSAMod({l2: shards[:1]}, use_LIReC=True).execute()
            texts.append({p.name: p.read_text() for p in sorted(out.glob("*.jsonl"))})
        assert texts[0], "no shard file written — test is vacuous"
        assert sum(t.count("\n") for t in texts[0].values()) > 10
        assert texts[1] == texts[0]
