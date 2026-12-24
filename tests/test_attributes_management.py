"""
Tests for the attributes-management pipeline: DTOs and their JSONL storage, stable ids, the trajectory-attributes
handler and its registry / predicates, merge-on-read of patch rows, the search producer's and the analyzer's reuse of
stored rows, the Tier-3 post-process, the atlas (CMF / shard) writer, the run summary, and the kamidelta / gcd-slope
consistency of the spectral attributes.
"""

import json
import math
import multiprocessing as mp
import os

import numpy as np
import pytest
import sympy as sp

from ramanujantools import Position
from ramanujantools.cmf import pFq as rt_pFq

from dreamer import e
from dreamer.extraction.hyperplanes import Hyperplane
from dreamer.extraction.shard import Shard
from dreamer.utils.storage.dtos import CmfDTO, CmfFamilyDTO, ShardDTO, TrajectoryDTO
from dreamer.utils.storage.trajectory_attributes import (
    TrajectoryAttributesHandler,
    _serialize_encoding,
    _stable_id,
    build_trajectory_dtos,
    derive_cmf_and_shard_ids,
    derive_trajectory_id,
    tier1_config_fingerprint,
    walk_depth_for,
)
from dreamer.utils.storage.attribute_registry import (
    ATTRIBUTE_REGISTRY,
    PREDICATES,
    attribute_name,
    compute_attribute,
    compute_attributes,
    register_attribute,
    register_predicate,
)
from dreamer.utils.storage import Exporter, Importer, Formats
from dreamer.utils.storage.attribute_fingerprints import attribute_fingerprint
from dreamer.utils.multi_processing import (
    load_seen_shards,
    load_seen_trajectories,
    load_seen_trajectory_ids,
)


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def simple_cmf():
    """1F1(z=1) — a minimal 2-symbol CMF."""
    return rt_pFq(1, 1, sp.Integer(1))


@pytest.fixture
def symbols(simple_cmf):
    return list(simple_cmf.matrices.keys())


@pytest.fixture
def zero_shift(symbols):
    return Position({s: sp.Integer(0) for s in symbols})


@pytest.fixture
def simple_shard(simple_cmf, symbols, zero_shift):
    """A bounded shard with two hyperplanes and an interior point at (1,1)."""
    hps = [Hyperplane(symbols[0], symbols), Hyperplane(symbols[1], symbols)]
    interior = Position({symbols[0]: sp.Integer(1), symbols[1]: sp.Integer(1)})
    return Shard(simple_cmf, e, hps, [1, 1], zero_shift, interior)


@pytest.fixture
def whole_space_shard(simple_cmf, symbols, zero_shift):
    """An unconstrained (whole-space) shard."""
    return Shard(simple_cmf, e, [], [], zero_shift)


@pytest.fixture
def minimal_handler(simple_cmf, simple_shard, symbols):
    """Handler for the (1,1) ray from (1,1) of 1F1, with constant e and the shard (as the producer builds it)."""
    traj = Position({symbols[0]: sp.Integer(1), symbols[1]: sp.Integer(1)})
    start = Position({symbols[0]: sp.Integer(1), symbols[1]: sp.Integer(1)})
    return TrajectoryAttributesHandler.from_cmf(
        simple_cmf, traj, start,
        constant=e.value_sympy,
        searchable=simple_shard,
    )


KAMI_DEPTH = 300


@pytest.fixture(scope="module")
def kami_handler():
    """2F1(-1) → log 2 on the ray (-4, 8, 5) from (-1, 2, 1), walked to depth 300 (identifies log 2)."""
    cmf = rt_pFq(2, 1, -1)
    syms = list(cmf.matrices.keys())
    start = Position({s: sp.Rational(v) for s, v in zip(syms, (-1, 2, 1))})
    direction = Position({s: sp.Rational(v) for s, v in zip(syms, (-4, 8, 5))})
    h = TrajectoryAttributesHandler.from_cmf(cmf, direction, start, sp.log(2), walk_depth=KAMI_DEPTH, walk_type=1)
    assert h.delta(KAMI_DEPTH) > -1
    return h


def _jsonl_lines(path):
    """Parsed non-blank JSON lines of *path*."""
    return [json.loads(ln) for ln in open(path).read().splitlines() if ln.strip()]


# ---------------------------------------------------------------------------
# 1. DTO serialization round-trips
# ---------------------------------------------------------------------------

class TestDTOSerialization:

    def test_shard_dto_required_fields_before_optional(self):
        """ShardDTO builds from its required fields only (field-order fix); optional fields default to None."""
        dto = ShardDTO(shard_id="s1", cmf_id="c1", shard_encoding=(1, -1), dimensionality=2, dimension=2,
                       found_constants=["pi"])
        assert dto.orthogonality_defect is None and dto.interior_point is None

    def test_trajectory_dto_round_trip(self):
        """A TrajectoryDTO survives JSON with tuple fields restored and ``extra`` metrics stored as flat columns."""
        dto = TrajectoryDTO(
            trajectory_id="abc123", cmf_id="4F3", shard_id="sh1", constant="e",
            start_point=(1, 2), direction=(0, 1),
            recurrence_relation="a(n)*f(n) + b(n)*f(n-1) = 0", recurrence_order=1,
            identified=True, delta=1.5, p_vector=(1, 0), q_vector=(0, 1), walk_type=2,
            extra={"eigenvalues": ["1+0j", "0.5"], "spectral_gap": 0.5},
        )
        line = json.loads(dto.to_json_line())
        assert line["spectral_gap"] == 0.5 and "extra" not in line   # flat, not nested
        restored = TrajectoryDTO.from_dict(line)
        assert restored == dto
        assert isinstance(restored.start_point, tuple) and isinstance(restored.direction, tuple)
        assert isinstance(restored.p_vector, tuple)
        assert restored.extra["eigenvalues"] == ["1+0j", "0.5"]

    def test_trajectory_dto_minimal_row_defaults(self):
        """A row without ``walk_type`` / p / q / metric columns parses as walk type 1, p = q = None, empty extra."""
        d = {"trajectory_id": "old", "cmf_id": "c", "shard_id": "s", "constant": "e",
             "start_point": [1], "direction": [0], "delta": 1.0, "identified": True}
        restored = TrajectoryDTO.from_dict(d)
        assert restored.walk_type == 1
        assert restored.p_vector is None and restored.q_vector is None
        assert restored.extra == {}

    def test_frozen_dto_extra_is_mutable(self):
        """Fields of the frozen DTO cannot be reassigned, but metrics can still be added to ``extra`` in place."""
        dto = TrajectoryDTO(trajectory_id="t", cmf_id="c", shard_id="s", constant="e",
                            start_point=(0,), direction=(1,), delta=1.0)
        dto.extra["eigenvalues"] = ["1+0j"]
        assert dto.extra["eigenvalues"] == ["1+0j"]
        with pytest.raises(Exception):  # dataclasses.FrozenInstanceError
            dto.trajectory_id = "new_id"

    @pytest.mark.parametrize("dto", [
        ShardDTO(shard_id="sh", cmf_id="cf", shard_encoding=(1, -1, 1), dimensionality=3, dimension=2,
                 found_constants=["e"], interior_point=(2, 3, 4)),
        CmfDTO(cmf_id="4F3_shift1", family_id="4F3", cmf_hyperplanes=["x=0", "y+z=1"],
               coordinate_shift=(1, 0, -1), found_constants=["zeta3"]),
        CmfFamilyDTO(family_id="4F3", global_family_id="pFq",
                     matrix_definitions={"x": "[[1, n], [0, 1]]", "y": "[[1, 0], [n, 1]]"}, dimensions=2),
    ], ids=["shard", "cmf", "family"])
    def test_atlas_dto_round_trip(self, dto):
        """Shard / CMF / family DTOs survive JSON unchanged (tuple fields stay tuples, so equality holds)."""
        assert type(dto).from_dict(json.loads(dto.to_json_line())) == dto


# ---------------------------------------------------------------------------
# 2. Stable-id helpers
# ---------------------------------------------------------------------------

class TestStableIds:

    def test_stable_id(self):
        """``_stable_id`` is deterministic, order-sensitive, hex, and honours ``length`` (default 16)."""
        assert _stable_id("a", "b", "c") == _stable_id("a", "b", "c")
        assert _stable_id("a", "b") != _stable_id("b", "a")
        assert len(_stable_id("x", length=8)) == 8 and len(_stable_id("x", length=32)) == 32
        assert all(c in "0123456789abcdef" for c in _stable_id("hello", "world"))
        assert len(_stable_id("")) == 16

    def test_serialize_encoding(self, simple_cmf, symbols, zero_shift, simple_shard, whole_space_shard):
        """The shard encoding serialises to its comma-joined ±1 vector ("whole_space" when unconstrained), and
        different shards serialise differently."""
        s = _serialize_encoding(simple_shard)
        assert s == ",".join(str(int(v)) for v in simple_shard.encoding) == _serialize_encoding(simple_shard)
        assert _serialize_encoding(whole_space_shard) == "whole_space"
        hps_b = [Hyperplane(symbols[0], symbols), Hyperplane(symbols[1], symbols),
                 Hyperplane(symbols[0] + symbols[1] - 10, symbols)]
        interior_b = Position({symbols[0]: sp.Integer(3), symbols[1]: sp.Integer(3)})
        shard_b = Shard(simple_cmf, e, hps_b, [1, 1, -1], zero_shift, interior_b)
        assert _serialize_encoding(shard_b) != s

    def test_derive_cmf_and_shard_ids(self, simple_shard, whole_space_shard):
        """cmf_id is the CMF name; shard_id is ``"<cmf_id>__<16-hex hash>"``, deterministic, also for the whole space."""
        cmf_id, shard_id, enc = derive_cmf_and_shard_ids(simple_shard)
        assert cmf_id == simple_shard.cmf_name
        assert shard_id.startswith(f"{cmf_id}__")
        assert derive_cmf_and_shard_ids(simple_shard)[1] == shard_id
        cmf_w, shard_w, enc_w = derive_cmf_and_shard_ids(whole_space_shard)
        assert enc_w == "whole_space"
        assert shard_w.startswith(f"{cmf_w}__") and len(shard_w.rsplit("__", 1)[1]) == 16
        assert shard_w != shard_id


# ---------------------------------------------------------------------------
# 3. Handler invariants
# ---------------------------------------------------------------------------

class TestHandlerInvariants:

    def test_identification_invariants(self, minimal_handler):
        """identified ⇔ finite δ; identified ⇒ p/q vectors of length traj_size and a finite limit; unidentified ⇒
        no p/q and a NaN limit (Limit values are never computed without p/q — that caused the zoo crashes)."""
        ident = minimal_handler.identified()
        delta = minimal_handler.delta()
        assert isinstance(ident, bool) and isinstance(delta, float) and delta == delta   # not NaN
        assert ident == math.isfinite(delta)
        assert abs(delta) < 1e9 or delta == float("-inf")
        p, q, limit = minimal_handler.p_vector(), minimal_handler.q_vector(), minimal_handler.limit()
        if ident:
            assert len(p) == len(q) == minimal_handler.traj_size()
            assert abs(float(limit)) < 1e15
        else:
            assert p is None and q is None
            assert math.isnan(float(limit))

    def test_identified_ray_invariants(self, kami_handler):
        """On an identified log 2 ray: finite δ, p/q of length traj_size, and a limit equal to log 2 to 1e-10."""
        assert kami_handler.identified() is True and math.isfinite(kami_handler.delta(KAMI_DEPTH))
        p, q = kami_handler.p_vector(), kami_handler.q_vector()
        assert len(p) == len(q) == kami_handler.traj_size()
        assert abs(float(kami_handler.limit()) - math.log(2)) < 1e-10

    def test_identified_false_without_constant(self, simple_cmf, symbols):
        """A handler built without a constant cannot identify — returns False."""
        traj = Position({symbols[0]: sp.Integer(1), symbols[1]: sp.Integer(1)})
        handler = TrajectoryAttributesHandler.from_cmf(simple_cmf, traj, traj, constant=None)
        assert handler.identified() is False


# ---------------------------------------------------------------------------
# 4. build_trajectory_dtos factory
# ---------------------------------------------------------------------------

def _build(handler, symbols, start=(1, 1), **kw):
    """``build_trajectory_dtos`` on the (1,1) direction from *start*, placeholder ids."""
    start_p = Position({symbols[0]: sp.Integer(start[0]), symbols[1]: sp.Integer(start[1])})
    direction = Position({symbols[0]: sp.Integer(1), symbols[1]: sp.Integer(1)})
    kwargs = dict(cmf_id="c", shard_id="s", cmf_name="c", shard_encoding_str="enc")
    kwargs.update(kw)
    return build_trajectory_dtos(handler, start=start_p, direction=direction, **kwargs)


class TestBuildTrajectoryDtos:

    def test_one_row_per_constant_with_tier1_fields(self, minimal_handler, symbols):
        """One flat row per constant with δ and p/q set; recurrence and extra metrics stay empty by default."""
        dtos = _build(minimal_handler, symbols)
        assert len(dtos) == 1
        dto = dtos[0]
        assert dto.constant == str(e.value_sympy)
        assert isinstance(dto.delta, float) and (abs(dto.delta) < 1e9 or dto.delta == float("-inf"))
        assert dto.recurrence_relation is None and dto.recurrence_order is None
        assert dto.extra == {}   # δ objective needs no extra metric
        if dto.p_vector is None:
            assert dto.q_vector is None
        else:
            assert isinstance(dto.p_vector, tuple) and len(dto.p_vector) == minimal_handler.traj_size()

    def test_trajectory_id_depends_on_start_only_deterministically(self, minimal_handler, symbols, simple_cmf):
        """The same (start, direction) always gives the same id; a different start gives a different id."""
        a1 = _build(minimal_handler, symbols)[0].trajectory_id
        a2 = _build(minimal_handler, symbols)[0].trajectory_id
        direction = Position({symbols[0]: sp.Integer(1), symbols[1]: sp.Integer(1)})
        start_b = Position({symbols[0]: sp.Integer(2), symbols[1]: sp.Integer(3)})
        handler_b = TrajectoryAttributesHandler.from_cmf(simple_cmf, direction, start_b, constant=e.value_sympy)
        b = _build(handler_b, symbols, start=(2, 3))[0].trajectory_id
        assert a1 == a2 != b

    def test_objective_override_stores_as_flat_column(self, minimal_handler, symbols, monkeypatch):
        """A non-δ objective is computed per constant and stored as a flat column under its own name."""
        from dreamer.configs import config
        monkeypatch.setattr(config.system, "OPTIMIZATION_OBJECTIVE", "convergence_rate")
        monkeypatch.setattr(minimal_handler, "convergence_rate", lambda *a, **k: 0.375)
        dto = _build(minimal_handler, symbols)[0]
        assert dto.extra.get("convergence_rate") == 0.375
        assert json.loads(dto.to_json_line())["convergence_rate"] == 0.375

    def test_compute_recurrence_opt_in_populates_recurrence(self, minimal_handler, symbols):
        """``compute_recurrence=True`` populates the recurrence fields."""
        dto = _build(minimal_handler, symbols, compute_recurrence=True)[0]
        assert isinstance(dto.recurrence_relation, str) and dto.recurrence_relation
        assert dto.recurrence_order >= 1


# ---------------------------------------------------------------------------
# 5. SerialSearcher.sample_pairs
# ---------------------------------------------------------------------------

class TestSamplePairs:

    def test_pairs_start_inside_the_shard(self, simple_shard):
        """Sampled (trajectory, start) pairs exist and every start lies in the shard."""
        from dreamer.search.methods.hedgehog_scan import SerialSearcher
        pairs = SerialSearcher(simple_shard, e, use_LIReC=False).sample_pairs()
        assert pairs
        for traj, start in pairs:
            assert isinstance(traj, Position) and simple_shard.in_space(start)

    def test_falls_back_to_origin_without_interior_point(self, simple_cmf, symbols, zero_shift):
        """Without an interior point the shard's origin is used as the start of every pair."""
        from dreamer.search.methods.hedgehog_scan import SerialSearcher
        shard_no_point = Shard(simple_cmf, e, [Hyperplane(symbols[0], symbols)], [1], zero_shift, interior_point=None)
        pairs = SerialSearcher(shard_no_point, e, use_LIReC=False).sample_pairs()
        assert pairs
        origin = Position({s: sp.Integer(0) for s in symbols})
        assert all(start == origin for _, start in pairs)

    def test_custom_start_is_used(self, simple_shard, symbols):
        """An explicit start is the start of every returned pair."""
        from dreamer.search.methods.hedgehog_scan import SerialSearcher
        custom_start = Position({symbols[0]: sp.Integer(2), symbols[1]: sp.Integer(2)})
        pairs = SerialSearcher(simple_shard, e, use_LIReC=False).sample_pairs(starts=custom_start)
        assert all(s == custom_start for _, s in pairs)


# ---------------------------------------------------------------------------
# 6. JSONL storage: Exporter / Importer, seen-id loading, merge-on-read
# ---------------------------------------------------------------------------

def _make_dto(trajectory_id: str = "t1", delta: float = 1.0, constant: str = "e") -> TrajectoryDTO:
    """Build a minimal flat per-(traj, constant) TrajectoryDTO."""
    return TrajectoryDTO(
        trajectory_id=trajectory_id, cmf_id="cmf", shard_id="shard", constant=constant,
        start_point=(1, 2), direction=(0, 1), recurrence_relation="a*f(n) + b*f(n-1) = 0",
        recurrence_order=1, identified=True, delta=delta,
    )


class TestJsonlStorage:

    def test_export_then_import_dtos(self, tmp_path):
        """DTOs exported as JSONL come back in order and rebuild into equal DTOs."""
        dtos = [_make_dto("a", 1.0), _make_dto("b", 2.0), _make_dto("c", 3.0)]
        Exporter.export(root=str(tmp_path), f_name="traj", fmt=Formats.JSONL, data=dtos)
        records = Importer.imprt(str(tmp_path / "traj.jsonl"))
        assert [r["trajectory_id"] for r in records] == ["a", "b", "c"]
        assert [r["delta"] for r in records] == [1.0, 2.0, 3.0]
        assert [TrajectoryDTO.from_dict(r) for r in records] == dtos

    def test_export_plain_dicts_and_reject_non_iterable(self, tmp_path):
        """Plain dicts are exported with json.dumps; a non-iterable payload raises TypeError."""
        Exporter.export(root=str(tmp_path), f_name="d", fmt=Formats.JSONL, data=[{"a": 1}, {"a": 2}])
        assert Importer.imprt(str(tmp_path / "d.jsonl")) == [{"a": 1}, {"a": 2}]
        with pytest.raises(TypeError):
            Exporter.export(root=str(tmp_path), f_name="bad", fmt=Formats.JSONL, data=42)

    def test_export_without_f_name_exists_ok_and_clean_exists(self, tmp_path):
        """Without f_name: exists_ok=False writes into a new directory and raises only when it already exists;
        clean_exists still rejects data that is not a dict or list, and leaves the existing directory untouched."""
        root = tmp_path / "out"
        Exporter.export(root=str(root), exists_ok=False, fmt=Formats.JSON, data=[{"a": 1}])
        assert Importer.imprt(str(root / "1.json")) == {"a": 1}
        with pytest.raises(FileExistsError):
            Exporter.export(root=str(root), exists_ok=False, fmt=Formats.JSON, data=[{"a": 2}])
        with pytest.raises(TypeError):
            Exporter.export(root=str(root), clean_exists=True, fmt=Formats.JSON, data=42)
        assert (root / "1.json").is_file()

    def test_import_skips_malformed_and_blank_lines(self, tmp_path):
        """A crash-truncated or corrupt line is skipped, not fatal; an empty file gives []."""
        path = tmp_path / "mixed.jsonl"
        path.write_text(json.dumps({"x": 1}) + "\ncompletely not json\n" + json.dumps({"x": 2}) + "\n\n")
        assert Importer.imprt(str(path)) == [{"x": 1}, {"x": 2}]
        (tmp_path / "empty.jsonl").write_text("")
        assert Importer.imprt(str(tmp_path / "empty.jsonl")) == []

    def test_importer_merge_combines_rows_of_one_trajectory(self, tmp_path):
        """``merge=True`` folds patch rows into their base row; ``merge=False`` returns every line."""
        path = tmp_path / "t.jsonl"
        rows = [{"trajectory_id": "t1", "constant": "e", "delta": 1.0, "eigenvalues": ["1"]},
                {"trajectory_id": "t1", "constant": "e", "spectral_gap": 0.3},
                {"trajectory_id": "t2", "constant": "e", "delta": 2.0}]
        path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        merged = Importer._read_jsonl(str(path), merge=True)
        assert len(merged) == 2
        t1 = next(r for r in merged if r["trajectory_id"] == "t1")
        assert (t1["delta"], t1["eigenvalues"], t1["spectral_gap"]) == (1.0, ["1"], 0.3)
        assert len(Importer._read_jsonl(str(path), merge=False)) == 3

    def test_load_seen_trajectory_ids(self, tmp_path):
        """Ids of a file as a set: duplicates collapse, malformed / id-less lines are skipped, missing file → empty."""
        assert load_seen_trajectory_ids(str(tmp_path / "nonexistent.jsonl")) == set()
        path = tmp_path / "t.jsonl"
        path.write_text(
            json.dumps({"trajectory_id": "aaa"}) + "\n" + json.dumps({"trajectory_id": "bbb"}) + "\n"
            + "NOT JSON AT ALL\n" + json.dumps({"no_id_field": "x"}) + "\n"
            + json.dumps({"trajectory_id": "aaa"}) + "\n"
        )
        assert load_seen_trajectory_ids(str(path)) == {"aaa", "bbb"}

    def test_load_seen_trajectories_merges_patches(self, tmp_path):
        """Rows of one (trajectory, constant) merge left to right (later wins, new columns added, a patch without a
        base is kept); other constants of the trajectory stay separate rows; a missing file gives {}."""
        assert load_seen_trajectories(str(tmp_path / "nonexistent.jsonl")) == {}
        path = tmp_path / "t.jsonl"
        rows = [
            {"trajectory_id": "t", "constant": "e", "delta": 1.0, "eigenvalues": ["old"], "a": 1},
            {"trajectory_id": "t", "constant": "e", "b": 2, "eigenvalues": ["new"]},
            {"trajectory_id": "t", "constant": "e", "delta": 9.9, "c": 3},
            {"trajectory_id": "t", "constant": "log2", "delta": 0.2},
            {"trajectory_id": "orphan", "constant": "e", "spectral_gap": 0.5},
        ]
        path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        seen = load_seen_trajectories(str(path))
        assert set(seen) == {"t", "orphan"}
        assert set(seen["t"]) == {"e", "log2"}
        m = seen["t"]["e"]
        assert (m["a"], m["b"], m["c"], m["delta"], m["eigenvalues"]) == (1, 2, 3, 9.9, ["new"])
        assert seen["t"]["log2"]["delta"] == 0.2
        assert seen["orphan"]["e"]["spectral_gap"] == 0.5

    def test_stale_patch_after_fresh_row_keeps_value_and_fingerprint_paired(self, tmp_path, monkeypatch):
        """Merge-on-read is last-write-wins per attribute, so a stale patch appended after a fresh row overrides it — but
        only together with its own (old) fingerprint: the reuse check then recomputes that attribute and still reuses
        the fresh ones (a fresh fingerprint left on a stale value would be reused silently)."""
        from dreamer.configs import config
        from dreamer.utils.storage.attribute_fingerprints import stale_attributes
        monkeypatch.setattr(config.system, "REUSE_POLICY", "strict")
        fresh = {n: attribute_fingerprint(n, 1000) for n in ("eigenvalues", "gcd_slope")}
        rows = [
            {"trajectory_id": "t", "constant": "e", "eigenvalues": ["fresh"], "gcd_slope": 0.5, "fingerprints": fresh},
            {"trajectory_id": "t", "constant": "e", "eigenvalues": ["stale"], "fingerprints": {"eigenvalues": "old"}},
        ]
        path = tmp_path / "t.jsonl"
        path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        m = load_seen_trajectories(str(path))["t"]["e"]
        assert m["eigenvalues"] == ["stale"] and m["fingerprints"] == {**fresh, "eigenvalues": "old"}
        assert stale_attributes(m, ["eigenvalues", "gcd_slope"], 1000) == ["eigenvalues"]

    def test_writer_helpers(self, tmp_path):
        """``sink_item_dto`` unwraps ``(matrix, constant, record)`` items; ``write_jsonl_line`` writes a dict patch as
        one JSON line."""
        from dreamer.utils.multi_processing import sink_item_dto, write_jsonl_line
        patch = {"trajectory_id": "p1", "constant": "e", "spectral_gap": 0.7}
        assert sink_item_dto((None, None, patch)) is patch
        assert sink_item_dto(patch) is patch
        with open(tmp_path / "out.jsonl", "a") as fout:
            write_jsonl_line(patch, fout)
        assert _jsonl_lines(tmp_path / "out.jsonl") == [patch]


# ---------------------------------------------------------------------------
# 7. pFq coboundary fast eigenvalue path
# ---------------------------------------------------------------------------

class TestCoboundaryEigenvalues:
    """The pFq coboundary fast path reproduces the generic symbolic eigenvalues for both walk types, and falls back
    when the CMF is not a pFq or no CMF / trajectory is stored."""

    @staticmethod
    def _abs_sorted(eigs):
        return sorted(abs(complex(e.evalf(chop=True))) for e in eigs)

    @pytest.mark.parametrize("walk_type", [1, 2])
    def test_fast_path_matches_generic(self, walk_type):
        """4F3 eigenvalue moduli of the fast path equal the generic route's to 1e-7."""
        cmf = rt_pFq(4, 3, sp.Integer(1))
        x = sp.symbols("x:4")
        y = sp.symbols("y:3")
        start = Position({x[0]: 1, x[1]: 1, x[2]: 2, x[3]: 2, y[0]: 3, y[1]: 3, y[2]: 3})
        traj = Position({x[0]: 1, x[1]: 2, x[2]: 3, x[3]: 4, y[0]: 5, y[1]: 6, y[2]: 8})

        h_fast = TrajectoryAttributesHandler.from_cmf(cmf, traj, start, constant=None, walk_type=walk_type)
        fast = h_fast.sorted_eigenvalues()
        assert h_fast._exact_poincare_eigenvalues() is not None  # fast path engaged

        h_gen = TrajectoryAttributesHandler.from_cmf(cmf, traj, start, constant=None, walk_type=walk_type)
        h_gen._cmf = None  # force the generic path
        h_gen.clear_cache()
        generic = h_gen.sorted_eigenvalues()

        fa, ga = self._abs_sorted(fast), self._abs_sorted(generic)
        assert len(fa) == len(ga)
        for a, b in zip(fa, ga):
            assert abs(a - b) <= 1e-7 * max(1.0, a)

    @pytest.mark.parametrize("walk_type", [1, 2])
    def test_independent_of_global_mpmath_precision(self, walk_type):
        """Eigenvalues agree to 25 digits whatever the process-global ``mp.dps`` (8 or 15) — LIReC sets it globally, so
        pool workers once gave history-dependent λ (2F1(-1) log 2 shard)."""
        import mpmath as mp
        cmf = rt_pFq(2, 1, sp.Integer(-1))
        x = sp.symbols("x:2")
        y = sp.symbols("y:1")
        start = Position({x[0]: -1, x[1]: 2, y[0]: 1})
        traj = Position({x[0]: -13, x[1]: 12, y[0]: 4})

        def eigs():
            h = TrajectoryAttributesHandler.from_cmf(cmf, traj, start, constant=None, walk_type=walk_type)
            vals = h._exact_poincare_eigenvalues()
            assert vals is not None  # fast path engaged
            return [sp.N(e, 30) for e in vals]

        saved = mp.mp.dps
        try:
            mp.mp.dps = 50
            ref = eigs()
            for global_dps in (8, 15):
                mp.mp.dps = global_dps
                got = eigs()
                assert len(got) == len(ref)
                for a, b in zip(got, ref):
                    assert abs(a - b) <= sp.Float(10, 30) ** -25 * max(1, abs(b)), global_dps
        finally:
            mp.mp.dps = saved

    def test_falls_back_without_pfq(self, minimal_handler):
        """A non-pFq CMF, or a handler built from a bare matrix, skips the fast path; the generic route still works."""
        minimal_handler._cmf = object()  # not a pFq
        minimal_handler.clear_cache()
        assert minimal_handler._exact_poincare_eigenvalues() is None
        assert minimal_handler.sorted_eigenvalues() is not None

        cmf = rt_pFq(2, 1, sp.Integer(1))
        x = sp.symbols("x:2")
        y = sp.symbols("y:1")
        tmat = cmf.trajectory_matrix(Position({x[0]: 1, x[1]: 1, y[0]: 1}), Position({x[0]: 1, x[1]: 1, y[0]: 2}))
        assert TrajectoryAttributesHandler(tmat)._exact_poincare_eigenvalues() is None


class TestConvergenceRate:
    """``convergence_rate = approximated_digits_per_step / ||trajectory||_2``."""

    def test_equals_per_step_over_direction_norm(self, minimal_handler, monkeypatch):
        """With the per-step gain pinned to 8, the rate on direction (1, 1) is 8/√2 (also through the registry)."""
        monkeypatch.setattr(minimal_handler, "approximated_digits_per_step", lambda *a, **k: 8.0)
        minimal_handler.clear_cache()
        assert minimal_handler.convergence_rate() == pytest.approx(8.0 / math.sqrt(2.0))
        assert compute_attribute(minimal_handler, "convergence_rate") == pytest.approx(8.0 / math.sqrt(2.0))

    def test_real_chain_matches_on_identified_ray(self, kami_handler):
        """End to end on an identified ray: rate · ||v||_2 == approximated_digits_per_step, ||(-4, 8, 5)|| = √105."""
        per_step = kami_handler.approximated_digits_per_step(KAMI_DEPTH)
        rate = kami_handler.convergence_rate(KAMI_DEPTH)
        assert per_step is not None and rate is not None
        assert abs(rate - per_step / math.sqrt(105.0)) <= 1e-12 * max(1.0, abs(per_step))

    def test_none_when_unavailable(self, minimal_handler, monkeypatch):
        """A missing per-step gain, or no stored direction (bare-matrix handler), gives None instead of raising."""
        monkeypatch.setattr(minimal_handler, "approximated_digits_per_step", lambda *a, **k: None)
        minimal_handler.clear_cache()
        assert minimal_handler.convergence_rate() is None

        cmf = rt_pFq(2, 1, sp.Integer(1))
        x = sp.symbols("x:2")
        y = sp.symbols("y:1")
        tmat = cmf.trajectory_matrix(Position({x[0]: 1, x[1]: 1, y[0]: 1}), Position({x[0]: 1, x[1]: 1, y[0]: 2}))
        assert TrajectoryAttributesHandler(tmat, constant=e.value_sympy).convergence_rate() is None


# ---------------------------------------------------------------------------
# 8. Central attribute registry
# ---------------------------------------------------------------------------

class TestAttributeRegistry:

    def test_known_attributes_are_registered(self):
        """Every public JSON-safe handler attribute and every default TIER2_ATTRIBUTES name is in the registry."""
        from dreamer.configs.search import search_config
        expected = {
            "delta", "order", "formula", "identified", "p_vector", "q_vector", "traj_size", "projection_column",
            "eigenvalues", "eigenvalue_errors", "spectral_gap", "gcd_slope", "coeff_degrees",
            "approximated_digits_per_step", "digits_approximation", "convergence_rate", "precision_at",
            "companion_coboundary_rank", "delta_prediction", "error_formula_ratio",
            "delta_sequence", "digits_per_step",
            "relation", "recurrence_coeffs",
        }
        assert expected <= set(ATTRIBUTE_REGISTRY)
        for spec in search_config.TIER2_ATTRIBUTES:
            assert attribute_name(spec) in ATTRIBUTE_REGISTRY, spec

    def test_register_custom_and_unknown_raises(self, minimal_handler):
        """A registered attribute is computable by name; an unknown name raises KeyError naming it."""
        register_attribute("custom_const", lambda _h: 42)
        try:
            assert compute_attribute(minimal_handler, "custom_const") == 42
        finally:
            del ATTRIBUTE_REGISTRY["custom_const"]
        with pytest.raises(KeyError, match="not_a_real_attr"):
            compute_attribute(minimal_handler, "not_a_real_attr")

    def test_compute_attributes_collects_typed_dict(self, minimal_handler):
        """``compute_attributes`` returns exactly the requested names with their types; () gives {}."""
        out = compute_attributes(minimal_handler, ("delta", "order", "formula"))
        assert set(out) == {"delta", "order", "formula"}
        assert isinstance(out["delta"], float) and isinstance(out["order"], int) and isinstance(out["formula"], str)
        assert compute_attributes(minimal_handler, ()) == {}

    def test_compute_attributes_error_policy(self, minimal_handler):
        """A failing attribute is stored as ``<name>_error`` while the others still run; ``on_error="raise"`` raises."""
        register_attribute("always_fails", lambda _h: (_ for _ in ()).throw(ValueError("boom")))
        try:
            out = compute_attributes(minimal_handler, ("delta", "always_fails"))
            assert "delta" in out and "boom" in out["always_fails_error"]
            with pytest.raises(ValueError):
                compute_attributes(minimal_handler, ("always_fails",), on_error="raise")
        finally:
            del ATTRIBUTE_REGISTRY["always_fails"]

    def test_identified_independent_of_call_order(self, simple_cmf, simple_shard, symbols):
        """``identified`` asked first (before δ / p) equals ``identified`` asked after ``p_vector``."""
        traj = Position({symbols[0]: sp.Integer(1), symbols[1]: sp.Integer(1)})
        kwargs = dict(constant=e.value_sympy, searchable=simple_shard)
        h_first = TrajectoryAttributesHandler.from_cmf(simple_cmf, traj, traj, **kwargs)
        h_last = TrajectoryAttributesHandler.from_cmf(simple_cmf, traj, traj, **kwargs)
        ident_first = compute_attribute(h_first, "identified")
        h_last.p_vector()
        assert ident_first == compute_attribute(h_last, "identified")

    def test_registry_outputs_are_json_serializable(self, minimal_handler):
        """Every registered attribute that computes on the fixture yields JSON-safe output (no SymPy / mpmath leak)."""
        for name in ATTRIBUTE_REGISTRY:
            try:
                value = compute_attribute(minimal_handler, name)
            except Exception:
                continue  # computation failure is orthogonal to serialization
            json.dumps(value)


# ---------------------------------------------------------------------------
# 9. Conditional attribute computation — predicates and (name, predicate) specs
# ---------------------------------------------------------------------------

class TestConditionalAttributes:
    """``compute_attributes`` accepts mixed string / ``(name, predicate)`` specs; predicates are callables (handler,
    or handler + context) or names in PREDICATES."""

    def test_attribute_name_extracts_from_string_and_tuple(self):
        """``attribute_name`` returns the bare name for both spec forms."""
        assert attribute_name("delta") == "delta"
        assert attribute_name(("eigenvalues", "if_identified")) == "eigenvalues"
        assert attribute_name(("eigenvalues", lambda _h: True)) == "eigenvalues"

    def test_mixed_spec_list(self, minimal_handler):
        """Strings always compute; a truthy predicate computes; a falsy one omits the attribute (no ``_error``)."""
        out = compute_attributes(minimal_handler, (
            "order", ("formula", lambda _h: True), ("delta", lambda _h: False),
        ))
        assert set(out) == {"order", "formula"}

    def test_unknown_predicate_name_raises(self, minimal_handler):
        """A misspelled predicate name fails loudly."""
        with pytest.raises(KeyError, match="no_such_predicate"):
            compute_attributes(minimal_handler, (("eigenvalues", "no_such_predicate"),))

    def test_named_predicates(self, minimal_handler):
        """``if_identified`` and ``if_has_degree_2`` gate on the handler; a user-registered name is honoured."""
        out = compute_attributes(minimal_handler, (("order", "if_identified"),))
        assert ("order" in out) == minimal_handler.identified()
        expected = 2 in minimal_handler.coeff_degrees()
        out = compute_attributes(minimal_handler, (("order", "if_has_degree_2"),))
        assert ("order" in out) == expected
        register_predicate("always_yes", lambda _h: True)
        try:
            assert "order" in compute_attributes(minimal_handler, (("order", "always_yes"),))
        finally:
            del PREDICATES["always_yes"]

    def test_context_aware_predicate(self, minimal_handler):
        """A two-argument predicate receives ``(handler, context)`` and gates on the context."""
        seen = {}

        def gate(h, ctx):
            seen["h"], seen["ctx"] = h, ctx
            return ctx.get("go", False)

        out = compute_attributes(minimal_handler, (("order", gate),), context={"go": True, "marker": "ok"})
        assert "order" in out
        assert seen["h"] is minimal_handler and seen["ctx"] == {"go": True, "marker": "ok"}
        assert compute_attributes(minimal_handler, (("order", gate),), context={"go": False}) == {}

    def test_top_n_delta_selects_only_top_records(self, minimal_handler):
        """``if_top_n_delta`` computes the gated attribute exactly for the top-N δ trajectories of the context."""
        records = [{"trajectory_id": "t1", "delta": 0.3}, {"trajectory_id": "t2", "delta": 1.7},
                   {"trajectory_id": "t3", "delta": 2.5}]
        top_n_ids = {r["trajectory_id"] for r in sorted(records, key=lambda r: -r["delta"])[:2]}
        got = {
            r["trajectory_id"]: "formula" in compute_attributes(
                minimal_handler, (("formula", "if_top_n_delta"),),
                context={"trajectory_id": r["trajectory_id"], "top_n_ids": top_n_ids},
            )
            for r in records
        }
        assert got == {"t1": False, "t2": True, "t3": True}


# ---------------------------------------------------------------------------
# 10. System.__best_trajectory_record — JSONL scan logic
# ---------------------------------------------------------------------------

class _ConstE:
    name = "e"


def _summary_shard():
    """A whole-space 1F1(1) shard: the rows below are fresh for it (only fresh rows count; R92 item 9)."""
    from ramanujantools.cmf import pFq as _pFq
    from dreamer.extraction.shard import Shard
    cmf = _pFq(1, 1, sp.Integer(1))
    return Shard(cmf, e, [], [], Position({s: sp.Integer(0) for s in cmf.matrices.keys()}))


def _best_record(tmp_path, monkeypatch, files, shard_ids, objective="delta"):
    """Write *files* ({stem: [rows]}) under EXPORT_SEARCH_RESULTS and run ``System.__best_trajectory_record``."""
    from dreamer.configs.system import sys_config
    from dreamer.system.system import System
    monkeypatch.setattr(sys_config, "EXPORT_SEARCH_RESULTS", str(tmp_path))
    for stem, rows in files.items():
        (tmp_path / f"{stem}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    shard = _summary_shard()
    return System._System__best_trajectory_record(_ConstE(), {sid: shard for sid in shard_ids}, objective)


def _row(tid, delta=None, **extra):
    """A flat search row for constant e (``delta`` omitted when None), fresh for :func:`_summary_shard`."""
    from dreamer.utils.walk_type import searchable_walk_type
    shard = _summary_shard()
    fp = tier1_config_fingerprint(walk_depth_for(shard.cmf, {0: 1, 1: 0}), walk_type=searchable_walk_type(shard))
    r = {"trajectory_id": tid, "constant": "e", "identified": True, "start_point": [0, 0], "direction": [1, 0],
         "config_fingerprint": str(fp)}
    if delta is not None:
        r["delta"] = delta
    r.update(extra)
    return r


class TestBestTrajectoryRecord:
    """The system stage's JSONL scan returns ``(record, value)`` of this run's best trajectory, or ``(None, None)``."""

    def test_finds_max_delta_across_files(self, tmp_path, monkeypatch):
        """The highest δ over all this run's shard files wins; rows without δ are skipped."""
        files = {"cmfA__sh1": [_row("a1", 1.2), _row("a2", 2.5), _row("no_delta")],
                 "cmfB__sh2": [_row("b1", 4.7)]}
        record, value = _best_record(tmp_path, monkeypatch, files, {"cmfA__sh1", "cmfB__sh2"})
        assert record["trajectory_id"] == "b1" and value == pytest.approx(4.7)

    def test_scoped_to_run_shards_ignores_other_runs(self, tmp_path, monkeypatch):
        """A leftover file of an earlier run (higher δ, same constant) does not leak into this run's best."""
        files = {"cmfA__sh1": [_row("a1", 9.9)], "cmfB__sh2": [_row("b1", 1.0)]}
        record, value = _best_record(tmp_path, monkeypatch, files, {"cmfB__sh2"})
        assert record["trajectory_id"] == "b1" and value == pytest.approx(1.0)

    def test_none_without_results(self, tmp_path, monkeypatch):
        """A missing results directory, or one without JSONL files, gives (None, None)."""
        from dreamer.configs.system import sys_config
        from dreamer.system.system import System
        monkeypatch.setattr(sys_config, "EXPORT_SEARCH_RESULTS", str(tmp_path / "nonexistent"))
        assert System._System__best_trajectory_record(_ConstE(), {"any__sh": None}, "delta") == (None, None)
        monkeypatch.setattr(sys_config, "EXPORT_SEARCH_RESULTS", str(tmp_path))
        (tmp_path / "stray.txt").write_text("not a jsonl file")
        assert System._System__best_trajectory_record(_ConstE(), {"stray": None}, "delta") == (None, None)

    def test_ranks_by_active_objective(self, tmp_path, monkeypatch):
        """Under a non-δ objective the record maximising that objective wins, even with a lower δ."""
        files = {"cmfA__sh": [_row("hi_delta", 5.0, convergence_rate=0.10),
                              _row("hi_rate", 0.3, convergence_rate=0.80)]}
        record, value = _best_record(tmp_path, monkeypatch, files, {"cmfA__sh"}, "convergence_rate")
        assert record["trajectory_id"] == "hi_rate" and value == pytest.approx(0.80)


# ---------------------------------------------------------------------------
# 11. Search producer: reuse of stored rows
# ---------------------------------------------------------------------------

def _freeze_sample_pairs(monkeypatch, shard, **kw):
    """Sample once and pin ``SerialSearcher.sample_pairs`` to that list (sampling is not deterministic)."""
    from dreamer.search.methods.hedgehog_scan import SerialSearcher
    pairs = SerialSearcher(shard, e, use_LIReC=False).sample_pairs(**kw)
    monkeypatch.setattr(SerialSearcher, "sample_pairs", lambda self, *_a, **_kw: list(pairs))
    return pairs


def _seed_rows(shard, pairs, present=()):
    """``seen_trajectories`` for *pairs*: a fresh Tier-1 row per constant carrying the *present* attributes with
    matching fingerprints."""
    cmf_id, shard_id, enc_str = derive_cmf_and_shard_ids(shard)
    seen = {}
    for traj_p, start_p in pairs:
        tid = derive_trajectory_id(shard_id, shard.cmf_name, enc_str,
                                   tuple(int(v) for v in start_p.values()), tuple(int(v) for v in traj_p.values()))
        wd = walk_depth_for(shard.cmf, traj_p)
        row = {"trajectory_id": tid, "config_fingerprint": tier1_config_fingerprint(wd)}
        for name in present:
            row[name] = "pre-computed"
        if present:
            row["fingerprints"] = {n: attribute_fingerprint(n, wd) for n in present}
        seen[tid] = {c.name: {**row, "constant": c.name} for c in shard.consts}
    return seen


def _produce(shard, seen):
    """Run ``SearcherModV1._produce`` on *shard* and return the items it sent to the sink."""
    from dreamer.search.searchers.hedgehog_scan_mod import SearcherModV1
    cmf_id, shard_id, enc_str = derive_cmf_and_shard_ids(shard)
    items = []
    SearcherModV1([shard], use_LIReC=False)._produce(
        shard=shard, identified_consts=list(shard.consts), cmf_id=cmf_id, shard_id=shard_id,
        shard_encoding_str=enc_str, sink=items.append, seen_trajectories=seen,
    )
    return items


def _count_calls(monkeypatch, owner, name):
    """Replace ``owner.name`` by a pass-through that counts its calls; returns the one-element counter list."""
    calls = [0]
    original = getattr(owner, name)

    def counting(*args, **kwargs):
        calls[0] += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(owner, name, counting)
    return calls


class TestSearchProducer:

    def test_new_trajectories_emit_full_dtos_and_are_recorded(self, simple_shard):
        """Unseen trajectories reach the sink as full TrajectoryDTOs (no symbolic matrix shipped) and are added to
        ``seen_trajectories``."""
        seen = {}
        items = _produce(simple_shard, seen)
        assert items
        for traj_matrix, constant, payload in items:
            assert isinstance(payload, TrajectoryDTO)
            assert traj_matrix is None and constant is not None
        assert seen
        for by_const in seen.values():
            assert by_const and all("trajectory_id" in r and "constant" in r for r in by_const.values())

    def test_fully_covered_trajectory_is_skipped_without_a_walk(self, simple_shard, monkeypatch):
        """A stored row with a fresh Tier-1 and every configured Tier-2 attribute fresh sends nothing and builds no
        handler (no walk on re-runs)."""
        from dreamer.configs import config
        monkeypatch.setattr(config.search, "TIER2_ATTRIBUTES", ("eigenvalues",))
        pairs = _freeze_sample_pairs(monkeypatch, simple_shard)
        seen = _seed_rows(simple_shard, pairs, present=("eigenvalues",))
        builds = _count_calls(monkeypatch, TrajectoryAttributesHandler, "from_cmf")
        assert _produce(simple_shard, seen) == []
        assert builds[0] == 0

    def test_missing_tier2_attribute_emits_patch_only(self, simple_shard, monkeypatch):
        """A stored row missing one Tier-2 attribute gets a patch with just that attribute — never the fresh one —
        and the Tier-1 symbolic fields (formula, order) are not recomputed."""
        from dreamer.configs import config
        monkeypatch.setattr(config.search, "TIER2_ATTRIBUTES", ("eigenvalues", "spectral_gap"))
        pairs = _freeze_sample_pairs(monkeypatch, simple_shard)
        seen = _seed_rows(simple_shard, pairs, present=("eigenvalues",))
        formula = _count_calls(monkeypatch, TrajectoryAttributesHandler, "formula_str")
        order = _count_calls(monkeypatch, TrajectoryAttributesHandler, "order")
        items = _produce(simple_shard, seen)
        assert items
        for _m, _c, payload in items:
            assert isinstance(payload, dict) and "trajectory_id" in payload and "constant" in payload
            assert "eigenvalues" not in payload
            assert "spectral_gap" in payload or "spectral_gap_error" in payload
        assert formula[0] == 0 and order[0] == 0

    def test_tier3_worker_direct_call(self, simple_shard):
        """``_tier3_task`` computes the requested attributes for a stored row on a seeded handler and returns a flat
        patch with per-attribute fingerprints."""
        from dreamer.post_process.tier3_post_process_mod import Tier3Task, _SEED_FIELDS, _tier3_task
        from dreamer.search.methods.hedgehog_scan import SerialSearcher
        from dreamer.utils.stage_pool import StagePool

        traj_p, start_p = SerialSearcher(simple_shard, e, use_LIReC=False).sample_pairs()[0]
        handler = TrajectoryAttributesHandler.from_cmf(simple_shard.cmf, traj_p, start_p, searchable=simple_shard)
        cmf_id, shard_id, enc = derive_cmf_and_shard_ids(simple_shard)
        (dto,) = build_trajectory_dtos(
            handler, cmf_id=cmf_id, shard_id=shard_id, cmf_name=simple_shard.cmf_name,
            shard_encoding_str=enc, start=start_p, direction=traj_p, constants=[e],
        )
        row = json.loads(dto.to_json_line())
        task = Tier3Task(
            jsonl_path="unused", cmf_name=simple_shard.cmf_name,
            record={k: row.get(k) for k in _SEED_FIELDS}, constant=e.value_sympy,
            specs=("traj_size", "eigenvalues"), context=None,
        )
        with StagePool(workers=1, extra={"cmf_lookup": {simple_shard.cmf_name: simple_shard.cmf}}):
            out = _tier3_task(task)
        assert out["trajectory_id"] == row["trajectory_id"] and out["constant"] == e.name
        assert out["traj_size"] == row.get("traj_size", out["traj_size"])
        assert "eigenvalues" in out or "eigenvalues_error" in out
        assert set(out["fingerprints"]) == {"traj_size", "eigenvalues"}

    def test_direct_write_creates_jsonl_without_subprocesses(self, simple_shard, tmp_path, monkeypatch):
        """With no Tier-2 attributes ``_run_shard`` writes the shard JSONL from the main process (no subprocess)."""
        from dreamer.search.searchers.hedgehog_scan_mod import SearcherModV1
        from dreamer.configs import config
        from dreamer.configs.system import sys_config

        monkeypatch.setattr(config.search, "TIER2_ATTRIBUTES", ())
        monkeypatch.setattr(sys_config, "EXPORT_SEARCH_RESULTS", str(tmp_path))
        process_calls = _count_calls(monkeypatch, mp, "Process")

        SearcherModV1([simple_shard], use_LIReC=False)._run_shard(
            shard=simple_shard, identified_consts=list(simple_shard.consts),
        )
        assert process_calls[0] == 0
        (jsonl,) = tmp_path.glob("*.jsonl")
        records = _jsonl_lines(jsonl)
        assert records and all("trajectory_id" in r for r in records)


# ---------------------------------------------------------------------------
# 12. Analyzer cross-run dedup
# ---------------------------------------------------------------------------

def _write_cached_rows(path, shard, pairs, delta=1.0):
    """Write a fresh identified Tier-1 row for constant e for each of *pairs* to *path* — fresh for the analysis stage:
    the fingerprint is taken at the analysis identification depth (R85; the analysis recomputes rows of another
    depth)."""
    from dreamer.configs.analysis import analysis_identification_depth
    _cmf_id, shard_id, enc_str = derive_cmf_and_shard_ids(shard)
    with open(path, "w") as fout, analysis_identification_depth():
        for traj_p, start_p in pairs:
            tid = derive_trajectory_id(shard_id, shard.cmf_name, enc_str,
                                       tuple(int(v) for v in start_p.values()), tuple(int(v) for v in traj_p.values()))
            fout.write(json.dumps({
                "trajectory_id": tid, "constant": e.name, "delta": delta, "identified": True,
                "config_fingerprint": tier1_config_fingerprint(walk_depth_for(shard.cmf, traj_p)),
            }) + "\n")


@pytest.fixture
def analysis_dirs(tmp_path, monkeypatch):
    """Search results in *tmp_path*, identification threshold off (every shard passes)."""
    from dreamer.configs.system import sys_config
    from dreamer.configs.analysis import analysis_config
    monkeypatch.setattr(sys_config, "EXPORT_SEARCH_RESULTS", str(tmp_path))
    monkeypatch.setattr(analysis_config, "IDENTIFY_THRESHOLD", -1)
    return tmp_path


class TestAnalyzerDedup:
    """The analysis stage reuses trajectories already on file and walks only the rest."""

    def test_load_seen_shards(self, tmp_path):
        """Shard rows keyed by shard_id; rows without one are skipped; a missing file gives {}."""
        assert load_seen_shards(str(tmp_path / "missing.jsonl")) == {}
        path = tmp_path / "e.jsonl"
        path.write_text("\n".join(json.dumps(r) for r in [
            {"shard_id": "s1", "best_delta": 1.5}, {"shard_id": "s2", "best_delta": 2.5}, {"no_id_here": True},
        ]) + "\n")
        result = load_seen_shards(str(path))
        assert set(result) == {"s1", "s2"} and result["s1"]["best_delta"] == 1.5

    def test_cached_trajectories_are_not_walked(self, simple_shard, analysis_dirs, monkeypatch):
        """With every sampled trajectory on file the analyzer still samples, builds no handler, and ranks the shard."""
        from dreamer.analysis.analyzers.serial_scan.analyzer_mod import AnalyzerModV1
        from dreamer.configs.analysis import analysis_config
        from dreamer.search.methods.hedgehog_scan import SerialSearcher

        pairs = SerialSearcher(simple_shard, e, use_LIReC=False).sample_pairs(
            trajectory_generator=analysis_config.NUM_TRAJECTORIES_FROM_DIM,
            sampling_method=analysis_config.SAMPLING_METHOD,
        )
        sampled = [0]

        def fixed(self_, *a, **k):
            sampled[0] += 1
            return list(pairs)

        monkeypatch.setattr(SerialSearcher, "sample_pairs", fixed)
        _shard_id = derive_cmf_and_shard_ids(simple_shard)[1]
        _write_cached_rows(analysis_dirs / f"{_shard_id}.jsonl", simple_shard, pairs, delta=2.5)
        builds = _count_calls(monkeypatch, TrajectoryAttributesHandler, "from_cmf")

        result = AnalyzerModV1({e: [simple_shard]}).execute()
        assert sampled[0] >= 1
        assert builds[0] == 0
        assert simple_shard in result[e]

    def test_partial_cache_only_walks_missing(self, simple_shard, analysis_dirs, monkeypatch):
        """With one of n sampled trajectories on file, exactly n-1 handlers are built."""
        from dreamer.analysis.analyzers.serial_scan.analyzer_mod import AnalyzerModV1
        from dreamer.configs.analysis import analysis_config

        pairs = _freeze_sample_pairs(monkeypatch, simple_shard,
                                     trajectory_generator=analysis_config.NUM_TRAJECTORIES_FROM_DIM)
        assert len(pairs) >= 2
        _shard_id = derive_cmf_and_shard_ids(simple_shard)[1]
        _write_cached_rows(analysis_dirs / f"{_shard_id}.jsonl", simple_shard, pairs[:1])
        builds = _count_calls(monkeypatch, TrajectoryAttributesHandler, "from_cmf")

        AnalyzerModV1({e: [simple_shard]}).execute()
        assert builds[0] == len(pairs) - 1

    def test_writes_per_trajectory_records(self, simple_shard, analysis_dirs):
        """An uncached run writes one Tier-1 row per trajectory to ``EXPORT_SEARCH_RESULTS/<shard_id>.jsonl``."""
        from dreamer.analysis.analyzers.serial_scan.analyzer_mod import AnalyzerModV1

        AnalyzerModV1({e: [simple_shard]}).execute()
        shard_id = derive_cmf_and_shard_ids(simple_shard)[1]
        records = _jsonl_lines(analysis_dirs / f"{shard_id}.jsonl")
        assert records
        for record in records:
            assert {"trajectory_id", "constant", "delta", "identified"} <= set(record)
            assert record["shard_id"] == shard_id

    def test_writes_to_separate_store_when_flag_on(self, simple_shard, tmp_path, monkeypatch):
        """With ``STORE_TRAJECTORIES_SEPARATELY`` rows go to EXPORT_ANALYSIS_RESULTS and none to the search store."""
        from dreamer.analysis.analyzers.serial_scan.analyzer_mod import AnalyzerModV1
        from dreamer.configs.system import sys_config
        from dreamer.configs.analysis import analysis_config

        search_dir, analysis_dir = tmp_path / "search", tmp_path / "analysis"
        monkeypatch.setattr(sys_config, "EXPORT_SEARCH_RESULTS", str(search_dir))
        monkeypatch.setattr(sys_config, "EXPORT_ANALYSIS_RESULTS", str(analysis_dir))
        monkeypatch.setattr(analysis_config, "IDENTIFY_THRESHOLD", -1)
        monkeypatch.setattr(analysis_config, "STORE_TRAJECTORIES_SEPARATELY", True)

        AnalyzerModV1({e: [simple_shard]}).execute()
        shard_id = derive_cmf_and_shard_ids(simple_shard)[1]
        assert _jsonl_lines(analysis_dir / f"{shard_id}.jsonl")
        assert not (search_dir / f"{shard_id}.jsonl").exists()

    def test_records_only_identified_found_constants(self, simple_shard, symbols, analysis_dirs, monkeypatch):
        """The shard record lists a constant as found only when a trajectory identified it."""
        import dreamer.analysis.analyzers.serial_scan.analyzer_mod as am
        from dreamer.configs.system import sys_config
        from dreamer.configs.analysis import analysis_config
        from dreamer.search.methods.hedgehog_scan import SerialSearcher
        from dreamer.utils.storage.atlas_writer import write_shard_records

        monkeypatch.setattr(sys_config, "EXPORT_CMFS", str(analysis_dirs))
        monkeypatch.setattr(analysis_config, "STORE_TRAJECTORIES_SEPARATELY", False)
        traj = Position({symbols[0]: sp.Integer(1), symbols[1]: sp.Integer(1)})
        start = simple_shard.get_interior_point()
        monkeypatch.setattr(SerialSearcher, "sample_pairs", lambda self_, *a, **k: [(traj, start)])
        # Deterministic identification: skip the real walk; e is identified.
        monkeypatch.setattr(am.TrajectoryAttributesHandler, "from_cmf", classmethod(lambda cls, *a, **k: None))

        class _FakeDTO:
            constant = e.name
            delta = 1.0
            identified = True

            def to_json_line(self):
                return json.dumps({"trajectory_id": "x", "constant": e.name, "delta": 1.0, "identified": True})

        monkeypatch.setattr(am, "build_trajectory_dtos", lambda *a, **k: [_FakeDTO()])
        write_shard_records(str(analysis_dirs), simple_shard.cmf_name, [simple_shard], found_constants=[])

        am.AnalyzerModV1({e: [simple_shard]}).execute()
        rec = _jsonl_lines(next(analysis_dirs.glob("*__shards.jsonl")))[0]
        assert rec["found_constants"] == [e.name]

    def test_includes_selected_trajectory(self, simple_shard, symbols, analysis_dirs, monkeypatch):
        """A shard's ``selected_trajectory`` is walked and recorded even when the sampler draws nothing."""
        from dreamer.analysis.analyzers.serial_scan.analyzer_mod import AnalyzerModV1
        from dreamer.search.methods.hedgehog_scan import SerialSearcher

        traj = Position({symbols[0]: sp.Integer(1), symbols[1]: sp.Integer(1)})
        simple_shard.selected_trajectory = traj
        monkeypatch.setattr(SerialSearcher, "sample_pairs", lambda self_, *a, **k: [])
        _cmf_id, shard_id, enc_str = derive_cmf_and_shard_ids(simple_shard)
        start = simple_shard.get_interior_point()
        expected_tid = derive_trajectory_id(shard_id, simple_shard.cmf_name, enc_str,
                                            tuple(int(v) for v in start.values()), tuple(int(v) for v in traj.values()))

        AnalyzerModV1({e: [simple_shard]}).execute()
        ids = {r["trajectory_id"] for r in _jsonl_lines(analysis_dirs / f"{shard_id}.jsonl")}
        assert expected_tid in ids


# ---------------------------------------------------------------------------
# 13. worker_pool — the main-process result writer
# ---------------------------------------------------------------------------

def _double_worker(item):
    """Worker for tests: returns ``(label, value*2)``."""
    label, value = item
    return (label, value * 2)


def _write_repr(item, fout):
    fout.write(repr(item) + "\n")


class TestWorkerPool:
    """``worker_pool`` writes ``writer_fn(worker_fn(item))`` per push, in the calling process."""

    def test_writes_transformed_items_in_order(self, tmp_path):
        """``worker_fn=None`` writes items unchanged; a worker_fn is applied before writing; order is kept."""
        from dreamer.utils.multi_processing import worker_pool
        out_a, out_b = tmp_path / "a.txt", tmp_path / "b.txt"
        with worker_pool(worker_fn=None, writer_fn=_write_repr, output_path=str(out_a)) as push:
            push(("a", 1))
            push(("b", 2))
        assert out_a.read_text().strip().splitlines() == ["('a', 1)", "('b', 2)"]
        with worker_pool(worker_fn=_double_worker, writer_fn=_write_repr, output_path=str(out_b)) as push:
            push(("x", 1))
            push(("x", 2))
        assert out_b.read_text().strip().splitlines() == ["('x', 2)", "('x', 4)"]

    def test_producer_error_propagates_and_keeps_written_lines(self, tmp_path):
        """A raising producer surfaces its error and the lines pushed before it are on disk (crash safety)."""
        from dreamer.utils.multi_processing import worker_pool
        output = tmp_path / "out.txt"
        with pytest.raises(RuntimeError, match="producer-side"):
            with worker_pool(worker_fn=None, writer_fn=_write_repr, output_path=str(output)) as push:
                push(("x", 1))
                raise RuntimeError("producer-side failure")
        assert output.read_text().strip().splitlines() == ["('x', 1)"]

    def test_batches_flushes(self, tmp_path, monkeypatch):
        """The writer flushes every WRITER_BATCH_SIZE items, not per push."""
        from dreamer.configs.system import sys_config
        from dreamer.utils.multi_processing import worker_pool

        monkeypatch.setattr(sys_config, "WRITER_BATCH_SIZE", 3)
        flush_calls = [0]
        real_open = open

        class FlushCountingFile:
            def __init__(self, f):
                self._f = f

            def write(self, *a, **kw):
                return self._f.write(*a, **kw)

            def flush(self):
                flush_calls[0] += 1
                return self._f.flush()

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return self._f.__exit__(*a)

        monkeypatch.setattr("dreamer.utils.multi_processing.open",
                            lambda *a, **k: FlushCountingFile(real_open(*a, **k)), raising=False)
        with worker_pool(worker_fn=None, writer_fn=_write_repr, output_path=str(tmp_path / "b.txt")) as push:
            push(("x", 1))
            push(("x", 2))
            assert flush_calls[0] == 0
            push(("x", 3))
            assert flush_calls[0] == 1
            push(("x", 4))
            assert flush_calls[0] == 1


# ---------------------------------------------------------------------------
# 14. Tier-3 post-process stage
# ---------------------------------------------------------------------------

@pytest.fixture
def tier3_results(tmp_path, monkeypatch):
    """Search results in *tmp_path*; returns a setter for ``post_process.TIER3_ATTRIBUTES``."""
    from dreamer.configs.system import sys_config
    from dreamer.configs import config
    monkeypatch.setattr(sys_config, "EXPORT_SEARCH_RESULTS", str(tmp_path))
    return lambda attrs: monkeypatch.setattr(config.post_process, "TIER3_ATTRIBUTES", attrs)


class TestTier3PostProcess:
    """The Tier-3 stage runs after Search and appends patch rows to the existing shard JSONLs."""

    def test_short_circuit_when_no_tier3_attrs_configured(self, simple_shard, tmp_path, tier3_results):
        """Empty ``TIER3_ATTRIBUTES`` → no file is touched."""
        from dreamer.post_process.tier3_post_process_mod import Tier3PostProcessModV1
        tier3_results(())
        jsonl = tmp_path / "anything.jsonl"
        seeded = json.dumps({"trajectory_id": "t1", "cmf_id": simple_shard.cmf_name}) + "\n"
        jsonl.write_text(seeded)
        Tier3PostProcessModV1({e: [simple_shard]}).execute()
        assert jsonl.read_text() == seeded

    def test_skips_fully_covered_trajectory_without_worker(self, simple_shard, tmp_path, tier3_results, monkeypatch):
        """A shard whose rows already carry every Tier-3 attribute starts no subprocess and gets no patch."""
        from dreamer.post_process.tier3_post_process_mod import Tier3PostProcessModV1
        tier3_results(("asymptotics",))
        cmf_id, shard_id, _ = derive_cmf_and_shard_ids(simple_shard)
        jsonl = tmp_path / f"{shard_id}.jsonl"
        seeded = json.dumps({"trajectory_id": "t1", "cmf_id": cmf_id, "start_point": [1, 1], "direction": [1, 1],
                             "extended_metrics": {"asymptotics": ["pre-computed"]}}) + "\n"
        jsonl.write_text(seeded)
        process_calls = _count_calls(monkeypatch, mp, "Process")
        Tier3PostProcessModV1({e: [simple_shard]}).execute()
        assert process_calls[0] == 0
        assert jsonl.read_text() == seeded

    def test_skips_shards_not_in_priorities(self, simple_shard, tmp_path, tier3_results):
        """A shard JSONL whose shard is not in ``priorities`` (failed the analysis threshold) is left untouched."""
        from dreamer.post_process.tier3_post_process_mod import Tier3PostProcessModV1
        tier3_results(("kamidelta",))
        _cmf_id, prioritised_shard_id, _ = derive_cmf_and_shard_ids(simple_shard)
        orphan_shard_id = prioritised_shard_id.rsplit("__", 1)[0] + "__deadbeefdeadbeef"
        orphan_jsonl = tmp_path / f"{orphan_shard_id}.jsonl"
        text = json.dumps({
            "trajectory_id": f"{orphan_shard_id}__cafef00dcafef00d", "cmf_id": prioritised_shard_id.rsplit("__", 1)[0],
            "shard_id": orphan_shard_id, "start_point": [1, 1], "direction": [1, 1], "extended_metrics": {},
        }) + "\n"
        orphan_jsonl.write_text(text)
        Tier3PostProcessModV1({e: [simple_shard]}).execute()
        assert orphan_jsonl.read_text() == text

    def test_appends_patch_for_missing_tier3_attr(self, simple_shard, tmp_path, tier3_results):
        """A row missing a Tier-3 attribute gets a flat patch row (value or ``_error``) with its id and constant."""
        from dreamer.post_process.tier3_post_process_mod import Tier3PostProcessModV1
        tier3_results(("kamidelta",))
        cmf_id, shard_id, _ = derive_cmf_and_shard_ids(simple_shard)
        jsonl = tmp_path / f"{shard_id}.jsonl"
        jsonl.write_text(json.dumps({"trajectory_id": "t-needs-tier3", "cmf_id": cmf_id, "constant": e.name,
                                     "start_point": [1, 1], "direction": [1, 1]}) + "\n")
        Tier3PostProcessModV1({e: [simple_shard]}).execute()
        lines = _jsonl_lines(jsonl)
        assert len(lines) >= 2
        patch = lines[-1]
        assert patch["trajectory_id"] == "t-needs-tier3" and patch.get("constant") == e.name
        assert "kamidelta" in patch or "kamidelta_error" in patch

    def test_cmf_lookup(self, simple_shard, tmp_path, monkeypatch):
        """The CMF lookup reuses the searchables' CMF objects; with no priorities it reads EXPORT_CMFS (empty → {})."""
        from dreamer.post_process.tier3_post_process_mod import Tier3PostProcessModV1
        from dreamer.configs.system import sys_config
        assert Tier3PostProcessModV1({e: [simple_shard]})._cmf_lookup[simple_shard.cmf_name] is simple_shard.cmf
        monkeypatch.setattr(sys_config, "EXPORT_CMFS", str(tmp_path))
        assert Tier3PostProcessModV1({})._cmf_lookup == {}


# ---------------------------------------------------------------------------
# 15. Atlas writer (CmfDTO / CmfFamilyDTO / ShardDTO JSONL storage)
# ---------------------------------------------------------------------------

class TestAtlasWriter:
    """``atlas_writer``: the loading-stage CMF / family writer and the extraction-stage shard writer, both idempotent
    on rerun, plus the post-analysis backfills."""

    def test_build_cmf_and_family_dtos(self, simple_cmf, zero_shift):
        """The family DTO names 1F1 / pFq with its dimension; the CMF DTO carries id, family, constants and shift."""
        from dreamer.utils.storage.atlas_writer import build_cmf_dto, build_cmf_family_dto
        from dreamer.utils.types import CMFData

        fam = build_cmf_family_dto(simple_cmf)
        assert (fam.family_id, fam.global_family_id, fam.dimensions) == ("1F1", "pFq", len(simple_cmf.matrices))
        assert fam.matrix_definitions
        assert CmfFamilyDTO.from_dict(json.loads(fam.to_json_line())) == fam

        dto = build_cmf_dto(CMFData(cmf=simple_cmf, shift=zero_shift, cmf_name="test_cmf"), [e])
        assert (dto.cmf_id, dto.family_id, dto.found_constants, dto.cmf_hyperplanes) == \
            ("test_cmf", "1F1", [e.name], [])
        assert all(v == 0 for v in dto.coordinate_shift)

    def test_build_shard_dto(self, simple_shard, whole_space_shard):
        """The shard DTO uses the derived ids, the shard's ±1 encoding and interior point; whole space → empty
        encoding with full dimensionality."""
        from dreamer.utils.storage.atlas_writer import build_shard_dto
        dto = build_shard_dto(simple_shard)
        cmf_id, shard_id, _ = derive_cmf_and_shard_ids(simple_shard)
        assert (dto.shard_id, dto.cmf_id) == (shard_id, cmf_id)
        assert e.name in dto.found_constants
        assert dto.interior_point == (1, 1) and dto.shard_encoding == (1, 1)
        w = build_shard_dto(whole_space_shard)
        assert w.shard_encoding == () and w.dimensionality == len(whole_space_shard.symbols)

    def test_append_dtos_jsonl_appends_only_newcomers(self, tmp_path):
        """Only ids not yet in the file are appended (idempotent rerun)."""
        from dreamer.utils.storage.atlas_writer import append_dtos_jsonl
        path = str(tmp_path / "cmfs.jsonl")
        mk = lambda cid: CmfDTO(cmf_id=cid, family_id="1F1", cmf_hyperplanes=[], coordinate_shift=(0,),
                                found_constants=["e"])
        assert append_dtos_jsonl(path, [mk("a")], "cmf_id") == 1
        assert append_dtos_jsonl(path, [mk("a")], "cmf_id") == 0
        assert append_dtos_jsonl(path, [mk("a"), mk("b")], "cmf_id") == 1
        assert [r["cmf_id"] for r in _jsonl_lines(path)] == ["a", "b"]

    def test_write_cmf_records_idempotent(self, tmp_path, simple_cmf, zero_shift):
        """Loading writes one CMF row (no constants found yet) and one family row; a rerun adds nothing."""
        from dreamer.utils.storage.atlas_writer import write_cmf_records
        from dreamer.utils.types import CMFData
        data = CMFData(cmf=simple_cmf, shift=zero_shift, cmf_name="test_cmf")
        write_cmf_records(str(tmp_path), [data])
        write_cmf_records(str(tmp_path), [data])
        cmfs = _jsonl_lines(tmp_path / "cmfs.jsonl")
        fams = _jsonl_lines(tmp_path / "cmf_families.jsonl")
        assert len(cmfs) == 1 and cmfs[0]["cmf_id"] == "test_cmf" and cmfs[0]["found_constants"] == []
        assert len(fams) == 1 and fams[0]["family_id"] == "1F1"

    def test_write_shard_records_idempotent_round_trip(self, tmp_path, simple_shard):
        """Extraction writes one ``<cmf>__shards.jsonl`` row that parses back to the ShardDTO; a rerun writes 0."""
        from dreamer.utils.storage.atlas_writer import write_shard_records
        assert write_shard_records(str(tmp_path), simple_shard.cmf_name, [simple_shard], found_constants=[]) == 1
        assert write_shard_records(str(tmp_path), simple_shard.cmf_name, [simple_shard], found_constants=[]) == 0
        (path,) = tmp_path.glob("*__shards.jsonl")
        (record,) = _jsonl_lines(path)
        assert record["found_constants"] == []
        restored = ShardDTO.from_dict(record)
        assert restored.shard_id == derive_cmf_and_shard_ids(simple_shard)[1]
        assert restored.cmf_id == simple_shard.cmf_name

    def test_update_shard_found_constants(self, tmp_path, simple_shard):
        """Found constants are added to the shard row (additive, idempotent); an unknown shard id is a no-op."""
        from dreamer.utils.storage.atlas_writer import write_shard_records, update_shard_found_constants
        write_shard_records(str(tmp_path), simple_shard.cmf_name, [simple_shard], found_constants=[])
        _, shard_id, _ = derive_cmf_and_shard_ids(simple_shard)
        assert update_shard_found_constants(str(tmp_path), simple_shard.cmf_name, {shard_id: [e.name]}) is True
        assert _jsonl_lines(next(tmp_path.glob("*__shards.jsonl")))[0]["found_constants"] == [e.name]
        assert update_shard_found_constants(str(tmp_path), simple_shard.cmf_name, {shard_id: [e.name]}) is False
        assert update_shard_found_constants(str(tmp_path), simple_shard.cmf_name,
                                            {"no-such-shard": [e.name]}) is False

    def test_update_cmf_hyperplanes(self, tmp_path, simple_cmf, zero_shift, symbols):
        """The extraction backfill fills ``cmf_hyperplanes`` of the existing row, keeping its other fields; an unknown
        CMF or a missing file is a no-op returning False."""
        from dreamer.utils.storage.atlas_writer import write_cmf_records, update_cmf_hyperplanes
        from dreamer.utils.types import CMFData
        hps = [Hyperplane(symbols[0], symbols), Hyperplane(symbols[1], symbols)]
        assert update_cmf_hyperplanes(str(tmp_path), "anything", hps) is False   # no cmfs.jsonl yet
        write_cmf_records(str(tmp_path), [CMFData(cmf=simple_cmf, shift=zero_shift, cmf_name="cmf_a")])
        before = _jsonl_lines(tmp_path / "cmfs.jsonl")[0]
        assert before["cmf_hyperplanes"] == []
        assert update_cmf_hyperplanes(str(tmp_path), "nope", hps) is False
        assert update_cmf_hyperplanes(str(tmp_path), "cmf_a", hps) is True
        after = _jsonl_lines(tmp_path / "cmfs.jsonl")[0]
        assert len(after["cmf_hyperplanes"]) == 2
        assert after["cmf_id"] == "cmf_a" and after["family_id"] == before["family_id"]

    def test_cmf_name_does_not_contain_constant(self, simple_cmf):
        """``cmf_name`` is constant-agnostic, so one CMF can host several constants under one id."""
        from dreamer.loading.funcs.base_cmf import BaseCMF
        bc = BaseCMF(const=e, cmf_name="my_cmf", cmf=simple_cmf, shifts=[0, 0])
        assert "e" not in bc.cmf_name.split("__")
        assert bc.cmf_name.startswith("my_cmf")


# ---------------------------------------------------------------------------
# 16. Summary writer
# ---------------------------------------------------------------------------

def _write_rows(path, rows):
    """Write flat per-(trajectory, constant) rows to *path* (parents created)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def _srow(shard_id, suffix, const, delta, identified=True, **extra):
    """A flat search row of *shard_id* for *const*."""
    return {"trajectory_id": f"{shard_id}__{suffix}", "cmf_id": shard_id.rsplit("__", 1)[0], "shard_id": shard_id,
            "constant": const, "delta": delta, "identified": identified, **extra}


class TestSummaryWriter:
    """``dreamer.utils.storage.summary``: the markdown run summary, built from hand-made result trees."""

    def test_missing_or_empty_root(self, tmp_path):
        """A missing results root gives None; an empty one still writes a minimal report."""
        from dreamer.utils.storage.summary import write_summary
        assert write_summary(search_results_root=str(tmp_path / "does_not_exist")) is None
        root = tmp_path / "search results"
        root.mkdir()
        assert write_summary(search_results_root=str(root)) is not None
        text = (root / "summary.md").read_text()
        assert "Pipeline Summary" in text and "nothing to summarise" in text.lower()

    def test_single_shard_renders_full_report(self, tmp_path):
        """Counts (3 trajectories, 2 identified, 1 positive δ), the best δ 0.2800 and its start → direction render."""
        from dreamer.utils.storage.summary import write_summary
        root = tmp_path / "search results"
        cmf_id = "pFq_2_1_-1__0_0_0"
        shard_id = f"{cmf_id}__deadbeefdeadbeef"
        _write_rows(str(root / f"{shard_id}.jsonl"), [
            _srow(shard_id, "a" * 16, "log-2", 0.28, start_point=[-3, 1, -1], direction=[-1, 1, 0]),
            _srow(shard_id, "b" * 16, "log-2", -0.5, start_point=[-3, 1, -1], direction=[0, 1, 0]),
            _srow(shard_id, "c" * 16, "log-2", float("-inf"), identified=False,
                  start_point=[-3, 1, -1], direction=[-1, 0, -1]),
        ])
        assert write_summary(search_results_root=str(root)) is not None
        text = (root / "summary.md").read_text()
        assert "Pipeline Summary" in text and "log-2" in text
        assert "0.2800" in text
        assert f"CMF `{cmf_id}`" in text
        assert "| 3 | 2 | 1 |" in text
        assert "`[-3, 1, -1]` → `[-1, 1, 0]`" in text
        assert "start point: `[-3, 1, -1]`" in text and "direction: `[-1, 1, 0]`" in text

    def test_this_run_shards_filter(self, tmp_path):
        """With ``this_run_shards`` only this run's shards and constants are summarised: a leftover shard file and a
        constant the run did not touch disappear."""
        from dreamer.utils.storage.summary import write_summary
        root = tmp_path / "search results"
        current = {"pFq_X__1111111111111111", "pFq_X__2222222222222222"}
        orphan = "pFq_X__3333333333333333"
        old_pi = "pFq_old__deadbeefdeadbeef"
        for sid in list(current) + [orphan]:
            _write_rows(str(root / f"{sid}.jsonl"), [_srow(sid, "deadbeefdeadbeef", "log-2", 0.5,
                                                          start_point=[0, 0], direction=[1, 0])])
        _write_rows(str(root / f"{old_pi}.jsonl"), [_srow(old_pi, "a" * 16, "pi", 0.9)])

        write_summary(search_results_root=str(root))
        assert orphan.rsplit("__", 1)[-1] in (root / "summary.md").read_text()

        write_summary(search_results_root=str(root), this_run_shards={"log-2": current})
        text = (root / "summary.md").read_text()
        assert orphan.rsplit("__", 1)[-1] not in text
        assert all(sid.rsplit("__", 1)[-1] in text for sid in current)
        assert "| 2 |" in text and "this run only" in text
        assert "## pi" not in text

    def test_overall_best_picks_max_across_constants(self, tmp_path):
        """The overview's best δ is the maximum over all constants (pi's 0.5 among 0.1 / 0.5 / 0.3)."""
        from dreamer.utils.storage.summary import write_summary
        root = tmp_path / "search results"
        for const, cmf_id, suffix, delta in [("log-2", "pFq_A", "1" * 16, 0.10), ("pi", "pFq_B", "2" * 16, 0.50),
                                             ("e", "pFq_C", "3" * 16, 0.30)]:
            sid = f"{cmf_id}__{suffix}"
            _write_rows(str(root / f"{sid}.jsonl"), [_srow(sid, "deadbeefdeadbeef", const, delta)])
        write_summary(search_results_root=str(root))
        text = (root / "summary.md").read_text()
        assert all(f"`{c}`" in text for c in ("log-2", "pi", "e"))
        assert "Overall best δ" in text and "0.5000" in text and "constant: `pi`" in text

    def test_patch_lines_do_not_inflate_trajectory_counts(self, tmp_path):
        """Patch rows of one trajectory merge into its base row: counted as 1 trajectory, not 3."""
        from dreamer.utils.storage.summary import write_summary
        root = tmp_path / "search results"
        shard_id = "pFq_X__deadbeefdeadbeef"
        base = _srow(shard_id, "cafef00dcafef00d", "log-2", 0.7)
        tid = base["trajectory_id"]
        _write_rows(str(root / f"{shard_id}.jsonl"), [
            base,
            {"trajectory_id": tid, "constant": "log-2", "gcd_slope": 0.5},
            {"trajectory_id": tid, "extended_metrics": {"asymptotics": ["1"]}},   # legacy patch without constant
        ])
        write_summary(search_results_root=str(root))
        assert "| 1 | 1 | 1 |" in (root / "summary.md").read_text()

    def test_start_point_column(self, tmp_path):
        """The shard table shows the interior point from the EXPORT_CMFS shard file, or an em-dash without one."""
        from dreamer.utils.storage.summary import write_summary
        search_root, cmfs_root = tmp_path / "search results", tmp_path / "CMFs"
        shard_id = "pFq_X__deadbeefdeadbeef"
        _write_rows(str(search_root / f"{shard_id}.jsonl"), [
            _srow(shard_id, "cafef00dcafef00d", "log-2", 0.42, start_point=[7, -3], direction=[1, 0])])
        _write_rows(str(cmfs_root / "log-2" / "pFq_X__shards.jsonl"), [{
            "shard_id": shard_id, "cmf_id": "pFq_X", "shard_encoding": [1, -1], "dimensionality": 2,
            "found_constants": ["log-2"], "interior_point": [7, -3]}])
        write_summary(search_results_root=str(search_root), export_cmfs_root=str(cmfs_root))
        text = (search_root / "summary.md").read_text()
        assert "Start point" in text and "`[7, -3]`" in text

        write_summary(search_results_root=str(search_root))
        text = (search_root / "summary.md").read_text()
        assert "Start point" in text and "| — |" in text

    def test_start_point_column_reads_the_atlas_writer_layout(self, tmp_path, simple_shard):
        """The interior point is found in the shard file where the extraction stage's ``write_shard_records``
        actually writes it (flat ``<EXPORT_CMFS>/<cmf>__shards.jsonl``)."""
        from dreamer.utils.storage.atlas_writer import write_shard_records
        from dreamer.utils.storage.summary import write_summary
        search_root, cmfs_root = tmp_path / "search results", tmp_path / "CMFs"
        write_shard_records(str(cmfs_root), simple_shard.cmf_name, [simple_shard], found_constants=[])
        _, shard_id, _ = derive_cmf_and_shard_ids(simple_shard)
        _write_rows(str(search_root / f"{shard_id}.jsonl"), [
            _srow(shard_id, "cafef00dcafef00d", e.name, 0.42, start_point=[5, 5], direction=[1, 0])])
        write_summary(search_results_root=str(search_root), export_cmfs_root=str(cmfs_root))
        assert "`[1, 1]`" in (search_root / "summary.md").read_text()


# ---------------------------------------------------------------------------
# 17. kamidelta / gcd_slope consistency with the measured δ
# ---------------------------------------------------------------------------

class TestKamidelta:
    """kamidelta (``delta_prediction``) and the spectral attributes on the ``kami_handler`` ray.

    Regression: ``gcd_slope`` once came from ramanujantools' ``{n: 1}`` walk instead of the ``{n: 0}`` walk δ is
    measured on; the denominator then grew ~30 % faster and kamidelta landed far below δ (δ≈0.26, kamidelta≈-0.03).
    """

    DEPTH = KAMI_DEPTH

    def test_prediction_tracks_delta_and_is_argmin(self, kami_handler):
        """kamidelta is within 0.03 of δ and is the pair prediction closest to δ (re-derived independently)."""
        pred = kami_handler.delta_prediction(self.DEPTH)
        actual = kami_handler.delta(self.DEPTH)
        assert abs(float(pred["predicted_delta"]) - actual) < 0.03
        slope = float(kami_handler.gcd_slope(self.DEPTH))
        best = min((-1 + float(sp.log(m1 / m2)) / slope for _l1, _l2, m1, m2 in kami_handler._unique_eigenvalue_pairs()),
                   key=lambda p: abs(p - actual))
        assert abs(float(pred["predicted_delta"]) - best) < 1e-9

    def test_gcd_slope_matches_delta_walk_denominator(self, kami_handler):
        """``gcd_slope`` equals (to 5 %) the growth of log q of the convergents δ uses (the ``{n: 0}`` walk)."""
        slope = kami_handler.gcd_slope(self.DEPTH)
        depths = list(range(self.DEPTH - 50, self.DEPTH))
        ys = [float(sp.log(l.as_rational().q).evalf(30)) for l in kami_handler._limits(depths)]
        direct = float(np.polyfit(np.array(depths, dtype=float), np.array(ys, dtype=float), 1)[0])
        assert abs(float(slope) - direct) < 0.05 * abs(direct)

    def test_eigenvalue_pairs(self, kami_handler):
        """The chosen pair is |λ₁| > |λ₂| > 0 with λ₁ the dominant eigenvalue; the candidate pairs are the C(k, 2)
        ordered pairs of the k distinct non-zero moduli."""
        pred = kami_handler.delta_prediction(self.DEPTH)
        n1, n2 = float(pred["norm_1"]), float(pred["norm_2"])
        assert n1 > n2 > 0.0
        norms = [float(TrajectoryAttributesHandler._eigenvalue_norm(e)) for e in kami_handler.sorted_eigenvalues()]
        assert abs(n1 - max(norms)) < 1e-6 * max(norms)
        pairs = kami_handler._unique_eigenvalue_pairs()
        assert pairs and all(float(m1) > float(m2) > 0.0 for _a, _b, m1, m2 in pairs)
        mags = {round(float(m), 9) for _a, _b, m, _n in pairs} | {round(float(n), 9) for _a, _b, _m, n in pairs}
        assert len(pairs) == len(mags) * (len(mags) - 1) // 2

    def test_digits_per_step_matches_observed_convergence(self, kami_handler):
        """approximated_digits_per_step = log10(|λ₁|/|λ₂|) of the chosen pair and equals (to 1 %) the per-step error
        decay measured on the walk."""
        pred = kami_handler.delta_prediction(self.DEPTH)
        eig_dps = float(kami_handler.approximated_digits_per_step(self.DEPTH))
        assert abs(eig_dps - float(sp.log(pred["norm_1"] / pred["norm_2"], 10))) < 1e-6
        depths = [200, 220, 240, 260, 280, 300]
        rats = [sp.Rational(int(l.as_rational().p), int(l.as_rational().q)) for l in kami_handler._limits(depths)]
        ys = [float(sp.log(abs(r - rats[-1]), 10)) for r in rats[:-1]]
        observed_decay = -float(np.polyfit(np.array(depths[:-1], dtype=float), np.array(ys), 1)[0])
        assert abs(eig_dps - observed_decay) / observed_decay < 0.01
