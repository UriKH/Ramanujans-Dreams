"""Tests for System priority export/import using the shard-ID JSON format.

Since Task 7, analysis priorities are stored as lightweight JSON files
containing only shard IDs (``{"cmf_name": ..., "shard_ids": [...]}``)
instead of full serialised Shard objects.  On import, shards are
reconstructed from the matching ``<cmf>__shards.jsonl`` + formatter JSON in
``EXPORT_CMFS``.

The old pickle paths have been removed.
"""

from __future__ import annotations

import json
from typing import Dict, List, cast

import sympy as sp
from ramanujantools import Position
from ramanujantools.cmf import pFq as rt_pFq

from dreamer import pi
from dreamer.extraction.extractor import extract_cmf_hyperplanes
from dreamer.extraction.shard import Shard
from dreamer.loading.funcs.pFq_fmt import pFq as pFq_fmt
from dreamer.system import system as system_mod
from dreamer.system.system import System
from dreamer.utils.constants.constant import Constant
from dreamer.utils.logger import Logger
from dreamer.utils.schemes.searchable import Searchable
from dreamer.utils.schemes.searcher_scheme import SearcherModScheme
from dreamer.utils.storage.atlas_writer import (
    build_shard_dto,
    update_found_constants,
    write_cmf_records,
    write_shard_records,
)
from dreamer.utils.storage.trajectory_attributes import derive_cmf_and_shard_ids


class _DummySearcher:
    def __init__(self, *args, **kwargs):
        pass

    def execute(self):
        return None


def _setup_export(export_root, formatter, const):
    """Write formatter JSON + full-CMF shards JSONL + cmfs.jsonl to export_root."""
    cmf_data = formatter.to_cmf()
    actual_cmf_name = cmf_data.cmf_name

    safe_key = "".join(c for c in const.name if c.isalnum() or c in ("-", "_"))
    fmt_dir = export_root / safe_key
    fmt_dir.mkdir(parents=True)
    (fmt_dir / f"{actual_cmf_name}.json").write_text(json.dumps(formatter.to_json_obj()))

    # Build a shard using the actual CMF hyperplanes so encoding length matches.
    hps = extract_cmf_hyperplanes(cmf_data)
    encoding = [1] * len(hps)
    symbols = list(cmf_data.cmf.matrices.keys())
    interior = Position({s: sp.Integer(1) for s in symbols})
    shard = Shard.from_cmf_data(cmf_data, [const], hps, encoding, interior)

    write_shard_records(str(export_root), actual_cmf_name, [shard])
    write_cmf_records(str(export_root), [cmf_data])
    update_found_constants(str(export_root), actual_cmf_name, [const.name])

    _, shard_id, _ = derive_cmf_and_shard_ids(shard)
    return shard, shard_id, actual_cmf_name


# ---------------------------------------------------------------------------
# Priority export tests
# ---------------------------------------------------------------------------

def test_system_exports_priorities_as_shard_id_json(monkeypatch, tmp_path):
    """Priorities export as one shard-ID JSON per CMF: ``<root>/<const>/<safe_cmf>.json`` with
    ``{"cmf_name", "const_name", "shard_ids"}`` holding exactly that CMF's shards."""
    priorities_root = tmp_path / "priorities"

    monkeypatch.setattr(system_mod.sys_config, "EXPORT_CMFS", "")
    monkeypatch.setattr(system_mod.sys_config, "EXPORT_ANALYSIS_PRIORITIES", str(priorities_root))

    formatter_a = pFq_fmt(const=pi, p=1, q=1, z=sp.Integer(1))
    cmf_data_a = formatter_a.to_cmf()
    hps_a = extract_cmf_hyperplanes(cmf_data_a)
    enc_a = [1] * len(hps_a)
    syms_a = list(cmf_data_a.cmf.matrices.keys())
    pt_a = Position({s: sp.Integer(1) for s in syms_a})
    shard_a1 = Shard.from_cmf_data(cmf_data_a, [pi], hps_a, enc_a, pt_a)
    shard_a2 = Shard.from_cmf_data(cmf_data_a, [pi], hps_a, enc_a, pt_a)

    formatter_b = pFq_fmt(const=pi, p=2, q=1, z=sp.Integer(-1))
    cmf_data_b = formatter_b.to_cmf()
    hps_b = extract_cmf_hyperplanes(cmf_data_b)
    enc_b = [1] * len(hps_b)
    syms_b = list(cmf_data_b.cmf.matrices.keys())
    pt_b = Position({s: sp.Integer(1) for s in syms_b})
    shard_b1 = Shard.from_cmf_data(cmf_data_b, [pi], hps_b, enc_b, pt_b)

    _, sid_a1, _ = derive_cmf_and_shard_ids(shard_a1)
    _, sid_a2, _ = derive_cmf_and_shard_ids(shard_a2)
    _, sid_b1, _ = derive_cmf_and_shard_ids(shard_b1)

    system = System(
        function_sources=[],
        extractor=None,
        analyzers=[],
        searcher=cast(type[SearcherModScheme], _DummySearcher),
    )
    monkeypatch.setattr(
        system, "_System__analysis_stage",
        lambda *_: {pi: [shard_a1, shard_a2, shard_b1]},
    )
    monkeypatch.setattr(system, "_System__search_stage", lambda *_: None)

    system.run(constants=[pi])

    const_dir = priorities_root / pi.name
    cmf_a_safe = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in cmf_data_a.cmf_name).strip("_")
    cmf_b_safe = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in cmf_data_b.cmf_name).strip("_")
    assert (const_dir / f"{cmf_a_safe}.json").is_file()
    assert (const_dir / f"{cmf_b_safe}.json").is_file()

    rec_a = json.loads((const_dir / f"{cmf_a_safe}.json").read_text())
    rec_b = json.loads((const_dir / f"{cmf_b_safe}.json").read_text())

    assert rec_a["cmf_name"] == cmf_data_a.cmf_name
    assert rec_a["const_name"] == pi.name
    assert set(rec_a["shard_ids"]) == {sid_a1, sid_a2}
    assert rec_b["cmf_name"] == cmf_data_b.cmf_name
    assert rec_b["shard_ids"] == [sid_b1]


# ---------------------------------------------------------------------------
# Priority import tests
# ---------------------------------------------------------------------------

def test_system_imports_priorities_from_shard_id_json(monkeypatch, tmp_path):
    """Without analyzers, priorities load from shard-ID JSON and are rebuilt into the right Shard."""
    export_root = tmp_path / "export"
    priorities_root = tmp_path / "priorities"

    monkeypatch.setattr(system_mod.sys_config, "EXPORT_CMFS", str(export_root))
    monkeypatch.setattr(system_mod.sys_config, "EXPORT_ANALYSIS_PRIORITIES", str(priorities_root))

    formatter = pFq_fmt(const=pi, p=1, q=1, z=sp.Integer(1))
    shard, shard_id, actual_cmf_name = _setup_export(export_root, formatter, pi)

    prio_const_dir = priorities_root / pi.name
    prio_const_dir.mkdir(parents=True)
    safe_cmf = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in actual_cmf_name).strip("_")
    (prio_const_dir / f"{safe_cmf}.json").write_text(json.dumps({
        "cmf_name": actual_cmf_name,
        "const_name": pi.name,
        "shard_ids": [shard_id],
    }))

    captured: Dict = {}

    system = System(
        function_sources=[],
        extractor=None,
        analyzers=None,
        searcher=cast(type[SearcherModScheme], _DummySearcher),
    )

    def _capture_search_stage(priorities):
        captured.update(priorities)

    monkeypatch.setattr(system, "_System__search_stage", _capture_search_stage)
    system.run(constants=[pi])

    assert pi in captured, "Priorities must be loaded for pi"
    assert len(captured[pi]) == 1
    reconstructed = captured[pi][0]
    assert isinstance(reconstructed, Shard)
    assert reconstructed.cmf_name == actual_cmf_name


def test_system_loads_shards_from_jsonl_without_extractor(monkeypatch, tmp_path):
    """Shards are rebuilt from EXPORT_CMFS (formatter JSON + shards JSONL) without running the extractor."""
    export_root = tmp_path / "export"

    monkeypatch.setattr(system_mod.sys_config, "EXPORT_CMFS", str(export_root))
    monkeypatch.setattr(system_mod.sys_config, "EXPORT_ANALYSIS_PRIORITIES", "")

    formatter = pFq_fmt(const=pi, p=1, q=1, z=sp.Integer(1))
    shard, shard_id, actual_cmf_name = _setup_export(export_root, formatter, pi)

    captured: Dict = {}

    def _capture_analysis(cmf_data_arg, *_args, **_kwargs):
        captured["shard_dict"] = cmf_data_arg
        return {}

    system = System(
        function_sources=[],
        extractor=None,
        analyzers=["placeholder"],
        searcher=cast(type[SearcherModScheme], _DummySearcher),
    )
    monkeypatch.setattr(system, "_System__analysis_stage", _capture_analysis)

    system.run(constants=[pi])

    assert "shard_dict" in captured
    assert pi in captured["shard_dict"], "Shard must be loaded for pi"
    assert len(captured["shard_dict"][pi]) == 1
    assert isinstance(captured["shard_dict"][pi][0], Shard)
    assert captured["shard_dict"][pi][0].cmf_name == actual_cmf_name


def test_compact_analysis_results_single_analyzer_keeps_its_order():
    """One analyzer: the consensus is exactly its own ranking."""
    compact = System._System__compact_analysis_results
    assert compact([{"pi": ["c", "a", "d", "b"]}]) == {"pi": ["c", "a", "d", "b"]}


def test_compact_analysis_results_agreeing_analyzers_keep_their_order():
    """Two analyzers with the same ranking: the consensus is that ranking."""
    compact = System._System__compact_analysis_results
    assert compact([{"pi": ["b", "c", "a"]}, {"pi": ["b", "c", "a"]}]) == {"pi": ["b", "c", "a"]}


def test_compact_analysis_results_majority_wins_each_pair():
    """Three analyzers with an acyclic majority (a>b 3:0, a>c 2:1, c>b 2:1) give a, c, b — the order the old
    topological sort gave when it had no cycle."""
    compact = System._System__compact_analysis_results
    rankings = [{"pi": ["a", "b", "c"]}, {"pi": ["a", "c", "b"]}, {"pi": ["c", "a", "b"]}]
    assert compact(rankings) == {"pi": ["a", "c", "b"]}


def test_compact_analysis_results_preference_cycle_gives_defined_deterministic_order():
    """Three analyzers with cyclic rankings (Condorcet: a>b>c, b>c>a, c>a>b) tie on pair wins and on Borda sums;
    the merge does not raise and falls back to the stable id (here the string), independent of the input order."""
    compact = System._System__compact_analysis_results
    rankings = [{"pi": ["a", "b", "c"]}, {"pi": ["b", "c", "a"]}, {"pi": ["c", "a", "b"]}]
    assert compact(rankings) == {"pi": ["a", "b", "c"]}
    assert compact(list(reversed(rankings))) == {"pi": ["a", "b", "c"]}


def test_compact_analysis_results_cycle_broken_by_borda_then_pair_wins():
    """A 4-shard profile whose majority graph has a cycle among b, c, d below a: a wins all pairs, the cycle
    members tie on pair wins and are ordered by Borda position sum (lower first)."""
    compact = System._System__compact_analysis_results
    rankings = [
        {"pi": ["a", "b", "c", "d"]},
        {"pi": ["a", "c", "d", "b"]},
        {"pi": ["d", "a", "b", "c"]},
    ]
    # pairs: a>b 3:0, a>c 3:0, a>d 2:1, b>c 2:1, c>d 2:1, d>b 2:1 -> wins a=3, b=c=d=1
    # Borda sums: b=1+3+2=6, c=2+1+3=6, d=3+2+0=5 -> d, then b, c by id
    assert compact(rankings) == {"pi": ["a", "d", "b", "c"]}



def test_compact_analysis_results_two_way_tie_uses_stable_id_not_hash():
    """Two analyzers disagreeing on a pair (formerly broken by ``hash()``, which varies with PYTHONHASHSEED) give
    the stable-id order whichever ranking comes first."""
    compact = System._System__compact_analysis_results
    assert compact([{"pi": ["b", "a"]}, {"pi": ["a", "b"]}]) == {"pi": ["a", "b"]}
    assert compact([{"pi": ["a", "b"]}, {"pi": ["b", "a"]}]) == {"pi": ["a", "b"]}


def test_priorities_export_warns_on_shard_without_id(monkeypatch, tmp_path):
    """A shard whose ID cannot be derived is left out of the priorities JSON with a warning naming it."""
    priorities_root = tmp_path / "priorities"
    monkeypatch.setattr(system_mod.sys_config, "EXPORT_CMFS", "")
    monkeypatch.setattr(system_mod.sys_config, "EXPORT_ANALYSIS_PRIORITIES", str(priorities_root))

    formatter = pFq_fmt(const=pi, p=1, q=1, z=sp.Integer(1))
    cmf_data = formatter.to_cmf()
    hps = extract_cmf_hyperplanes(cmf_data)
    pt = Position({s: sp.Integer(1) for s in cmf_data.cmf.matrices.keys()})
    good = Shard.from_cmf_data(cmf_data, [pi], hps, [1] * len(hps), pt)
    bad = Shard.from_cmf_data(cmf_data, [pi], hps, [1] * len(hps), pt)
    _, sid_good, _ = derive_cmf_and_shard_ids(good)

    def _derive(shard):
        if shard is bad:
            raise ValueError("no id")
        return derive_cmf_and_shard_ids(shard)

    monkeypatch.setattr(system_mod, "derive_cmf_and_shard_ids", _derive)
    printed: List[str] = []
    monkeypatch.setattr(Logger, "print_func", lambda msg, *a, **k: printed.append(str(msg)))

    system = System(function_sources=[], extractor=None, analyzers=[],
                    searcher=cast(type[SearcherModScheme], _DummySearcher))
    monkeypatch.setattr(system, "_System__analysis_stage", lambda *_: {pi: [good, bad]})
    monkeypatch.setattr(system, "_System__search_stage", lambda *_: None)
    system.run(constants=[pi])

    (rec_file,) = list((priorities_root / pi.name).glob("*.json"))
    assert json.loads(rec_file.read_text())["shard_ids"] == [sid_good]
    warnings = [m for m in printed if "[WARNING]" in m and "no id" in m]
    assert len(warnings) == 1 and cmf_data.cmf_name in warnings[0]


# ---------------------------------------------------------------------------
# Shard reload cost (R104: kite runs spent ~40 min rebuilding shards)
# ---------------------------------------------------------------------------

def _setup_export_many(export_root, formatter, const, encodings):
    """Write formatter JSON + one shard per encoding (all found for *const*) + cmfs.jsonl to export_root.
    :return: (shard ids in encoding order, CMF name, the CMF's hyperplane count)."""
    cmf_data = formatter.to_cmf()
    safe_key = "".join(c for c in const.name if c.isalnum() or c in ("-", "_"))
    fmt_dir = export_root / safe_key
    fmt_dir.mkdir(parents=True)
    (fmt_dir / f"{cmf_data.cmf_name}.json").write_text(json.dumps(formatter.to_json_obj()))
    hps = extract_cmf_hyperplanes(cmf_data)
    interior = Position({s: sp.Integer(1) for s in cmf_data.cmf.matrices.keys()})
    shards = [Shard.from_cmf_data(cmf_data, [const], hps, enc(len(hps)), interior) for enc in encodings]
    write_shard_records(str(export_root), cmf_data.cmf_name, shards)
    write_cmf_records(str(export_root), [cmf_data])
    update_found_constants(str(export_root), cmf_data.cmf_name, [const.name])
    return [derive_cmf_and_shard_ids(s)[1] for s in shards], cmf_data.cmf_name, len(hps)


_THREE_ENCODINGS = (lambda n: [1] * n, lambda n: [-1] * n, lambda n: [(-1) ** i for i in range(n)])


def _count_hyperplane_extractions(monkeypatch):
    """Wrap ``extract_cmf_hyperplanes`` (looked up on its module at call time, as reload and patches do) to count
    its calls. :return: The list the wrapper appends one entry per call to."""
    import dreamer.extraction.extractor as extractor_mod
    calls: List[str] = []
    original = extractor_mod.extract_cmf_hyperplanes

    def _counted(cmf_data):
        calls.append(cmf_data.cmf_name)
        return original(cmf_data)

    monkeypatch.setattr(extractor_mod, "extract_cmf_hyperplanes", _counted)
    return calls


def test_load_shards_from_export_extracts_hyperplanes_once_per_cmf(monkeypatch, tmp_path):
    """Reloading many shards of one CMF derives the CMF's hyperplanes once, not once per shard: they depend only on
    the CMF (R104: 81 kite shards x one symbolic extraction each = ~40 min on Zeus). The shards are unchanged."""
    from dreamer.utils.storage.atlas_writer import load_shards_from_export
    export_root = tmp_path / "export"
    formatter = pFq_fmt(const=pi, p=1, q=1, z=sp.Integer(1))
    sids, _cmf_name, n_hps = _setup_export_many(export_root, formatter, pi, _THREE_ENCODINGS)
    assert n_hps >= 2, "the CMF needs several hyperplanes for distinct encodings"
    calls = _count_hyperplane_extractions(monkeypatch)

    loaded = load_shards_from_export(str(export_root), [pi])

    assert sorted(derive_cmf_and_shard_ids(s)[1] for s in loaded[pi]) == sorted(sids)
    assert len(calls) == 1


def test_import_priorities_extracts_hyperplanes_once_per_cmf(monkeypatch, tmp_path):
    """Importing several prioritised shards of one CMF derives the CMF's hyperplanes once, and rebuilds exactly the
    listed shards, in the export's order."""
    export_root = tmp_path / "export"
    priorities_root = tmp_path / "priorities"
    monkeypatch.setattr(system_mod.sys_config, "EXPORT_CMFS", str(export_root))
    monkeypatch.setattr(system_mod.sys_config, "EXPORT_ANALYSIS_PRIORITIES", str(priorities_root))
    formatter = pFq_fmt(const=pi, p=1, q=1, z=sp.Integer(1))
    sids, cmf_name, _n = _setup_export_many(export_root, formatter, pi, _THREE_ENCODINGS)
    (priorities_root / pi.name).mkdir(parents=True)
    safe_cmf = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in cmf_name).strip("_")
    (priorities_root / pi.name / f"{safe_cmf}.json").write_text(json.dumps(
        {"cmf_name": cmf_name, "const_name": pi.name, "shard_ids": sids[1:]}))
    system = System(function_sources=[], extractor=None, analyzers=None,
                    searcher=cast(type[SearcherModScheme], _DummySearcher))
    calls = _count_hyperplane_extractions(monkeypatch)

    priorities = system._System__import_priorities([pi], {})

    assert [derive_cmf_and_shard_ids(s)[1] for s in priorities[pi]] == sids[1:]
    assert len(calls) == 1


def test_reloaded_shard_equals_extracted_shard(tmp_path):
    """A shard rebuilt from the export has the same hyperplane matrices, encoding, start point and id as the shard
    that was written (regression guard for sharing the CMF's hyperplanes across its shards)."""
    from dreamer.utils.storage.atlas_writer import load_shards_from_export
    export_root = tmp_path / "export"
    formatter = pFq_fmt(const=pi, p=2, q=1, z=sp.Integer(-1))
    cmf_data = formatter.to_cmf()
    sids, _cmf_name, _n = _setup_export_many(export_root, formatter, pi, _THREE_ENCODINGS)
    hps = extract_cmf_hyperplanes(cmf_data)
    interior = Position({s: sp.Integer(1) for s in cmf_data.cmf.matrices.keys()})
    expected = {sid: Shard.from_cmf_data(cmf_data, [pi], hps, enc(len(hps)), interior)
                for sid, enc in zip(sids, _THREE_ENCODINGS)}

    loaded = load_shards_from_export(str(export_root), [pi])[pi]

    assert len(loaded) == len(expected)
    for shard in loaded:
        ref = expected[derive_cmf_and_shard_ids(shard)[1]]
        assert shard.encoding == ref.encoding
        assert shard.A.tolist() == ref.A.tolist() and shard.b.tolist() == ref.b.tolist()
        assert shard.symbols == ref.symbols
        assert dict(shard.get_interior_point()) == dict(ref.get_interior_point())
