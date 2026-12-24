"""Tests for the Tier-3 post-process two-phase top-N ranking pipeline."""
import json
import os
from types import SimpleNamespace

from dreamer.configs import config
from dreamer.post_process.tier3_post_process_mod import Tier3PostProcessModV1
from dreamer.utils.storage.predicate_specs import parse_predicate_spec
from dreamer.utils.storage.trajectory_attributes import derive_cmf_and_shard_ids


#: Stand-in CMF: only its dimension enters a row's Tier-1 fingerprint (walk depth from the direction's length).
_CMF = SimpleNamespace(dim=lambda: 3)


def _shard(cmf_name, encoding):
    return SimpleNamespace(cmf_name=cmf_name, encoding=encoding, cmf=_CMF)


def _fresh_fp(cmf, direction):
    """Current Tier-1 fingerprint of *direction* (rows must be fresh to be graphed / ranked; R92 item 9)."""
    from dreamer.utils.storage.trajectory_attributes import tier1_config_fingerprint, walk_depth_for
    from dreamer.utils.walk_type import searchable_walk_type
    return str(tier1_config_fingerprint(walk_depth_for(cmf, dict(enumerate(direction))),
                                        walk_type=searchable_walk_type(None)))


class _Const:
    """Hashable stand-in for a Constant (SimpleNamespace defines __eq__ → unhashable)."""

    def __init__(self, name):
        self.name = name
        self.value_sympy = None


def _const(name):
    return _Const(name)


def _write_jsonl(path, records):
    with open(path, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")


def _rec(tid, cmf_id, shard_id, delta, direction=(1, 0, 0), const="pi", **extended):
    # One flat per-(trajectory, constant) row; metrics are top-level columns.
    return {
        "trajectory_id": tid,
        "cmf_id": cmf_id,
        "shard_id": shard_id,
        "constant": const,
        "start_point": [0, 0, 0],
        "direction": list(direction),
        "delta": delta,
        "config_fingerprint": _fresh_fp(_CMF, direction),
        **extended,
    }


def _nest(*recs):
    """Nest flat records into ``{trajectory_id: {constant: record}}``."""
    out = {}
    for r in recs:
        out.setdefault(r["trajectory_id"], {})[r.get("constant")] = r
    return out


# ---------------------------------------------------------------------------
# Pure ranking helper
# ---------------------------------------------------------------------------

def test_rank_into_top_n():
    """``top N highest/lowest`` selects the N best / worst rows; rows without the metric are excluded."""
    def rank(spec, records):
        target = set()
        Tier3PostProcessModV1._rank_into(target, _nest(*records), parse_predicate_spec(spec), "pi")
        return target

    rows = [_rec(k, "C", "S", d) for k, d in (("a", 0.1), ("b", 0.9), ("c", 0.5), ("d", 0.3))]
    assert rank("top 2 highest delta in shard", rows) == {"b", "c"}
    assert rank("top 1 lowest delta in shard", rows) == {"a"}
    assert rank("top 2 highest delta in shard",
                [_rec("a", "C", "S", 0.5), {"trajectory_id": "b", "constant": "pi"}]) == {"a"}


# ---------------------------------------------------------------------------
# Pre-skip + context construction
# ---------------------------------------------------------------------------

class TestSurvivesAndContext:
    def test_survives_only_when_in_top_n(self):
        """A trajectory survives the pre-skip only in the top-N set; a handler-only predicate always survives."""
        resolved = [("asymptotics", parse_predicate_spec("top 1 highest delta in shard"))]
        key = "top_1_highest_delta_in_shard"
        sets = {key: {"t1"}}
        assert Tier3PostProcessModV1._survives_top_n({"asymptotics"}, "t1", sets, resolved) is True
        assert Tier3PostProcessModV1._survives_top_n({"asymptotics"}, "t9", sets, resolved) is False
        resolved = [("relation", parse_predicate_spec("max_degree below 5"))]
        # Can't decide without the handler → must survive (worker decides).
        assert Tier3PostProcessModV1._survives_top_n({"relation"}, "t9", {}, resolved) is True

    def test_build_context_singleton_membership(self):
        """The worker context carries only this trajectory's membership (singleton or empty), not the full set."""
        resolved = [("asymptotics", parse_predicate_spec("top 1 highest delta in shard"))]
        key = "top_1_highest_delta_in_shard"
        sets = {key: {"t1", "t2"}}
        ctx_in = Tier3PostProcessModV1._build_context("t1", sets, resolved)
        ctx_out = Tier3PostProcessModV1._build_context("t9", sets, resolved)
        assert ctx_in["top_n_sets"][key] == {"t1"}   # singleton, not the full set
        assert ctx_out["top_n_sets"][key] == set()


# ---------------------------------------------------------------------------
# End-to-end Phase-1 ranking over real JSONL files
# ---------------------------------------------------------------------------

class TestComputeTopNSets:
    def test_shard_and_cmf_scope(self, tmp_path, monkeypatch):
        """Shard scope ranks within each shard; CMF scope pools all of the CMF's shards."""
        monkeypatch.setattr(config.system, "EXPORT_SEARCH_RESULTS", str(tmp_path))

        cmf = "myCMF"
        shard1 = _shard(cmf, (1, -1, 1))
        shard2 = _shard(cmf, (-1, 1, 1))
        _, sid1, _ = derive_cmf_and_shard_ids(shard1)
        _, sid2, _ = derive_cmf_and_shard_ids(shard2)

        # shard1: deltas 0.1, 0.9 ; shard2: deltas 0.5, 0.95
        _write_jsonl(os.path.join(str(tmp_path), sid1 + ".jsonl"), [
            _rec("a", cmf, sid1, 0.1), _rec("b", cmf, sid1, 0.9),
        ])
        _write_jsonl(os.path.join(str(tmp_path), sid2 + ".jsonl"), [
            _rec("c", cmf, sid2, 0.5), _rec("d", cmf, sid2, 0.95),
        ])

        const = _const("pi")
        mod = Tier3PostProcessModV1({const: [shard1, shard2]})

        shard_sel = parse_predicate_spec("top 1 highest delta in shard")
        cmf_sel = parse_predicate_spec("top 2 highest delta in cmf")
        sets = mod._compute_top_n_sets([shard_sel, cmf_sel])

        # Per shard: best of each shard → {b, d}.
        assert sets[shard_sel.key] == {"b", "d"}
        # Whole CMF top 2 → 0.95 (d), 0.9 (b).
        assert sets[cmf_sel.key] == {"b", "d"}
        # Whole CMF top 1 → the global max 0.95, which lives in shard2.
        top1 = parse_predicate_spec("top 1 highest delta in cmf")
        assert mod._compute_top_n_sets([top1])[top1.key] == {"d"}


# ---------------------------------------------------------------------------
# Robustness of the Tier-3 stage (R72)
# ---------------------------------------------------------------------------

def test_failing_tier3_task_does_not_abort_the_stage(tmp_path, monkeypatch):
    """A worker that returns a TaskError is logged and skipped: the stage keeps going and writes the other rows'
    patches (it used to read ``task.patch`` — a Tier3Task has no ``patch`` — and abort the whole module)."""
    from dreamer.post_process import tier3_post_process_mod as mod
    from dreamer.utils.stage_pool import TaskError

    def _task(tid):
        return mod.Tier3Task(str(tmp_path / "s.jsonl"), "c", {"trajectory_id": tid, "constant": "pi"}, None, (), {})

    tasks = [_task("bad-trajectory"), _task("good-trajectory")]
    stage = Tier3PostProcessModV1.__new__(Tier3PostProcessModV1)
    stage._cmf_lookup = {}
    monkeypatch.setattr(config.post_process, "TIER3_ATTRIBUTES", ("delta_sequence",))
    monkeypatch.setattr(mod, "total_core_budget", lambda: 1)          # serial, in-process pool
    monkeypatch.setattr(stage, "_shard_paths", lambda: [str(tmp_path / "s.jsonl")])
    monkeypatch.setattr(stage, "_plan_jsonl", lambda path, sets: tasks)
    monkeypatch.setattr(mod, "_tier3_task", lambda t: (
        TaskError(t.record["trajectory_id"], "boom") if t.record["trajectory_id"].startswith("bad")
        else {"trajectory_id": t.record["trajectory_id"], "constant": "pi", "x": 1}))
    stage._compute_attributes_stage()
    lines = [json.loads(s) for s in (tmp_path / "s.jsonl").read_text().splitlines()]
    assert [r["trajectory_id"] for r in lines] == ["good-trajectory"]


def test_each_row_uses_its_own_constant_when_a_shard_is_under_several(tmp_path):
    """A shard listed under two constants (one CMF searched for both) has rows of both constants in its JSONL; each
    row must be resolved to its own constant, not to the one the shard was listed under first."""
    shard = _shard("myCMF", (1, -1, 1))
    _, sid, _ = derive_cmf_and_shard_ids(shard)
    a, b = _const("A"), _const("B")
    a.value_sympy, b.value_sympy = "value-A", "value-B"
    stage = Tier3PostProcessModV1({a: [shard], b: [shard]})
    assert stage._constant_sympy({"shard_id": sid, "constant": "A"}) == "value-A"
    assert stage._constant_sympy({"shard_id": sid, "constant": "B"}) == "value-B"


def test_standalone_row_constant_is_resolved_by_its_registered_name():
    """Without priorities (post-process run on its own) a row's constant is looked up by name in the constant
    registry: names such as ``log-2`` or ``zeta-3`` are not sympy expressions, so parsing them gives a wrong value."""
    from dreamer.utils.constants.ready_made_consts import log, zeta
    import sympy as sp
    log(2), zeta(3)
    stage = Tier3PostProcessModV1({})
    assert stage._constant_sympy({"shard_id": "x", "constant": "log-2"}) == sp.log(2)
    assert stage._constant_sympy({"shard_id": "x", "constant": "zeta-3"}) == sp.zeta(3)
