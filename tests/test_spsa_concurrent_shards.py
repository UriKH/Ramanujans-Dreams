"""
HybridSPSAMod runs independent shards concurrently (R88), as SimulatedAnnealingMod does: every shard's rows are the
same as in a one-after-another run.  Real walks on 2F1(-1) log 2 shards with the batched mode.
"""
from dreamer.configs import config
from dreamer.configs.system import sys_config

from test_sa_concurrent_shards import _log2_shards  # noqa: E402  (pytest puts tests/ on sys.path)


def test_spsa_module_rows_identical_sequential_and_concurrent(tmp_path, monkeypatch):
    """HybridSPSAMod (batched) writes byte-identical per-shard JSONL files sequentially and with 2 shard processes."""
    from dreamer.search.searchers.spsa_adam_mod import HybridSPSAMod

    monkeypatch.setattr(config.identification, "DEPTH_LADDER", (200,))
    monkeypatch.setattr(config.identification, "REQUIRED_DIGITS", 30)
    monkeypatch.setattr(config.search, "TIER2_ATTRIBUTES", ())
    monkeypatch.setattr(config.search, "SPSA_MODE", "batched")
    monkeypatch.setattr(config.search, "SPSA_WALK_BUDGET", 14)
    monkeypatch.setattr(config.search, "SPSA_RESTART_RESERVOIR", 10)
    monkeypatch.setattr(config.search, "ENABLE_MICRO_HILL_CLIMB", False)
    monkeypatch.setattr(config.analysis, "STORE_TRAJECTORIES_SEPARATELY", False)
    monkeypatch.setattr(sys_config, "TOTAL_CORES", 4)
    texts = {}
    for mode, k in (("sequential", 1), ("concurrent", 2)):
        out = tmp_path / mode
        monkeypatch.setattr(sys_config, "EXPORT_SEARCH_RESULTS", str(out))
        monkeypatch.setattr(config.search, "SPSA_CONCURRENT_SHARDS", k)
        l2, shards = _log2_shards(monkeypatch)
        shards = shards[:2]
        HybridSPSAMod({l2: shards}, use_LIReC=True).execute()
        texts[mode] = {p.name: p.read_text() for p in sorted(out.glob("*.jsonl"))}
    assert texts["sequential"], "no shard files written — test is vacuous"
    assert sum(t.count("\n") for t in texts["sequential"].values()) > 10
    assert texts["concurrent"] == texts["sequential"]


def test_spsa_restarted_shard_searches_as_uninterrupted(tmp_path, monkeypatch):
    """A shard re-run after its process died seeds only from the rows its file had before the first attempt
    (``seed_upto``), so the killed attempt's rows are cached walks only and the final file is that of an
    uninterrupted run (R113)."""
    from dreamer.search.searchers.spsa_adam_mod import run_spsa_shard

    monkeypatch.setattr(config.identification, "DEPTH_LADDER", (200,))
    monkeypatch.setattr(config.identification, "REQUIRED_DIGITS", 30)
    monkeypatch.setattr(config.search, "TIER2_ATTRIBUTES", ())
    monkeypatch.setattr(config.search, "SPSA_MODE", "batched")
    monkeypatch.setattr(config.search, "SPSA_WALK_BUDGET", 40)
    monkeypatch.setattr(config.search, "SPSA_RESTART_RESERVOIR", 10)
    monkeypatch.setattr(config.search, "ENABLE_MICRO_HILL_CLIMB", False)
    monkeypatch.setattr(config.analysis, "STORE_TRAJECTORIES_SEPARATELY", False)
    monkeypatch.setattr(sys_config, "TOTAL_CORES", 1)
    monkeypatch.setattr(sys_config, "EXPORT_SEARCH_RESULTS", str(tmp_path))
    l2, shards = _log2_shards(monkeypatch)
    shard = shards[0]

    shard_id = run_spsa_shard(shard, [l2], True, seed_upto=0)
    path = tmp_path / f"{shard_id}.jsonl"
    uninterrupted = path.read_text()
    lines = uninterrupted.splitlines(keepends=True)
    assert len(lines) > 10, "test is vacuous"

    for kept in (len(lines) // 2, len(lines)):          # killed half way, and right at the end
        path.write_text("".join(lines[:kept]))
        run_spsa_shard(shard, [l2], True, seed_upto=0)
        assert path.read_text() == uninterrupted


def test_spsa_module_passes_the_size_before_the_first_attempt(tmp_path, monkeypatch):
    """A concurrent run gives each shard process its file's size before any attempt, a torn last line cut first."""
    from dreamer.search.searchers import spsa_adam_mod
    from dreamer.utils.storage.trajectory_attributes import derive_cmf_and_shard_ids

    monkeypatch.setattr(sys_config, "EXPORT_SEARCH_RESULTS", str(tmp_path))
    monkeypatch.setattr(config.search, "SPSA_CONCURRENT_SHARDS", 2)
    monkeypatch.setattr(sys_config, "TOTAL_CORES", 4)
    l2, shards = _log2_shards(monkeypatch)
    shards = shards[:2]
    ids = [derive_cmf_and_shard_ids(s)[1] for s in shards]
    (tmp_path / f"{ids[0]}.jsonl").write_text('{"a": 1}\n{"torn')
    jobs = []
    monkeypatch.setattr(spsa_adam_mod, "run_shards",
                        lambda task, j, plan, **kw: jobs.extend(j) or {sid: "ok" for sid, _ in j})

    spsa_adam_mod.HybridSPSAMod({l2: shards}, use_LIReC=True).execute()

    assert {sid: args[3] for sid, args in jobs} == {ids[0]: len('{"a": 1}\n'), ids[1]: 0}
