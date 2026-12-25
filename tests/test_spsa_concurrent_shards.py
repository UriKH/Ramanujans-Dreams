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
