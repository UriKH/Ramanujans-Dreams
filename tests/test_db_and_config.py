"""Tests for the SQLite database round-trip (DB v1).

Covers insert / select, a missing constant, duplicate inserts, and config defaults / metadata export.
"""
import pytest
from dataclasses import fields
from dreamer.loading.databases.db_v1.db import DB
from dreamer.loading.funcs.pFq_fmt import pFq


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture
def log2():
    from dreamer import log
    return log(2)


@pytest.fixture
def const_pi():
    from dreamer import pi
    return pi


@pytest.fixture
def tmp_db(tmp_path):
    """Create a temporary DB that is cleaned up after each test."""
    db_path = str(tmp_path / "test.db")
    db = DB(path=db_path)
    yield db
    del db


# ---------------------------------------------------------------------------
# 1. Insert and select
# ---------------------------------------------------------------------------
class TestDBInsertSelect:

    def test_insert_and_select(self, tmp_db, log2):
        """All formatters inserted for a constant are selected back as their CMFs (2F1 → 3 axes, 3F1 → 4)."""
        tmp_db.insert(log2, [pFq(log2, 2, 1, -1), pFq(log2, 3, 1, -1)])
        assert sorted(d.cmf.dim() for d in tmp_db.select(log2)) == [3, 4]   # 2F1 and 3F1

    def test_select_nonexistent_raises(self, tmp_db, const_pi):
        """Selecting a constant that is not in the DB raises ConstantDoesNotExist."""
        from dreamer.loading.errors import ConstantDoesNotExist

        with pytest.raises(ConstantDoesNotExist) as exc_info:
            tmp_db.select(const_pi)
        assert ConstantDoesNotExist.message_prefix in str(exc_info.value)


# ---------------------------------------------------------------------------
# 2. Duplicate handling
# ---------------------------------------------------------------------------
class TestDBDuplicates:

    def test_duplicate_insert_raises(self, tmp_db, log2):
        """Inserting the same formatter twice raises."""
        fmt = pFq(log2, 2, 1, -1)
        tmp_db.insert(log2, [fmt])

        with pytest.raises(Exception):
            tmp_db.insert(log2, [fmt])


# ---------------------------------------------------------------------------
# 2b. JSON command files (DB.from_json)
# ---------------------------------------------------------------------------
class TestDBFromJson:

    @staticmethod
    def _command_file(tmp_path, entry):
        import json
        path = tmp_path / "cmd.json"
        path.write_text(json.dumps({"command": "insert", "data": [entry]}))
        return str(path)

    def test_exported_formatter_round_trips(self, tmp_db, tmp_path, log2):
        """A formatter exported with ``to_json_obj`` (which writes ``consts``) is imported by ``DB.from_json``."""
        path = self._command_file(tmp_path, pFq(log2, 2, 1, -1).to_json_obj())
        tmp_db.from_json(path)
        assert [d.cmf.dim() for d in tmp_db.select(log2)] == [3]

    def test_old_single_const_key_still_reads(self, tmp_db, tmp_path, log2):
        """An old file with ``const`` (a single name) instead of ``consts`` is still imported."""
        entry = pFq(log2, 2, 1, -1).to_json_obj()
        entry["data"]["const"] = entry["data"].pop("consts")[0]
        tmp_db.from_json(self._command_file(tmp_path, entry))
        assert [d.cmf.dim() for d in tmp_db.select(log2)] == [3]

    def test_multi_constant_formatter_is_imported_under_every_constant(self, tmp_db, tmp_path, log2):
        """A formatter with several constants is stored under each of them, as when it is passed to System directly
        (the run's constants then pick the subset)."""
        from dreamer.utils.constants.ready_made_consts import pi
        tmp_db.from_json(self._command_file(tmp_path, pFq([log2, pi], 2, 1, -1).to_json_obj()))
        assert [d.cmf.dim() for d in tmp_db.select(log2)] == [3]
        assert [d.cmf.dim() for d in tmp_db.select(pi)] == [3]


# ---------------------------------------------------------------------------
# 3. Config consistency
# ---------------------------------------------------------------------------
class TestConfigConsistency:

    def test_default_callables_are_sane(self):
        """Default trajectory counts are positive for dims 1–4 and the default walk depth is in [1, 1500]."""
        from dreamer.configs.analysis import analysis_config
        from dreamer.configs.search import search_config
        for d in range(1, 5):
            assert analysis_config.NUM_TRAJECTORIES_FROM_DIM(d) > 0, d
            assert search_config.NUM_TRAJECTORIES_FROM_DIM(d) > 0, d
        for traj_len in [1, 10, 100, 1000]:
            depth = search_config.DEPTH_FROM_TRAJECTORY_LEN(traj_len, 3)
            assert 1 <= depth <= 1500, f"Depth {depth} out of range for len={traj_len}"

    def test_all_config_fields_have_non_empty_description_metadata(self):
        """Every config field documents itself (the description is exported with the run configuration)."""
        from dreamer.configs import config

        for section_name, section_cfg in config.iter_sections():
            for field_obj in fields(section_cfg):
                desc = field_obj.metadata.get("description", "")
                assert isinstance(desc, str) and desc.strip(), (
                    f"{section_name}.{field_obj.name} is missing a non-empty description metadata entry"
                )

    def test_export_configurations_with_metadata_preserves_values(self):
        """The metadata export carries the same values as the plain export, each with a description."""
        from dreamer.configs import config

        values_only = config.export_configurations()
        with_metadata = config.export_configurations_with_metadata()

        for section_name, section_payload in values_only.items():
            assert section_name in with_metadata
            for key, value in section_payload.items():
                assert key in with_metadata[section_name]
                assert with_metadata[section_name][key]["value"] == value
                assert with_metadata[section_name][key]["description"].strip()



# ---------------------------------------------------------------------------
# 4. Aggregating several DB modules
# ---------------------------------------------------------------------------
class TestDBAggregate:

    def test_aggregate_merges_same_constant_from_two_dbs(self, const_pi, log2):
        """Two DB modules returning the same constant are merged into one set per constant (R72 I2: the old code
        added a list to a set and exited the program)."""
        from dreamer.utils.schemes.db_scheme import DBModScheme

        class _FakeDB(DBModScheme):
            def __init__(self, data):
                super().__init__()
                self.data = data

            def execute(self, constants=None):
                return self.data

        dbs = [_FakeDB({const_pi: ["a", "b"]}), _FakeDB({const_pi: ["b", "c"], log2: ["d"]})]
        results = DBModScheme.aggregate(dbs, [const_pi, log2])
        assert results == {const_pi: {"a", "b", "c"}, log2: {"d"}}
