"""R36: the deep-walk self-check of identified forms (post-process, on by default).

A genuine form holds its digit line at twice its δ depth; a wrong form does not and is reported, never deleted.
Case: 3F2(½), log 2, trajectory A (identification_cases), walk type 1 — the stored row of the identification tests.
"""
import json
from types import SimpleNamespace

import pytest
import sympy as sp
from ramanujantools import Position
from ramanujantools.cmf import pFq as rt_pFq

from dreamer.configs import config
from dreamer.post_process.verify_forms import failure_message, rows_to_verify, verify_row
from dreamer.utils.storage.trajectory_attributes import TrajectoryAttributesHandler, build_trajectory_dtos

from identification_cases import DIR_A, START_A


def _handler():
    cmf = rt_pFq(3, 2, sp.Rational(1, 2))
    syms = list(cmf.matrices.keys())

    def pos(t):
        return Position(dict(zip(syms, map(sp.Rational, t))))

    return TrajectoryAttributesHandler.from_cmf(cmf, pos(DIR_A), pos(START_A), constant=sp.log(2), walk_type=1)


@pytest.fixture(scope="module")
def row():
    h = _handler()
    (dto,) = build_trajectory_dtos(h, cmf_id="c", shard_id="s", cmf_name="3F2", shard_encoding_str="e",
                                   start=h._start_point, direction=h._trajectory, constants=[sp.log(2)])
    assert dto.identified
    return {"trajectory_id": dto.trajectory_id, "constant": dto.constant, "identified": True, "delta": dto.delta,
            "p_vector": dto.p_vector, "q_vector": dto.q_vector, "delta_depth": dto.delta_depth,
            "identify_digits": dto.identify_digits, "projection_column": dto.projection_column}


def test_defaults_are_on_twice_the_depth_and_ten_digits():
    """User 2026-12-22: on by default; 2026-11-26: walk to double the depth, margin 10 digits."""
    assert config.post_process.VERIFY_FORMS is True
    assert config.post_process.VERIFY_DEPTH_FACTOR == 2.0 and config.post_process.VERIFY_MARGIN_DIGITS == 10.0


def test_genuine_form_holds_its_line_at_twice_the_depth(row):
    patch = verify_row(_handler(), row, sp.log(2), factor=2.0, margin=10.0)
    assert patch["verified"] is True and patch["verify_depth"] == 2 * row["delta_depth"]
    assert patch["verify_digits"] >= patch["verify_expected_digits"]
    assert patch["verify_delta"] == pytest.approx(row["delta"], abs=0.05)
    assert failure_message(row, patch) is None


def test_wrong_form_fails_and_is_reported(row):
    """A form that agrees only to the identification depth (here: the genuine form plus a tiny change) misses its
    line at the deeper depth: verified = False, with a warning text; the row is not touched otherwise."""
    p = list(int(x) for x in row["p_vector"])
    p[0] += 1
    bad = dict(row, p_vector=p)
    patch = verify_row(_handler(), bad, sp.log(2), factor=2.0, margin=10.0)
    assert patch["verified"] is False
    assert "Form verification failed" in failure_message(bad, patch)


def test_one_check_per_form_and_constant_on_the_best_delta_row():
    """Each distinct (constant, form) is checked once, on its best-δ trajectory; a form already checked is skipped;
    unidentified rows are ignored.  The sign of a form does not make it distinct."""
    base = {"identified": True, "delta_depth": 1250, "identify_digits": 900.0}
    merged = {
        "t1": {"log2": dict(base, trajectory_id="t1", constant="log2", delta=-0.3, p_vector=[1, 2], q_vector=[3, 4])},
        "t2": {"log2": dict(base, trajectory_id="t2", constant="log2", delta=-0.1, p_vector=[-1, -2],
                            q_vector=[-3, -4])},
        "t3": {"log2": dict(base, trajectory_id="t3", constant="log2", delta=-0.2, p_vector=[5, 6], q_vector=[7, 8],
                            verified=True)},
        "t4": {"log2": dict(base, trajectory_id="t4", constant="log2", delta=0.5, p_vector=[5, 6], q_vector=[7, 8])},
        "t5": {"log2": dict(base, trajectory_id="t5", constant="log2", delta=0.9, identified=False,
                            p_vector=None, q_vector=None)},
    }
    assert [r["trajectory_id"] for r in rows_to_verify(merged)] == ["t2"]


def test_stage_patches_the_shard_file_and_reports_a_failure(tmp_path, monkeypatch):
    """End to end: the post-process stage reads the shard's rows, checks each form once and appends the verdict as a
    patch; a wrong form gets verified = False and a form_verification_failed warning event."""
    from dreamer.post_process import tier3_post_process_mod as mod
    from dreamer.utils.multi_processing import load_seen_trajectories
    h = _handler()
    (good,) = build_trajectory_dtos(h, cmf_id="c", shard_id="s", cmf_name="3F2", shard_encoding_str="e",
                                    start=h._start_point, direction=h._trajectory, constants=[sp.log(2)])
    bad = good.__class__.from_dict(dict(json.loads(good.to_json_line()), trajectory_id="bad",
                                        p_vector=[int(good.p_vector[0]) + 1] + [int(x) for x in good.p_vector[1:]]))
    path = tmp_path / "s.jsonl"
    path.write_text(good.to_json_line() + "\n" + bad.to_json_line() + "\n")
    events = []
    monkeypatch.setattr(mod.Logger, "event", classmethod(lambda cls, kind, msg, level=None, **f: events.append(kind)))
    stage = mod.Tier3PostProcessModV1.__new__(mod.Tier3PostProcessModV1)
    stage._cmf_lookup = {"c": rt_pFq(3, 2, sp.Rational(1, 2))}
    shard = SimpleNamespace(cmf=stage._cmf_lookup["c"], use_inv_t=True)   # walk type 1, as the rows (fresh)
    monkeypatch.setattr(stage, "_shard_files", lambda: [(str(path), shard)])
    monkeypatch.setattr(stage, "_constant_sympy", lambda record: sp.log(2))
    stage._verify_forms_stage()
    rows = load_seen_trajectories(str(path))
    by_id = {tid: next(iter(by_c.values())) for tid, by_c in rows.items()}
    assert by_id[good.trajectory_id]["verified"] is True
    assert by_id["bad"]["verified"] is False
    assert events == ["form_verification_failed"]
    stage._verify_forms_stage()                       # a second run checks nothing again
    assert events == ["form_verification_failed"]


def test_line_runs_to_the_depth_actually_walked(row):
    """The check walks ⌈k·d⌉; the expected digits must use that depth's ratio ⌈k·d⌉/d, not the nominal k (else a
    fractional k·d gives a false shortfall of part of a step's digits, as in the held-out rule before PR #45)."""
    import math
    k = 1.5001                                        # 1.5001·1250 = 1875.125 → walked 1876
    patch = verify_row(_handler(), row, sp.log(2), factor=k, margin=10.0)
    d, deep = row["delta_depth"], patch["verify_depth"]
    assert deep == math.ceil(k * d) and deep / d != k
    ratio = deep / d
    height = max(abs(int(x)) for x in list(row["p_vector"]) + list(row["q_vector"]))
    tol = 10.0 + (ratio - 1) * math.log10(height)
    assert patch["verify_expected_digits"] == pytest.approx(ratio * patch["verify_digits_at_delta_depth"] - tol,
                                                            abs=1e-9)
    assert patch["verified"] is True


def test_joint_forms_are_reported_as_not_checked(tmp_path, monkeypatch):
    """Joint rows (one p per constant, no p_vector/q_vector) are not verified yet (R78); the stage must say how many
    distinct joint forms it left unchecked instead of printing nothing (R77)."""
    from dreamer.post_process import tier3_post_process_mod as mod
    joint_row = {"trajectory_id": "j1", "constant": "joint[zeta-2,zeta-3]", "identified": True, "p_vector": None,
                 "q_vector": None, "joint_forms": {"q": [0, 0, -18, 0], "p": [[0, -3, -34, 0], [-3, 8, -4, 0]]},
                 "delta": 0.03, "delta_depth": 500, "identify_digits": 40, "cmf_id": "c", "shard_id": "s",
                 "direction": [1, 0, 0, 0, 0]}
    same_form = dict(joint_row, trajectory_id="j2", delta=0.02)
    path = tmp_path / "s.jsonl"
    path.write_text(json.dumps(joint_row) + "\n" + json.dumps(same_form) + "\n")
    messages = []

    class _Logger:
        Levels = mod.Logger.Levels
        buffer_print = staticmethod(mod.Logger.buffer_print)

        def __init__(self, msg, level=None):
            messages.append(str(msg))

        def log(self):
            return None

        @classmethod
        def event(cls, *a, **k):
            return None

    monkeypatch.setattr(mod, "Logger", _Logger)
    stage = mod.Tier3PostProcessModV1.__new__(mod.Tier3PostProcessModV1)
    stage._cmf_lookup = {"c": rt_pFq(3, 2, sp.Rational(1, 2))}
    # The rows carry no fingerprint: 'keep' counts them as fresh (this test is about the joint-form report).
    monkeypatch.setattr(config.system, "REUSE_POLICY", "keep")
    monkeypatch.setattr(stage, "_shard_files", lambda: [(str(path), SimpleNamespace(cmf=stage._cmf_lookup["c"]))])
    stage._verify_forms_stage()
    assert any("1 joint form" in m and "not checked" in m for m in messages)
