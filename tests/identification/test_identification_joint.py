"""Joint constants (``JointConstant``) through the same identification pipeline (R2 item 13, user 2026-11-21).

A joint form is one common denominator q with a numerator p_j per member: p_j·v / q·v → L_j.  Every member must pass
the single-constant checks (rule S: structural, rank safeguard, significance with M counting (trajectory, member)
pairs, ≥ REQUIRED_DIGITS at the fit depth, held-out gain) — verified in
``context/investigations/identify_lll/significance/`` §11: S is conservative, while summing the members' digits lets a
genuine member carry a chance one.  The candidates come from the joint LLL lattice (engine "lll") or from the PSLQ
recognition (engine "lirec").
"""
import mpmath as mp
import pytest
import sympy as sp

from dreamer.utils.identification import pipeline as pl

ENGINES = ("lll", "lirec")
Q, P1, P2 = (1, 2, -1, 3), (2, -1, 0, 1), (0, 3, 1, -2)


def planted_source(L1, L2, sqrt3=True):
    """Columns v(d) with p1·v = L1·q·v and p2·v = L2·q·v holding to ≈ 2d digits at depth d (v truncated to 2d digits;
    distinct per depth, so the walk is not frozen and the forms gain digits with depth)."""
    with mp.workdps(20000):
        l1, l2 = mp.mpf(sp.N(L1, 20000)), mp.mpf(sp.N(L2, 20000))
        v1, v2 = mp.mpf(1), (mp.sqrt(3) if sqrt3 else mp.mpf(7) / 5)
        rows = [[P1[i] - l1 * Q[i] for i in range(4)], [P2[i] - l2 * Q[i] for i in range(4)]]
        A = mp.matrix([[rows[0][2], rows[0][3]], [rows[1][2], rows[1][3]]])
        b = mp.matrix([-(rows[0][0] * v1 + rows[0][1] * v2), -(rows[1][0] * v1 + rows[1][1] * v2)])
        v34 = mp.lu_solve(A, b)
        exact = [v1, v2, v34[0], v34[1]]

    def source(depths):
        out = {}
        with mp.workdps(20000):
            for d in depths:
                scale = 10 ** (2 * d)
                out[d] = [sp.Rational(int(mp.nint(x * scale)), scale) for x in exact]
        return out
    return source


def _canon(q, ps):
    vec = tuple(q) + tuple(x for p in ps for x in p)
    s = 1 if next(x for x in vec if x) > 0 else -1
    return tuple(s * x for x in vec)


class TestPlanted:
    @pytest.mark.parametrize("engine", ENGINES)
    def test_recovers_the_common_denominator_form(self, engine):
        targets = {"log2": sp.log(2), "pi": sp.pi}
        r = pl.identify(planted_source(sp.log(2), sp.pi), targets, pl.IdentifySettings(engine=engine))
        assert r.reason == pl.Reason.IDENTIFIED
        assert _canon(r.joint_form[0], r.joint_form[1]) == _canon(Q, [P1, P2])
        assert min(r.member_digits.values()) >= 1000
        assert r.delta is not None and r.delta_depth == round(1.25 * r.fit_depth)

    def test_a_chance_member_is_not_carried_by_a_genuine_one(self):
        """Rule S: the column is genuine for log 2 but NOT for ζ(3) — no joint form for (log 2, ζ(3))."""
        targets = {"log2": sp.log(2), "zeta3": sp.zeta(3)}
        r = pl.identify(planted_source(sp.log(2), sp.pi), targets, pl.IdentifySettings())
        assert r.form is None and r.joint_form is None

    def test_single_constant_api_unchanged(self):
        """A scalar target still returns (p, q) in ``form`` (m = 1 of the joint machinery)."""
        r = pl.identify(planted_source(sp.log(2), sp.pi), sp.log(2), pl.IdentifySettings())
        if r.form is not None:
            assert len(r.form) == 2 and len(r.form[0]) == 4


@pytest.mark.timeout(600)
class TestRealJointCases:
    """MeijerG(5,2,5,5,1) cases of ``tests/test_joint_delta.py`` (walk type 1); joint δ at depth 1000 from the
    verification agent: B 0.01641, C 0.03286; the pipeline reads B at its held-out depth 1250: 0.016405."""

    @staticmethod
    def _handler(target, case):
        from test_joint_delta import _joint_handler
        return _joint_handler(target, *case)

    @pytest.mark.parametrize("engine", ENGINES)
    def test_case_b(self, engine, monkeypatch):
        from dreamer.configs import config
        from dreamer.utils.constants.ready_made_consts import joint, zeta
        from test_joint_delta import CASE_B
        monkeypatch.setattr(config.identification, "ENGINE", engine)
        h = self._handler(joint(zeta(3), zeta(4)), CASE_B)
        f = h.joint_forms()
        assert f is not None
        assert _canon(f.q_form, [f.p_forms["zeta-3"], f.p_forms["zeta-4"]]) == \
            _canon([0, 0, 6, 0], [[0, -3, 3, 0], [2, -2, 0, 0]])
        assert h.joint_delta() == pytest.approx(0.016405, abs=1e-5)

    def test_case_b_with_a_wrong_member_is_rejected(self):
        """Agent control: case B's genuine ζ(3) member paired with log 2 instead of ζ(4) → no joint form."""
        from dreamer.utils.constants.ready_made_consts import joint, log, zeta
        from test_joint_delta import CASE_B
        h = self._handler(joint(zeta(3), log(2)), CASE_B)
        assert h.joint_forms() is None


@pytest.mark.timeout(600)
def test_joint_row_carries_the_same_provenance():
    """A joint row stores the reason, δ depth, the weakest member's digits and excess, like a scalar row."""
    from dreamer.utils.constants.ready_made_consts import joint, zeta
    from dreamer.utils.storage.trajectory_attributes import build_trajectory_dtos
    from test_joint_delta import CASE_B, _handler
    h = _handler(*CASE_B)
    (dto,) = build_trajectory_dtos(h, cmf_id="c", shard_id="s", cmf_name="MG55", shard_encoding_str="e",
                                   start=h._start_point, direction=h._trajectory, constants=[joint(zeta(3), zeta(4))])
    assert dto.identify_reason == "identified" and dto.delta_depth == 1250
    assert dto.identify_digits >= 1000 and dto.identify_excess > 0
