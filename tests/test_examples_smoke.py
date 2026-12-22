"""Smoke test of the runnable examples (R81): each example runs end to end through the whole pipeline and reproduces
its documented value.  Marked ``slow`` (minutes each): skipped in CI, run before a release with
``pytest --run-slow tests/test_examples_smoke.py`` (or ``RD_RUN_SLOW=1``).

The joint-δ example broke on main (R76) without any test noticing: examples run only here.
"""
import os
import re
import subprocess
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BEST = re.compile(r'Best joint_delta for "[^"]+" is (-?[0-9.]+)')


def _run_example(rel_path, tmp_path, *args, timeout=1500):
    """Runs an example script as the user would (``python <script> …``) in an empty folder; returns its output."""
    env = dict(os.environ, PYTHONPATH=REPO + os.pathsep + os.environ.get("PYTHONPATH", ""))
    proc = subprocess.run([sys.executable, os.path.join(REPO, rel_path), *args], cwd=tmp_path, env=env,
                          capture_output=True, text=True, timeout=timeout)
    out = proc.stdout + proc.stderr
    assert proc.returncode == 0, f"{rel_path} exited {proc.returncode}:\n{out[-4000:]}"
    return out


@pytest.mark.slow
@pytest.mark.timeout(1800)
def test_joint_mg55_half_zeta2_zeta3_pipeline(tmp_path):
    """MG55 paired half, {ζ(2), ζ(3)}: seed inside Σa − Σb = 4 with a shard ray (R62/R76); documented joint δ ≈ 0.0329
    on the seed direction (0.032863 at the pipeline depth, b45b9c7 and main)."""
    out = _run_example("examples/joint_delta/run_mg55_half_zeta2_zeta3.py", tmp_path, "--pipeline", "--out", "out")
    best = BEST.findall(out)
    assert best, out[-4000:]
    assert float(best[-1]) == pytest.approx(0.032863, abs=5e-4)
    assert "SelectedSeedError" not in out and "Traceback" not in out


@pytest.mark.slow
@pytest.mark.timeout(1800)
def test_joint_mg55_integer_zeta3_zeta4_pipeline(tmp_path):
    """MG55 integer field, {ζ(3), ζ(4)} (Sheevy's case B): the pipeline runs and finds a positive joint δ
    (documented ≈ +0.0168 at depth 1000)."""
    out = _run_example("examples/joint_delta/run_mg55_integer_zeta3_zeta4.py", tmp_path, "--pipeline", "--out", "out")
    best = BEST.findall(out)
    assert best, out[-4000:]
    assert float(best[-1]) > 0
    assert "Traceback" not in out
