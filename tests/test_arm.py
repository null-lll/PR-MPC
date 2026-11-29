from pathlib import Path

import numpy as np
import pytest

from physics_mpc.arm import TwoLinkArm

MODEL = Path(__file__).resolve().parents[1] / "assets/two_link_arm.xml"


def test_deterministic_reset_and_timing():
    arm = TwoLinkArm(MODEL)
    initial = [0.3, -0.2, 0.1, 0]
    arm.reset(initial)
    first = arm.step([0.5, -0.2])
    assert arm.data.time == pytest.approx(0.02)
    arm.reset(initial)
    np.testing.assert_allclose(arm.step([0.5, -0.2]), first, atol=1e-12)


def test_payload_and_damping_change_dynamics():
    nominal = TwoLinkArm(MODEL)
    actual = TwoLinkArm(MODEL, payload_kg=0.4, damping=0.25)
    for arm in [nominal, actual]:
        arm.reset([0.5, -0.4, 0.2, -0.1])
    assert not np.allclose(nominal.step([1, -0.5]), actual.step([1, -0.5]))


def test_reject_fractional_substeps():
    with pytest.raises(ValueError):
        TwoLinkArm(MODEL, control_dt=0.003)
