"""Open an interactive arm viewer; close the window to stop."""

import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

from physics_mpc.arm import TwoLinkArm

ROOT = Path(__file__).resolve().parents[1]
arm = TwoLinkArm(ROOT / "assets/two_link_arm.xml")
arm.reset([0.5, -0.4, 0, 0])
with mujoco.viewer.launch_passive(arm.model, arm.data) as viewer:
    while viewer.is_running():
        start = time.perf_counter()
        target = np.array([0.5, -0.4])
        arm.data.ctrl[:] = np.clip(12 * (target - arm.data.qpos) - 2 * arm.data.qvel, -8, 8)
        mujoco.mj_step(arm.model, arm.data)
        viewer.sync()
        time.sleep(max(0, arm.model.opt.timestep - (time.perf_counter() - start)))
