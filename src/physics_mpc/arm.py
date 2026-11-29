"""MuJoCo ground-truth arm. Separate instances can represent nominal/actual physics."""

from pathlib import Path

import mujoco
import numpy as np


class TwoLinkArm:
    def __init__(self, model_path: str | Path, payload_kg=0.1, damping=0.1, control_dt=0.02):
        self.model = mujoco.MjModel.from_xml_path(str(Path(model_path).resolve()))
        self.data = mujoco.MjData(self.model)
        self.control_dt = float(control_dt)
        ratio = self.control_dt / self.model.opt.timestep
        if self.control_dt <= 0 or not np.isclose(ratio, round(ratio)):
            raise ValueError("control_dt must be a positive integer multiple of timestep")
        if payload_kg <= 0 or damping < 0:
            raise ValueError("payload must be positive; damping must be nonnegative")
        payload = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "payload")
        mass_ratio = payload_kg / self.model.body_mass[payload]
        self.model.body_mass[payload] = payload_kg
        self.model.body_inertia[payload] *= mass_ratio
        self.model.dof_damping[:] = damping
        mujoco.mj_setConst(self.model, self.data)
        self.substeps = round(ratio)
        self.reset()

    @property
    def state(self):
        return np.concatenate((self.data.qpos.copy(), self.data.qvel.copy()))

    def reset(self, state=None):
        mujoco.mj_resetData(self.model, self.data)
        if state is not None:
            state = np.asarray(state, dtype=float)
            if state.shape != (4,) or not np.isfinite(state).all():
                raise ValueError("state must have four finite values [q1,q2,dq1,dq2]")
            self.data.qpos[:] = state[:2]
            self.data.qvel[:] = state[2:]
        mujoco.mj_forward(self.model, self.data)
        return self.state

    def _set_action(self, action):
        action = np.asarray(action, dtype=float)
        if action.shape != (2,) or not np.isfinite(action).all():
            raise ValueError("action must have two finite torque values")
        self.data.ctrl[:] = np.clip(
            action, self.model.actuator_ctrlrange[:, 0], self.model.actuator_ctrlrange[:, 1]
        )

    def acceleration(self, action):
        """Instantaneous simulator acceleration at the current state, before integration."""
        self._set_action(action)
        mujoco.mj_forward(self.model, self.data)
        return self.data.qacc.copy()

    def step(self, action):
        self._set_action(action)
        mujoco.mj_step(self.model, self.data, nstep=self.substeps)
        return self.state
