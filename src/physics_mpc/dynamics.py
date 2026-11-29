"""Batched differentiable planar dynamics, learned accelerations and matched RK4."""

import mujoco
import numpy as np
import torch
from torch import nn

from physics_mpc.arm import TwoLinkArm


def nominal_parameters(model_path, payload_kg=0.1, damping=0.1):
    """Read mass/COM/inertia from the nominal XML, never from held-out physics metadata."""
    model = TwoLinkArm(model_path, payload_kg, damping).model
    ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
           for name in ("link1", "link2", "payload")]
    require = [model.body_ipos[i, :2] for i in ids]
    if (not np.allclose(require, 0) or not np.allclose(model.opt.gravity[:2], 0)
            or not np.allclose(model.dof_armature, 0)
            or not np.allclose(model.dof_frictionloss, 0)
            or not np.allclose(model.jnt_axis, [[0, 1, 0], [0, 1, 0]])):
        raise ValueError("Analytic dynamics supports this planar, frictionless-joint XML only")
    masses = model.body_mass[ids]
    inertia = []
    for i in ids:
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, model.body_iquat[i])
        axis = rotation.reshape(3, 3)[1]
        inertia.append(float(np.sum(axis**2 * model.body_inertia[i])))
    c1, c2 = -model.body_ipos[ids[:2], 2]
    l1, l2 = -model.body_pos[ids[1:], 2]
    m1, m2, mp = masses
    i1, i2, ip = inertia
    return {
        "a": float(i1 + m1*c1*c1 + i2 + m2*(l1*l1+c2*c2)
                   + ip + mp*(l1*l1+l2*l2)),
        "b": float(l1*(m2*c2+mp*l2)),
        "d": float(i2+m2*c2*c2+ip+mp*l2*l2),
        "g1": float(-model.opt.gravity[2]*(m1*c1+(m2+mp)*l1)),
        "g2": float(-model.opt.gravity[2]*(m2*c2+mp*l2)),
        "damping": float(damping),
    }


class NominalDynamics(nn.Module):
    def __init__(self, parameters):
        super().__init__()
        self.parameters_dict = dict(parameters)
        self.register_buffer("coefficients", torch.tensor([
            parameters[k] for k in ("a", "b", "d", "g1", "g2", "damping")
        ], dtype=torch.float64))

    def forward(self, state, action):
        a, b, d, g1, g2, damping = self.coefficients.to(state).unbind()
        q1, q2, v1, v2 = state.unbind(-1)
        m11 = a + 2*b*torch.cos(q2)
        m12 = d + b*torch.cos(q2)
        coriolis1 = -b*torch.sin(q2)*(2*v1*v2+v2*v2)
        coriolis2 = b*torch.sin(q2)*v1*v1
        gravity2 = g2*torch.sin(q1+q2)
        r1 = action[..., 0] - coriolis1 - g1*torch.sin(q1) - gravity2 - damping*v1
        r2 = action[..., 1] - coriolis2 - gravity2 - damping*v2
        determinant = m11*d-m12*m12
        return torch.stack(((d*r1-m12*r2)/determinant,
                            (m11*r2-m12*r1)/determinant), dim=-1)


def encode(state, action):
    return torch.cat((torch.sin(state[..., :2]), torch.cos(state[..., :2]),
                      state[..., 2:], action), dim=-1)


def fit_normalization(states, actions, accelerations):
    """Call with train tensors only. Both learned models use identical scales."""
    features = encode(states, actions)
    return {"input_mean": features.mean(0), "input_std": features.std(0, correction=0).clamp_min(1e-6),
            "target_mean": accelerations.mean(0),
            "target_std": accelerations.std(0, correction=0).clamp_min(1e-6)}


class LearnedDynamics(nn.Module):
    def __init__(self, kind, normalization, parameters, hidden_dim=128, hidden_layers=2):
        super().__init__()
        if kind not in ("mlp", "residual"):
            raise ValueError("Expected mlp or residual")
        self.kind = kind
        for key, value in normalization.items():
            self.register_buffer(key, torch.as_tensor(value, dtype=torch.float32).clone())
        self.nominal = NominalDynamics(parameters)
        layers, width = [], 8
        for _ in range(hidden_layers):
            layers.extend([nn.Linear(width, hidden_dim), nn.SiLU()])
            width = hidden_dim
        layers.append(nn.Linear(width, 2))
        self.network = nn.Sequential(*layers)
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, state, action):
        correction = self.network((encode(state, action)-self.input_mean)/self.input_std)
        base = self.nominal(state, action) if self.kind == "residual" else self.target_mean
        return base + correction*self.target_std


def rk4_step(model, state, action, control_dt=0.02, substeps=10):
    """Zero-order-held action; same 2ms RK4 steps as the simulator by default."""
    step = control_dt/substeps

    def derivative(x):
        return torch.cat((x[..., 2:], model(x, action)), dim=-1)

    for _ in range(substeps):
        k1 = derivative(state)
        k2 = derivative(state + step/2*k1)
        k3 = derivative(state + step/2*k2)
        k4 = derivative(state + step*k3)
        state = state + step/6*(k1+2*k2+2*k3+k4)
    return state
