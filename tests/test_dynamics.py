from pathlib import Path

import numpy as np
import torch

from physics_mpc.arm import TwoLinkArm
from physics_mpc.dynamics import LearnedDynamics, NominalDynamics, fit_normalization
from physics_mpc.dynamics import nominal_parameters, rk4_step

MODEL = Path(__file__).resolve().parents[1] / "assets/two_link_arm.xml"


def test_analytic_acceleration_and_integration_match_mujoco():
    rng = np.random.default_rng(314)
    states = rng.uniform([-2, -2, -8, -8], [2, 2, 8, 8], (64, 4))
    actions = rng.uniform(-8, 8, (64, 2))
    arm = TwoLinkArm(MODEL)
    accelerations, next_states = [], []
    for state, action in zip(states, actions, strict=True):
        arm.reset(state)
        accelerations.append(arm.acceleration(action))
        next_states.append(arm.step(action))
    analytic = NominalDynamics(nominal_parameters(MODEL))
    state, action = torch.tensor(states), torch.tensor(actions)
    np.testing.assert_allclose(analytic(state, action).numpy(), accelerations, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(rk4_step(analytic, state, action).numpy(), next_states,
                               rtol=1e-10, atol=1e-10)


def test_zero_residual_equals_physics_and_normalization_uses_given_training_data():
    states = torch.tensor([[0., 0., 1., 2.], [0.5, -0.4, 3., 4.]])
    actions = torch.tensor([[1., 2.], [3., 4.]])
    targets = torch.tensor([[2., -2.], [4., 6.]])
    normalization = fit_normalization(states, actions, targets)
    np.testing.assert_allclose(normalization["target_mean"], [3., 2.])
    np.testing.assert_allclose(normalization["input_mean"][-2:], [2., 3.])
    parameters = nominal_parameters(MODEL)
    residual = LearnedDynamics("residual", normalization, parameters)
    physics = NominalDynamics(parameters)
    torch.testing.assert_close(residual(states, actions), physics(states, actions))
    loss = (residual(states, actions)-targets).square().mean()
    loss.backward()
    assert torch.isfinite(residual.network[-1].weight.grad).all()
    assert residual.network[-1].weight.grad.abs().sum() > 0
