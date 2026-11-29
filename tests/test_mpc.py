from pathlib import Path

import numpy as np
import torch
import yaml

from physics_mpc.dynamics import NominalDynamics, nominal_parameters
from physics_mpc.mpc import CEMMPC, LinearizedMPC, RolloutCost, affine_prediction_matrices, solve_box_qp

ROOT = Path(__file__).resolve().parents[1]


def test_cost_uses_next_state_and_target_alignment():
    class ZeroAcceleration(torch.nn.Module):
        def forward(self, state, action):
            return torch.zeros_like(action)

    settings = yaml.safe_load((ROOT/"configs/mpc.yaml").read_text())["planner"]
    settings.update(horizon=3)
    cost = RolloutCost(ZeroAcceleration(), settings, 0.02)
    reference = torch.zeros(3, 4)
    reference[:, 0] = torch.arange(1, 4)*0.02
    reference[:, 2] = 1
    value = cost(torch.tensor([0., 0., 1., 0.]), torch.zeros(2, 3, 2), reference)
    torch.testing.assert_close(value, torch.zeros(2), atol=1e-10, rtol=0)


def test_scripted_cem_bounds_warm_start_and_repeatability():
    torch.set_num_threads(1)
    settings = yaml.safe_load((ROOT/"configs/mpc.yaml").read_text())["planner"]
    settings.update(horizon=5, candidates=16, elites=4, iterations=2, noise_knots=3)
    model = NominalDynamics(nominal_parameters(ROOT/"assets/two_link_arm.xml")).float()
    controller = CEMMPC(model, settings)
    state = np.array([0.2, -0.1, 0, 0])
    reference = np.zeros((5, 4))
    controller.reset(123)
    first, diagnostics = controller.act(state, reference)
    assert np.isfinite(diagnostics["predicted_cost"])
    assert np.max(np.abs(first)) <= settings["torque_limit"]
    assert controller.mean.shape == (5, 2)
    controller.reset(123)
    repeated, _ = controller.act(state, reference)
    np.testing.assert_array_equal(first, repeated)


def test_affine_condensation_matches_step_by_step_prediction():
    rng = np.random.default_rng(123)
    ad = np.eye(4)+rng.normal(0, 0.01, (4, 4))
    bd, offset = rng.normal(0, 0.03, (4, 2)), rng.normal(0, 0.01, 4)
    initial, actions = rng.normal(size=4), rng.normal(size=(8, 2))
    sx, su, sc = affine_prediction_matrices(ad, bd, offset, 8)
    state, states = initial.copy(), []
    for action in actions:
        state = ad@state+bd@action+offset
        states.append(state.copy())
    np.testing.assert_allclose(sx@initial+su@actions.reshape(-1)+sc, np.asarray(states).reshape(-1))


def test_local_model_and_qp_for_double_integrator():
    class DoubleIntegrator(torch.nn.Module):
        def forward(self, state, action):
            return action

    settings = yaml.safe_load((ROOT/"configs/mpc.yaml").read_text())["planner"]
    controller = LinearizedMPC(DoubleIntegrator(), settings)
    initial = np.array([0.2, -0.1, 0.1, 0])
    action = np.array([0.5, -0.3])
    ad, bd, offset = controller.linearize(initial, action)
    expected = np.r_[initial[:2]+0.02*initial[2:]+0.5*0.02**2*action,
                     initial[2:]+0.02*action]
    np.testing.assert_allclose(ad@initial+bd@action+offset, expected, atol=1e-12)
    reference = np.zeros((controller.horizon, 4))
    planned, diagnostics = controller.act(initial, reference)
    assert np.isfinite(planned).all()
    assert np.max(np.abs(planned)) <= settings["torque_limit"]
    assert diagnostics["optimizer_success"]
    assert diagnostics["projected_gradient_inf"] < 1e-4


def test_active_set_known_box_solution():
    hessian = np.diag([1., 2., 3., 4.])
    linear = np.array([-10., 0.2, 9., -12.])
    solution, converged, _ = solve_box_qp(hessian, linear, np.zeros(4), 1)
    np.testing.assert_allclose(solution, [1, -0.1, -1, 1], atol=1e-12)
    assert converged


def test_active_set_coupled_problem_satisfies_independent_kkt_check():
    rng = np.random.default_rng(77)
    matrix = rng.normal(size=(12, 12))
    hessian = matrix.T@matrix+0.01*np.eye(12)
    linear = rng.normal(size=12)*5
    solution, converged, _ = solve_box_qp(hessian, linear, rng.uniform(-1, 1, 12), 1)
    assert converged
    assert np.max(np.abs(solution)) <= 1
    gradient = hessian@solution+linear
    interior = np.abs(solution) < 1-1e-8
    assert np.max(np.abs(gradient[interior]), initial=0) < 1e-6
    assert np.min(gradient[solution <= -1+1e-8], initial=0) >= -1e-6
    assert np.max(gradient[solution >= 1-1e-8], initial=0) <= 1e-6
