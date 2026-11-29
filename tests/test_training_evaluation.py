from io import BytesIO
from pathlib import Path

import numpy as np
import torch

from physics_mpc.dynamics import LearnedDynamics, fit_normalization, nominal_parameters
from physics_mpc.evaluation import endpoint_metrics, evaluate_model, statistic
from physics_mpc.training import load_learned

MODEL = Path(__file__).resolve().parents[1] / "assets/two_link_arm.xml"


def test_checkpoint_roundtrip():
    x, u, y = torch.randn(16, 4), torch.randn(16, 2), torch.randn(16, 2)
    norm = fit_normalization(x, u, y)
    parameters = nominal_parameters(MODEL)
    model = LearnedDynamics("residual", norm, parameters, 16, 2).float()
    with torch.no_grad():
        model.network[-1].bias.fill_(0.1)
    stream = BytesIO()
    torch.save({"kind": "residual", "normalization": norm, "nominal_parameters": parameters,
                "hidden_dim": 16, "hidden_layers": 2, "state_dict": model.state_dict()}, stream)
    stream.seek(0)
    restored, _ = load_learned(stream)
    torch.testing.assert_close(model(x, u), restored(x, u))


def test_rollout_does_not_feed_back_corrupted_ground_truth():
    class ZeroAcceleration(torch.nn.Module):
        def forward(self, state, action):
            return torch.zeros_like(action)

    states = np.zeros((1, 7, 4))
    states[0, :, 0] = np.arange(7)*0.02
    states[0, :, 2] = 1
    states[0, 2, 0] += 10  # Evaluation target corrupted; must not become the next rollout state.
    arrays = {"states": states, "actions": np.zeros((1, 6, 2)),
              "accelerations": np.zeros((1, 6, 2))}
    config = {"evaluation": {"rollout_steps": [1, 2, 5], "rollout_start_stride": 10}}
    metrics, _ = evaluate_model(ZeroAcceleration(), arrays, config,
                              {"control_dt": 0.02, "timestep": 0.002}, torch.device("cpu"))
    assert metrics["horizons"]["2"]["position_rmse_rad"] > 7
    assert metrics["horizons"]["5"]["position_rmse_rad"] < 1e-7


def test_failed_windows_and_runs_are_not_silently_removed():
    metrics = endpoint_metrics(np.zeros((2, 4)), np.zeros((2, 4)), np.array([True, False]))
    assert metrics["position_rmse_rad"] is None
    assert metrics["diverged_windows"] == 1
    assert statistic([0.1, None])["mean"] is None
