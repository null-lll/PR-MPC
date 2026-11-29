"""Exercise real CUDA, simulation, optimization and rendering; save observed results."""

import argparse
import importlib.metadata
import json
import os
import platform
import sys
from pathlib import Path

import imageio.v3 as iio
import mujoco
import numpy as np
import scipy.optimize
import torch
import yaml
from torch.utils.tensorboard import SummaryWriter

from physics_mpc.arm import TwoLinkArm

ROOT = Path(__file__).resolve().parents[1]


def main():
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-cuda", action="store_true")
    parser.add_argument("--skip-render", action="store_true")
    args = parser.parse_args()
    output = ROOT / "outputs" / "setup"
    output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    torch.set_num_threads(4)
    cfg = yaml.safe_load((ROOT / "configs/experiment.yaml").read_text(encoding="utf-8"))
    cuda = torch.cuda.is_available()
    if args.require_cuda and not cuda:
        raise RuntimeError("CUDA unavailable; install the CUDA PyTorch build and check driver")
    device = torch.device("cuda" if cuda else "cpu")
    x = torch.randn(256, 6, device=device)
    y = torch.randn(256, 2, device=device)
    network = torch.nn.Sequential(torch.nn.Linear(6, 128), torch.nn.SiLU(),
                                  torch.nn.Linear(128, 2)).to(device)
    optimizer = torch.optim.AdamW(network.parameters(), lr=1e-3)
    before = network[0].weight.detach().clone()
    for _ in range(10):
        loss = (network(x) - y).square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    if cuda:
        torch.cuda.synchronize()
    assert torch.isfinite(loss) and not torch.equal(before, network[0].weight)
    with SummaryWriter(log_dir=str(output / "tensorboard")) as writer:
        writer.add_scalar("setup/synthetic_loss", float(loss.detach().cpu()), 10)

    sim = cfg["simulation"]
    arm = TwoLinkArm(ROOT / sim["model"], control_dt=sim["control_dt"])
    actual = TwoLinkArm(ROOT / sim["model"], payload_kg=0.4, damping=0.25)
    initial = np.array([0.5, -0.4, 0.0, 0.0])
    arm.reset(initial)
    actual.reset(initial)
    time, states = [0.0], [initial]
    for step in range(100):
        action = np.array([0.3 * np.sin(step * 0.1), 0.15 * np.cos(step * 0.1)])
        states.append(arm.step(action))
        actual.step(action)
        time.append(arm.data.time)
    states = np.asarray(states)
    assert np.isfinite(states).all()
    assert np.isclose(time[-1], 2.0)
    mismatch = float(np.linalg.norm(arm.state - actual.state))
    assert mismatch > 1e-6, "Payload/friction perturbation did not affect dynamics"
    np.savez_compressed(output / "smoke_rollout.npz", time=time, states=states)

    result = scipy.optimize.minimize(lambda u: float(np.sum(u**2)), np.ones(2),
                                     bounds=[(-8, 8)] * 2, method="L-BFGS-B")
    assert result.success and result.fun < 1e-8
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots()
    ax.plot(time, states[:, :2], label=["shoulder", "elbow"])
    ax.set(xlabel="Time (s)", ylabel="Joint angle (rad)", title="Environment smoke rollout")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "smoke_rollout.png", dpi=150)
    plt.close(fig)
    rendered = False
    if not args.skip_render:
        arm.reset(initial)
        with mujoco.Renderer(arm.model, height=480, width=640) as renderer:
            renderer.update_scene(arm.data, camera="overview")
            iio.imwrite(output / "arm_preview.png", renderer.render())
        rendered = True
    report = {
        "python": platform.python_version(), "executable": sys.executable,
        "platform": platform.platform(),
        "packages": {p: importlib.metadata.version(p) for p in
                     ["torch", "mujoco", "numpy", "scipy", "matplotlib", "PyYAML"]},
        "cuda_available": cuda, "torch_cuda_runtime": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if cuda else None,
        "cuda_training_step_passed": cuda, "simulation_steps": 100,
        "simulation_seconds": float(time[-1]), "perturbation_state_difference": mismatch,
        "optimizer_passed": bool(result.success), "render_passed": rendered,
        "tensorboard_write_passed": True,
        "note": "Environment smoke test only; not research or MPC performance results.",
    }
    (output / "environment_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"Artifacts: {output}")


if __name__ == "__main__":
    main()
