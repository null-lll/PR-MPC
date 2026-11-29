"""Verify dataset integrity and replay transitions; write a coverage report and figure."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import yaml

from physics_mpc.arm import TwoLinkArm
from physics_mpc.collection import ARRAY_FIELDS, SPLITS, file_hash, summarize, trajectory_seed

ROOT = Path(__file__).resolve().parents[1]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def inspect(directory):
    directory = directory.resolve()
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    config = yaml.safe_load((directory / "config.yaml").read_text(encoding="utf-8"))
    require(manifest["status"] == "complete", "Dataset collection is incomplete")
    require(file_hash(directory / "model.xml") == manifest["model_sha256"], "XML hash mismatch")
    sim = config["simulation"]
    steps = round(sim["episode_seconds"] / sim["control_dt"])
    splits, summaries, replay_count = {}, {}, 0
    for split in SPLITS:
        meta = manifest["splits"][split]
        source = directory / meta["file"]
        require(file_hash(source) == meta["sha256"], f"File hash mismatch: {split}")
        with np.load(source, allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in archive.files}
        n = meta["trajectories"]
        require(arrays["states"].shape == (n, steps + 1, 4), f"State shape mismatch: {split}")
        for name in ARRAY_FIELDS:
            dim = 4 if name in ("states", "nominal_next_states", "reference_states") else 2
            length = steps + 1 if name == "states" else steps
            require(arrays[name].shape == (n, length, dim), f"Array shape mismatch: {split}/{name}")
            require(np.isfinite(arrays[name]).all(), f"Nonfinite values: {split}/{name}")
        for name in ("seed", "payload_kg", "damping", "policy", "trajectory_id"):
            require(arrays[name].shape == (n,), f"Metadata shape mismatch: {split}/{name}")
        require(len(set(arrays["trajectory_id"].tolist())) == n, f"Duplicate IDs: {split}")
        np.testing.assert_allclose(arrays["time"], np.arange(steps + 1) * sim["control_dt"])
        np.testing.assert_array_equal(arrays["actions"], np.clip(
            arrays["requested_actions"], -sim["torque_limit"], sim["torque_limit"]))
        expected_seeds = np.array([trajectory_seed(config["seed"], split, i)
                                   for i in range(n)], dtype=np.uint64)
        np.testing.assert_array_equal(arrays["seed"], expected_seeds)
        for key, train_key, ood_key, changed in (
            ("payload_kg", "train_payload_kg", "ood_payload_kg", ("ood_payload", "ood_joint")),
            ("damping", "train_joint_damping", "ood_joint_damping", ("ood_damping", "ood_joint")),
        ):
            lower, upper = config["data"][ood_key if split in changed else train_key]
            require(np.all((arrays[key] >= lower) & (arrays[key] <= upper)),
                    f"Physics outside configured ranges: {split}/{key}")
        # Replay saved transitions from both policy types and multiple time offsets.
        for episode in sorted({0, min(1, n - 1), n - 1}):
            actual = TwoLinkArm(directory / "model.xml", float(arrays["payload_kg"][episode]),
                                float(arrays["damping"][episode]), sim["control_dt"])
            nominal = TwoLinkArm(directory / "model.xml", sim["nominal_payload_kg"],
                                 sim["nominal_joint_damping"], sim["control_dt"])
            for step in sorted({0, steps // 2, steps - 1}):
                state, action = arrays["states"][episode, step], arrays["actions"][episode, step]
                actual.reset(state)
                nominal.reset(state)
                np.testing.assert_allclose(actual.acceleration(action),
                    arrays["accelerations"][episode, step], rtol=1e-10, atol=1e-10)
                np.testing.assert_allclose(nominal.acceleration(action),
                    arrays["nominal_accelerations"][episode, step], rtol=1e-10, atol=1e-10)
                np.testing.assert_allclose(actual.step(action), arrays["states"][episode, step + 1],
                                           rtol=1e-10, atol=1e-10)
                np.testing.assert_allclose(nominal.step(action),
                    arrays["nominal_next_states"][episode, step], rtol=1e-10, atol=1e-10)
                replay_count += 1
        summaries[split] = summarize(arrays)
        splits[split] = arrays
    for i, left in enumerate(("train", "validation", "test")):
        for right in ("train", "validation", "test")[:i]:
            require(set(splits[left]["seed"].tolist()).isdisjoint(splits[right]["seed"].tolist()),
                    f"Seed leakage: {left}/{right}")
    ids = np.concatenate([s["trajectory_id"] for s in splits.values()])
    require(len(np.unique(ids)) == len(ids), "Trajectory IDs overlap across splits")
    for split in ("ood_payload", "ood_damping", "ood_joint"):
        for key in ("seed", "policy", "reference_states"):
            np.testing.assert_array_equal(splits[split][key], splits["test"][key])
        np.testing.assert_array_equal(splits[split]["states"][:, 0], splits["test"]["states"][:, 0])
    np.testing.assert_array_equal(splits["ood_payload"]["damping"], splits["test"]["damping"])
    np.testing.assert_array_equal(splits["ood_damping"]["payload_kg"], splits["test"]["payload_kg"])
    # Pairing must not accidentally duplicate entire trajectories after changing physics.
    for split in ("ood_payload", "ood_damping", "ood_joint"):
        require(not np.allclose(splits[split]["states"][:, 1:], splits["test"]["states"][:, 1:]),
                f"OOD perturbation has no effect: {split}")
    report = {
        "integrity_passed": True,
        "finite_values_passed": True,
        "trajectory_split_disjointness_passed": True,
        "paired_ood_checks_passed": True,
        "replayed_transitions": replay_count,
        "replay_tolerance": {"rtol": 1e-10, "atol": 1e-10},
        "total_trajectories": sum(s["trajectories"] for s in summaries.values()),
        "total_transitions": sum(s["transitions"] for s in summaries.values()),
        "npz_total_bytes": sum((directory / f"{s}.npz").stat().st_size for s in SPLITS),
        "splits": summaries,
        "quality_warnings": [f"{split}: torque clipping exceeds 5% of actuator samples"
                             for split, stats in summaries.items()
                             if stats["torque_clipped_fraction"] > 0.05],
        "limitations": ["Simulation state data; no real robot, images, noise or contact.",
                        "Held-out parameter tests in the same simulator are not sim-to-real evidence.",
                        "Nominal prediction errors here are data checks, not trained-model results.",
                        "Policies cover a limited excitation distribution; test new control policies separately."],
    }
    (directory / "quality_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    make_figure(directory, splits)
    return report


def make_figure(directory, splits):
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    train = splits["train"]
    for axis, policy in zip(axes[0], ("smooth_random_torque", "sine_tracking_pd"), strict=True):
        indices = np.flatnonzero(train["policy"] == policy)
        if not len(indices):
            axis.set_title(f"{policy} (not collected)")
            continue
        index = indices[0]
        axis.plot(train["time"], train["states"][index, :, 0], label="q1")
        axis.plot(train["time"], train["states"][index, :, 1], label="q2")
        if policy == "sine_tracking_pd":
            axis.plot(train["time"][:-1], train["reference_states"][index, :, 0],
                      "--", alpha=0.7, label="q1 reference")
        axis.set(title=policy, xlabel="Time (s)", ylabel="Position (rad, unwrapped)")
        axis.legend()
    for split, arrays in splits.items():
        axes[1, 0].scatter(arrays["payload_kg"], arrays["damping"], s=16, alpha=0.65, label=split)
    axes[1, 0].set(xlabel="Payload (kg)", ylabel="Joint damping (N m s/rad)",
                   title="Physical parameter coverage")
    axes[1, 0].legend(fontsize=7)
    for split in ("train", "ood_joint"):
        states = splits[split]["states"].reshape(-1, 4)
        stride = max(1, len(states) // 3000)
        axes[1, 1].scatter(states[::stride, 0], states[::stride, 2], s=3, alpha=0.25, label=split)
    axes[1, 1].set(xlabel="Shoulder position (rad, unwrapped)",
                   ylabel="Shoulder velocity (rad/s)", title="Sampled state coverage")
    axes[1, 1].legend()
    fig.suptitle("Two-link arm simulation dataset: collection quality overview")
    fig.tight_layout()
    fig.savefig(directory / "quality_report.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    args = parser.parse_args()
    report = inspect(args.dataset)
    print(json.dumps({key: value for key, value in report.items() if key != "splits"}, indent=2))
    print(f"Reports: {args.dataset.resolve()}")


if __name__ == "__main__":
    main()
