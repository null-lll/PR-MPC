"""Reproducible, trajectory-disjoint simulation data for dynamics learning."""

import hashlib
import importlib.metadata
import json
import platform
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import yaml

from physics_mpc.arm import TwoLinkArm

SPLITS = ("train", "validation", "test", "ood_payload", "ood_damping", "ood_joint")
POLICIES = ("smooth_random_torque", "sine_tracking_pd")
ARRAY_FIELDS = (
    "states", "actions", "requested_actions", "accelerations", "nominal_accelerations",
    "nominal_next_states", "reference_states",
)


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def trajectory_seed(seed, split, index):
    # Held-out physics tests are paired with ID test initial states and excitation seeds.
    namespace = {"train": 0, "validation": 1}.get(split, 2)
    return int(np.random.SeedSequence([seed, namespace, index]).generate_state(1, np.uint64)[0])


def physical_parameters(data_cfg, split, seed):
    rng = np.random.default_rng(np.random.SeedSequence([seed, 0]))
    mass_range = data_cfg["train_payload_kg"]
    damping_range = data_cfg["train_joint_damping"]
    if split in ("ood_payload", "ood_joint"):
        mass_range = data_cfg["ood_payload_kg"]
    if split in ("ood_damping", "ood_joint"):
        damping_range = data_cfg["ood_joint_damping"]
    return float(rng.uniform(*mass_range)), float(rng.uniform(*damping_range))


def rollout_trajectory(config, model_path, split, index):
    """Return arrays and hidden physics metadata; no fitted normalization or test feedback."""
    sim = config["simulation"]
    seed = trajectory_seed(config["seed"], split, index)
    mass, damping = physical_parameters(config["data"], split, seed)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
    arm = TwoLinkArm(model_path, mass, damping, sim["control_dt"])
    nominal = TwoLinkArm(model_path, sim["nominal_payload_kg"],
                         sim["nominal_joint_damping"], sim["control_dt"])
    if not np.isclose(arm.model.opt.timestep, sim["timestep"]):
        raise ValueError("Config timestep must match XML timestep")
    ratio = sim["episode_seconds"] / sim["control_dt"]
    if not np.isfinite(ratio) or ratio < 1 or not np.isclose(ratio, round(ratio)):
        raise ValueError("Episode duration must be a positive integer number of control steps")
    steps = round(ratio)
    limit = float(sim["torque_limit"])
    if not 0 < limit <= np.min(arm.model.actuator_ctrlrange[:, 1]):
        raise ValueError("Configured torque limit must be positive and within XML actuator limits")
    policy = config["data"]["policies"][index % len(config["data"]["policies"])]
    if policy not in POLICIES:
        raise ValueError(f"Unknown policy: {policy}")
    kp = np.asarray(config["data"]["tracking_kp"], dtype=float)
    kd = np.asarray(config["data"]["tracking_kd"], dtype=float)
    if (kp.shape != (2,) or kd.shape != (2,) or not np.isfinite(kp).all()
            or not np.isfinite(kd).all() or np.any(kp <= 0) or np.any(kd < 0)):
        raise ValueError("PD gains must contain two finite positive kp / nonnegative kd values")
    initial = np.r_[rng.uniform(-0.8, 0.8, 2), rng.uniform(-0.3, 0.3, 2)]
    t = np.arange(steps) * sim["control_dt"]
    amplitude = rng.uniform(0.2, 0.8, 2)
    omega = 2 * np.pi * rng.uniform(0.15, 0.6, 2)
    phase = rng.uniform(-np.pi, np.pi, 2)
    offset = rng.uniform(-0.25, 0.25, 2)
    angle = t[:, None] * omega + phase
    references = np.concatenate((offset + amplitude * np.sin(angle),
                                 amplitude * omega * np.cos(angle)), axis=1)
    knot_times = np.arange(0, sim["episode_seconds"] + 0.25, 0.25)
    knots = rng.uniform(-1, 1, (len(knot_times), 2))
    amplitudes = rng.uniform([0.5, 0.2], [2.5, 1.0])
    # Raised-cosine interpolation has zero derivative at each knot (smooth torque).
    interval = np.minimum(np.floor(t / 0.25).astype(int), len(knots) - 2)
    weight = (1 - np.cos(np.pi * (t - knot_times[interval]) / 0.25)) / 2
    excitation = ((1 - weight[:, None]) * knots[interval]
                  + weight[:, None] * knots[interval + 1]) * amplitudes
    result = {name: np.empty((steps, 4 if name in
              ("nominal_next_states", "reference_states") else 2), dtype=np.float64)
              for name in ARRAY_FIELDS if name != "states"}
    result["states"] = np.empty((steps + 1, 4), dtype=np.float64)
    result["reference_states"][:] = references
    result["states"][0] = arm.reset(initial)
    for step in range(steps):
        state = arm.state
        requested = excitation[step].copy()
        if policy == "sine_tracking_pd":
            requested = (kp * (references[step, :2] - state[:2])
                         + kd * (references[step, 2:] - state[2:])
                         + 0.15 * excitation[step])
        action = np.clip(requested, -limit, limit)
        nominal.reset(state)
        result["requested_actions"][step] = requested
        result["actions"][step] = action
        result["accelerations"][step] = arm.acceleration(action)
        result["nominal_accelerations"][step] = nominal.acceleration(action)
        result["nominal_next_states"][step] = nominal.step(action)
        result["states"][step + 1] = arm.step(action)
    if not all(np.isfinite(value).all() for value in result.values()):
        raise RuntimeError(f"Non-finite trajectory: {split}/{index}; no trajectory was silently dropped")
    if not np.isclose(arm.data.time, sim["episode_seconds"]):
        raise RuntimeError("Simulation clock and configured duration disagree")
    result.update(seed=seed, payload_kg=mass, damping=damping, policy=policy,
                  trajectory_id=f"{split}-{index:06d}")
    return result


def summarize(arrays):
    states = arrays["states"]
    requested, actions = arrays["requested_actions"], arrays["actions"]
    error = arrays["nominal_next_states"] - states[:, 1:]
    return {
        "trajectories": int(len(states)),
        "transitions": int(actions.shape[0] * actions.shape[1]),
        "state_min": states.min(axis=(0, 1)).tolist(),
        "state_max": states.max(axis=(0, 1)).tolist(),
        "action_min": actions.min(axis=(0, 1)).tolist(),
        "action_max": actions.max(axis=(0, 1)).tolist(),
        "torque_clipped_fraction": float(np.mean(np.abs(requested - actions) > 1e-12)),
        "payload_kg_range": [float(arrays["payload_kg"].min()), float(arrays["payload_kg"].max())],
        "damping_range": [float(arrays["damping"].min()), float(arrays["damping"].max())],
        "policies": {p: int(np.sum(arrays["policy"] == p)) for p in POLICIES},
        "nominal_one_step_rmse_per_state": np.sqrt(np.mean(error**2, axis=(0, 1))).tolist(),
        "acceleration_residual_rms": np.sqrt(np.mean(
            (arrays["accelerations"] - arrays["nominal_accelerations"])**2, axis=(0, 1))).tolist(),
    }


def collect_dataset(config, project_root, destination):
    root, destination = Path(project_root).resolve(), Path(destination).resolve()
    data_cfg = config["data"]
    counts = [data_cfg["train_trajectories"], data_cfg["validation_trajectories"],
              data_cfg["test_trajectories"], *([data_cfg["ood_trajectories"]] * 3)]
    if any(not isinstance(n, int) or n <= 0 for n in counts):
        raise ValueError("All split counts must be positive integers")
    if counts[2] != counts[3]:
        raise ValueError("Paired ID/OOD tests require equal test_trajectories and ood_trajectories")
    if not data_cfg["policies"] or any(p not in POLICIES for p in data_cfg["policies"]):
        raise ValueError("At least one supported collection policy is required")
    for name in ("train_payload_kg", "ood_payload_kg", "train_joint_damping", "ood_joint_damping"):
        bounds = np.asarray(data_cfg[name], dtype=float)
        if bounds.shape != (2,) or not np.isfinite(bounds).all() or bounds[0] >= bounds[1]:
            raise ValueError(f"Invalid parameter interval: {name}")
        if bounds[0] < 0 or ("payload" in name and bounds[0] == 0):
            raise ValueError(f"Nonphysical parameter interval: {name}")
    for train_key, ood_key in (("train_payload_kg", "ood_payload_kg"),
                               ("train_joint_damping", "ood_joint_damping")):
        train, ood = data_cfg[train_key], data_cfg[ood_key]
        if max(train[0], ood[0]) <= min(train[1], ood[1]):
            raise ValueError(f"ID and OOD intervals must be disjoint: {train_key}")
    model_path = root / config["simulation"]["model"]
    if not model_path.is_file():
        raise FileNotFoundError(model_path)
    destination.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    (destination / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    (destination / "model.xml").write_bytes(model_path.read_bytes())
    manifest = {
        "schema_version": 1,
        "status": "incomplete",
        "created_at": datetime.now(timezone(timedelta(hours=8))).isoformat(),
        "base_seed": config["seed"],
        "python": platform.python_version(),
        "packages": {p: importlib.metadata.version(p) for p in ("numpy", "mujoco", "PyYAML")},
        "model_sha256": file_hash(model_path),
        "source_sha256": {name: file_hash(Path(__file__).parent / name)
                          for name in ("collection.py", "arm.py")},
        "state_order": ["q1", "q2", "dq1", "dq2"],
        "units": {"position": "rad (unwrapped)", "velocity": "rad/s",
                  "acceleration": "rad/s^2", "action": "N m", "payload": "kg",
                  "damping": "N m s/rad", "time": "s"},
        "control_dt": config["simulation"]["control_dt"],
        "physics_metadata_is_model_input": False,
        "acceleration_label": "Instantaneous simulator qacc before integration, not finite difference",
        "reference_states": "Used only by sine_tracking_pd; recorded but unused for random torque",
        "split_protocol": "Whole trajectories; train/validation/test seeds disjoint. OOD tests paired "
                          "with test seeds, initial states and reference/excitation sequences. "
                          "Feedback actions may differ under changed dynamics. No normalization fitted.",
        "splits": {},
    }
    manifest_path = destination / "manifest.json"

    def save_manifest():
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    save_manifest()
    for split, count in zip(SPLITS, counts, strict=True):
        trajectories = []
        for index in range(count):
            trajectories.append(rollout_trajectory(config, model_path, split, index))
            if (index + 1) % 20 == 0 or index == count - 1:
                print(f"{split}: {index + 1}/{count} trajectories", flush=True)
        arrays = {name: np.stack([item[name] for item in trajectories]) for name in ARRAY_FIELDS}
        for key in ("payload_kg", "damping", "policy", "trajectory_id"):
            arrays[key] = np.asarray([item[key] for item in trajectories])
        arrays["seed"] = np.asarray([item["seed"] for item in trajectories], dtype=np.uint64)
        arrays["time"] = np.arange(arrays["states"].shape[1]) * config["simulation"]["control_dt"]
        file = destination / f"{split}.npz"
        np.savez_compressed(file, **arrays)
        manifest["splits"][split] = {"file": file.name, "sha256": file_hash(file),
                                     **summarize(arrays)}
        save_manifest()
    manifest["total_trajectories"] = sum(s["trajectories"] for s in manifest["splits"].values())
    manifest["total_transitions"] = sum(s["transitions"] for s in manifest["splits"].values())
    manifest["elapsed_seconds"] = time.perf_counter() - started
    manifest["status"] = "complete"
    save_manifest()
    return manifest
