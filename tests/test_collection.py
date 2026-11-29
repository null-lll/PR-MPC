from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import yaml

from physics_mpc.collection import ARRAY_FIELDS, physical_parameters, rollout_trajectory, trajectory_seed

ROOT = Path(__file__).resolve().parents[1]
CONFIG = yaml.safe_load((ROOT / "configs/experiment.yaml").read_text(encoding="utf-8"))


def test_repeatability_and_paired_ood():
    config = deepcopy(CONFIG)
    config["simulation"]["episode_seconds"] = 0.1
    model = ROOT / config["simulation"]["model"]
    first = rollout_trajectory(config, model, "test", 0)
    repeated = rollout_trajectory(config, model, "test", 0)
    ood = rollout_trajectory(config, model, "ood_payload", 0)
    for name in ARRAY_FIELDS:
        np.testing.assert_array_equal(first[name], repeated[name])
    np.testing.assert_array_equal(first["states"][0], ood["states"][0])
    np.testing.assert_array_equal(first["actions"], ood["actions"])
    assert first["damping"] == ood["damping"]
    assert not np.allclose(first["states"][1:], ood["states"][1:])
    assert first["states"].shape == (6, 4)
    assert np.max(np.abs(first["actions"])) <= config["simulation"]["torque_limit"]


def test_seeds_and_ood_intervals():
    groups = [{trajectory_seed(42, split, i) for i in range(20)}
              for split in ("train", "validation", "test")]
    assert all(groups[i].isdisjoint(groups[j]) for i in range(3) for j in range(i))
    for split in ("ood_payload", "ood_damping", "ood_joint"):
        for i in range(20):
            seed = trajectory_seed(42, split, i)
            mass, damping = physical_parameters(CONFIG["data"], split, seed)
            mass_bounds = CONFIG["data"]["ood_payload_kg" if split != "ood_damping"
                                         else "train_payload_kg"]
            damping_bounds = CONFIG["data"]["ood_joint_damping" if split != "ood_payload"
                                            else "train_joint_damping"]
            assert mass_bounds[0] <= mass <= mass_bounds[1]
            assert damping_bounds[0] <= damping <= damping_bounds[1]


def test_fractional_episode_is_rejected():
    config = deepcopy(CONFIG)
    config["simulation"]["episode_seconds"] = 0.031
    with pytest.raises(ValueError, match="duration"):
        rollout_trajectory(config, ROOT / config["simulation"]["model"], "train", 0)
