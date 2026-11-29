"""Collect a new dataset; refuse to overwrite an existing output directory."""

import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path

import yaml

from physics_mpc.collection import collect_dataset

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/experiment.yaml")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--quick", action="store_true", help="14 trajectories, 1 second each")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.quick:
        config["simulation"]["episode_seconds"] = 1.0
        config["data"].update(train_trajectories=4, validation_trajectories=2,
                              test_trajectories=2, ood_trajectories=2)
    stamp = datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d_%H%M%S")
    destination = args.output or ROOT / config["data"]["directory"] / f"arm_v1_{stamp}"
    if not destination.is_absolute():
        destination = ROOT / destination
    manifest = collect_dataset(config, ROOT, destination)
    print(f"Saved {manifest['total_trajectories']} trajectories / "
          f"{manifest['total_transitions']} transitions to {destination}")


if __name__ == "__main__":
    main()
