"""Run the paired MPC experiment using the completed, frozen training suite."""

import argparse
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT/"configs/mpc.yaml")
    parser.add_argument("--training-run", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--development", action="store_true",
                        help="Nominal known plant, seed42 networks, one new 0.6s reference; no OOD tuning")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = str(config["torch_threads"])
    import torch
    from physics_mpc.closed_loop import run_suite
    torch.set_num_threads(config["torch_threads"])
    if args.development:
        config.update(duration_seconds=0.6, task_seeds=[7000], conditions=["nominal_development"],
                      training_seeds=[42])
    training_run = args.training_run or Path(json.loads((ROOT/"outputs/training/current.json").read_text())["path"])
    if not training_run.is_absolute():
        training_run = ROOT/training_run
    stamp = datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d_%H%M%S")
    prefix = "development" if args.development else "closed_loop"
    destination = args.output or ROOT/"outputs/mpc"/f"{prefix}_{stamp}"
    if not destination.is_absolute():
        destination = ROOT/destination
    print(f"Output: {destination}", flush=True)
    report = run_suite(config, training_run, destination, args.development)
    print(json.dumps(report["aggregate"], indent=2))
    if not args.development:
        print(f"Create and select the verified report: python scripts/report_mpc.py {destination}")


if __name__ == "__main__":
    main()
