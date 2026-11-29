"""Train two networks and evaluate them with the fixed nominal-physics baseline."""

import argparse
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import torch
import yaml

from physics_mpc.training import train_suite

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/experiment.yaml")
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--skip-evaluation", action="store_true")
    args = parser.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.epochs is not None:
        config["training"]["epochs"] = args.epochs
    if args.seeds is not None:
        config["training"]["seeds"] = args.seeds
    requested_device = config["device"] if args.device == "auto" else args.device
    if requested_device == "auto":
        requested_device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(requested_device)
    dataset = args.dataset or Path(json.loads((ROOT / "data/current.json").read_text())["path"])
    if not dataset.is_absolute():
        dataset = ROOT / dataset
    stamp = datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d_%H%M%S")
    destination = args.output or ROOT / "outputs/training" / f"baselines_{stamp}"
    if not destination.is_absolute():
        destination = ROOT / destination
    print(f"Dataset: {dataset}\nOutput: {destination}\nDevice: {device}", flush=True)
    train_suite(config, dataset, destination, device)
    if not args.skip_evaluation:
        from physics_mpc.evaluation import evaluate_suite
        evaluate_suite(destination, device)
        (ROOT / "outputs/training/current.json").write_text(
            json.dumps({"path": str(destination.relative_to(ROOT)),
                        "summary": str((destination / "summary.md").relative_to(ROOT))}, indent=2),
            encoding="utf-8")
    print(f"Run saved to {destination}", flush=True)


if __name__ == "__main__":
    main()
