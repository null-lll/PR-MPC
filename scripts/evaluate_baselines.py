"""Re-evaluate an already trained baseline suite without retraining."""

import argparse
from pathlib import Path

import torch

from physics_mpc.evaluation import evaluate_suite


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(4)
    evaluate_suite(args.run, torch.device(args.device))


if __name__ == "__main__":
    main()
