"""Audit saved run artifacts independently of the optimization process."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from physics_mpc.collection import file_hash
from physics_mpc.dynamics import fit_normalization
from physics_mpc.training import load_learned, read_split, tensors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    training = json.loads((run/"training.json").read_text(encoding="utf-8"))
    evaluation = json.loads((run/"evaluation.json").read_text(encoding="utf-8"))
    config = yaml.safe_load((run/"config.yaml").read_text(encoding="utf-8"))
    if training["status"] != "training_complete" or evaluation["status"] != "complete":
        raise ValueError("Run is incomplete")
    dataset = Path(training["dataset"])
    if file_hash(dataset/"manifest.json") != training["dataset_manifest_sha256"]:
        raise ValueError("Dataset provenance mismatch")
    for source, digest in training["source_sha256"].items():
        if file_hash(run/"source"/source) != digest:
            raise ValueError(f"Source snapshot mismatch: {source}")
    expected = fit_normalization(*tensors(read_split(dataset, "train"), torch.device("cpu")))
    saved = torch.load(run/"normalization.pt", weights_only=True, map_location="cpu")
    for key in expected:
        torch.testing.assert_close(saved[key], expected[key], rtol=1e-5, atol=1e-6)
    seen, checkpoints = set(), []
    for record in training["models"]:
        key = (record["kind"], record["seed"])
        if key in seen:
            raise ValueError("Duplicate model/seed pair")
        seen.add(key)
        path = run/record["checkpoint"]
        model, checkpoint = load_learned(path)
        if (checkpoint["kind"], checkpoint["seed"]) != key:
            raise ValueError("Checkpoint model/seed does not match training record")
        history = json.loads((path.parent/"history.json").read_text())
        best = min(history, key=lambda h: h["validation_normalized_acceleration_mse"])
        if best["epoch"] != checkpoint["best_epoch"] or best["epoch"] != record["best_epoch"]:
            raise ValueError("Checkpoint was not selected using minimum validation loss")
        np.testing.assert_allclose(best["validation_normalized_acceleration_mse"],
                                   checkpoint["best_validation_loss"], rtol=0, atol=0)
        for name in expected:
            torch.testing.assert_close(checkpoint["normalization"][name], saved[name], rtol=0, atol=0)
            torch.testing.assert_close(getattr(model, name), saved[name], rtol=0, atol=0)
        if sum(p.numel() for p in model.parameters()) != record["trainable_parameters"]:
            raise ValueError("Recorded network size does not match checkpoint")
        checkpoints.append({"kind": key[0], "seed": key[1], "sha256": file_hash(path),
                            "validation_selected_epoch": best["epoch"]})
    expected_pairs = {(kind, seed) for kind in ("mlp", "residual") for seed in config["training"]["seeds"]}
    if seen != expected_pairs:
        raise ValueError("Missing model/seed training run")
    if len(evaluation["runs"]) != (len(seen)+1)*4:
        raise ValueError("Unexpected number of evaluation rows")
    for aggregate in evaluation["aggregate"]:
        group = [r for r in evaluation["runs"] if r["kind"] == aggregate["kind"]
                 and r["split"] == aggregate["split"]]
        values = [r["acceleration_rmse_rad_s2"] for r in group]
        np.testing.assert_allclose(aggregate["acceleration_rmse_rad_s2"]["mean"], np.mean(values))
        for h in evaluation["horizons"]:
            for metric in ("position_rmse_rad", "velocity_rmse_rad_s"):
                values = [r["horizons"][str(h)][metric] for r in group]
                stats = aggregate["horizons"][str(h)][metric]
                if all(v is not None for v in values):
                    np.testing.assert_allclose(stats["mean"], np.mean(values))
                    np.testing.assert_allclose(stats["std"], np.std(values, ddof=1) if len(values) > 1 else 0)
                elif stats["mean"] is not None:
                    raise ValueError("Diverged runs omitted from overall summary")
    report = {"passed": True, "training_only_normalization_verified": True,
              "validation_only_checkpoint_selection_verified": True,
              "source_and_dataset_provenance_verified": True,
              "seed_aggregation_verified": True, "evaluation_rows": len(evaluation["runs"]),
              "checkpoints": checkpoints}
    (run/"verification.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    torch.set_num_threads(4)
    main()
