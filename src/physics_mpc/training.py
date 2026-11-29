"""Train acceleration baselines using training-only scaling and validation-only selection."""

import importlib.metadata
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.tensorboard import SummaryWriter

from physics_mpc.collection import file_hash
from physics_mpc.dynamics import LearnedDynamics, fit_normalization, nominal_parameters


def read_split(dataset, split):
    dataset = Path(dataset)
    manifest = json.loads((dataset / "manifest.json").read_text(encoding="utf-8"))
    if manifest["status"] != "complete":
        raise ValueError("Dataset collection has not completed")
    path = dataset / manifest["splits"][split]["file"]
    if file_hash(path) != manifest["splits"][split]["sha256"]:
        raise ValueError(f"Dataset checksum mismatch: {split}")
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def tensors(arrays, device):
    state = arrays["states"][:, :-1].reshape(-1, 4)
    action = arrays["actions"].reshape(-1, 2)
    target = arrays["accelerations"].reshape(-1, 2)
    return [torch.as_tensor(x.copy(), dtype=torch.float32, device=device)
            for x in (state, action, target)]


def load_learned(checkpoint_path, device="cpu"):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = LearnedDynamics(checkpoint["kind"], checkpoint["normalization"],
                            checkpoint["nominal_parameters"], checkpoint["hidden_dim"],
                            checkpoint["hidden_layers"]).float().to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint


def train_one(kind, seed, config, train, validation, normalization, parameters, destination):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = train[0].device
    settings, architecture = config["training"], config["model"]
    model = LearnedDynamics(kind, normalization, parameters, architecture["hidden_dim"],
                            architecture["hidden_layers"]).float().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"],
                                  weight_decay=settings["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=settings["epochs"])
    generator = torch.Generator(device=device).manual_seed(seed)
    directory = destination / f"{kind}_seed{seed}"
    directory.mkdir()
    writer = SummaryWriter(str(directory / "tensorboard"))
    best, best_epoch, stale, history = math.inf, 0, 0, []
    started = time.perf_counter()
    x, u, y = train
    vx, vu, vy = validation
    for epoch in range(1, settings["epochs"]+1):
        epoch_start = time.perf_counter()
        model.train()
        order = torch.randperm(len(x), generator=generator, device=device)
        total = torch.zeros((), device=device)
        for indices in order.split(settings["batch_size"]):
            prediction = model(x[indices], u[indices])
            loss = ((prediction-y[indices])/model.target_std).square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), settings["gradient_clip_norm"])
            optimizer.step()
            total += loss.detach()*len(indices)
        model.eval()
        with torch.inference_mode():
            validation_loss = float((((model(vx, vu)-vy)/model.target_std).square().mean()).cpu())
        train_loss = float((total/len(x)).cpu())
        if not math.isfinite(validation_loss) or not math.isfinite(train_loss):
            raise RuntimeError(f"Non-finite loss: {kind}/{seed}/{epoch}")
        record = {"epoch": epoch, "train_normalized_acceleration_mse": train_loss,
                  "validation_normalized_acceleration_mse": validation_loss,
                  "learning_rate": optimizer.param_groups[0]["lr"],
                  "epoch_seconds": time.perf_counter()-epoch_start}
        history.append(record)
        writer.add_scalar("loss/train", train_loss, epoch)
        writer.add_scalar("loss/validation", validation_loss, epoch)
        if validation_loss < best:
            improvement = best-validation_loss
            best, best_epoch = validation_loss, epoch
            stale = 0 if improvement > 1e-6 else stale+1
            checkpoint = {
                "schema_version": 1, "kind": kind, "seed": seed, "best_epoch": epoch,
                "best_validation_loss": best, "hidden_dim": architecture["hidden_dim"],
                "hidden_layers": architecture["hidden_layers"],
                "nominal_parameters": parameters,
                "normalization": {k: v.detach().cpu() for k, v in normalization.items()},
                "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "input_description": "sin/cos(q1,q2), dq1,dq2, torque1,torque2; no hidden physics",
                "target_description": "Instantaneous acceleration (rad/s^2)",
                "train_samples": len(x),
            }
            torch.save(checkpoint, directory / "best.pt")
        else:
            stale += 1
        scheduler.step()
        if epoch == 1 or epoch % 10 == 0:
            print(f"{kind} seed={seed} epoch={epoch}/{settings['epochs']} "
                  f"train={train_loss:.6f} val={validation_loss:.6f} best={best:.6f}", flush=True)
        if stale >= settings["early_stopping_patience"]:
            print(f"{kind} seed={seed}: early stop at epoch {epoch}", flush=True)
            break
    writer.close()
    (directory / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    return {"kind": kind, "seed": seed, "checkpoint": f"{directory.name}/best.pt",
            "best_epoch": best_epoch, "epochs_run": len(history),
            "best_validation_normalized_acceleration_mse": best,
            "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "elapsed_seconds": time.perf_counter()-started}


def train_suite(config, dataset, destination, device):
    dataset, destination = Path(dataset).resolve(), Path(destination).resolve()
    settings = config["training"]
    if (settings["epochs"] < 1 or settings["batch_size"] < 1
            or not settings["seeds"] or len(set(settings["seeds"])) != len(settings["seeds"])):
        raise ValueError("Positive epoch/batch counts and unique training seeds are required")
    train = tensors(read_split(dataset, "train"), device)
    validation = tensors(read_split(dataset, "validation"), device)
    normalization = fit_normalization(*train)
    data_config = yaml.safe_load((dataset / "config.yaml").read_text(encoding="utf-8"))
    sim = data_config["simulation"]
    parameters = nominal_parameters(dataset / "model.xml", sim["nominal_payload_kg"],
                                     sim["nominal_joint_damping"])
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    (destination / "dataset_manifest.json").write_bytes((dataset / "manifest.json").read_bytes())
    (destination / "dataset_config.yaml").write_bytes((dataset / "config.yaml").read_bytes())
    (destination / "model.xml").write_bytes((dataset / "model.xml").read_bytes())
    torch.save({k: v.detach().cpu() for k, v in normalization.items()}, destination / "normalization.pt")
    source_dir = destination / "source"
    source_dir.mkdir()
    for name in ("dynamics.py", "training.py", "evaluation.py"):
        (source_dir / name).write_bytes((Path(__file__).parent / name).read_bytes())
    report = {
        "status": "training", "dataset": str(dataset),
        "dataset_manifest_sha256": file_hash(dataset / "manifest.json"),
        "train_samples": len(train[0]), "validation_samples": len(validation[0]),
        "normalization_fit_split": "train only", "selection_split": "validation only",
        "device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "torch": str(torch.__version__),
        "packages": {p: importlib.metadata.version(p) for p in ("numpy", "mujoco", "torch")},
        "nominal_parameters": parameters, "models": [],
        "source_sha256": {name: file_hash(Path(__file__).parent / name)
                          for name in ("dynamics.py", "training.py", "evaluation.py")},
        "protocol": "Both networks fit identical instantaneous-acceleration labels, input encoding, "
                    "train-only scales, minibatch ordering, architecture and optimization budget. "
                    "Residual output adds nominal analytic acceleration. Test/OOD data is not used "
                    "for optimization, early stopping or checkpoint selection.",
    }
    report_path = destination / "training.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for kind in ("mlp", "residual"):
        for seed in settings["seeds"]:
            report["models"].append(train_one(kind, seed, config, train, validation,
                                             normalization, parameters, destination))
            report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    report["status"] = "training_complete"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
