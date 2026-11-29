"""Paired closed-loop simulation with frozen models and explicit runtime accounting."""

import importlib.metadata
import json
import os
import platform
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import torch
import yaml

from physics_mpc.arm import TwoLinkArm
from physics_mpc.collection import file_hash, physical_parameters
from physics_mpc.dynamics import NominalDynamics, rk4_step
from physics_mpc.mpc import CEMMPC, LinearizedMPC
from physics_mpc.training import load_learned, read_split


def reference_case(config, task_seed):
    rng = np.random.default_rng(np.random.SeedSequence([config["seed"], task_seed, 1]))
    steps = round(config["duration_seconds"]/config["control_dt"])
    t = np.arange(steps+config["planner"]["horizon"]+1)*config["control_dt"]
    amplitude = rng.uniform(0.35, 0.5, 2)
    omega = 2*np.pi*rng.uniform(0.18, 0.32, 2)
    phase = rng.uniform(-np.pi, np.pi, 2)
    offset = rng.uniform(-0.1, 0.1, 2)
    angles = t[:, None]*omega+phase
    reference = np.c_[offset+amplitude*np.sin(angles), amplitude*omega*np.cos(angles)]
    initial = reference[0]+rng.uniform(-0.03, 0.03, 4)
    planner_seed = int(np.random.SeedSequence([config["seed"], task_seed, 33]).generate_state(1, np.uint64)[0])
    return reference, initial, planner_seed


def get_model(record, training, training_run):
    if record["kind"] == "physics":
        return NominalDynamics(training["nominal_parameters"]).float()
    model, _ = load_learned(training_run/record["checkpoint"], "cpu")
    return model


@torch.inference_mode()
def integration_audit(model, dataset, planner_substeps, dt):
    data = read_split(dataset, "validation")
    states = data["states"][:, :-1].reshape(-1, 4)[::20]
    actions = data["actions"].reshape(-1, 2)[::20]
    random_actions = np.random.default_rng(12345).uniform(-8, 8, actions.shape)
    x = torch.tensor(np.r_[states, states], dtype=torch.float32)
    u = torch.tensor(np.r_[actions, random_actions], dtype=torch.float32)
    reference = rk4_step(model, x, u, dt, 10)
    approximation = rk4_step(model, x, u, dt, planner_substeps)
    error = (approximation-reference).double().numpy()
    result = {"samples": len(x), "planning_substeps": planner_substeps,
              "reference_substeps": 10,
              "position_rmse_rad": float(np.sqrt(np.mean(error[:, :2]**2))),
              "velocity_rmse_rad_s": float(np.sqrt(np.mean(error[:, 2:]**2))),
              "maximum_position_error_rad": float(np.max(np.abs(error[:, :2]))),
              "maximum_velocity_error_rad_s": float(np.max(np.abs(error[:, 2:]))),
              "protocol": "Validation states: half recorded controls, half fixed-seed uniform ±8 N m."}
    result["passed"] = bool(np.isfinite(error).all()
        and result["position_rmse_rad"] <= 2e-4 and result["velocity_rmse_rad_s"] <= 0.02
        and result["maximum_position_error_rad"] <= 0.005
        and result["maximum_velocity_error_rad_s"] <= 0.5)
    return result


@torch.inference_mode()
def linearization_audit(model, dataset, settings, dt):
    data = read_split(dataset, "validation")
    x = data["states"][:, :-1].reshape(-1, 4)[::157]
    actions = data["actions"].reshape(-1, 2)[::157]
    previous = np.concatenate((np.zeros_like(data["actions"][:, :1]), data["actions"][:, :-1]), axis=1)
    previous = previous.reshape(-1, 2)[::157]
    candidates = np.r_[actions, np.random.default_rng(12345).uniform(-8, 8, actions.shape)]
    states, centers = np.r_[x, x], np.r_[previous, previous]
    controller = LinearizedMPC(model, settings, dt)
    predictions = []
    for state, center, action in zip(states, centers, candidates, strict=True):
        ad, bd, offset = controller.linearize(state, center)
        predictions.append(ad@state+bd@action+offset)
    reference = rk4_step(model, torch.tensor(states), torch.tensor(candidates), dt, 10).numpy()
    error = np.asarray(predictions)-reference
    return {"samples": len(states), "passed": bool(np.isfinite(error).all()),
            "position_rmse_rad": float(np.sqrt(np.mean(error[:, :2]**2))),
            "velocity_rmse_rad_s": float(np.sqrt(np.mean(error[:, 2:]**2))),
            "maximum_position_error_rad": float(np.max(np.abs(error[:, :2]))),
            "maximum_velocity_error_rad_s": float(np.max(np.abs(error[:, 2:]))),
            "protocol": "Local affine model centered on validation states and previous controls; "
                "half candidate controls recorded, half uniform ±8 N m; compared to nonlinear model "
                "RK4 2ms. This reports approximation error, not an equivalence claim. "
                "Pass criterion is finite output; controller quality is evaluated in closed loop."}


def episode(controller, model_path, physics, config, reference, initial, planner_seed):
    plant = TwoLinkArm(model_path, physics[0], physics[1], config["control_dt"])
    state = plant.reset(initial)
    controller.reset(planner_seed)
    steps = round(config["duration_seconds"]/config["control_dt"])
    states, actions, diagnostics = [state], [], []
    failure = None
    for step in range(steps):
        future = reference[step+1:step+1+controller.horizon]
        action, diagnostic = controller.act(state, future)
        state = plant.step(action)
        states.append(state)
        actions.append(action)
        diagnostics.append(diagnostic)
        if (not np.isfinite(state).all()
            or np.max(np.abs(state[:2])) > config["success"]["divergence_position_rad"]
            or np.max(np.abs(state[2:])) > config["success"]["divergence_velocity_rad_s"]):
            failure = "plant_state_diverged"
            break
    arrays = {"states": np.asarray(states), "actions": np.asarray(actions),
              "reference_states": reference[:len(states)],
              "time": np.arange(len(states))*config["control_dt"],
              "latency_ms": np.asarray([d["latency_ms"] for d in diagnostics]),
              "predicted_cost": np.asarray([d["predicted_cost"] for d in diagnostics]),
              "invalid_candidates": np.asarray([d["invalid_candidates"] for d in diagnostics]),
              "fallback": np.asarray([d["fallback"] for d in diagnostics])}
    if "optimizer_success" in diagnostics[0]:
        for key in ("optimizer_success", "optimizer_status", "optimizer_iterations", "projected_gradient_inf",
                    "linearization_ms", "optimization_ms"):
            arrays[key] = np.asarray([d[key] for d in diagnostics])
    error = arrays["states"]-arrays["reference_states"]
    qrmse = float(np.sqrt(np.mean(error[:, :2]**2))) if np.isfinite(error).all() else None
    vrmse = float(np.sqrt(np.mean(error[:, 2:]**2))) if np.isfinite(error).all() else None
    maximum = float(np.max(np.abs(error[:, :2]))) if np.isfinite(error).all() else None
    latency = arrays["latency_ms"]
    metrics = {"completed": failure is None, "failure": failure, "completed_steps": len(actions),
               "position_rmse_rad": qrmse if failure is None else None,
               "velocity_rmse_rad_s": vrmse if failure is None else None,
               "partial_position_rmse_rad": qrmse,
               "maximum_position_error_rad": maximum,
               "torque_rms_nm": float(np.sqrt(np.mean(arrays["actions"]**2))),
               "torque_delta_rms_nm": float(np.sqrt(np.mean(np.diff(arrays["actions"], axis=0)**2)))
                                        if len(actions) > 1 else 0.0,
               "torque_saturation_fraction": float(np.mean(np.abs(arrays["actions"])
                                                    >= config["planner"]["torque_limit"]-1e-5)),
               "latency_mean_ms": float(np.mean(latency)),
               "latency_p95_ms": float(np.quantile(latency, 0.95)),
               "deadline_miss_fraction": float(np.mean(latency > config["control_dt"]*1000)),
               "fallback_steps": int(arrays["fallback"].sum()),
               "success": bool(failure is None and qrmse is not None
                    and qrmse <= config["success"]["position_rmse_rad"]
                    and maximum <= config["success"]["maximum_position_error_rad"])}
    metrics["optimizer_success_fraction"] = float(arrays["optimizer_success"].mean()) \
        if "optimizer_success" in arrays else None
    return arrays, metrics


def aggregate(rows, destination):
    summaries = []
    for condition in dict.fromkeys(r["condition"] for r in rows):
        for kind in ("physics", "mlp", "residual"):
            group = [r for r in rows if r["condition"] == condition and r["kind"] == kind]
            seed_means = []
            for seed in dict.fromkeys(r["model_seed"] for r in group):
                values = [r["position_rmse_rad"] for r in group if r["model_seed"] == seed]
                seed_means.append(float(np.mean(values)) if all(v is not None for v in values) else None)
            complete = all(v is not None for v in seed_means)
            latencies, optimizer_success, iterations = [], [], []
            for row in group:
                with np.load(destination/row["file"], allow_pickle=False) as data:
                    latencies.append(data["latency_ms"])
                    if "optimizer_success" in data:
                        optimizer_success.append(data["optimizer_success"])
                        iterations.append(data["optimizer_iterations"])
            latency = np.concatenate(latencies)
            summaries.append({"condition": condition, "kind": kind, "episodes": len(group),
                "model_seeds": len(seed_means),
                "position_rmse_rad": float(np.mean(seed_means)) if complete else None,
                "position_rmse_seed_std": float(np.std(seed_means, ddof=1))
                    if complete and len(seed_means) > 1 else (0.0 if complete else None),
                "success_fraction": sum(r["success"] for r in group)/len(group),
                "completed_fraction": sum(r["completed"] for r in group)/len(group),
                "torque_rms_nm": float(np.mean([r["torque_rms_nm"] for r in group])),
                "latency_mean_ms": float(latency.mean()),
                "latency_p95_ms": float(np.quantile(latency, 0.95)),
                "deadline_miss_fraction": float(np.mean(latency > group[0]["control_dt"]*1000)),
                "fallback_steps": sum(r["fallback_steps"] for r in group),
                "optimizer_success_fraction": float(np.concatenate(optimizer_success).mean())
                    if optimizer_success else None,
                "optimizer_iterations_mean": float(np.concatenate(iterations).mean())
                    if iterations else None})
    return summaries


def run_suite(config, training_run, destination, development=False):
    training_run, destination = Path(training_run).resolve(), Path(destination).resolve()
    training = json.loads((training_run/"training.json").read_text(encoding="utf-8"))
    verification = json.loads((training_run/"verification.json").read_text(encoding="utf-8"))
    if training["status"] != "training_complete" or not verification["passed"]:
        raise ValueError("A completed and verified frozen-model run is required")
    dataset = Path(training["dataset"])
    data_config = yaml.safe_load((dataset/"config.yaml").read_text(encoding="utf-8"))
    if not np.isclose(config["control_dt"], data_config["simulation"]["control_dt"]):
        raise ValueError("Control period must match dataset/model period")
    ratio = config["duration_seconds"]/config["control_dt"]
    if ratio < 1 or not np.isclose(ratio, round(ratio)):
        raise ValueError("Duration must be a positive integer number of control steps")
    if config["planner"]["method"] not in ("local_linear_qp", "cem"):
        raise ValueError("Unsupported MPC method")
    expected = {(r["kind"], r["seed"]): r["sha256"] for r in verification["checkpoints"]}
    records = [{"kind": "physics", "seed": None, "checkpoint": None},
               *[r for r in training["models"] if r["seed"] in config["training_seeds"]]]
    if len(records) != 1+2*len(config["training_seeds"]):
        raise ValueError("Missing requested model checkpoints")
    for record in records[1:]:
        if file_hash(training_run/record["checkpoint"]) != expected[(record["kind"], record["seed"])]:
            raise ValueError("Frozen checkpoint hash mismatch")
    destination.mkdir(parents=True, exist_ok=False)
    (destination/"episodes").mkdir()
    (destination/"config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    source_dir = destination/"source"
    source_dir.mkdir()
    for name in ("mpc.py", "closed_loop.py"):
        (source_dir/name).write_bytes((Path(__file__).parent/name).read_bytes())
    (destination/"model.xml").write_bytes((dataset/"model.xml").read_bytes())
    report = {"status": "running", "mode": "development" if development else "formal",
        "created_at": datetime.now(timezone(timedelta(hours=8))).isoformat(),
        "training_run": str(training_run), "training_verification_sha256": file_hash(training_run/"verification.json"),
        "platform": platform.platform(), "processor": platform.processor(), "device": "cpu",
        "torch_threads": torch.get_num_threads(),
        "blas_thread_environment": {k: os.environ.get(k) for k in
                                    ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
        "inference_dtype": "float64" if config["planner"]["method"] == "local_linear_qp" else "float32",
        "packages": {p: importlib.metadata.version(p) for p in ("torch", "numpy", "mujoco", "scipy")},
        "control_dt": config["control_dt"], "model_weights_updated": False,
        "source_sha256": {name: file_hash(source_dir/name) for name in ("mpc.py", "closed_loop.py")},
        "protocol": "Paired new reference trajectories and initial states; identical optimizer settings, "
            "cost, warm-start/proposal initialization and limits. Full state feedback at each control step. "
            "Perfect state observation and future reference; static hidden physics within each episode. "
            "Plant: MuJoCo RK4 2ms. Planner method is explicit in planner.method. "
            "Offline closed-loop simulation pauses while solving: no computational delay is injected. "
            "All complete solves are timed, including noise generation and action extraction; "
            "Controller construction/three warm-up solves are excluded and reported separately.",
        "planner": config["planner"], "success_definition": config["success"],
        "integration_audits": [], "model_setup": [], "episodes": []}
    started = time.perf_counter()
    report_file = destination/"results.json"

    def save():
        report_file.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")

    save()
    # Audit every requested model before looking at formal closed-loop outcomes.
    for record in records:
        model = get_model(record, training, training_run)
        audit = (linearization_audit(model, dataset, config["planner"], config["control_dt"])
                 if config["planner"]["method"] == "local_linear_qp" else
                 integration_audit(model, dataset, config["planner"]["rk4_substeps"], config["control_dt"]))
        audit.update(kind=record["kind"], model_seed=record["seed"])
        report["integration_audits"].append(audit)
        save()
        print(f"Integration audit {record['kind']}/{record['seed']}: {audit}", flush=True)
        if not audit["passed"]:
            raise ValueError("Model approximation audit failed")
    for record in records:
        setup_started = time.perf_counter()
        model = get_model(record, training, training_run)
        controller_class = LinearizedMPC if config["planner"]["method"] == "local_linear_qp" else CEMMPC
        controller = controller_class(model, config["planner"], config["control_dt"])
        compile_seconds = time.perf_counter()-setup_started
        warmup_seconds = controller.warmup()
        report["model_setup"].append({"kind": record["kind"], "model_seed": record["seed"],
                                      "compile_seconds": compile_seconds, "warmup_seconds": warmup_seconds})
        for condition in config["conditions"]:
            for task_seed in config["task_seeds"]:
                reference, initial, planner_seed = reference_case(config, task_seed)
                physics_seed = int(np.random.SeedSequence([config["seed"], task_seed, 2]).generate_state(1, np.uint64)[0])
                physics = (0.1, 0.1) if development else physical_parameters(data_config["data"], condition, physics_seed)
                arrays, metrics = episode(controller, dataset/"model.xml", physics, config,
                                           reference, initial, planner_seed)
                name = f"{record['kind']}_{record['seed']}_{condition}_{task_seed}.npz"
                path = destination/"episodes"/name
                np.savez_compressed(path, **arrays)
                row = {"kind": record["kind"], "model_seed": record["seed"], "condition": condition,
                       "task_seed": task_seed, "planner_seed": planner_seed,
                       "payload_kg": physics[0], "damping": physics[1], "control_dt": config["control_dt"],
                       "file": f"episodes/{name}", "sha256": file_hash(path), **metrics}
                report["episodes"].append(row)
                save()
                print(f"Closed loop {name}: q RMSE={metrics['position_rmse_rad']}, "
                      f"latency={metrics['latency_mean_ms']:.1f}ms, success={metrics['success']}", flush=True)
    report["aggregate"] = aggregate(report["episodes"], destination)
    report["elapsed_seconds"] = time.perf_counter()-started
    report["status"] = "complete"
    save()
    return report
