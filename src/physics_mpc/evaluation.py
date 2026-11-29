"""Evaluate frozen models on identical held-out actions without teacher forcing."""

import csv
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from physics_mpc.collection import file_hash
from physics_mpc.dynamics import NominalDynamics, rk4_step
from physics_mpc.training import load_learned, read_split, tensors

KINDS = ("physics", "mlp", "residual")
EVAL_SPLITS = ("test", "ood_payload", "ood_damping", "ood_joint")
LABELS = {"physics": "Nominal physics", "mlp": "MLP", "residual": "Physics + residual"}


def endpoint_metrics(prediction, truth, alive):
    valid = alive & np.isfinite(prediction).all(axis=-1)
    error = prediction[valid].astype(np.float64)-truth[valid].astype(np.float64)
    q = float(np.sqrt(np.mean(error[:, :2]**2))) if len(error) else None
    v = float(np.sqrt(np.mean(error[:, 2:]**2))) if len(error) else None
    return {"position_rmse_rad": q if valid.all() else None,
            "velocity_rmse_rad_s": v if valid.all() else None,
            "finite_only_position_rmse_rad": q,
            "finite_only_velocity_rmse_rad_s": v,
            "valid_fraction": float(valid.mean()), "diverged_windows": int((~valid).sum()),
            "windows": len(valid)}


@torch.inference_mode()
def evaluate_model(model, arrays, config, simulation, device):
    model.eval()
    x, u, y = tensors(arrays, device)
    acceleration_error = (model(x, u)-y).double()
    acceleration_rmse = float(acceleration_error.square().mean().sqrt().cpu())
    per_joint = acceleration_error.square().mean(0).sqrt().cpu().tolist()
    horizons = sorted(set(config["evaluation"]["rollout_steps"]))
    stride = config["evaluation"]["rollout_start_stride"]
    steps = arrays["actions"].shape[1]
    if not horizons or min(horizons) < 1 or max(horizons) > steps or stride < 1:
        raise ValueError("Invalid evaluation horizons or stride")
    starts = np.arange(0, steps-max(horizons)+1, stride)
    episodes = np.repeat(np.arange(len(arrays["states"])), len(starts))
    offsets = np.tile(starts, len(arrays["states"]))
    state = torch.tensor(arrays["states"][episodes, offsets], dtype=torch.float32, device=device)
    actions = torch.tensor(arrays["actions"], dtype=torch.float32, device=device)
    ep, off = torch.tensor(episodes, device=device), torch.tensor(offsets, device=device)
    alive = torch.ones(len(state), dtype=torch.bool, device=device)
    ratio = simulation["control_dt"]/simulation["timestep"]
    if not np.isclose(ratio, round(ratio)):
        raise ValueError("Control timestep must be an integer multiple of RK4 timestep")
    metrics = {}
    sample = [state[0].cpu().numpy().copy()]
    for step in range(1, max(horizons)+1):
        state = rk4_step(model, state, actions[ep, off+step-1],
                          simulation["control_dt"], round(ratio))
        # No clipping of valid predictions; mark diverged windows and preserve failure counts.
        alive &= torch.isfinite(state).all(-1) & (state.abs().amax(-1) < 1e6)
        state = torch.where(alive[:, None], state, torch.zeros_like(state))
        sample.append(state[0].cpu().numpy().copy() if bool(alive[0]) else np.full(4, np.nan))
        if step in horizons:
            predicted = state.cpu().numpy()
            truth = arrays["states"][episodes, offsets+step]
            metrics[str(step)] = endpoint_metrics(predicted, truth, alive.cpu().numpy())
    return {"acceleration_rmse_rad_s2": acceleration_rmse,
            "acceleration_rmse_per_joint_rad_s2": per_joint,
            "horizons": metrics}, np.asarray(sample)


def statistic(values):
    valid = [value for value in values if value is not None and np.isfinite(value)]
    return {"mean": float(np.mean(valid)) if len(valid) == len(values) and valid else None,
            "std": float(np.std(valid, ddof=1)) if len(valid) == len(values) and len(valid) > 1
            else (0.0 if len(valid) == 1 and len(values) == 1 else None),
            "n": len(values), "complete_runs": len(valid)}


def aggregate_results(rows, horizons):
    result = []
    for split in EVAL_SPLITS:
        for kind in KINDS:
            subset = [row for row in rows if row["split"] == split and row["kind"] == kind]
            result.append({"split": split, "kind": kind,
                "acceleration_rmse_rad_s2": statistic([r["acceleration_rmse_rad_s2"] for r in subset]),
                "horizons": {str(h): {
                    "position_rmse_rad": statistic([r["horizons"][str(h)]["position_rmse_rad"]
                                                     for r in subset]),
                    "velocity_rmse_rad_s": statistic([r["horizons"][str(h)]["velocity_rmse_rad_s"]
                                                       for r in subset]),
                    "diverged_windows": sum(r["horizons"][str(h)]["diverged_windows"] for r in subset),
                } for h in horizons}})
    return result


def format_stat(value):
    if value["mean"] is None:
        return "diverged/incomplete"
    return f"{value['mean']:.5f}" + (f" ± {value['std']:.5f}" if value["n"] > 1 else " (fixed)")


def write_summary(destination, report, training):
    lines = ["# 三组动力学基线：离线预测结果", "",
             f"数据集：`{report['dataset']}`。训练样本 {training['train_samples']:,} 条，"
             f"验证样本 {training['validation_samples']:,} 条。",
             "", "纯物理模型固定、不训练；MLP 和物理＋残差各使用相同的随机种子、"
             "数据、网络规模和优化预算。均值 ± 标准差只表示训练种子的变化，"
             "不是置信区间。模型仅依据验证集加速度损失选取检查点。", "",
             "加速度指标使用全部测试状态；滚动预测使用共同的轨迹内起点，"
             "每步只输入模型预测状态和已记录动作，不使用未来真实状态。"
             "RK4 步长与仿真相同，位置和速度分开计量。", "",
             "| 数据分组 | 模型 | 加速度 RMSE (rad/s²) | 1步位置 RMSE (rad) | "
             "10步位置 RMSE (rad) | 50步位置 RMSE (rad) | 50步速度 RMSE (rad/s) |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for row in report["aggregate"]:
        h = row["horizons"]
        lines.append(f"| {row['split']} | {LABELS[row['kind']]} | "
            f"{format_stat(row['acceleration_rmse_rad_s2'])} | "
            + " | ".join(format_stat(h[str(step)]["position_rmse_rad"]) for step in (1, 10, 50))
            + f" | {format_stat(h['50']['velocity_rmse_rad_s'])} |")
    lines.extend(["", "## 验证集选模记录", "",
                  "| 模型 | 种子 | 最佳轮次 | 实际训练轮次 | 验证归一化加速度 MSE |", "|---|---:|---:|---:|---:|"])
    for model in training["models"]:
        lines.append(f"| {model['kind']} | {model['seed']} | {model['best_epoch']} | "
                     f"{model['epochs_run']} | {model['best_validation_normalized_acceleration_mse']:.6f} |")
    lines.extend(["", "## 适用范围", "",
                  "- 本轮是同一仿真器内的低维状态预测，不包含视觉、接触、测量噪声或真实机器人。",
                  "- OOD 三组与 test 成对共享初始状态和激励种子，不能视为独立随机数据集。",
                  "- 多步评测重放已有动作序列，尚未验证闭环 MPC 的控制成功率或实时性。",
                  "- 物理参数未作为学习模型输入；同一状态和动作可能对应不同实际动力学。",
                  "- 尚未做不同训练数据量的消融，本轮只使用完整训练集。",
                  "- 发散窗口不被静默删除：只要存在发散，相应整体 RMSE 不报告为有效数值。",
                  "", "图表：`comparison.png`、`training_curves.png`。逐种子明细见 "
                  "`evaluation.json` 和 `metrics.csv`，权重位于各模型种子目录的 `best.pt`。", ""])
    (destination / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def make_plots(destination, report, training):
    os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[2]/".cache/matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    horizon = str(max(report["horizons"]))
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, split in zip(axes.flat, EVAL_SPLITS, strict=True):
        subset = [r for r in report["aggregate"] if r["split"] == split]
        means = [r["horizons"][horizon]["position_rmse_rad"]["mean"] for r in subset]
        std = [r["horizons"][horizon]["position_rmse_rad"]["std"] for r in subset]
        ax.bar(np.arange(3), [v if v is not None else np.nan for v in means],
               yerr=[s if s is not None else 0 for s in std], capsize=4,
               color=["#74828f", "#de9446", "#258b79"])
        ax.set_xticks(np.arange(3), [LABELS[r["kind"]] for r in subset], fontsize=8)
        ax.set(title=split, ylabel=f"{horizon}-step position RMSE (rad)")
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle("Held-out open-loop prediction: same windows and recorded actions")
    fig.tight_layout()
    fig.savefig(destination/"comparison.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, kind in zip(axes, ("mlp", "residual"), strict=True):
        for record in training["models"]:
            if record["kind"] != kind:
                continue
            history = json.loads((destination/Path(record["checkpoint"]).parent/"history.json").read_text())
            epochs = [h["epoch"] for h in history]
            curve, = ax.plot(epochs, [h["validation_normalized_acceleration_mse"] for h in history],
                             label=f"val seed {record['seed']}")
            ax.plot(epochs, [h["train_normalized_acceleration_mse"] for h in history],
                    "--", color=curve.get_color(), alpha=0.5)
        ax.set(title=LABELS[kind], xlabel="Epoch", ylabel="Normalized acceleration MSE", yscale="log")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(destination/"training_curves.png", dpi=160)
    plt.close(fig)


def evaluate_suite(destination, device):
    destination = Path(destination).resolve()
    training = json.loads((destination/"training.json").read_text(encoding="utf-8"))
    if training["status"] != "training_complete":
        raise ValueError("Training suite is not complete")
    dataset = Path(training["dataset"])
    if file_hash(dataset/"manifest.json") != training["dataset_manifest_sha256"]:
        raise ValueError("Dataset manifest changed since training")
    config = yaml.safe_load((destination/"config.yaml").read_text(encoding="utf-8"))
    simulation = yaml.safe_load((destination/"dataset_config.yaml").read_text(encoding="utf-8"))["simulation"]
    horizons = sorted(set(config["evaluation"]["rollout_steps"]))
    report = {"status": "evaluating", "dataset": str(dataset), "horizons": horizons,
              "control_dt": simulation["control_dt"], "rk4_timestep": simulation["timestep"],
              "rollout_start_stride": config["evaluation"]["rollout_start_stride"],
              "protocol": "All acceleration samples; identical within-trajectory starts for horizons; "
                          "free-running predicted states and held recorded actions, no teacher forcing. "
                          "State magnitude >=1e6 or nonfinite values count as divergence. "
                          "Seed statistics use sample standard deviation; physics is fixed, evaluated once.",
              "runs": []}
    models = [{"kind": "physics", "seed": None, "checkpoint": None}, *training["models"]]
    started, samples = time.perf_counter(), {}
    for record in models:
        if record["kind"] == "physics":
            model = NominalDynamics(training["nominal_parameters"]).float().to(device)
        else:
            model, _ = load_learned(destination/record["checkpoint"], device)
        for split in EVAL_SPLITS:
            arrays = read_split(dataset, split)
            metrics, sample = evaluate_model(model, arrays, config, simulation, device)
            row = {"kind": record["kind"], "seed": record["seed"], "split": split, **metrics}
            report["runs"].append(row)
            name = f"{record['kind']}_{record['seed']}_{split}"
            samples[name] = sample
            samples[f"truth_{split}"] = arrays["states"][0, :max(horizons)+1]
            print(f"Evaluated {name}: acc={row['acceleration_rmse_rad_s2']:.5f}, "
                  f"{max(horizons)}-step q RMSE="
                  f"{row['horizons'][str(max(horizons))]['position_rmse_rad']}", flush=True)
            (destination/"evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    report["aggregate"] = aggregate_results(report["runs"], horizons)
    report["elapsed_seconds"] = time.perf_counter()-started
    report["status"] = "complete"
    (destination/"evaluation.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    np.savez_compressed(destination/"rollout_examples.npz", **samples)
    with (destination/"metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["kind", "seed", "split", "horizon",
            "acceleration_rmse_rad_s2", "position_rmse_rad", "velocity_rmse_rad_s", "diverged_windows"])
        writer.writeheader()
        for row in report["runs"]:
            for horizon, metrics in row["horizons"].items():
                writer.writerow({"kind": row["kind"], "seed": row["seed"], "split": row["split"],
                    "horizon": horizon, "acceleration_rmse_rad_s2": row["acceleration_rmse_rad_s2"],
                    **{k: metrics[k] for k in ("position_rmse_rad", "velocity_rmse_rad_s", "diverged_windows")}})
    write_summary(destination, report, training)
    make_plots(destination, report, training)
    print(f"Evaluation complete: {destination/'summary.md'}", flush=True)
    return report
