"""Audit saved closed-loop episodes, write comparison plots and a readable report."""

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
import yaml

from physics_mpc.arm import TwoLinkArm
from physics_mpc.collection import file_hash

ROOT = Path(__file__).resolve().parents[1]
LABELS = {"physics": "Nominal physics", "mlp": "MLP", "residual": "Physics + residual"}
COLORS = {"physics": "#74828f", "mlp": "#de9446", "residual": "#258b79"}


def audit(run, report, config):
    if report["status"] != "complete" or report["mode"] != "formal":
        raise ValueError("Only a complete formal run can be selected")
    conditions = config["conditions"]
    expected = len(conditions)*len(config["task_seeds"])*(1+2*len(config["training_seeds"]))
    if len(report["episodes"]) != expected:
        raise ValueError("Missing closed-loop episodes")
    training_run = Path(report["training_run"])
    verification = json.loads((training_run/"verification.json").read_text())
    if file_hash(training_run/"verification.json") != report["training_verification_sha256"]:
        raise ValueError("Training verification changed")
    training = json.loads((training_run/"training.json").read_text())
    expected_weights = {(r["kind"], r["seed"]): r["sha256"] for r in verification["checkpoints"]}
    for model in training["models"]:
        if file_hash(training_run/model["checkpoint"]) != expected_weights[(model["kind"], model["seed"])]:
            raise ValueError("Frozen model checkpoint changed")
    for name, digest in report["source_sha256"].items():
        if file_hash(run/"source"/name) != digest:
            raise ValueError("Controller source snapshot changed")
    paired, physics, keys = {}, {}, set()
    replayed, control_updates, misses = 0, 0, 0
    for row in report["episodes"]:
        key = (row["condition"], row["task_seed"], row["kind"], row["model_seed"])
        if key in keys:
            raise ValueError("Duplicate episode")
        keys.add(key)
        path = run/row["file"]
        if file_hash(path) != row["sha256"]:
            raise ValueError(f"Episode hash mismatch: {path}")
        with np.load(path, allow_pickle=False) as archive:
            data = {name: archive[name] for name in archive.files}
        state, action, reference = data["states"], data["actions"], data["reference_states"]
        if len(state) != len(action)+1:
            raise ValueError("State/action alignment mismatch")
        if np.max(np.abs(action)) > config["planner"]["torque_limit"]+1e-10:
            raise ValueError("Torque constraint violation")
        np.testing.assert_allclose(data["time"], np.arange(len(state))*config["control_dt"])
        task = row["task_seed"]
        if task in paired:
            np.testing.assert_array_equal(state[0], paired[task][0])
            np.testing.assert_array_equal(reference, paired[task][1][:len(reference)])
        else:
            paired[task] = (state[0].copy(), reference.copy())
        case = (row["condition"], task)
        if case in physics:
            if physics[case] != (row["payload_kg"], row["damping"]):
                raise ValueError("Physical parameters differ between models in paired case")
        else:
            physics[case] = (row["payload_kg"], row["damping"])
        if row["completed"]:
            qrmse = float(np.sqrt(np.mean((state[:, :2]-reference[:, :2])**2)))
            np.testing.assert_allclose(qrmse, row["position_rmse_rad"], rtol=1e-12)
            maximum = float(np.max(np.abs(state[:, :2]-reference[:, :2])))
            success = qrmse <= config["success"]["position_rmse_rad"] \
                and maximum <= config["success"]["maximum_position_error_rad"]
            if bool(success) != row["success"]:
                raise ValueError("Success classification mismatch")
        latency = data["latency_ms"]
        if not np.isfinite(latency).all() or np.min(latency) <= 0:
            raise ValueError("Invalid timing data")
        np.testing.assert_allclose(latency.mean(), row["latency_mean_ms"])
        control_updates += len(action)
        misses += int(np.sum(latency > config["control_dt"]*1000))
        plant = TwoLinkArm(run/"model.xml", row["payload_kg"], row["damping"], config["control_dt"])
        for step in sorted({0, len(action)//2, len(action)-1}):
            plant.reset(state[step])
            np.testing.assert_allclose(plant.step(action[step]), state[step+1], atol=1e-10, rtol=1e-10)
            replayed += 1
    for task in config["task_seeds"]:
        nominal = physics[("test", task)]
        if physics[("ood_payload", task)][1] != nominal[1] \
                or physics[("ood_damping", task)][0] != nominal[0]:
            raise ValueError("Single-parameter OOD pairing mismatch")
    for aggregate in report["aggregate"]:
        rows = [r for r in report["episodes"] if r["kind"] == aggregate["kind"]
                and r["condition"] == aggregate["condition"]]
        means = []
        for seed in dict.fromkeys(r["model_seed"] for r in rows):
            values = [r["position_rmse_rad"] for r in rows if r["model_seed"] == seed]
            means.append(np.mean(values) if all(v is not None for v in values) else None)
        if all(v is not None for v in means):
            np.testing.assert_allclose(np.mean(means), aggregate["position_rmse_rad"])
            np.testing.assert_allclose(np.std(means, ddof=1) if len(means) > 1 else 0,
                                       aggregate["position_rmse_seed_std"])
        elif aggregate["position_rmse_rad"] is not None:
            raise ValueError("Failed episodes silently excluded")
    result = {"passed": True, "episodes": len(keys), "control_updates": control_updates,
              "replayed_plant_transitions": replayed, "deadline_misses": misses,
              "deadline_miss_fraction": misses/control_updates,
              "paired_initial_states_references_and_physics_verified": True,
              "frozen_weights_and_source_hashes_verified": True,
              "torque_constraints_and_metrics_verified": True,
              "model_seed_aggregation_verified": True}
    (run/"verification.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def figures(run, report, config):
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT/".cache/matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, condition in zip(axes.flat, config["conditions"], strict=True):
        rows = [r for r in report["aggregate"] if r["condition"] == condition]
        ax.bar(np.arange(3), [r["position_rmse_rad"] if r["position_rmse_rad"] is not None
                              else np.nan for r in rows],
               yerr=[r["position_rmse_seed_std"] or 0 for r in rows], capsize=4,
               color=[COLORS[r["kind"]] for r in rows])
        ax.set_xticks(np.arange(3), [LABELS[r["kind"]] for r in rows], fontsize=8)
        ax.set(title=condition, ylabel="Closed-loop position RMSE (rad)")
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle("Paired local-linear MPC: 5 reference tasks; frozen learned models")
    fig.tight_layout()
    fig.savefig(run/"comparison.png", dpi=160)
    plt.close(fig)
    task = config["task_seeds"][0]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for column, condition in enumerate(("test", "ood_joint")):
        for kind in ("physics", "mlp", "residual"):
            row = next(r for r in report["episodes"] if r["kind"] == kind
                       and r["condition"] == condition and r["task_seed"] == task
                       and r["model_seed"] in (None, 42))
            with np.load(run/row["file"], allow_pickle=False) as data:
                for joint in range(2):
                    axes[joint, column].plot(data["time"], data["states"][:, joint],
                                             label=LABELS[kind], color=COLORS[kind])
                    if kind == "physics":
                        axes[joint, column].plot(data["time"], data["reference_states"][:, joint],
                                                 "k--", label="Reference", linewidth=1)
        for joint in range(2):
            axes[joint, column].set(title=f"{condition} / joint {joint+1}",
                                    xlabel="Simulation time (s)", ylabel="Position (rad)")
            axes[joint, column].legend(fontsize=7)
    fig.suptitle(f"Example task {task}; learned-model seed 42 (not best-seed selection)")
    fig.tight_layout()
    fig.savefig(run/"tracking_examples.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for kind in ("physics", "mlp", "residual"):
        rows = [r for r in report["aggregate"] if r["kind"] == kind]
        axes[0].plot(config["conditions"], [r["latency_p95_ms"] for r in rows], "o-",
                     label=LABELS[kind], color=COLORS[kind])
        axes[1].plot(config["conditions"], [100*r["deadline_miss_fraction"] for r in rows], "o-",
                     label=LABELS[kind], color=COLORS[kind])
    axes[0].axhline(config["control_dt"]*1000, linestyle="--", color="black", label="Control budget")
    axes[0].set(ylabel="P95 full solve latency (ms)")
    axes[1].set(ylabel="Solves exceeding control budget (%)")
    for ax in axes:
        ax.legend(fontsize=7)
        ax.tick_params(axis="x", labelrotation=15)
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(run/"latency.png", dpi=160)
    plt.close(fig)


def summary(run, report, config, verification):
    lines = ["# 冻结动力学模型的 MPC 闭环实验", "",
        f"完成 {verification['episodes']} 次、{verification['control_updates']:,} 个控制更新。"
        f"每次 {config['duration_seconds']} 秒，控制周期 {config['control_dt']*1000:g}ms，"
        f"预测 {config['planner']['horizon']} 步（{config['planner']['horizon']*config['control_dt']:.2f} 秒）。", "",
        "本轮使用**局部线性化 MPC**：每个控制周期在实测状态和上一力矩处重新线性化冻结的"
        "加速度模型，精确离散化该局部仿射系统，将未来轨迹代价凝聚为凸二次规划，"
        "用直接线性求解/主动集方法处理 ±8 N·m 约束，只执行第一步动作。"
        "不是在整个预测时域内精确滚动原始非线性模型的非线性 MPC。", "",
        "三个模型共用代价、预测范围、约束和优化器，权重没有更新。常规与三组域外条件"
        "使用同样的 5 条新正弦目标轨迹和初始状态。每组学习模型使用种子 42/43/44，"
        "固定物理模型只运行一次。物理参数在单次实验内不变，并未提供给控制器。", "",
        "## 跟踪与求解结果", "",
        "每个训练种子先在 5 个任务上平均，再报告 3 个训练种子的均值与样本标准差。"
        "固定模型报告 5 个任务的均值，无训练种子标准差；误差棒不是置信区间。", "",
        "| 条件 | 模型 | 位置 RMSE (rad) | 成功率 | 力矩 RMS (N·m) | 平均求解 ms | P95 ms | 超20ms比例 | QP收敛率 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in report["aggregate"]:
        rmse = f"{row['position_rmse_rad']:.6f}" if row["position_rmse_rad"] is not None else "未完成"
        if row["kind"] != "physics" and row["position_rmse_rad"] is not None:
            rmse += f" ± {row['position_rmse_seed_std']:.6f}"
        lines.append(f"| {row['condition']} | {LABELS[row['kind']]} | {rmse} | "
            f"{row['success_fraction']:.0%} | {row['torque_rms_nm']:.4f} | "
            f"{row['latency_mean_ms']:.3f} | {row['latency_p95_ms']:.3f} | "
            f"{row['deadline_miss_fraction']:.3%} | {row['optimizer_success_fraction']:.1%} |")
    lines.extend(["", "成功预先定义为：完整运行、全程位置 RMSE ≤0.1 rad、任一关节的最大位置误差 ≤0.35 rad。"
        "初始状态在目标初始状态附近随机扰动 ±0.03；这是平滑轨迹跟踪，未覆盖大幅到达或接触任务。", "",
        "## 模型近似与适用范围", "",
        "- 真实环境用 MuJoCo RK4 2ms 积分；规划使用当前局部仿射近似，反馈每 20ms 更新。",
        "- `integration_audits` 比较局部近似与原始非线性模型的单步差异，包含 ±8 N·m 的"
        "压力输入。有限性检查通过不代表二者等价；近似误差已逐模型保留。",
        "- 计时包含模型线性化、矩阵构造、优化、动作提取；控制器构建和 3 次预热另列，未计入稳定期求解统计。",
        "- 这是离线闭环仿真：求解时暂停仿真时间，未注入计算延迟。耗时结果属于当前机器实测，"
        "不构成硬实时保证，也未验证真实机器人。",
        "- 使用完整状态和未来参考，未加入传感噪声、接触或瞬时负载切换。",
        "- 动力学权重保持冻结；没有基于正式闭环结果重新选模或调参。", "",
        "- 开发阶段修复过 QP 求解器收敛问题，诊断试运行包含与最终结果重合的任务。"
        "模型、代价和预测时域没有根据跟踪成绩调整；本轮属于工程基线，不声称预注册盲测。",
        "- 本轮已执行力矩没有触及饱和边界，不能据此推断饱和或大扰动条件下的控制表现。",
        "",
        "## 核查与文件", "",
        f"已核查全部文件哈希、配对条件、力矩约束和指标，重放 {verification['replayed_plant_transitions']} 个"
        f"真实环境状态转移。总共记录 {verification['deadline_misses']} 次超过 20ms 的求解。", "",
        "`episodes/` 保存所有状态、参考、动作、逐步耗时、优化器状态和 KKT 梯度残差；"
        "`results.json` 保存明细与分组统计，`verification.json` 保存核查结论。", "",
        "图表：`comparison.png`、`tracking_examples.png`、`latency.png`。"
        "可选视频 `tracking_demo.mp4` 重放 task 7001、联合域外条件和学习模型种子42的保存状态，"
        "红球为参考关节姿态对应的末端位置。", ""])
    (run/"summary.md").write_text("\n".join(lines), encoding="utf-8")
    fields = ["condition", "kind", "position_rmse_rad", "position_rmse_seed_std", "success_fraction",
              "torque_rms_nm", "latency_mean_ms", "latency_p95_ms", "deadline_miss_fraction",
              "optimizer_success_fraction"]
    with (run/"metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(report["aggregate"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    report = json.loads((run/"results.json").read_text(encoding="utf-8"))
    config = yaml.safe_load((run/"config.yaml").read_text(encoding="utf-8"))
    verification = audit(run, report, config)
    summary(run, report, config, verification)
    figures(run, report, config)
    (ROOT/"outputs/mpc/current.json").write_text(json.dumps({"path": str(run.relative_to(ROOT)),
        "summary": str((run/"summary.md").relative_to(ROOT)), "verified": True}, indent=2), encoding="utf-8")
    print(json.dumps(verification, indent=2))
    print(f"Report: {run/'summary.md'}")


if __name__ == "__main__":
    main()
