# 三组动力学基线训练与评测

## 运行与产物

在 Test 中运行，默认读取 `data/current.json` 指向的已验收数据。新运行创建独立目录，既有目录不覆盖。

```powershell
# GPU：MLP 和物理＋残差各训练种子 42、43、44，然后评测三组基线
.\.venv\Scripts\python.exe scripts\train_baselines.py --device cuda

# 只训练，之后单独评测；替换为实际运行目录
.\.venv\Scripts\python.exe scripts\train_baselines.py --device cuda --skip-evaluation
.\.venv\Scripts\python.exe scripts\evaluate_baselines.py outputs\training\baselines_日期_时间

# 训练和评测完成后，审计归一化来源、验证集选模、代码/数据哈希与种子汇总
.\.venv\Scripts\python.exe scripts\verify_baselines.py outputs\training\baselines_日期_时间
```

完整流程成功后，`outputs/training/current.json` 记录最新完成运行。单轮检查、未完成训练不会更新该指针。只训练或单独重跑评测不会更新指针。

每次运行包含：

- `training.json`：实际设备、数据哈希、模型规模、最佳验证轮次、训练耗时和运行状态。
- `config.yaml`、`dataset_config.yaml`、`dataset_manifest.json`、`model.xml`：配置与数据出处快照。
- `source/`：本轮动力学、训练和评测代码快照。
- `normalization.pt`：只在训练集拟合的输入和目标尺度。
- `mlp_seed*/best.pt`、`residual_seed*/best.pt`：验证集损失最优权重，内含架构、尺度、名义物理常数和最佳轮次。
- 各种子目录的 `history.json` 和 `tensorboard/`：逐轮损失与日志。
- `evaluation.json`、`metrics.csv`、`summary.md`：逐种子和汇总评测结果。
- `verification.json`：独立审计脚本完成后保存的核查记录与各检查点 SHA256。
- `comparison.png`、`training_curves.png`、`rollout_examples.npz`：比较图、训练曲线与第一个测试起点的预测示例。

## 公平对照

| 基线 | 加速度预测 | 学习参数 |
|---|---|---|
| physics | 固定名义二连杆解析动力学 | 无 |
| mlp | 训练集加速度均值 + MLP 输出 × 训练集加速度标准差 | 两层 128 隐单元 SiLU 网络 |
| residual | 名义物理加速度 + MLP 输出 × 同一标准差 | 相同规模的网络 |

名义负载为 0.1 kg，阻尼为 0.1 N·m·s/rad。解析模型的质量、惯量、质心和杆长从数据集 XML 中的名义系统提取；它与 MuJoCo 的加速度和积分结果经过独立随机状态测试。实现针对当前无接触平面二连杆，不是通用机器人解析动力学求解器。

网络输入均为 `[sin(q1),sin(q2),cos(q1),cos(q2),dq1,dq2,u1,u2]`，归一化均值与标准差只在 40,000 条训练转移上拟合。实际负载、阻尼、真实加速度和名义下一状态都不作为网络输入；真实加速度仅用作监督标签。

两网络均优化同一物理量的损失：

`mean(((predicted_acceleration - true_acceleration) / training_acceleration_std)^2)`

这使损失尺度一致，不用残差自身的标准差重新加权。每个种子下两模型采用相同初始网络权重、训练样本排列与优化配置：AdamW、初始学习率 0.001、weight decay 1e-5、batch size 256、最多 100 轮、余弦学习率调度、梯度范数上限 10。连续 20 轮没有实质验证改善时提前停止。提前停止可能导致实际训练轮次不同，结果中逐一记录。

检查点依据完整验证集的归一化加速度 MSE 选择；不依据测试集、OOD 指标或滚动预测结果选模。每组学习模型跑 3 个种子；固定物理模型只评测一次，其 0 标准差不表示数据不确定性。这里没有拟合能量守恒或稳定性约束。

## 评测解释

加速度 RMSE 使用每组全部 5,000 条测试转移，单位 rad/s²。

滚动预测使用同一组轨迹内起点：50 步仍不跨越轨迹边界，起点间隔 10 个控制步。当前每组 20 条轨迹、每条 21 个起点，共 420 个窗口。三个模型重放相同的已记录动作序列，从共同真实初始状态出发，此后状态完全由模型递推；反馈采集器不在评测中重新运行。

- 1、10、50 个控制步分别对应 0.02、0.2、1 秒。
- 每个控制步均为 10 个 2ms RK4 子步，动作在控制步内保持不变。
- 位置和速度分别计算 RMSE，不把 rad 与 rad/s 混成一个主指标。
- 测试包含常规 test、仅负载域外、仅阻尼域外、二者联合域外。
- 神经网络汇总为 3 种子的均值与样本标准差，不是置信区间；未进行轨迹 bootstrap。
- 若出现非有限值或状态绝对值达到 1e6，该窗口标记为发散。整体 RMSE 不会只保留成功窗口；明细额外提供有限窗口指标用于诊断。

归一化器在训练进程中只接触 train；测试和 OOD 文件只在训练完成后的评测阶段加载。运行保存数据与代码哈希，便于追溯；种子与确定性选项针对当前 PyTorch/驱动环境，不承诺跨设备逐位一致。

## 加载模型用于后续控制

```python
import json
from pathlib import Path
import torch
from physics_mpc.training import load_learned
from physics_mpc.dynamics import rk4_step

root = Path(".")
run = root / json.loads((root / "outputs/training/current.json").read_text())["path"]
model, checkpoint = load_learned(run / "residual_seed42/best.pt", device="cuda")
x = torch.tensor([[0.2, -0.1, 0.0, 0.0]], device="cuda")
u = torch.tensor([[0.1, -0.1]], device="cuda")
with torch.inference_mode():
    acceleration = model(x, u)
    next_state = rk4_step(model, x, u, control_dt=0.02, substeps=10)
```

加载器内部已包含归一化和物理先验，不要再手动标准化输入。控制系统仍需在外部执行力矩约束。

本训练实验只做完整训练数据量下的离线预测基线。独立的 [MPC 闭环实验](mpc_experiments.md) 已完成局部线性化控制对比；真实机器人、含计算延迟的闭环、少样本消融和视觉输入尚未验证。不同物理参数产生的加速度标签可能在相同状态和动作下不同，当前无记忆模型也没有参数辨识模块，后续可以据此分析预测误差来源。
