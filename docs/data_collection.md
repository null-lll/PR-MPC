# 动力学数据采集

数据来自本地 MuJoCo 二自由度机械臂，无接触、无相机、无测量噪声。质量与阻尼在每条轨迹开始时采样，轨迹内保持不变。它是仿真动力学学习数据，不代表真实机器人采集或 sim-to-real 验证。

## 运行

```powershell
# 正式采集：260 条轨迹，每条 5 秒，20ms 控制周期，共 65,000 条状态转移
.\.venv\Scripts\python.exe scripts\collect_data.py

# 小规模检查：14 条轨迹，每条 1 秒
.\.venv\Scripts\python.exe scripts\collect_data.py --quick

# 指定目录；已有目录会拒绝覆盖
.\.venv\Scripts\python.exe scripts\collect_data.py --output data\my_dataset

# 验证文件哈希、数据完整性、分组隔离、OOD 配对和保存的动力学标签
.\.venv\Scripts\python.exe scripts\inspect_dataset.py data\my_dataset
```

默认输出为 `data/arm_v1_日期_时间/`，时间使用 Asia/Shanghai 时区。目录包含六个 NPZ 分组、`manifest.json`、实际运行配置与 XML 快照。验收脚本额外生成 `quality_report.json` 和 `quality_report.png`。manifest 为 `complete` 才表示采集完成；中途失败的目录保留为 `incomplete`，不可作为完整数据集使用。

当前已验收并选用的数据目录记录在 `data/current.json`，路径为 `data/arm_v1_20261126_110200`。该文件用于定位本次选用数据，运行新采集或检查命令不会自动改变选择；后续需要在验收通过后明确更新。较早一版因控制增益偏高、力矩饱和而未选用，保留作诊断。

## 分组

| 分组 | 轨迹数 | 转移数 | 负载 kg | 关节阻尼 N·m·s/rad |
|---|---:|---:|---|---|
| train | 160 | 40,000 | 0.05–0.20 | 0.05–0.15 |
| validation | 20 | 5,000 | 0.05–0.20 | 0.05–0.15 |
| test | 20 | 5,000 | 0.05–0.20 | 0.05–0.15 |
| ood_payload | 20 | 5,000 | 0.30–0.50 | 与 test 配对一致 |
| ood_damping | 20 | 5,000 | 与 test 配对一致 | 0.20–0.30 |
| ood_joint | 20 | 5,000 | 0.30–0.50 | 0.20–0.30 |

训练、验证和常规测试采用不同的轨迹种子。三个 OOD 分组刻意复用 test 的种子、初始状态、参考轨迹及随机激励，实现参数变化的配对比较；它们不是三组独立样本。反馈控制动作会随系统响应变化，不能假定 OOD 的全部动作与 test 相同。每个分组交替使用两种策略，正式采集时各占一半。

- `smooth_random_torque`：每 0.25 秒生成力矩节点，用升余弦插值平滑连接。肩、肘的激励幅度分别在 0.5–2.5、0.2–1.0 N·m 内采样。
- `sine_tracking_pd`：随机偏置、幅值、相位和频率的正弦参考，加 PD 控制与弱随机激励。肩、肘的 Kp 分别为 5.0、1.2，Kd 为 0.8、0.12，实际值保存在配置中。控制器不读取实际负载或阻尼；动作统一裁剪到 ±8 N·m。参考轨迹用于生成数据，不保证高精度跟踪。质量报告会对超过 5% 的力矩裁剪比例给出提示。

## NPZ 格式

使用 `np.load(path, allow_pickle=False)` 读取，`N` 为该分组轨迹数，`T=250`。

| 字段 | 形状 | 含义 |
|---|---|---|
| states | N × (T+1) × 4 | `[q1,q2,dq1,dq2]`，角度未 wrap，单位 rad、rad/s |
| actions | N × T × 2 | 实际施加的裁剪后力矩，N·m |
| requested_actions | N × T × 2 | 裁剪前力矩，用于统计饱和比例 |
| accelerations | N × T × 2 | 当前状态施加动作后、积分前的瞬时仿真加速度 |
| nominal_accelerations | N × T × 2 | 同一状态、同一动作下名义模型的瞬时加速度 |
| nominal_next_states | N × T × 4 | 同一状态、同一动作下名义模型积分 20ms 的结果 |
| reference_states | N × T × 4 | 正弦参考的位置和速度；随机力矩策略不使用此字段 |
| time | T+1 | 每条轨迹的采样时间，秒 |
| seed / trajectory_id / policy | N | 种子、唯一轨迹 ID、采集策略名 |
| payload_kg / damping | N | 实际物理参数，仅作分析元数据，默认不作为模型输入 |

连续数组保存为 float64；加载训练批次时可转 float32。NPZ 无需 pickle。名义模型使用 0.1 kg 负载和 0.1 N·m·s/rad 阻尼，且在每个采样状态重置后预测，避免滚动误差污染单步标签。

## 训练使用

```python
import numpy as np
import json
from pathlib import Path

dataset = Path(json.loads(Path("data/current.json").read_text())["path"])
with np.load(dataset / "train.npz", allow_pickle=False) as d:
    x = d["states"][:, :-1]             # 当前状态
    u = d["actions"]                   # 已施加动作
    y_next = d["states"][:, 1:]         # 下一状态
    y_residual_acc = d["accelerations"] - d["nominal_accelerations"]
    y_residual_next = y_next - d["nominal_next_states"]
```

`accelerations` 是仿真器提供的特权监督标签，不能当作真实机器人传感器读数。RK4 积分期间加速度会变化，因此瞬时加速度不能直接等同于 `(dq_next-dq)/dt`。两种残差标签要分别配合匹配的积分或预测方案，不能混用。

归一化参数只能在 train 拟合；比较数据量时按完整轨迹选择子集。多步预测要在同一条轨迹内取连续动作序列，不可跨轨迹拼接。隐藏负载与阻尼元数据应与默认模型输入隔离，避免不公平的参数泄漏。

这是首版低维激励数据。后续 MPC 可能访问新的状态分布，届时应补充闭环采集数据，并保持原始测试集固定。
