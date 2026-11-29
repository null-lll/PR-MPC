# PR-MPC · 物理先验残差动力学与 MPC

目标：在二自由度机械臂的负载与关节摩擦发生变化时，比较纯物理模型、纯神经网络和物理＋残差模型的预测与闭环控制表现。

## 当前阶段

已实现项目配置、仿真数据采集、动力学训练、离线预测评测与局部线性化 MPC 闭环实验。训练结果通过 `outputs/training/current.json` 定位，核查完成的 MPC 结果通过 `outputs/mpc/current.json` 定位。尚未验证真实机器人或包含实际计算延迟的实时控制。

## MPC 闭环实验

```powershell
.\.venv\Scripts\python.exe scripts\run_mpc.py
.\.venv\Scripts\python.exe scripts\report_mpc.py outputs\mpc\closed_loop_日期_时间
```

本机已完成 140 次、每次 5 秒的配对闭环实验，共 35,000 次控制更新。使用冻结模型、相同的 0.4 秒预测时域、代价和力矩约束，包含常规参数和 3 组域外参数。查看 [正式报告](outputs/mpc/closed_loop_20261127_110119/summary.md)、[跟踪图](outputs/mpc/closed_loop_20261127_110119/tracking_examples.png) 与 [实验协议](docs/mpc_experiments.md)。这是局部线性化 MPC，未将其等同于完整非线性 MPC。

## 动力学基线

```powershell
.\.venv\Scripts\python.exe scripts\train_baselines.py --device cuda
```

对照固定名义物理模型、纯 MLP、物理＋残差网络。两组网络各训练 3 个种子，使用验证集选取最佳权重，然后比较常规及域外测试的加速度和 1/10/50 步预测。结果、权重和曲线保存到 `outputs/training/baselines_日期_时间/`。协议、评测含义和加载权重的示例见 [训练说明](docs/baseline_training.md)。

本机已完成 [本轮实验报告](outputs/training/baselines_20261126_165454/summary.md)，另有 [结果对比图](outputs/training/baselines_20261126_165454/comparison.png) 和 [产物核查记录](outputs/training/baselines_20261126_165454/verification.json)。常规测试 1 秒位置 RMSE：固定物理模型 0.07260 rad，MLP 为 0.07506 ± 0.00217 rad，物理＋残差为 0.06893 ± 0.00077 rad。域外测试中残差模型没有全面占优，详见完整报告。此结果尚不代表闭环控制性能。

## 数据采集

```powershell
.\.venv\Scripts\python.exe scripts\collect_data.py
# 将下面目录替换为采集命令实际输出的目录
.\.venv\Scripts\python.exe scripts\inspect_dataset.py data\arm_v1_日期_时间
```

默认采集 260 条 5 秒轨迹，共 65,000 条状态转移，包含训练、验证、常规测试和三组物理参数域外测试。完整字段、策略、数据划分和训练读取示例见 [数据采集说明](docs/data_collection.md)。每次采集创建新目录，拒绝覆盖已有数据。

本机当前选用数据集为 `data/arm_v1_20261126_110200`，可通过 [data/current.json](data/current.json) 定位。已通过文件哈希、分组隔离、OOD 配对和 54 个转移重放检查，六个分组均未发生力矩裁剪。查看 [质量报告](data/arm_v1_20261126_110200/quality_report.json) 和 [覆盖图](data/arm_v1_20261126_110200/quality_report.png)。较早的 `105857` 目录为未选用的调试采集，保留了说明文件。

## 本机运行

在 Test 目录打开 PowerShell。无需激活虚拟环境，也无需修改系统执行策略。

```powershell
# 检查 CUDA、反向传播、动力学、数值优化和离屏渲染
.\.venv\Scripts\python.exe scripts\check_environment.py --require-cuda

# 打开机械臂交互窗口，关闭窗口结束
.\.venv\Scripts\python.exe scripts\view_arm.py

# 基础测试与代码检查
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ruff check .
```

自检输出位于 `outputs/setup/`：`environment_report.json`、`arm_preview.png`、`smoke_rollout.png`、`smoke_rollout.npz` 和 TensorBoard 写入测试日志。默认仿真在 CPU 上运行；神经网络使用 CUDA。显卡驱动显示的 CUDA 版本与 PyTorch 自带运行时版本可以不同；当前项目使用 CUDA 12.8 的 PyTorch wheel，无需单独安装 CUDA Toolkit。

VS Code 已配置本地 `.venv` 解释器。Notebook 中选择该环境作为内核即可，不需要向全局注册内核。

## 文件

- `configs/experiment.yaml`：仿真、采集、模型、MPC 和评测计划参数；采集与自检已经使用其中对应参数。
- `assets/two_link_arm.xml`：垂直平面二连杆，肩肘力矩输入，默认末端负载 0.1 kg。
- `src/physics_mpc/arm.py`：仿真接口；状态顺序为 `[q1, q2, dq1, dq2]`，角度 rad、角速度 rad/s、力矩 N·m。
- `scripts/`：安装、自检和交互预览入口。
- `tests/`：确定性、控制周期和物理参数扰动验证。
- `requirements-lock.txt`：安装后生成的依赖版本快照。

仿真积分步长 2 ms，控制周期 20 ms，每次 step 执行 10 个积分步；电机力矩限制 ±8 N·m。当前模型不启用接触，适合先验证无接触动力学。payload 和关节阻尼可以分别设置，真实系统与名义系统必须使用独立实例。

## 实施进度与后续工作

1. **数据采集已完成**：按完整轨迹划分训练/验证/测试，保存物理参数和随机种子。
2. **动力学基线已完成**：固定物理模型、MLP、物理＋残差，学习模型各 3 个种子，归一化只拟合训练集。
3. **预测评测已完成**：完整训练数据下的 1/10/50 步预测及三组物理参数域外测试。少样本和数据量消融尚未执行。
4. **局部线性化 MPC 已完成**：140 次配对仿真、35,000 次控制更新，保存逐步耗时与误差。原始非线性 CEM 仅作开发原型。
5. **后续研究**：可进一步研究参数辨识、少样本表现、扰动/饱和工况及包含计算延迟的闭环测试。

建议第一轮在本机完成低维状态建模，后续再考虑视觉输入或真实机器人。

## 重新配置

使用有效的 Python 3.12 路径创建环境（本次使用已有 Conda 环境的解释器作为基础，仅在本目录安装依赖）：

```powershell
# 本机已验证可用的 Python 3.12；更换电脑时替换为当地有效路径
& D:\Miniconda\envs\gscq-ai\python.exe -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-torch.txt
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

也可以运行 `powershell -ExecutionPolicy Bypass -File scripts/setup.ps1`；这里 Bypass 只对该进程生效，不修改系统策略。需要指定其他基础解释器时，在命令末尾加 `-Python312 'C:\path\to\python.exe'`。本机 `py -3.12` 登记的旧路径已失效，因此脚本优先使用上面的有效解释器。

首次配置保留了 `.cache/wheels/` 下的 CUDA PyTorch 安装包，已核验官方索引的 SHA256。安装脚本会优先复用它并再次校验，避免重复下载约 3.5GB 文件。`.cache/`、`.venv/`、原始数据和实验输出均已加入 `.gitignore`。

锁定文件用于 Windows / Python 3.12 复现：先安装 `requirements-torch.txt`（或使用安装脚本复用本地缓存），再用 `pip install -r requirements-lock.txt`，最后 `pip install -e . --no-deps`。锁定文件内不包含依赖本机路径的 wheel URL，可用 `scripts/lock_environment.py` 更新。

官方安装说明：[PyTorch](https://pytorch.org/get-started/locally/)、[MuJoCo Python](https://mujoco.readthedocs.io/en/stable/python.html)。
