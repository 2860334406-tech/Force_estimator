# G1 胸部力估计器与胸推跟踪策略

> 胸部和双肩共用一套估计器时，使用 [V2-F 力头适配版](../fusion/README.md)。本目录的原策略也支持[融合闭环](../fusion/simulation.md)。

这里同时提供胸部力估计器和原 EXP-022 胸推跟踪／卸力策略。估计器从机器人本体历史重建接触观测，策略用接触历史和本体观测生成关节动作。B1、B2、C 三档共用同一个估计器和同一个 Actor。验证场景为 Unitree G1 正向胸推仿真。

| 模块 | 代码和权重 | 输入 → 输出 |
| --- | --- | --- |
| **胸部估计器** | [推理代码](src/g1_chest_estimator/) · [估计器权重](weights/g1_chest_native8_20261204.pt) | 每控制拍 4×139D 本体特征 → 一帧原生格式 8D 接触观测 |
| **原 EXP-022 胸推策略** | [策略目录](policy/) · [原策略权重](policy/policy.pt) | 96D 原策略本体观测 + 最近四帧 8D → 29D 关节动作 |
| **MuJoCo 闭环** | [仿真启动与资产](simulation/) | 真值／估计两路分别控制同一套胸推任务，输出逐回合卸力、跑满、摔倒结果 |
| 评测和复现 | [评测记录](evaluations/) · [训练与仿真特征](reproduction/) | 逐维误差、闭环配对结果、训练快照与数据口径 |

## 两个模块怎么接

```text
已完成的本体采样 20 × 139D（每个子步 5 ms）
    → 确定性扩展与归一化 20 × 210D
    → 因果 TCN
    → 一帧 16D
    → 带历史状态的共享力头
    → 最新原生 8D（每 20 ms）
    → 原 96D 本体观测 + 最近四帧 8D → EXP-022 Actor → 29D 动作
```

接触历史从旧到新。16D 是估计器内部潜变量，T1 只用于训练。力头直接发布与原策略接口一致的 8D，Actor 按原 checkpoint 的统计量归一化完整 128D 输入。

## CPU 快速体验

使用 Python 3.11 或更新版本。从仓库根目录运行以下命令。

```bash
sha256sum -c chest/SHA256SUMS
cd chest
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python examples/replay_packets.py --device cpu
python -m examples.replay_policy
python -m unittest discover -s tests -v
```

- `replay_packets.py` 只运行估计器。附带的 C 档仿真片段应输出 `frames 96 contact_frames 10 shape (96, 8)`。可传入 `--input <文件.npz>`，文件中的 `packets_5ms` 应为 `[T,4,139]`。用 `--out <文件.npy>` 保存结果。
- `replay_policy` 继续把估计 8D 历史交给随仓库提供的原 Actor，输出 `frames 96, actor_input (1, 128), action (1, 29)`。样例前 96D 使用零占位，验证维度、权重加载与推理接线。完整动作和实际卸力效果需用原环境的 96D 本体观测运行闭环。

两个命令仅需 PyTorch、NumPy 和附带的文件。

## MuJoCo 闭环运行

要让策略在仿真里实际控制机器人，从仓库根目录按[仿真安装步骤](simulation/README.md)拉取固定的 SMP 子模块并安装 CUDA 依赖。场景用的先验、特征模型和标定参考已随本仓库提供。安装后运行：

```bash
.venv/bin/python chest/simulation/run_closed_loop.py --grade C --n 8 --out outputs/chest_c.json
```

同一批 8 个初态分别跑原生真值输入和估计输入。可用 `--grade B1` 或 `--grade B2` 切换档位。先查看输出中的卸力、跑满和摔倒次数，再按仿真说明扩到每档 200 对。

## 接入自己的控制循环

下面的 `body_packet`、`body_obs96` 和 `done_mask` 由环境提供。初始化一次后，每完成一个 20 ms 控制拍，给估计器送入刚执行完的四条本体采样。

```python
from g1_chest_estimator import ChestEstimator
from policy.actor import Exp022Actor  # 从 chest/ 运行

estimator = ChestEstimator("weights/g1_chest_native8_20261204.pt",
                           batch_size=num_envs, device=device)
actor = Exp022Actor("policy/policy.pt").to(device)

# 回合开始或独立重置指定环境时调用 estimator.reset(mask)。
# 每次执行 1 个 20 ms 控制拍后，把刚完成的 4 个 5 ms 特征送入。
packet8 = estimator.step(body_packet, terminal=done_mask)  # [B,4,139] -> [B,8]
actor_obs = estimator.actor_input(body_obs96)             # [B,96] -> [B,128]
action = actor(actor_obs)                                  # [B,128] -> [B,29]
# 下一拍按原策略的关节顺序和动作尺度执行 action。
```

| 0 基索引 | 通道 | 单位或坐标约定 |
| --- | --- | --- |
| 0 | 接触标志 | 0 或 1 |
| 1 | 归一化滤波法向力 | 机器人重量比例。此仿真配置乘 327.0766 得 N |
| 2–4 | 接触方向 XYZ | 航向系，单位向量。有接触但几何未有效时可为 0 |
| 5–7 | 作用点 XYZ | 相对基座原点，在根部航向系表达，m |

接触标志关闭时，其余七维清零。力标量是策略接口的滤波法向载荷。原生 8D 按表中的尺度送给 Actor，报告时才把力通道换算成 N。139D 特征的字段、时间和重置规则见[接口说明](docs/INTERFACE.md)。

## 仿真验证

同一未训练修改的原 EXP-022 Actor，三档各 200 对配对初态，只换输入来源。

| 档位 | 原生 8D 卸力成功 | 估计 8D 卸力成功 | 跑满 12 s，原生 → 估计 |
| --- | ---: | ---: | ---: |
| B1 | 187/200 | 190/200 | 186 → 186 |
| B2 | 191/200 | 190/200 | 187 → 185 |
| C | 195/200 | 195/200 | 195 → 193 |
| 合计 | 573/600 | 575/600 | 568 → 564 |

卸力由仿真真实接触力判定。卸力成功、跑满和摔倒分别统计。旁路评估仍有 B1、B2 接触首拍漏报和几何缺失。表中结果仅覆盖这三档正向胸推仿真。

- [闭环报告](evaluations/closed_loop_report.md) · [逐回合记录](evaluations/closed_loop_episodes.csv)
- [三档 8D 各维 MAE/P95](evaluations/native8_error_report.md) · [CSV](evaluations/native8_error_200_by_grade.csv)
- [C 档无球硬例补修和独立压力盲测](evaluations/c_hard_case_report.md)
- [三阶段训练复现资料](reproduction/README.md)
