# G1 胸部力估计器 · 原生 8D

这是 **胸部专用** 权重，面向 Unitree G1 的正向胸推。B1、B2、C 使用同一个模型。肩部、腿部、斜推、多点接触和全身不属于这版权重的验证范围。

```text
已完成的本体采样 20 × 139D（每个子步 5 ms）
    → 确定性扩展与归一化 20 × 210D
    → 因果 TCN
    → 一帧 16D
    → 带历史状态的共享力头
    → 最新原生 8D（每 20 ms）
    → 最近四帧 8D + 原 96D 本体观测 → EXP-022 Actor
```

上图末行表示两部分共同构成策略输入。**实际拼接顺序是 96D 本体在前，四帧 8D 在后，接触历史从旧到新。** 不在线调用 T1，不再套旧适配器或加一层 EMA。16D 不逐维赋予物理含义。

## 下载与快速运行

- [最新版胸部权重](weights/g1_chest_native8_20261204.pt)，保留了本次闭环所用文件的原始字节。
- SHA-256 `9d2b07c451876d6cfc62a1b69df540f6415543fd9606fc796722d998c359cfad`。
- 运行样例不需要重新训练、VPS、MuJoCo 或原 Actor 权重。示例输入是随包附带的一段真实仿真特征记录。

从仓库根目录运行以下命令。

```bash
cd chest
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python examples/replay_packets.py --device cpu
python -m unittest discover -s tests -v
```

如需指定 CPU 或 CUDA 版 PyTorch，先装相应发行包再安装本目录。版本、已验证平台和仿真依赖见 [环境说明](docs/ENVIRONMENT.md)。

## 对接原策略

```python
from g1_chest_estimator import ChestEstimator

estimator = ChestEstimator("weights/g1_chest_native8_20261204.pt",
                           batch_size=num_envs, device=device)

# 回合开始或独立重置指定环境时调用 estimator.reset(mask)。
# 每次执行 1 个 20 ms 控制拍后，把刚完成的 4 个 5 ms 特征送入。
packet8 = estimator.step(body_packet, terminal=done_mask)  # [B,4,139] -> [B,8]
actor_obs = estimator.actor_input(body_obs96)              # [B,96] -> [B,128]
# 下一拍使用 actor_obs 计算动作，Actor 权重与原观测归一化不变。
```

| 0 基索引 | 通道 | 单位或坐标约定 |
| --- | --- | --- |
| 0 | 接触标志 | 0 或 1 |
| 1 | 归一化滤波法向力 | 机器人重量比例。此仿真配置乘 327.0766 得 N |
| 2–4 | 接触方向 XYZ | 航向系，单位向量。有接触但几何未有效时可为 0 |
| 5–7 | 作用点 XYZ | 相对基座原点，在根部航向系表达，m |

接触标志关闭时，其余七维清零。接触方向和作用点是**策略接口信号**，不是瞬时三维力、力矩或独立的传感器读数。139D 特征的字段、时间和重置规则见 [接口说明](docs/INTERFACE.md)。

## 仿真验证

同一未训练修改的原 EXP-022 Actor，三档各 200 对配对初态，只换输入来源。

| 档位 | 原生 8D 卸力成功 | 估计 8D 卸力成功 | 跑满 12 s，原生 → 估计 |
| --- | ---: | ---: | ---: |
| B1 | 187/200 | 190/200 | 186 → 186 |
| B2 | 191/200 | 190/200 | 187 → 185 |
| C | 195/200 | 195/200 | 195 → 193 |
| 合计 | 573/600 | 575/600 | 568 → 564 |

仿真真实接触力判定卸力。卸力成功、跑满和摔倒分别统计。离线评估仍能看到 B1、B2 接触首拍和几何缺失，不应把这版结论外推到全身或真实硬件。

- [闭环报告](evaluations/closed_loop_report.md) · [逐回合记录](evaluations/closed_loop_episodes.csv)
- [三档 8D 各维 MAE/P95](evaluations/native8_error_report.md) · [CSV](evaluations/native8_error_200_by_grade.csv)
- [C 档无球硬例补修和独立压力盲测](evaluations/c_hard_case_report.md)
- [三阶段训练复现资料](reproduction/README.md)
