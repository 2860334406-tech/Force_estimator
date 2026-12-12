# G1 肩部力估计器与 EXP-079 跟踪／卸力策略

> 胸部和双肩共用一套估计器时，使用 [V2-F 力头适配版](../fusion/README.md)。本目录的原策略也支持[融合闭环](../fusion/simulation.md)。

这个目录同时提供 **肩部本体力估计器**和 **原版 EXP-079 B2 跟踪／卸力策略**。0.12、0.15 m/s 两档、左右肩的前后侧共用一个估计器。验证场景是 Unitree G1 在 MuJoCo 中受 1 kg 球持续推压，不是实机验收。

| 模块 | 文件 | 输入 → 输出 |
| --- | --- | --- |
| 肩部估计器 | [推理代码](src/g1_shoulder_estimator/) · [权重](weights/g1_shoulder_exp079.pt) | 每拍 4×139D 本体特征 → 8D 力 + 2 位镜像路由 |
| 原 EXP-079 B2 跟踪／卸力策略 | [策略说明](policy/README.md) · [权重](policy/policy.pt) | 原策略 96D 本体观测 + 32D 力历史 + 2 位路由 → 29D 关节动作 |
| 测试与复现 | [闭环启动](simulation/README.md) · [闭环报告](evaluations/closed_loop_report.md) · [训练资料](reproduction/README.md) | 固定策略，用同一批初态比较真值和估计输入 |

## 在线信号流

```text
最近 48 个 5 ms 本体子步（每个 139D）
     → 因果 TCN → 16D
                     ├ 力头 → 最新 8D 力
                     └ 路由头 → 当前 2 位镜像路由

原策略 96D 本体观测 + 最近四帧 8D 力（旧 → 新）+ 两位路由
     → 原 EXP-079 B2 Actor → 29D 关节动作
```

T1 只参与训练，在线不运行。两位路由与八维力并列，不是 8D 的一部分。估计模式下不向估计器或 Actor 混入接触真值、球状态或已知推球方向。完整字段、时间和重置规则见[接口说明](docs/INTERFACE.md)。

## CPU 快速体验

从仓库根目录执行。需要 Python 3.11+，CPU 的 PyTorch 即可。

```bash
sha256sum -c shoulder/SHA256SUMS
cd shoulder
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python examples/replay_packets.py
python -m examples.replay_policy --policy policy/policy.pt
python -m unittest discover -s tests -v
```

- 第一个示例重放随附的 184 帧本体片段，应该输出 `shape (184, 10)`。可传 `--input <文件.npz>`，其 `body_5ms` 字段应为 `[T,4,139]`；可传 `--out <文件.npy>` 保存估计。
- 第二个示例加载原 Actor，验证 `actor_input (1, 130)` 和 `action (1, 29)`。这里前 96 维是联调占位，不能拿该动作输出评价策略效果。真实闭环必须使用原环境的 96D。
- **无需下载 SMP 就能运行上述 CPU 示例。** 运行完整 MuJoCo 闭环，需要另行获取原 SMP 场景源代码、prior、标定和 GSI 初态。参见[仿真安装和运行](simulation/README.md)。

## 接入自己的循环

```python
from g1_shoulder_estimator import ShoulderEstimator
from policy.actor import Exp079Actor  # 从 shoulder/ 运行

est = ShoulderEstimator("weights/g1_shoulder_exp079.pt", batch_size=B, device=device)
actor = Exp079Actor("policy/policy.pt").to(device)

# 在每个 20 ms 控制拍开始前，使用此前已经获得的接触历史和当前的原生 body96。
action = actor(est.actor_input(body96))
# 环境执行 action，产生刚完成的 4 个实际 5 ms 本体子步。
contact10 = est.step(body_5ms, terminal=done_mask)  # 真值不经过这个入口
# 下一控制拍用更新后的力历史与当前路由。按环境重置各 lane。
```

## 200 对／工况仿真验收

两臂使用同一个固定 Actor 和同批初态。球半径 5 cm、质量 1 kg、整场恒速推进不回撤。保留自碰撞终止，这次球推基准关闭超力终止。从原生真值换到估计的只有 4 帧 8D 力与两位路由。跑满指走完 12 s，**不等同于达到卸力判据**。

| 球速 | 工况 | 真值输入跑满 | 估计输入跑满 |
| --- | --- | ---: | ---: |
| 0.12 m/s | 左肩前侧 | 200/200 | 200/200 |
| 0.12 m/s | 左肩后侧 | 199/200 | 199/200 |
| 0.12 m/s | 右肩前侧 | 200/200 | 199/200 |
| 0.12 m/s | 右肩后侧 | 193/200 | 193/200 |
| 0.15 m/s | 左肩前侧 | 200/200 | 200/200 |
| 0.15 m/s | 左肩后侧 | 197/200 | 196/200 |
| 0.15 m/s | 右肩前侧 | 197/200 | 197/200 |
| 0.15 m/s | 右肩后侧 | 168/200 | 172/200 |
| **合计** | | **1554/1600** | **1556/1600** |

0.15 m/s 右肩后侧是两臂最难的工况。总数接近不意味着每对初态结果一致，也不能据此断言估计输入优于真值。误差、漏报、路由和终止原因查看[完整 JSON](evaluations/closed_loop_200x8.json)。权重和推理样例的校验值见 [SHA256SUMS](SHA256SUMS)。
