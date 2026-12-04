# MuJoCo 特征预处理

若已有对应环境的 139D 记录，只需推理包。本目录提供训练和闭环用的 139D 预处理，不包含任何 Actor 或 prior 权重。

## 资产

`packet_io.FeaturePipe(asset, references, batch_size, workers=1)` 使用评估期的 G1 编译模型和标定参考文件。

| 资产 | 验证用 SHA-256 |
| --- | --- |
| `feature.mjb` | `288e80732b4d09b1ae6187bfaf352817504ac30ca7962ef39d79e74fe3c0be19` |
| `refs.npy` | `525eeb69b131af6c460d8814d360c6d4d5d29098c12deaa57348e7c7645ba5ca` |

这两个环境文件没有随公开仓库分发。使用项目原闭环环境的输入档案。不得用任意 G1 XML 或任意零位代替后仍沿用报告中的精度。编译模型必须保持 37 qpos、36 qvel、29 个关节执行器，以及同样的执行器顺序、IMU、腰和足部定义、左右手和髋碰撞几何。标定参考用前 24 帧关节位置的中位数。

## 记录 207D

每个 5 ms 子步记录以下数值并顺序拼接：

```text
qpos_before[37], qpos_after[37], qvel_before[36], qvel_after[36],
ctrl_executed[29], actuator_force_after[29], pelvis_imu_specific_force_after[3]
```

力矩从 `qfrc_actuator` 按对应执行器的关节自由度地址取值，不能用策略未裁剪输出代替实际 `ctrl`。按时间顺序叠成 `[B,4,207]`，传入 `pipe.step(records, valid)`，得到 `[B,4,139]`。然后将 139D 交给 [胸部运行入口](../../README.md)。环境物理子步需为 5 ms。终止环境从本拍清零，不跨回合拼接。

`enrich.py`、`upper_signals.py` 与 `feature_worker.py` 保留实验时的特征公式，Worker 首次计算带内置逐元素一致性核对。复跑完整闭环还需要原 EXP-022 Actor 和 SMP prior，闭环结果以 [评估记录](../../evaluations/closed_loop_report.md) 为准。
