# 胸部模型训练与评估复现

本目录保存训练源码快照、关键启动权重和环境预处理。发布权重已经完成训练。没有原始训练 rollout 时，也可以按 [胸部 README](../README.md) 运行回放和逐拍验收。

## 训练顺序

1. `training/train_native_head.py` 用原生真实 8D 训练 T1 与共享力头。T1 做 `8D→16D`，力头做 `16D→8D`，以同拍原生 8D 监督。
2. `training/refine_native_head.py` 精调真值侧点位。之后 `training/refit_truth_head_high_z.py` 补 B2 高点位，只拟合当前拍 Z 输出，冻结其余通道。
3. `training/align.py` 固定 T1 和真值侧力头，只训练本体 TCN，直接对齐同拍教师 16D。当前发布起点是 `baselines/initial_student.pt`。
4. `training/stages.py` 按顺序训练潜空间、接触/几何门控，再固定 TCN 训练力头。用 `training/preserve_gate.py` 限制最后一轮只训练现有连续量输出行，保留已学到的接触与几何门控。
5. `training/hard_repair.py` 是最终 C 档已知无球硬例的补修。先保持原力头、修 TCN，再冻结 TCN 和门控训练连续量。最后的独立 512 对 C 档压力盲测不含那个用于修复的旧回合。

在线路径只加载最终 TCN 和力头。所用 T1 已保存在最终 checkpoint 中以便复训，不参与在线推理。

## 运行前准备

训练源脚本是从已验证的实验快照归档，保留了相对工作目录、种子、固定上游权重校验和分组检查，不是用公开示例一键重训的入口。训练时需要独立保存的原生 `clean8`、5 ms `packet`（本体训练）、`valid`、`peak`，以及与每个 NPZ 配套的来源哈希和同初态同动作标记。不要拿示例片段替代真实训练集。

- 分档文件按 `B1.wet.npz`、`B1.dry.npz` 等命名。每个文件旁有 `B1.wet.json` 等元数据和 `B1.pair.json` 配对清单。
- 首轮训练目录含 `data/fit`、`data/blind` 与 `fit/student.pt`。三步实验为其下的子目录。新增 `data/fit`、`data/fit_more`、`data/blind` 分别提供新拟合组及盲测组。原真值教师可从 `baselines/frozen_truth_pair.pt` 获取。
- 可独立执行的首轮训练脚本支持传入数据目录、权重和输出目录。其余脚本按上述相对目录组织，并在启动前核验种子、版本和训练/开发隔离。运行时把本目录及 `src/g1_chest_estimator` 加入 `PYTHONPATH`。
- 重新采集应使用 [MuJoCo 特征预处理](sim/README.md)，且原 Actor、原生 8D、原门限和原 EMA 规则不变。完整训练/盲测轨迹与第三方仿真模型文件不随公开仓库分发。

[闭环逐回合数据](../evaluations/closed_loop_episodes.csv) · [原生 8D 的独立 200×3 误差](../evaluations/native8_error_200_by_grade.csv) · [最终 C 档修复报告](../evaluations/c_hard_case_report.md)
