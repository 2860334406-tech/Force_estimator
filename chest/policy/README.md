# EXP-022 胸推跟踪与卸力策略

这里保存原 EXP-022 胸推策略。策略根据本体状态和接触历史输出关节动作。它与胸部估计器在配对闭环中一起使用。

| 文件 | 用途 |
| --- | --- |
| [policy.pt](policy.pt) | 原 `model_31995.pt` 的完整 checkpoint，保留原始字节。包含 Actor、Critic、归一化和 PPO 恢复状态，确定性推理仅使用 `actor_state_dict`。 |
| [actor.py](actor.py) | 使用 PyTorch 加载原 Actor MLP 与 128D 观测归一化，输出 29D 确定性动作。 |

策略来源为 qc-1/smp 的 `chest_speed_gradient_v1`。权重与对应的公开发布副本及本项目闭环评测记录逐字节一致，校验值见[本仓库清单](../SHA256SUMS)。[原策略交接包的公开副本（含配置和 prior）](https://github.com/2860334406-tech/Diffusion-based-Motion-Data-Augmentation/tree/90efca2f9397dfe9cbf92759333823cca0177a6a/policy/chest_speed_gradient_v1)

每 20 ms，Actor 收到一帧 128D 输入。前 96 维由原策略环境构造，后 32 维为从旧到新的四帧原生格式 8D 接触观测。Actor 使用 checkpoint 自带的归一化，输出 29 个原策略动作坐标，按原环境的关节顺序、动作缩放和控制配置执行。仿真真值 8D 和本体估计 8D 可以在同一接口处互换。

从[胸部 README](../README.md)的 CPU 示例开始。需要在 MuJoCo 里实际执行 Actor 动作时，使用仓库内固定的 SMP 子模块、先验和场景资产。[闭环启动说明](../simulation/README.md)
