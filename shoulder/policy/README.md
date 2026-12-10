# 原版 EXP-079 B2 跟踪／卸力策略

[policy.pt](policy.pt) 保留原版最终 B2 checkpoint `model_10999.pt` 的完整字节，未在球推上重训。包含 Actor、Critic、归一化和原训练的恢复状态。本目录的 [actor.py](actor.py) 仅使用原 `actor_state_dict` 作确定性推理，并检查权重 SHA-256。

上游为 [qc-1/smp EXP-079 策略包](https://github.com/qc-1/smp/tree/a9a52a6124a4876cdd2033724656fcd420bafdfd/policy/exp079_bounded_reload_v1)，作者授权随此目录分发原策略权重。上游原训练使用拉索；本肩部估计器的配套实验使用实际 MuJoCo 小球接触。这是两个不同加载协议。

Actor 原生输入为 96D 本体观测和最近四帧 8D 力，随后单独附加两位 `prior_context`。只按 checkpoint 的经验统计标准化前 96D，后 32D 力历史与 2D 路由保持原值。第一层保留原来的 128D 线性项和独立 2D 路由投影。输出 29D 确定性动作，动作缩放、关节顺序和上一动作 EMA 都由原环境提供。

CPU 接线烟雾测试见[主 README](../README.md)。需要运行真实仿真动作，使用[闭环脚本](../simulation/README.md)，不要把 CPU 样例的 96D 零占位送进机器人。
