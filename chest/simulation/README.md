# MuJoCo 胸推闭环复现

> 使用共享胸肩模型时，安装融合包并传入 `--estimator fusion`。见[融合版运行命令](../../fusion/simulation.md)。

本目录提供正向胸推的 A/B 闭环。真值组和估计组使用同一份 EXP-022 Actor、相同初态和首拍动作。真值组读取环境生成的原生接触观测，估计组用当前本体历史重建的 4×8D 接触历史替换 Actor 的后 32 维。两组后续分别积分物理，卸力事件根据各自真实接触力判定。

## 下载并安装

在带 NVIDIA GPU 的 Linux x86-64 环境中使用 Python 3.11 和 [uv](https://docs.astral.sh/uv/)。GPU 驱动需要支持 PyTorch 的 CUDA 12.9 构建。

```bash
git clone --recurse-submodules https://github.com/2860334406-tech/Force_estimator.git
cd Force_estimator
sha256sum -c chest/SHA256SUMS

uv venv --python 3.11
uv pip install --torch-backend cu129 \
  --requirements chest/requirements-simulation-versions.txt \
  --overrides chest/requirements-simulation-versions.txt \
  --editable ./chest --editable ./chest/simulation/smp
```

已有克隆更新到包含仿真目录的版本后，在仓库根目录执行 `git submodule update --init -- chest/simulation/smp`。`--overrides` 固定经闭环验证的包版本。mjlab 1.6.0 的发布元数据声明了较早的 MuJoCo/RSL-RL 版本。

## 跑一组 C 档闭环

仍在仓库根目录执行：

```bash
.venv/bin/python chest/simulation/run_closed_loop.py --grade C --n 8 --out outputs/chest_c.json
```

程序会先跑真值组，再跑估计组，各运行 8 个同初态回合，并校验初态和首拍动作。终端列出卸力、跑满 12 秒、摔倒和接触历史发生替换的有效帧数。JSON 保存每个回合的结果、真实接触峰值、终止原因和两组的配对校验。第一次运行会编译 GPU 内核。

正式规模对照可以复用原 200 对闭环的种子：

```bash
.venv/bin/python chest/simulation/run_closed_loop.py --grade B1 --n 200 --seed 2631301 --out outputs/chest_b1_200.json
.venv/bin/python chest/simulation/run_closed_loop.py --grade B2 --n 200 --seed 2631302 --out outputs/chest_b2_200.json
.venv/bin/python chest/simulation/run_closed_loop.py --grade C  --n 200 --seed 2631303 --out outputs/chest_c_200.json
```

资源有限时先跑 `--n 8`。逐通道 MAE/P95 来自另一个旁路实验，在原生策略控制的同一条轨迹上逐拍比较；其口径、样本和结果见[八维误差报告](../evaluations/native8_error_report.md)。闭环统计可与[历史配对报告](../evaluations/closed_loop_report.md)对照。

## 目录里有什么

| 路径 | 用途 |
| --- | --- |
| [run_closed_loop.py](run_closed_loop.py) | 配置三档胸推场景，驱动 MuJoCo，并记录真值／估计接管对照 |
| [smp/](smp/) | 固定至 `90efca2f9397dfe9cbf92759333823cca0177a6a` 的 SMP 子模块，提供胸推任务、球轨控制、初始化、原生 8D 和终止逻辑 |
| [assets/feature.mjb.gz](assets/feature.mjb.gz) | 原评测的编译特征模型。程序解压到临时目录，生成 139D 前校验解压后的 SHA-256、关节布局和执行器顺序 |
| [assets/refs.npy](assets/refs.npy) | 估计器特征标定参考 |
| [assets/prior.pt](assets/prior.pt) | 原 EXP-022 使用的 SMP 先验，用于场景的状态初始化及任务相关计算 |
| [G1 资产授权](assets/LICENSE-Unitree) | Unitree G1 模型的版权和二进制再分发条款 |

场景由 SMP 任务与 mjlab 的 Unitree G1 资产构建。球半径为 0.10 m、质量 5 kg，物理步长为 5 ms，Actor 控制拍为 20 ms。特征模型来源于同一任务的仿真评估，先验与 [EXP-022 公布包](https://github.com/2860334406-tech/Diffusion-based-Motion-Data-Augmentation/tree/90efca2f9397dfe9cbf92759333823cca0177a6a/policy/chest_speed_gradient_v1)逐字节一致。G1 模型许可随压缩模型保留，模型来源见 [MuJoCo Menagerie Unitree G1](https://github.com/google-deepmind/mujoco_menagerie/tree/main/unitree_g1)。
