# 环境说明

## 独立推理

Python 3.11 或更新版本。运行时依赖 PyTorch、NumPy，版本范围见 [pyproject.toml](../pyproject.toml)。首个交付测试使用 Python 3.12.16、PyTorch 2.11.0（同一 CUDA wheel 的 CPU 执行路径）、NumPy 2.5.1。独立推理不依赖 MuJoCo、SMP、PPO 或 Actor。同一真实仿真片段也在原 VPS 的 CUDA 环境逐拍复验，通过门控完全一致检查，最大数值差约 1.94×10⁻⁷。MuJoCo 预处理的 207D→139D 输出已与实验实现逐元素核对。

首次校验建议运行 `python -m unittest discover -s tests -v`。测试对比实际仿真输入的逐拍结果，并检查四帧顺序、状态清零和输入形状。单段回放跳过前 7 拍做参考值对齐，以消除片段开始截掉的历史。

## 闭环仿真环境

| 组件 | 版本 |
| --- | --- |
| Python | 3.11.4 |
| PyTorch | 2.9.1+cu129 |
| NumPy | 2.4.2 |
| MuJoCo | 4.0.1 |
| mjlab | 1.6.0 |
| rsl-rl-lib | 5.5.2 |
| mujoco-warp | 4.0.1 |
| warp-lang（仿真运行时） | 1.15.0 |

原环境使用 NVIDIA A100，基础环境内的 Warp 1.19.0 被运行时的 Warp 1.15.0 覆盖。新安装直接选择实际执行的版本。依赖版本见[版本文件](../requirements-simulation-versions.txt)，安装命令和 SMP 子模块见[闭环复现说明](../simulation/README.md)。

原策略为 qc-1/smp 的 EXP-022 胸推策略，原 checkpoint 在[策略目录](../policy/)。[仿真资产目录](../simulation/assets/)包含 SMP prior、G1 编译特征模型和标定文件。只运行估计器时可直接用已有的 139D 特征。
