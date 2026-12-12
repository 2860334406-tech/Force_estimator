# G1 本体力估计

**推荐使用 [V2-F 力头适配版](fusion/README.md)**。胸部和双肩共用[一份估计器权重](fusion/weights/V2-F-head.pt)。模型每 20 ms 读取四个已完成的 5 ms 本体子步，估计接触开关、滤波法向力、方向和作用点，并给出肩部策略所需的两位镜像路由。

[CPU 回放](fusion/examples/replay.py) · [输入输出和策略接线](fusion/README.md) · [11 工况闭环结果](fusion/evaluations/README.md) · [MuJoCo 复现](fusion/simulation.md)

## 选择入口

| 用途 | 估计器 | 策略与仿真 |
| --- | --- | --- |
| 同一模型覆盖胸部、双肩 | [fusion/](fusion/) · V2-F 力头适配版 | 胸部接 EXP-022，肩部接 EXP-079，[两个入口](fusion/simulation.md)均支持 `--estimator fusion` |
| 复现原胸部模型 | [chest/](chest/) · 正向胸推 B1、B2、C | [EXP-022 策略](chest/policy/README.md) · [胸推仿真](chest/simulation/README.md) |
| 复现原肩部模型 | [shoulder/](shoulder/) · 左右肩前后侧，两档球速 | [EXP-079 策略](shoulder/policy/README.md) · [肩推仿真](shoulder/simulation/README.md) |

## CPU 快速验证

使用 Python 3.11 或以上版本。以下命令从新克隆开始，安装融合包及其复用的肩部网络定义。CPU 回放直接使用随仓库提供的本体片段。

```bash
git clone https://github.com/2860334406-tech/Force_estimator.git
cd Force_estimator
python3 -m venv .venv
source .venv/bin/activate
python -m pip install ./shoulder ./fusion
sha256sum -c fusion/SHA256SUMS
python fusion/examples/replay.py
python -m unittest discover -s fusion/tests -v
```

回放成功时会打印 `Verified A100 replay (3, 50, 10)`，对应三条轨迹、每条 50 个核验拍、每拍 10 维。需要原胸部估计器时再安装 `python -m pip install ./chest`。

## 仿真结果

在胸部 3 档、双肩 8 个工况中，每工况 200 对初态。统一估计器驱动各自原策略，胸部卸力 549/600，双肩卸力 1,315/1,600。共记录 2 次摔倒，另有 129 次因其他原因提前终止。左肩后侧两档的卸力成功率分别为 20.0% 和 38.5%。[完整结果](fusion/evaluations/README.md)列出了配对真值、卸力且跑满 12 秒的比例与终止条件。

当前验证范围为 G1 的单点胸推和肩推仿真。上层任务选择对应的卸力策略。多点同时受力、其他部位、自动切换策略和实机表现尚未验证。
