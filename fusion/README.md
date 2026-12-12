# G1 胸肩融合力估计器 · V2-F 力头适配版

[推荐权重](weights/V2-F-head.pt) · [推理代码](src/g1_fused_estimator/runtime.py) · [回放样例](examples/replay.py) · [仿真启动](simulation.md) · [评测数据](evaluations/README.md)

同一份权重覆盖胸部 B1、B2、C 及左右肩前后侧。在线估计器的输入只有按时间排列的本体特征。胸推任务使用原 EXP-022 策略，肩推任务使用原 EXP-079 B2 策略。任务选择由上层决定。两位路由仅用于肩部镜像控制，不能据此区分胸部与肩部。

## 从仓库根目录运行

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install ./shoulder ./fusion
sha256sum -c fusion/SHA256SUMS
python fusion/examples/replay.py
python -m unittest discover -s fusion/tests -v
```

已核验 Python 3.11、PyTorch 2.9.1 CPU、NumPy 2.4.2。安装 `./shoulder` 是为了复用 [TCN](../shoulder/src/g1_shoulder_estimator/tcn.py) 和[解码头定义](../shoulder/src/g1_shoulder_estimator/heads.py)。推理只加载 `fusion/weights/V2-F-head.pt`，其 SHA-256 为 `750e0eb84087c15ff11042fa48b2a16a46cce96df7b2f70adfae904b414111c0`。

[回放文件](fixtures/chest_shoulders.npz)含三条独立仿真片段，依次为胸部 C、0.15 m/s 左肩前与右肩前。每条 64 拍。第 12 拍填满 TCN 窗口，第 15 拍起力头可读到四个完整历史窗口。样例逐拍核对后 50 拍的 A100 参考输出，成功时打印 `Verified A100 replay (3, 50, 10)`。这是数值一致性检查，精度见[独立评测](evaluations/README.md)。

## 计算过程

```mermaid
flowchart TD
    A["每拍 4 × 139D 本体子步"] --> B["缓存最近 48 个子步 · 240 ms"]
    B --> C["共享因果 TCN"]
    C --> D["当前拍 16D 潜变量"]
    D --> E["最近 4 拍潜变量 → 力头"]
    D --> F["路由头 → 当前 2 位镜像路由"]
    E --> G["接触、法向力、方向、作用点 · 8D"]
    G --> H["最近 4 拍力历史 · 32D"]
    H --> I["胸推 · EXP-022 输入 128D"]
    H --> J["肩推 · EXP-079 输入 130D"]
    F --> J
    K["各任务原策略的 96D 本体观测"] --> I
    K --> J
```

训练时，胸部 8D 标签补两位零，肩部 8D 标签附原生镜像路由。共享真值编码器 T1 生成 16D 监督目标。TCN 从肩部模型初始化，在胸肩混合轨迹上学习预测该表示，随后用困难负样本及接触起止样本微调。在线由 TCN 直接生成 16D，T1 仅用于训练。

最后固定 TCN 和各门控，用实际预测的四拍潜变量适配幅值、方向 XYZ 和点位 XYZ 共七个连续量输出行，更新 791 个标量。适配训练池包含 1,448 对轨迹、1,194,529 个有效控制拍和 25,485 个原生受力拍。本目录提供发布模型、部署接口和评测记录。完整训练数据及中间实验权重未随包分发。

## 流式接口

```python
from g1_fused_estimator import FusedEstimator

est = FusedEstimator("fusion/weights/V2-F-head.pt", batch_size=1, device="cpu")

# 在当前控制拍开始时，将此前的接触历史与当前任务原生的 body96 拼接。
obs128 = est.actor_input(body96)                   # EXP-022
obs130 = est.actor_input(body96, with_route=True)  # EXP-079

# 所选策略执行动作，环境完成四个物理子步后，每个控制拍只调用一次。
out10 = est.step(packet, terminal=done_mask)
force_n = out10[:, 1] * est.weight_N
```

以上为环境接线示意。批量大小为 B，`body96` 为对应策略归一化前的 `[B,96]`。控制循环先选用对应的一路观测，下一拍再使用新估计。两套策略各自的归一化和 29 维动作读出见 [EXP-022](../chest/policy/README.md) 与 [EXP-079](../shoulder/policy/README.md)。

- `packet` 形状为 `[B,4,139]`，每子步 5 ms，从旧到新。包含关节状态、角速度、重力方向、PD 目标、执行力矩、IMU 比力、逆动力学残差、手髋距离和有效位。按[139D 字段顺序](../shoulder/docs/INTERFACE.md)构造，子步有效位在索引 138。
- `terminal` 为可选的 `[B]` 布尔掩码。设为真时该条输出置零并清空其历史。手动重置可调用 `est.reset(mask)` 或 `est.reset()`。每条独立轨迹需要独立状态。
- 历史不足时从左侧补零。两套策略都读取最近四拍从旧到新的 8D 力。肩部策略额外读取当前路由。切换任务或开始新回合时重置对应历史。

| 输出索引 | 含义与单位 |
| --- | --- |
| 0 | 接触开关，0 或 1 |
| 1 | 滤波法向力除以 327.07660302 N，上限 0.4。乘以 `est.weight_N` 得到牛顿 |
| 2 至 4 | 根链接航向系的接触方向，几何有效时为单位向量 |
| 5 至 7 | 相对根链接原点的作用点，根链接航向系，单位 m |
| 8 至 9 | 肩部镜像路由。可能值为 `[0,0]`、`[1,0]`、`[0,1]`，胸部策略忽略这两位 |

接触门、带载门和几何门分别解码。接触开启时可能出现力为零或几何缺失，使用方向和点位前应检查方向向量范数。力跟踪目标为 20 ms 发布的滤波法向力。瞬时冲击峰值由仿真传感器另行记录。

## 版本选择

在同批胸部回放中，V2-F 适配版、V2-G 和 V2-H 再接触配对版的起点漏检分别为 245、277、312 次（共 3,311 次起点），受力拍力大小 MAE 分别为 0.780、0.790、0.829 N。V2-F 适配版兼顾首拍与力跟踪，代价是非接触误报偏多，3,501/1,473,188 拍。版本对照和闭环数据的采集条件见[评测说明](evaluations/README.md)。
