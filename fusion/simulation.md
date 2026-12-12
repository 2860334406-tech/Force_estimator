# 用统一估计器运行两个原任务

以下命令从仓库根目录执行。先按相应任务的环境说明安装依赖和资产，再在同一 Python 环境安装融合包。两套仿真可使用不同的虚拟环境。

## 胸部 · EXP-022

按[胸推环境说明](../chest/simulation/README.md)准备 SMP 子模块、CUDA 和 MuJoCo。以下使用该文档创建的 uv 环境。

```bash
uv pip install --no-deps ./shoulder ./fusion
for grade in B1 B2 C; do
  case "$grade" in
    B1) seed=12139301 ;;
    B2) seed=12139302 ;;
    C)  seed=12139303 ;;
  esac
  .venv/bin/python chest/simulation/run_closed_loop.py \
    --estimator fusion --grade "$grade" --seed "$seed" --n 200 \
    --out "outputs/fusion_chest_${grade}.json"
done
```

小规模验证可先用 C 档和 `--n 4`。JSON 的 `native` 与 `estimated` 分别保存两组逐回合卸力、跑满、摔倒和终止项。默认 `--estimator chest` 使用原胸部模型。

## 双肩 · EXP-079

按[肩推环境说明](../shoulder/simulation/README.md)准备上游策略包和仿真环境，需要原 EXP-079 配套的源码、初态池、标定与 prior。设置 `SMP_POLICY_BUNDLE` 指向该策略包，使用新的结果目录。

```bash
python -m pip install ./shoulder ./fusion
python shoulder/simulation/run_closed_loop.py \
  --policy-bundle "$SMP_POLICY_BUNDLE" --estimator fusion \
  --per-case 200 --seed 12139400 --out outputs/fusion_shoulder
```

可先用 `--per-case 2` 和单独的输出目录检查接线。输出包含 `truth.npz`、`estimate.npz` 和 `summary.json`。汇总中的 `unload_success` 要求命中并触发回撤判据，`unload_success_and_full` 还要求跑满。`unload` 记录原始回撤判据。默认 `--estimator shoulder` 使用原肩部模型。

## 验证范围

发布入口已在 A100 上用胸部 C 档 4 对初态、双肩各 2 对初态检查融合模型与策略接线。完整[评测表](evaluations/README.md)来自发布前的同权重配对闭环实验，使用各自原任务环境。复跑时请核对权重、种子、环境资产和终止配置。浮点计算与仿真求解差异可能影响个别回合。
