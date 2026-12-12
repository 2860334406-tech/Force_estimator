# MuJoCo 肩推配对闭环

> 使用共享胸肩模型时，安装融合包并传入 `--estimator fusion`。见[融合版运行命令](../../fusion/simulation.md)。

CPU 样例和权重已经自包含。这里的完整模拟另需 [原 SMP EXP-079 策略包](https://github.com/qc-1/smp/tree/a9a52a6124a4876cdd2033724656fcd420bafdfd/policy/exp079_bounded_reload_v1) 的环境源码和资产，需要上游的读取权限。不要用胸部环境代替。程序不需要原训练服务器或它的路径。

1. 获取上游仓库对应版本。将此策略包内 Git LFS 对象实际拉取到本地。
2. 使用上游锁定的环境依赖（Linux、Python 3.11+、CUDA、PyTorch、mjlab、MuJoCo Warp）。[测试版本](requirements-verified.txt)列出本次实际的依赖版本；先按上游构建环境，再在同一 Python 环境执行 `python -m pip install -e ./shoulder`。
3. 将下文变量 `SMP_POLICY_BUNDLE` 指向上游 `policy/exp079_bounded_reload_v1` 目录。该目录须有 `source/`、`prior.pt`、`calibration.pt`、`action_reference.json`、`shared_reference.json`、`matched_evaluation_gsi.pt`。不需要再次传入上游政策权重，入口默认用本仓库的原版 `shoulder/policy/policy.pt`。

从本仓库根目录启动：

```bash
export SMP_POLICY_BUNDLE=/path/to/smp/policy/exp079_bounded_reload_v1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
python shoulder/simulation/run_closed_loop.py \
  --policy-bundle "$SMP_POLICY_BUNDLE" --per-case 2 --seed 804192 \
  --out outputs/shoulder_smoke
```

两档四侧共八工况。确认可运行后用 `--per-case 200` 和新的结果目录重跑。按可用 CPU 核数调整 `--workers`。同一 Actor 的两臂分别输入原生真值与估计结果，多环境以同种子、同批初态启动。末段保存两臂 `*.npz` 与 `summary.json`，包含 12 秒完成率、有效帧、力/路由指标与具体终止原因。配对初态哈希、Actor 首层接线和实际触肩速度在代码中检查。GPU 碰撞求解的细小差异可能使重跑的个别终止回合变化。
