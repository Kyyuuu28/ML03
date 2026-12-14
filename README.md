# ML2026 Assignment 3 — Network Intrusion Detection

本项目使用 NumPy + pandas 独立实现 XGBoost 风格的二阶梯度提升决策树（GBDT），根据网络连接特征预测正常/攻击流量。实现不调用 XGBoost、LightGBM、CatBoost、scikit-learn、PyTorch 等现成机器学习模型。

## 文件说明

- `model.py`：二阶梯度提升树、直方图分裂、正则化叶权重、编译式单样本推理和安全预测缓存。
- `solution.py`：作业要求的 `Solution.fit` / `Solution.forward` 接口。
- `evaluate.py`：项目附带的本地评测程序。
- `baseline_model.py`：初始版本模型，仅供 `analysis.py` 做优化前后对照，不参与最终提交模型推理。
- `analysis.py`：在相同训练数据、相同 2,000 条公开测试样本和相同 10 线程接口下，对初始版本与优化版本进行对照。
- `analysis_results.json`：对照实验实际运行结果。
- `result.json`：最终版本对完整 40,000 条公开测试数据的一次完整评测结果。
- `repeat_result.json`：同一最终代码的第二次完整评测结果，用于检查计时波动。
- `report.md`：算法设计、优化方法、实验设置和结果分析。
- `train.csv`、`test_public.csv`：作业数据。
- `requirements.txt`：依赖列表。

## 环境

建议 Python 3.11 或课程指定环境。依赖仅为 NumPy 和 pandas：

```bash
pip install -r requirements.txt
```

## 运行

```bash
# 快速接口检查
python evaluate.py --rows 5000

# 完整公开测试集评测（40,000 条）
python evaluate.py --test test_public.csv --out result.json

# 初始版本与优化版本的对照实验（2,000 条相同测试样本）
python analysis.py
```

`evaluate.py` 会从 `train.csv` 训练模型，并通过 `Solution.forward` 对测试样本进行单条预测。公开测试标签只用于评估指标，不进入模型训练。`analysis.py` 中的初始版本仅用于实验对照，不会被 `solution.py` 导入。

## 最新完整评测结果

| 指标 | 结果 | 要求/参考 |
|---|---:|---:|
| ROC-AUC | 0.994281 | ≥ 0.98 |
| Accuracy | 0.987225 | 越高越好 |
| Training Time | 0.902 s | 越短越好 |
| Testing Time | 0.712 s | 越短越好 |
| Latency | 0.801 s | 参考基线 1.11 s |

同一代码第二次完整评测 Latency 为 0.752 s。不同运行时的训练和推理时间会受 CPU 负载、操作系统调度和 Python 环境影响，最终以提交机器上的重新评测结果为准。
