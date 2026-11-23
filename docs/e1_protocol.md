# E1 冻结协议

协议版本：`e1-protocol-v1`  
数据版本：`cea37de99be44078f0e4b9796fd6f614d9110dc2`  
配置入口：`configs/experiments/e1.yaml`  
验证环境：Python 3.12.3，`requirements/e1-validated.txt`

## 任务

每个样本使用截至 `cutoff_frame=t` 的 16 帧合法 RGB 历史，预测

\[
Y_t=\frac{1}{9}\sum_{k=1}^{9}F_{\mathrm{pub}}(t+k).
\]

输入特征来自 E1.2 固定 DINOv2 ViT-S/14 全局帧特征缓存。模型侧只接收特征、有效观察掩码和任务时距；`TargetBatch` 独立保存载荷标签、样本 ID 和 fold。Static 只读截止帧特征，Temporal GRU 严格按顺序读取 `t-15..t`，缓存查询要求全部帧连续并以 cutoff 结束。

## 折与数据角色

七个开发折分别拥有 5 名 Train、1 名 Validation、1 名 Calibration 参与者。每一折和随机种子都独立拟合模型与 Train-only 标准化统计：

- Train：优化 constant-free Gaussian NLL。
- Validation：每个 epoch 计算 CRPS，用于早停和 checkpoint 选择。
- Calibration：checkpoint 选定后才开放，只拟合保持均值不变的全局 Gaussian dispersion factor。
- 当前没有 Future Held-out Test。这些结果只能称为参与者独立开发交叉验证。

当前冻结配置对 Train 中全部合法密集窗口采用等权采样。由于窗口重叠，统计汇总先在每个 fold 内对三个随机种子求均值，再对七个 held-out participant fold 做宏平均。种子不作为额外参与者，也不构成默认 ensemble。

## 模型

| ID | 输入 | 结构 | 输出 |
|---|---|---|---|
| Gaussian Prior | 无样本输入 | Train episode-balanced 全局矩估计 | Gaussian |
| Causal Time-only | 截止帧相对首帧的 elapsed 特征和固定周期基函数 | 32/32 MLP | Heteroscedastic Gaussian |
| Static RGB | 截止帧 384 维 DINOv2 特征 | 256/128 MLP，dropout 0.1 | Heteroscedastic Gaussian |
| Temporal GRU | 16×384 有序特征 | 2 层 GRU，hidden 256，head 128 | Heteroscedastic Gaussian |

视觉模型使用 AdamW、Train-only 标签标准化、严格正标准差和梯度裁剪。反变换同时恢复预测均值和标准差。正式种子固定为 `[0, 1, 2]`。

## 评分与校准

主指标是 float64 解析 Gaussian CRPS。辅助指标为预测中位数 MAE、RMSE、NLL、50%/80%/90% Coverage、区间宽度、Interval Score 和 `P(Y<0)`。所有正式 run 同时保存 raw 和 calibrated 结果，校准后结果不会覆盖 raw 结果。

校准方法只缩放标准差。它能改善 Calibration 参与者上的 Gaussian likelihood，但不保证迁移到另一个 Validation 参与者后改善 CRPS；E1.3 实际观察到明显的参与者迁移失败，因此两个版本必须并列报告。

2026-11-06 可信度审计后，Raw、episode-macro CRPS 被确定为 E1 当前主要开发结果。Dispersion Scaling 保留为预注册但失败的对照，不用于替代 Raw 主表。审计还确认最初 E1.3 表采用了窗口微平均；正式开发主表改用预声明的 episode 宏平均，原窗口表作为诊断保留。

## 可复现性与 provenance

每个正式 run 保存：

```text
artifacts/E1/e1-protocol-v1/models/<model>/<fold>/seed_<seed>/
├── best.pt                    # 需要训练的模型
├── training_history.json      # 需要训练的模型
├── parameters.json            # baseline 参数或输入审计
├── calibration.json
├── validation_raw.parquet
├── validation_calibrated.parquet
├── calibration_raw.parquet
├── metrics.json
├── result.json
└── run.json
```

逐样本表显式记录 `sample_id/source_id`、数据 fold、`model_fold_id`、模型 ID、观察截止帧和未来目标窗口。`run.json` 记录代码版本、数据版本、任务配置 hash、fold、模型配置和 seed。当前目录没有 Git 元数据，代码版本因此记录为 `package:0.2.0;git:unavailable`；复现时应将仓库提交到 Git 后再生成发布用 run record。

运行入口：

```bash
PYTHONPATH=src python -m physbelief.experiments.e1 smoke --device cuda
PYTHONPATH=src python -m physbelief.experiments.e1 baseline-all --device cuda
PYTHONPATH=src python -m physbelief.experiments.e1 train-all --device cuda
PYTHONPATH=src python -m physbelief.experiments.e1 summarize
```

`summarize` 要求 70 个正式 run 全部存在，核对每个预测文件与对应 fold manifest 的样本集合、参与者、模型 fold、模型 ID、时距、有限性和正尺度；任何不一致都会失败。
