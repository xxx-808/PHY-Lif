# E1.6 统一开发发布与 E2/E6 交接

完成日期：2026-11-07  
发布标识：`e1-development-v1`  
范围：七参与者独立开发交叉验证；当前没有独立 held-out test。

## 冻结内容

E1.6 没有训练新模型，也没有改变 Stage 0 样本、目标、折或预测。它从已有冻结产物重建统一评价视图，并纳入 8 个模型：Gaussian Prior、Causal Time-only Gaussian、Static RGB Gaussian、Temporal GRU Gaussian、Temporal GRU GMM K=3、Adapted GRU Gaussian、Temporal Transformer Gaussian 和 Diagonal Kalman-inspired Visual RKN Gaussian。

主评价固定为各折 Validation 参与者的 raw 预测，依次按 sample → episode → seed → participant 聚合。Calibration 参与者没有进入主表。旧的 dispersion-scaled 预测保留为失败诊断，默认索引只推荐 raw 文件。

## 统一开发结果

| 模型 | Episode-macro CRPS ↓ | 参与者 bootstrap 95% 区间 | MAE ↓ | 80% Coverage | 80% Width N ↓ | `P(Y<0)` |
|---|---:|---:|---:|---:|---:|---:|
| Adapted GRU Gaussian | **3.5011** | [2.7305, 4.5470] | **4.6066** | 0.8171 | 10.6836 | 0.2683 |
| Temporal GRU GMM K=3 | 3.8154 | [3.0523, 4.9639] | 5.0755 | 0.8335 | 14.5803 | **0.1772** |
| Temporal GRU Gaussian | 4.1153 | [3.3404, 5.2159] | 5.3529 | 0.7832 | 10.7637 | 0.2302 |
| Temporal Transformer Gaussian | 4.1396 | [3.2895, 5.3354] | 5.3421 | 0.7893 | 11.3632 | 0.2637 |
| Static RGB Gaussian | 4.1578 | [3.3890, 5.2274] | 5.5433 | 0.8311 | 13.7968 | 0.2477 |
| Diagonal Kalman-inspired Visual RKN Gaussian | 4.1747 | [3.3948, 5.3208] | 5.4551 | 0.8010 | 12.1057 | 0.2496 |
| Causal Time-only Gaussian | 4.7413 | [4.1870, 5.6622] | 6.5292 | 0.8886 | 21.3543 | 0.2677 |
| Gaussian Prior | 4.8834 | [4.3429, 5.7943] | 6.6222 | 0.9011 | 24.6139 | 0.2907 |

参与者聚类 bootstrap 以 7 名 Validation 参与者为重采样单位，使用 20,000 次固定种子重复。区间用于描述参与者异质性；参与者数量很少，不能把它理解为未来独立测试上的精确置信保证。

E1.6 的统一主表对每个 episode 等权，因此部分 Gaussian 数值与 E1.3 早期按样本汇总的表不同。例如 Temporal GRU Gaussian 从早期表的 4.0631 变为统一口径的 4.1153。底层预测、样本和逐行分数没有变化；后续跨模型引用应以本发布的 episode-macro 数值为准。

## 冻结比较结论

- Static RGB 相对 Prior 的 CRPS 差为 `-0.7256 N`，7/7 折更好；相对 Time-only 为 `-0.5834 N`，6/7 折更好。开发数据支持视觉具有额外预测价值。
- Temporal GRU 相对 Static 仅 `-0.0426 N`，2/7 折更好，bootstrap 区间跨 0。冻结视觉特征下没有稳定的时序优势。
- GMM 相对匹配 Gaussian 为 `-0.2999 N`，7/7 折更好。更灵活的条件分布在匹配架构下稳定改善 CRPS。
- Adapted GRU 相对 Frozen GRU 为 `-0.6142 N`，7/7 折更好；`>1 N` 条件 CRPS 由 6.6473 降至 5.8366。开发结果支持视觉表征适配缓解了冻结表示的限制。
- Adapted GRU 相对 GMM 为 `-0.3143 N`，但只在 5/7 折更好，不能据此声称它对所有参与者稳定超过 GMM。
- Transformer 相对 GRU 为 `+0.0243 N`，Visual RKN 相对 GRU 为 `+0.0595 N`。当前配置没有展示更稳定的时序架构收益。

精确符号检验与 bootstrap 都以参与者为单位。7/7 同方向时双侧符号检验最小值为 `0.015625`；其余比较的统计分辨率较低。

## 可靠性与物理限制

- 旧 dispersion scaling 使 GRU、Static、Time-only 和 Prior 的 CRPS 分别变化 `+2.2550`、`+0.8303`、`+0.1272` 和 `+0.0233 N`。Raw 继续作为正式开发结果。
- GMM 平均有效成分数为 2.5451，最大权重大于 0.95 的样本占 2.6335%，分量尺度范围为 0.1170–18.5487 N。没有全局单分量塌缩，但局部主导仍需保留诊断。
- 全部实数域分布仍向负载荷分配概率。Adapted GRU 虽然 CRPS 最低，平均负域质量仍为 26.83%。它没有解决非负支持域和精确零值结构；后续 Hurdle 对照仍有独立科学动机。
- `>1 N` 是事后条件诊断，没有用于模型选择。完整的状态分组可靠性分析属于 E2。

## Provenance 验收

- 154 个 raw Run、70 个 legacy calibrated 诊断文件，共索引 224 个预测文件和 5,347,936 行。
- 每个模型均覆盖 167,123 个唯一 Validation 样本；同一模型跨 Validation folds 没有重复物理样本。
- 样本集合、fold、Validation 参与者、source ID、目标窗口和分布类型全部通过核对。
- CRPS、NLL、绝对误差和负域质量逐行复算最大误差为 0；目标表示最大差为 `3.803e-6 N`，低于冻结容差 `1e-5 N`。
- 发布后重新检查 14 个发布文件和 224 个预测文件的字节数与 SHA-256，失败数为 0。
- 当前工作目录没有 Git 元数据，release 明确记录 `git_unavailable_in_current_workspace`。数据版本、配置哈希、Run ID、模型 ID、Checkpoint 路径及哈希均已冻结；这项代码版本限制不能由文件哈希替代。

## E2/E6 读取方式

E2/E6 使用 `prediction_index.parquet`，不加载 RGB 或 Checkpoint：

```python
from physbelief.evaluation import FrozenPredictionIndex

index = FrozenPredictionIndex.load(
    ".", "artifacts/E1/e1-development-v1/prediction_index.parquet"
)
prediction = index.read(
    "adapted_gru_gaussian", fold_id="dev_fold_00", seed=0
)
```

索引默认选择 `variant == "raw"` 且 `recommended_for_reuse == true`。若研究 calibration failure，可以显式读取 `calibrated`；它不能作为默认概率输出或独立校准评价。

## 主要产物

```text
artifacts/E1/e1-development-v1/
├── release_manifest.json
├── prediction_index.parquet
├── prediction_index_schema.json
├── provenance_audit.json
├── release_files_sha256.csv
├── run_metrics.parquet
├── episode_metrics.parquet
├── participant_fold_metrics.parquet
├── model_summary.parquet
├── paired_comparisons.parquet
├── stratified_metrics.parquet
├── stratified_summary.parquet
├── distribution_diagnostics.parquet
└── extreme_predictions.parquet
```

人类可读主报告位于 `artifacts/E1/e1-protocol-v1/reports/e1_development_report.md`。复现与复验命令为：

```bash
physbelief-e1-release build
physbelief-e1-release verify
```

任何会改变样本、目标、聚合、纳入模型、分布参数或预测文件的更新必须使用新的 release id。当前发布仅是开发交叉验证交付，不能命名为最终 Benchmark 性能，也不能替代未来独立参与者测试。
