# E2 Reference 九帧概率载荷轨迹：正式协议与开发基准

实现版本：`physbelief-bench 0.3.1`。**196/196 个正式 Run 完成，独立逐行审计和发布复验全部通过。**
协议：`e2_reference_trajectory_protocol_v1_frozen`。发布：`e2-reference-trajectory-release-v1`。
研究范围为七名参与者的 development cross-validation，没有独立最终测试参与者。

## 正式训练前的数值决策

诊断计划先保存在 `artifacts/E2/e2-formal-readiness-v1/diagnostic_plan.json`。
AMP 与 FP32 对照使用同一 V-JEPA fold 00 / seed 0、初始模型、Train/Validation 数据、
AdamW、batch、学习率、25 epochs 和 patience 5。没有使用 Calibration 做选择。

| 诊断 | 原 AMP FP16 | FP32 |
|---|---:|---:|
| 训练尝试 | 5,850 | 5,850 |
| 成功 optimizer updates | 5,836 | 5,850 |
| 非有限梯度 skips | 14 | 0 |
| GradScaler initial → final | 65,536 → 8 | 关闭 |


两次训练的 loss、checkpoint 和预测分布均有限、数值正定。FP32 的协方差条件数并未改善，
不能宣称 FP32 解决了统计过度自信或病态协方差；选择依据是全部更新成功、取消动态 loss scaling，
并对所有神经模型使用同一精度。诊断表明选择过程没有追求更低的单折分数。
不改变 Cholesky floor、head、学习率或其他训练超参数。

FP32 诊断已完成训练及预测后，最后的 provenance 写入发现 cache audit 路径指向诊断目录。
随后修复公共路径引用并补写 run record，没有重训或改写数值输出。该记录明确保留补写说明，
不作为正式 Run，也不替代正式矩阵中的 fold 00 / seed 0。

## Energy Score 的随机误差

保持同一 Energy Score 定义：

\[
\widehat{ES}=M^{-1}\sum_m\|X_m-y\|_2
-\frac{1}{2M}\sum_m\|X_m-X'_m\|_2.
\]

`X` 与 `X'` 来自两组独立 iid 标准正态样本，经过同一 Gaussian Cholesky 变换。
旧集成对所有预测行共享同一个随机 bank，行间 Monte Carlo 误差相关，不能借助大量样本消除。
16 个独立 root seeds 的试验显示，即使 4,096 draws，宏平均波动仍很大。

重复试验比较了 256、1,024 和 4,096 draws 以及两种随机流设计。共享 bank 的误差相关；按物理 cutoff 固定独立随机流后，宏平均估计的随机波动明显减小。单折诊断的具体分数和个体级资料保留在受控研究环境。

正式采用 **1,024 draws、按物理 cutoff 独立的固定随机流**。相同 cutoff 在不同模型、
fold、训练 seed 和 epoch 间使用相同随机数，保留配对比较；不同 cutoff 不共享随机 bank。
256 draws 在修正 coupling 后已明显稳定，1,024 提供四倍采样余量，选择依据为随机误差，
而非最低分数。根 seed 为 `20261123`；独立诊断 root seeds 为 `20261200…`。

每个 cutoff 的 entropy 为
`int.from_bytes(sha256(f"{seed}:{physical_cutoff_id}".encode()).digest()[:16], "little")`，
使用 `PCG64(entropy).standard_normal((2,M,9))`。无 antithetic pairing，行排序和 batch 大小不改变结果。
GPU binary64 与 NumPy 同定义 ES 的最大检查误差为约 `7.1e-15 N`。

保存的 25 个 FP32 checkpoint 在 256 / 1,024 / 4,096 draws 下均选中 epoch 25。
诊断后期的改善大于该次 Monte Carlo 波动。保留统一的 25 epochs / patience 5；结果属于预算受限比较，
不宣称已收敛，也不基于一折结果给特定模型延长预算。
Monte Carlo 误差检查只覆盖 V-JEPA fold 00，不能把其 SD 当作其他模型误差的上界。

## 冻结设计与执行

目标和数据沿用 [E2 集成审计](e2_trajectory_integration.md)：全部 167,123 个 Reference Natural
physical cutoffs、434 episodes、七名参与者，九帧目标的均值与 E1 Reference 标签最大误差为零。
没有删除样本、重新提取 cache 或调整参与者角色。

八个视觉模型沿用 `configs/features/e2_frozen_e1_registry.yaml` 的既有特征及 reader。
Backbone 全部冻结，视觉 head 统一为 `D→256→128→54`；Time-only 沿用合法八维特征和
`8→32→32→54`。54 个输出为九个均值和 45 个 Cholesky 下三角参数，对角为 softplus + 0.001。
Prior 每折以 Train episode 等权估计一次九维 Gaussian，使用预设 covariance floor。
各维 target mean/std 只由 Train 拟合，反变换同时恢复均值和 Cholesky 的行尺度。

所有神经模型使用 FP32 head 前向、loss、反向和推理；关闭 autocast、GradScaler 和 TF32，
`float32_matmul_precision=highest`。Prior 为闭式 float64 矩估计，不涉及 optimizer。
所有评分使用原始 N 单位和 binary64。Variogram Score 固定为 p=1、全部 i<j、
权重 `1/(j-i)` 并除以权重和，Gaussian 绝对差期望解析计算，单位 N²。
joint NLL 含完整 Gaussian 归一化常数和九维尺度变换。

训练预算继续继承对应 E1 配置：图像 batch 2,048 / lr 0.001，视频 batch 512 / lr 0.0003，
Time-only batch 4,096 / lr 0.001。统一 AdamW、weight decay 0.0001、clip norm 1、
25 epochs、patience 5、min delta 0.0001。以固定 1,024 draws 的 raw Validation
episode-macro ES 选 checkpoint；Calibration 隔离保存，没有校准或模型选择权限。

正式配置为 `configs/experiments/e2_formal.yaml`；协议、精度决策、矩阵、源码逐文件 SHA-256、
回归结果和诊断 checkpoint 的内容身份在训练前固化到
`artifacts/E2/e2-reference-trajectory-protocol-v1/`。
没有主仓库 Git metadata，不能虚构 commit；以 source snapshot 标识当前实现。

冻结 configuration hash：`18cd0e076da99c52d41a49ab0c15a3a373f3a165c033d3649b393f3efa75a147`。
冻结 source snapshot：`207068c8e0acfd96eff3dcbc3675529bef5bcab9be7cad507d2e3816f22a558d`。

矩阵为八视觉 + Time-only 各 7 folds × 3 seeds，以及 Prior 每折一次，共 196 个正式 Run。
正式目录与集成/诊断目录隔离，遇失败保存 failure record，禁止用集成结果填补。

## 命令

```bash
PYTHONPATH=src python -m physbelief.experiments.e2_benchmark verify-protocol
PYTHONPATH=src python -m physbelief.experiments.e2_benchmark run-all
PYTHONPATH=src python -m physbelief.evaluation.e2_benchmark build
PYTHONPATH=src python -m physbelief.evaluation.e2_benchmark verify
PYTHONPATH=src python scripts/audit_e2_infrastructure.py verify
```

独立 evaluator 从冻结均值、Cholesky 和目标重建全部五项评分，不调用生产评分 helper。
Energy Score 独立生成同协议随机数并直接计算两组预测之差；marginal CRPS 和 VS 用
SciPy 公式，joint NLL 用独立 `torch.distributions.MultivariateNormal`。
同时检查 checkpoint strict reload、Train normalizer、物理 cutoff / sample / split 身份，
以及 checkpoint 恢复后的首个完整推理 batch。Validation 与 Calibration 都核对逐行数值，
主要汇总只接受 Validation，并按 episode → seed → Validation participant → participant macro 聚合。

## 正式结果

以下均为 Reference `(9,9)`、Natural Support，按 sample → episode → seed → Validation
participant → participant macro 聚合。Prior 每折只有一次确定性拟合，不复制伪 seed。
所有指标越低越好；Mean frame Median MAE 对九个 Gaussian marginal 的中位数计算，等于各维均值。

| Model | Energy Score (N) | Mean frame CRPS (N) | Mean frame Median MAE (N) | Variogram Score (N²) | Joint NLL |
|---|---:|---:|---:|---:|---:|
| Gaussian Prior | 15.8153 | 5.0580 | 6.8786 | 7.2232 | 12.5372 |
| Causal Time-only | 16.3414 | 4.9783 | 6.9130 | 48.0585 | 27.7230 |
| ResNet-50 Static | 14.5953 | 4.6637 | 6.1823 | 6.3432 | 13.9071 |
| DINOv2 Static | 14.6694 | 4.6838 | 6.2175 | 6.6023 | 12.5381 |
| R(2+1)D-18 | 14.0180 | 4.4765 | 5.9490 | 6.0883 | 14.4494 |
| TSM-ResNet50 | 14.7968 | 4.7192 | 6.3403 | 7.2454 | 15.7182 |
| SlowFast R50 | **12.6714** | **4.0347** | **5.3641** | 5.5984 | 16.4699 |
| MViT v2-S | 13.1614 | 4.1894 | 5.6304 | 6.1044 | 12.3656 |
| VideoMAE ViT-B | 14.5674 | 4.6523 | 6.2947 | 6.8027 | 11.1255 |
| V-JEPA 2.1 | 13.0116 | 4.1544 | 5.6072 | **5.2957** | **9.3357** |

在本次开发汇总中，SlowFast 的 ES、marginal CRPS 和 Median MAE 最低；V-JEPA 的 VS 和
joint NLL 最低。不同联合概率指标的排序并不相同，不能据此声称某个模型的整个分布全面占优。
Time-only 的 joint ES、VS 和 NLL 均未超过 Prior；21 个 Run 的最佳 epoch 为 1（15 个）
或 2（6 个），全部按固定 patience 合法早停。没有因该结果而重训、改协方差或延长预算。

这些数值是七人开发交叉验证的汇总排名，不证明逐参与者稳定胜出、总体显著性或独立测试优势。
MC 精度评估来自 V-JEPA 单折；表格小数位用于记录计算结果，不代表统计不确定性只有这些小数位。
八个 backbone 的预训练、容量和输入形式不同，不将本表解释为等算力或单因素架构消融。

### 完整矩阵的数值记录

- 196/196 Run：168 个视觉、21 个 Time-only、7 个确定性 Prior；失败记录为 0。
- 神经模型累计尝试 / 成功 optimizer updates 为 743,202 / 743,202，非有限梯度 skip 为 0。
- 134 个 Run 以 `maximum_epochs_completed` 结束，55 个因 patience 结束；Prior 7 个为闭式拟合。
- 实际有 **136 个**神经 Run 完成 25 epochs，其中两个恰在 epoch 25 触发 patience。
  83 个 Run 的最佳 checkpoint 为 epoch 25。生成的 comparison report 中 max-budget 计数采用
  `maximum_epochs_completed` 终止原因；实际完成 epoch 数以本节和 `training_stability_summary.json` 为准。
- 所有已记录 loss、pre-clip gradient norm 和预测均有限；最大的 pre-clip norm 约 `3.52e11`，
  按冻结规则执行 norm 1 clipping，没有修改 optimizer 或 floor。
- 最小预测协方差特征值约 `2.03e-12 N²`，说明部分协方差接近奇异。正定和有限性通过不能
  解释为良好条件或完全校准。全量审计中的最大 condition number 约 `4.07e14`；这些分布仍通过
  Cholesky 检查，完整密度也通过独立三角求解验证。没有事后修改 covariance floor。
- 所有 Run 记录的 elapsed time 累加约 12,412 秒，包含数据加载、训练、评分和导出，
  多 worker 并行重叠；该量不是 GPU compute hours，也不用于宣称等算力比较。

定向测试 `18 passed`，全仓 `288 passed, 38 warnings`；新增训练、评分、协议脚本的 Ruff 检查通过。
warnings 来自既有 xFormers 缺失、官方 TorchScript/SDP 弃用提示和 VideoMAE processor 性能提示。

### 全量独立验收

| 检查 | 结果 |
|---|---:|
| 正式矩阵 / 失败 / integration 替代 | 196 / 0 / 0 |
| checkpoint 恢复和首个完整 batch 重放 | 189 个神经 strict load + 7 个 Prior 精确重载；最大重放误差 0 N |
| 原始 Validation / Calibration 预测文件 | 各 196，共 392 |
| Validation / Calibration prediction rows | 各 4,679,444 |
| Calibration 进入主要指标 | 0 行 |
| 每个模型每个 seed 的 Validation 物理支持集 | 167,123 cutoffs，完全匹配 E1 |
| 预测身份、目标和正定性 | 全量通过 |
| Run 配置副本与冻结配置 | 196 份逐字节一致 |
| Run source snapshot | 196 份与冻结身份一致 |
| 发布文件 SHA-256 | 71 / 71 通过 |
| 预测文件 SHA-256 | 392 / 392 通过 |

独立 oracle 复算全部 9,358,888 个 Validation + Calibration prediction rows。与存储分数的最大绝对差为：

| Metric | 最大差异 |
|---|---:|
| Energy Score | `8.53e-14 N` |
| Mean frame CRPS | `2.84e-14 N` |
| Mean frame Median MAE | `0 N` |
| Variogram Score | `4.55e-13 N²` |
| Joint NLL | `3.54e-8` |

冻结审计实现使用绝对容差：joint NLL `2e-7`，其他分数 `2e-8`。所有记录通过，未放宽容差。
Prior 另由逐样本 episode 权重重建 Train mean/covariance，与冻结闭式参数一致。
全量权威目标、fold / split 身份和 Train-only target normalizer 均重新验证。

既有 E1/T1、Stage 0 及 benchmark 的 15,316 个文件 bytes/mtime 无变化；八份复用 cache、
源 label/frame、E1 manifest 和 splits 的 SHA-256 无失败。E1 development 的 14 个发布文件
及 224 个预测文件另行全量复验 SHA-256，失败 0。此处是完整性复验，不改变历史 E1 评分或审计结论。

### 产物

正式 Run：`artifacts/E2/e2-reference-trajectory-v1/models/<model>/<fold>/seed_<seed>/`。
每个 Run 含 `configuration.yaml`、`frozen_protocol.json`、`best.pt`、Validation/Calibration
冻结分布预测、逐层级指标、`training_history.json`、`precision.json`、`result.json` 和 v2 `run.json`。
Prior 另保存闭式 `parameters.json`，history 为空、optimizer steps 为 0。

发布目录 `artifacts/E2/e2-reference-trajectory-release-v1/` 包括：

- [正式汇总 CSV](../artifacts/E2/e2-reference-trajectory-release-v1/model_summary.csv) 和 `model_summary.parquet`；
- `episode_metrics.parquet`、`run_metrics.parquet`、`participant_metrics.parquet` 和 `prediction_index.parquet`；
- `model_audits/*/audit.json`：196 Run / 392 文件的独立数值、身份、正定和 hash 验收；
- `training_stability_summary.json`、`joint_nll_tail_diagnostics.parquet` 和 `numerical_readiness/`；
- `completeness.json`、`non_mutation_verification.json`、`run_configuration_copy_check.json`、
  `e1_frozen_release_verification.json`、`release_manifest.json`。

NLL 尾部分位数为 prediction-row pooled 诊断，不能替代主要 participant-macro NLL；连续密度的 NLL
可以为负，不是负概率。Gaussian 在整个 R⁹ 上有支持域，也没有精确零点质量；本阶段没有声称
解决非负载荷分布或完成校准。136 个 epoch-cap Run 和高条件数是本发布的明确解释边界。

补充数值摘要的只读重建命令（从项目根目录执行，写入独立 E2 release 的派生摘要）：

```bash
python artifacts/E2/e2-reference-trajectory-release-v1/supplemental_numerical_report.py
```

重建发布后再运行 `physbelief.evaluation.e2_benchmark verify` 检查最终内容身份。
T1/E1 的历史预测、数据和缓存保持冻结。本阶段完成 E2，不启动 E3–E6。
