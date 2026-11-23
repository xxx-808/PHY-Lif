# E2 概率载荷轨迹预测：E1 基础设施审计与单模型集成

日期：2026-11-23  
实现版本：`physbelief-bench 0.3.0`  
配置：`configs/experiments/e2_trajectory.yaml`  
范围：E2 目标、共享联合分布 head、评价器和 V-JEPA 单折单 seed 工程集成。

状态：**已完成**。全量目标一致性、八份 E1 cache 复用、定向/回归测试、单次完整训练、
checkpoint 恢复、独立评价和既有产物非变更检查均通过。

## 任务与 E1 基础设施

E2 预测同一 E1 Reference `(H,W)=(9,9)` 窗口中的完整向量：

\[
\mathbf Y_t=[F_{\rm pub}(t+1),\ldots,F_{\rm pub}(t+9)]\in\mathbb R^9.
\]

权威输入是 `02_benchmark_samples/forecast_manifest.parquet`、
`02_benchmark_samples/splits.json` 和 `01_preprocessed/{frames,labels}/`。
逐帧发布载荷沿用 Stage 0 的 `sum(raw Sensel counts)/1736`，单位为 N，转换版本为
`egopressure_counts_sum_div_1736_v1`。E2 从已有逐帧 `force_N` 构造目标。

沿用七折参与者独立划分，每折 5 Train / 1 Validation / 1 Calibration，训练 seeds 为
`0/1/2`。原 `sample_id` 包含 fold 身份，完整保留；物理身份由
`(participant, sequence, cutoff_frame)` 对齐，E2 另生成稳定的 `physical_cutoff_id`。
合法观察窗口始终是 `t-15…t`。图像模型复用 E1 cutoff 帧表示，视频模型复用完整合法 clip
表示；目标、压力历史和未来 RGB 都不进入模型特征。

已复用的实现包括 `ForecastFeatureDataset`、`FrameFeatureStore`、
`CutoffClipFeatureStore`、`GaussianHead` 的隐藏层、E1 的 seeded DataLoader / seed 初始化、
Time-only 特征函数、配置加载以及 `physbelief-run-provenance-v2` 的产物哈希写入。
联合分布的 loss、预测序列化和 Energy Score 选择由独立的 E2 adapter 实现。

历史 `configs/experiments/e2.yaml` 定义的是 E1 标量预测诊断；本次使用独立的
`e2_trajectory.yaml`。共享协议验证器只为 `future_load_trajectory` 增加严格的 E2 分支，
既有 E1 配置和旧诊断配置继续通过兼容性测试。

## 全量目标验收

| 检查 | 结果 |
|---|---:|
| E1 Reference Natural cutoffs | 167,123 |
| 有效九帧轨迹 | 167,123 |
| 无效轨迹 / 删除样本 | 0 / 0 |
| Episode / participant | 434 / 7 |
| 七折 manifest 行身份检查 | 1,169,861 行，失败 0 |
| 轨迹均值与 E1 标签最大误差 | **0 N** |
| 预设均值绝对容差 | `1e-10 N` |

每个样本检查 16 帧历史和九帧目标处于相同有效 joint segment、帧号连续、participant /
sequence 一致、未来 label 有效且有限、发布载荷转换版本一致。
目标边界必须严格为 `cutoff+1…cutoff+9`。所有七折均核对原始 sample ID、物理 cutoff、
participant 角色、history / target 边界和 E1 标签。任何失败会输出审计错误并拒绝发布缩减后的目标集。

目标只按物理 cutoff 保存一次，fold 与角色继续由权威 E1 manifest 提供。
发布位于 `artifacts/E2/e2-trajectory-targets-v1/`：
`targets.parquet`、`target_audit.json` 和 `release_manifest.json`。
目标及所有 868 个源 frame/label 文件记录 SHA-256。

## 冻结表示复用

八份 cache 均通过全部 167,123 个合法 history/cutoff 的读取验收，维度和有限值检查通过。
全部 cache 文件内容哈希与已冻结 shard / metadata 清单核对，失败为 0。

| E1 表示 | 现有 reader | Head 输入维度 | E2 可训练参数 |
|---|---|---:|---:|
| ResNet-50 Static | FrameFeatureStore，取 cutoff | 2,048 | 564,406 |
| DINOv2 Static | FrameFeatureStore，取 cutoff | 384 | 138,422 |
| R(2+1)D-18 | CutoffClipFeatureStore | 512 | 171,190 |
| TSM-ResNet50 | CutoffClipFeatureStore | 2,048 | 564,406 |
| SlowFast R50 | CutoffClipFeatureStore | 2,304 | 629,942 |
| MViT v2-S | CutoffClipFeatureStore | 768 | 236,726 |
| VideoMAE ViT-B | CutoffClipFeatureStore | 768 | 236,726 |
| V-JEPA 2.1 | CutoffClipFeatureStore | 768 | 236,726 |

准确路径、对应 E1 配置和维度由 `configs/features/e2_frozen_e1_registry.yaml` 登记。
缓存读取过程不实例化预训练 backbone。没有重新提取或改变 feature，也没有新增 GRU、pooling、
projection 或 attention。

## 共享联合 Gaussian

视觉 head 保留 E1 的 `D→256→128`、GELU 和 dropout 0.1；输出层改为 54 维：
九个均值以及按 `numpy.tril_indices(9)` 顺序保存的 45 个下三角元素。
对角线使用 `softplus(raw)+1e-3`，其余下三角元素不受约束：

\[
\mathbf Y\mid X\sim\mathcal N(\mu,LL^\top).
\]

训练使用三角求解计算 constant-free joint NLL。Head 前向沿用 CUDA FP16 autocast +
GradScaler；Cholesky 参数组装和 loss 用 FP32，三角求解显式位于 autocast 外。
非有限 loss 直接报错；非有限 unscaled gradient 由 GradScaler 跳过更新，并保存 epoch、
attempt 和 scale before/after。推理及评分检查全部参数有限、Cholesky 对角为正，
并对 `LLᵀ` 再执行数值 Cholesky 验证。

每个 horizon 的 target mean/std 都只由该折 Train 拟合。
若 `D=diag(s_1,…,s_9)`，反标准化为 `mu_N=D mu_z+m`、`L_N=D L_z`，
因此 `Sigma_N=D Sigma_z D`。独立测试验证完整密度的 Jacobian 为 `sum(log(s_i))`。
冻结预测保存 float64 的权威目标、原始 N 单位均值和 45 个 Cholesky 元素。

Gaussian Prior 使用 Train 内 episode 等权的一阶和中心二阶矩；协方差增加预设的
`1e-6 × max(trace(Sigma)/9,1)` 对角项，再作 Cholesky。每折只需一次确定性拟合。
Time-only 直接调用已有 E1 的 8 维合法 elapsed-time 特征与 Train-only 连续特征标准化；
保留 `8→32→32`、无 dropout，只替换 54 维输出，共 3,126 个可训练参数。

训练 budget 从各模型对应 E1 配置继承：图像模型 batch 2,048 / lr `1e-3`，
视频模型 batch 512 / lr `3e-4`，Time-only batch 4,096 / lr `1e-3`；
AdamW、weight decay `1e-4`、最多 25 epochs、patience 5、min delta `1e-4`、gradient clip 1.0。
新任务以 raw Validation episode-macro Energy Score 选 checkpoint。
Calibration 只输出独立 raw 诊断预测，不参与拟合、标准化、早停或主要汇总。

## 统一评价定义

所有指标均在原始 N 单位中逐样本计算：

1. **Energy Score** 是主要联合指标，使用未按维数缩放的 Euclidean norm：
   `mean(||X_m-y||₂) - 0.5 mean(||X_m-X'_m||₂)`。
   固定 PCG64 seed `20261123`，两组独立 `256×9` 标准正态样本。
   同一组 common random numbers 用于所有样本、模型、epoch 和 batch 切分，
   两组不采用 antithetic 配对；有限样本估计值不裁零。单位 N。
2. **Mean per-frame CRPS** 使用九个 Gaussian marginal 的解析 CRPS 再平均。单位 N。
3. **Mean per-frame Median MAE** 使用九个 marginal median，再平均绝对误差。单位 N。
4. **Variogram Score** 固定 `p=1`、全部 `i<j` 时间对，权重为 `1/(j-i)`，
   以全部权重之和归一化：
   `sum(w_ij (|y_i-y_j| - E|X_i-X_j|)^2) / sum(w_ij)`。
   Gaussian difference 的绝对一阶矩使用解析计算，不额外引入 Monte Carlo 误差。单位 N²。
5. **Joint NLL** 使用九维、原始 N 单位的完整 normalized density，保留归一化常数。

汇总严格为 Sample → Episode → Seed → Validation Participant → Participant Macro。
评价器拒绝 Calibration 混入、重复 Run/sample identity、同 fold 多 Validation participant，
以及同一参与者出现在多个 Validation folds。集成阶段的单参与者汇总不能替代七人结果。

## 测试与集成产物

定向测试 `tests/test_e2_trajectory.py`：**14 passed**。
连同 E1 配置、训练及 provenance 检查：**32 passed**。
全仓回归：**284 passed，0 failed，38 warnings**。Warning 为既有 xFormers 缺失、
官方模型/PyTorch 弃用提示及 VideoMAE 独立 processor oracle 的性能提示。
新增 E2 文件和协议接入的 Ruff 检查通过。

测试包含独立 torch MultivariateNormal NLL oracle、协方差反标准化/Jacobian、
独立显式采样 Energy Score、batch/行排列不变性、标准正态 CRPS/variogram 手算值、
相同 marginal 而不同相关结构的对照、退化 Prior 的正定性、缺帧/无效值/边界/参与者错误拒绝，
以及不等长 episode、seed 和参与者的逐级汇总。

V-JEPA 的单折集成使用完整 Natural Support，并执行 checkpoint 严格恢复、预测身份校验和五项评分独立复算。原始单折指标、逐参与者行数和原始预测保留在受控研究环境中；单折结果不是正式 Benchmark 成绩。

工程审计、缓存完整 SHA-256 与回归记录保存在受控研究环境对应的 E2 integration 目录。

## 正式矩阵前的边界

当前 `formal_training_allowed: false`，正式训练矩阵尚未启动。
八种冻结表示、Prior 和 Time-only 已接入共享实现；只有 V-JEPA 的一个 fold/seed 执行了完整集成。
全量评估前需冻结正式 E2 matrix/release 协议，运行七折与三个 neural seeds，
对 Prior 保留每折一次拟合，并统一审计所有任务输出。

Energy Score 的 256 对样本是本阶段明确记录的 Monte Carlo 设置；本次未评估其跨 MC seed
误差或大规模排名收敛，正式使用时应保留这个数值精度边界。
本阶段没有训练或验证其余九个模型的真实 E2 Run；其共享实现/接口可用不等于完成科学比较。
九维 Gaussian 仍允许负载荷，不表示精确零点质量；当前仅验证要求的联合 Gaussian 模型。
结果仍属于七参与者开发协议，没有独立最终测试参与者。

历史 E1/T1 发布及缓存内容保持既有状态。主工作区没有 Git metadata；新 Run 使用共享
provenance v2 保存配置、逐文件源码 snapshot、环境和产物内容身份，不能事后恢复历史 E1 commit。

## 后续正式发布

正式阶段已完成，详见 [E2 正式协议与开发基准](e2_trajectory_benchmark.md)。独立配置
`e2_formal.yaml` 冻结统一 FP32 head 和按 physical cutoff 独立的 1,024-draw ES；196/196
正式 Run 及 392 个预测文件的独立审计和 SHA-256 复验通过。本文件保留集成阶段的历史配置与数值，
集成 Run 没有替代正式矩阵。
