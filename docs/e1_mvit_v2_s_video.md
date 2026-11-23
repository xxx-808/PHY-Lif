# E1 MViT v2-S Video Gaussian Baseline

完成日期：2026-11-19  
任务：E1 Reference `(H=9,W=9)`，Natural Support  
训练产物：`artifacts/E1/e1-mvit-v2-s-video-v1/`  
评估发布：`artifacts/E1/e1-mvit-v2-s-video-release-v1/`  
实现版本：`physbelief-bench 0.2.14`

## 结论

官方 TorchVision MViT v2-S Kinetics-400 V1 已完成权重与架构验收、16 帧视频接入、全量冻结特征缓存、7 folds × 3 seeds 正式训练和统一评价。21/21 个正式 Run 完成，统一预测审计通过，发布中 11 个受清单保护的文件通过 SHA-256 复验。

模型只读取截至 observation cutoff 的 16 个连续 Camera d RGB 帧，并使用官方权重变换生成 `[B,3,16,224,224]` 输入。完整预训练模型先 strict load，再将原始 Kinetics-400 classifier 替换为 `Identity`；最终 normalized CLS token 是唯一进入共享 Gaussian head 的视觉表示。没有加入自定义 token pooling、GRU、temporal adapter 或额外 attention。

Reference Natural Support 的 episode → seed → Validation participant 宏平均 CRPS 为 **3.6221 N**，Median MAE 为 **4.9626 N**。MViT 相对 Time-only、DINOv2 Static、ResNet-50 Static、R(2+1)D-18 和 TSM-ResNet50 均为 7/7 名参与者改善。相对 SlowFast R50 的 CRPS 高 `0.1247 N`，仅 2/7 人更好；相对 Frozen V-JEPA 2.1 高 `0.3288 N`，仅 1/7 人更好。因此本结果支持 MViT 提供稳定的视觉预测价值，但不支持其优于当前最强的视频表征。

## 官方模型与权重身份

| 项目 | 固定值/验收结果 |
|---|---|
| 官方实现 | TorchVision `mvit_v2_s` |
| TorchVision revision | `0.26.0+cu128` |
| 权重枚举 | `MViT_V2_S_Weights.KINETICS400_V1` |
| 预训练数据 | Kinetics-400 |
| 权重 URL | `https://download.pytorch.org/models/mvit_v2_s-ae3be167.pth` |
| 权重 bytes | `138,290,087` |
| 权重 SHA-256 | `ae3be16733081f6d1cd40e4ab980ca23d6df6dc6486d15ada05a5e8ab8c9b975` |
| MViT 源文件 SHA-256 | `76ca465f2be0bb7ff914ca434264ceb6736402856d164e5810491d5ba77d4210` |
| 官方 transform 源文件 SHA-256 | `5e5a7b80b2e73d00a3a7c798ef0f6e44ab90295eb02ecef5659308bc28219670` |
| 原完整模型参数 | 34,537,744，含 K400 classifier |
| 下游 backbone 参数 | 34,230,144，全部冻结 |
| CLS feature | final normalized CLS token，768 维 |
| Gaussian head | `768→256→128→2`，230,018 个可训练参数 |
| 下游总参数 | 34,460,162，其中 230,018 可训练 |

Checkpoint 由官方完整构造函数加载，随后才移除 classifier。真实授权 clip 上，捕获的 classifier 前表示与下游 `[1,768]` 特征逐元素一致；使用保留的官方 classifier 重建 logits，最大绝对误差为 `0`。因此缓存内容是原始分类器直接消费的 pre-classifier CLS 表示，400 维 action logits 没有进入载荷预测。

## 输入协议与预处理

输入严格遵守 E1 Reference 任务：

\[
Y_t^{(9,9)}=\frac{1}{9}\sum_{k=1}^{9}F_{\mathrm{pub}}(t+k).
\]

每个样本使用从 `t-15` 到 `t` 的 16 个连续、按时间升序排列的 Camera d RGB 帧。最后一帧等于 physical observation cutoff。输入不含 future RGB、压力历史、participant ID feature、目标或由目标派生的元数据。

预处理直接使用固定权重枚举的官方 transform：

1. 输入 RGB `uint8` 帧并转换为 float；
2. bilinear resize，使短边为 256；
3. center crop 到 `224×224`；
4. 使用 mean `(0.45,0.45,0.45)` 与 std `(0.225,0.225,0.225)` 标准化；
5. 组织为 `[B,3,16,224,224]`。

MViT 的 multiscale attention、positional embedding、normalization 和全部预训练参数保持官方实现。Benchmark 固定使用连续 16 帧，这满足本实验的观察协议，但其时间采样密度不等同于 Kinetics 预训练视频的原始采样过程。

## 全量冻结特征缓存

缓存 ID：`mvit_v2_s_k400_clip16_cls_fp32_v1`。

| 项目 | 结果 |
|---|---:|
| 唯一 physical cutoff | 167,123 |
| Sequence shards | 434 |
| 已核对 source-frame references | 2,673,968 |
| 每条 feature | FP32 `[768]` |
| Feature shard bytes | 489,432,526 |
| 完整缓存目录 bytes | 497,800,183 |
| 构建 elapsed time | 1,055.16 s |
| 构建失败 | 0 |
| Cutoff/source/history/shape/finite 审计失败 | 0 |

缓存按 `(participant, sequence, physical cutoff)` 唯一索引，不按 fold 或 seed 复制。构建采用 8 GPU 并行、每 GPU microbatch 4、CUDA FP16 autocast，最终 canonical feature 以 FP32 保存；434 个 sequence shard 采用临时文件后原子写入。

Direct/cache 数值验收覆盖三名参与者的 24 个合法 clip，并故意使用与缓存构建不同的 batch size。结果为：最小 cosine `0.99999948`、最大 relative L2 `0.0010168`、最大 absolute error `0.0012022`、平均 absolute error `0.0001723`，全部通过预先冻结的容差。由于 FP16 autocast 在不同 batch size 下存在小差异，本次没有声明 bitwise equivalence。

三段 clip 的时间倒序诊断得到 relative L2 `0.0913–0.3369`，全部与原顺序表示不同。这证明当前提取路径对时间顺序有响应，但不构成时间建模贡献的因果消融。

## Gaussian head 与训练协议

Head 复用现有 heteroscedastic Gaussian 实现：

```text
768-D frozen MViT normalized CLS feature
→ Linear 768→256 → activation/dropout
→ Linear 256→128 → activation/dropout
→ location + softplus(raw scale) + 1e-3
```

每折只用 5 名 Train 参与者拟合 target mean/std；Validation raw CRPS 用于 checkpoint selection；Calibration 预测单独导出，不参与训练、归一化、早停或主指标。训练使用 AdamW、learning rate `3e-4`、weight decay `1e-4`、batch 512、constant-free Gaussian NLL、gradient clip 1.0、最多 25 epochs、patience 5 和 seeds `0/1/2`。

| 训练项目 | 结果 |
|---|---:|
| 正式矩阵 | 7 folds × 3 seeds = 21/21 |
| 失败/partial Run | 0 |
| Early stop | 21/21 |
| Best epoch min/median/max | 4 / 11 / 18 |
| Attempted optimizer steps | 72,584 |
| Successful optimizer steps | 72,452 |
| Non-finite-gradient skips | 132（0.182%） |
| 累计 Run elapsed time | 3,949.54 s（1.097 GPU-hours） |
| Head training peak CUDA allocated/reserved | 29,919,744 / 33,554,432 bytes |

132 次 skip 是 FP16 autocast GradScaler 路径检测到非有限梯度后跳过的 optimizer update；所有正式 checkpoint、Validation/Calibration 预测及逐样本评分均为有限值。累计 elapsed time 是逐 Run 记录之和；七折并行执行，因此不等于 wall time，也不表示与其他系统严格等算力。

21 个正式 Run 均记录 `physbelief-run-provenance-v2`，共享配置 canonical hash `412fbb9be6b54819ea0930908c7f37a8a2b7dd79d12a1b3b147c77136864fd00`、task hash `397f3eba6583eb16b49ac9ed0721e8035e95d0ca0a9a4d7f4fde388b8fee63fb` 和 173 个当前文件组成的 source snapshot：

```text
36a36c0200780e4414ec2910f178da127cbb804159d2c41acf2b07d908913a89
```

主工作区没有 Git metadata，因此 Run 明确记录 `git.available=false`，没有推断或虚构 commit。

## Reference Natural Support 正式结果

下表采用冻结的 `Sample → Episode → Seed → Validation Participant → Macro-average` 口径。MAE 使用 predictive median；NLL 是牛顿单位下的完整 normalized density；IS80 是标准中心 80% Interval Score。

| Model | CRPS ↓ | Median MAE ↓ | Cov80 | Width80 (N) ↓ | IS80 (N) ↓ | NLL ↓ | P(Y<0) ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| MViT v2-S Video Gaussian | **3.6221** | **4.9626** | 0.8444 | **13.2002** | **25.4717** | 4.0370 | 0.2447 |

统一审计读取 21 个 Validation 文件、501,369 行含 seed 重复预测，对应 167,123 个唯一 cutoff、434 个 episode 和 7 名 Validation 参与者。逐行独立重算相对存储值的最大误差为 CRPS `2.84e-14 N`、MAE `0`、NLL `2.27e-13`、负质量 `2.22e-16`；身份失败数为 0，Calibration 进入主指标数为 0。

Cov80 为 `0.8444`，呈轻度过覆盖。NLL `4.0370` 低于 DINOv2 Static、ResNet-50、R(2+1)D、TSM 和 SlowFast，但高于 Time-only 与 V-JEPA；因此 CRPS 与 NLL 对不同误差形态的排序并不完全相同。参与者异质性仍然明显。Gaussian 对负载荷区域分配 `24.47%` 的平均概率质量，也没有表达精确零点质量。

## 身份匹配的 CRPS 对照

差值为 `MViT − comparator`；负值有利于 MViT。区间来自 10,000 次 participant bootstrap，LOPO 是每次去除一名参与者后的范围。七个参与者簇数量有限，区间只作开发阶段描述。

| Comparator | Δ CRPS (N) | MViT 胜出 | 95% participant bootstrap | LOPO range |
|---|---:|---:|---:|---:|
| Causal Time-only Gaussian | -1.1192 | 7/7 | [-1.3684, -0.9666] | [-1.1593, -1.0018] |
| DINOv2 Static RGB Gaussian | -0.5358 | 7/7 | [-0.7421, -0.3506] | [-0.5844, -0.4493] |
| ResNet-50 Static RGB Gaussian | -0.5262 | 7/7 | [-0.7860, -0.3067] | [-0.5776, -0.4153] |
| R(2+1)D-18 Video Gaussian | -0.3214 | 7/7 | [-0.6055, -0.0773] | [-0.3715, -0.2133] |
| TSM-ResNet50 Video Gaussian | -0.8019 | 7/7 | [-1.1482, -0.4711] | [-0.8882, -0.6875] |
| SlowFast R50 Video Gaussian | +0.1247 | 2/7 | [-0.1321, +0.3289] | [+0.0764, +0.2333] |
| Frozen V-JEPA 2.1 Video Gaussian | +0.3288 | 1/7 | [+0.1546, +0.4929] | [+0.2746, +0.3981] |

MViT、SlowFast、R(2+1)D、TSM、V-JEPA 与静态系统的 backbone 容量、预训练目标、预训练数据、空间分辨率和时间采样不完全匹配。这些是系统级开发集比较，差值不能单独归因于 multiscale attention 或 Transformer 架构。

## 正确性与回归测试

新增定向测试：`tests/vision/test_mvit_v2_s_baseline.py`。

实际执行结果：

- MViT 定向测试：`6 passed`；
- 全仓回归：`264 passed`，0 failed，37 warnings；
- 新增 Python 文件 Ruff：通过；
- `python -m compileall`：通过；
- MViT 发布：11 个受清单保护文件 SHA-256 失败数为 0；
- ResNet-50、R(2+1)D-18、TSM-ResNet50、SlowFast R50 和 V-JEPA 对照发布重新复验，失败数均为 0。

测试覆盖官方 checkpoint/hash/source identity、完整模型 strict load、`[B,3,16,224,224]` 输入、768 维有限 CLS 表示、classifier logits 重建、backbone 冻结/eval、Gaussian head gradient 与正 scale、真实历史权限、缓存 roundtrip、时间顺序响应、训练 smoke、checkpoint/prediction 导出和统一 evaluator 接入。

## 新增与修改文件

主要实现、配置与报告：

- `src/physbelief/vision/mvit_v2_s.py`
- `src/physbelief/vision/mvit_v2_s_cache.py`
- `src/physbelief/experiments/e1_mvit_v2_s.py`
- `src/physbelief/evaluation/e1_mvit_v2_s.py`
- `configs/features/mvit_v2_s_kinetics400_v1_video.yaml`
- `configs/experiments/e1_mvit_v2_s_video.yaml`
- `tests/vision/test_mvit_v2_s_baseline.py`
- `requirements/e1-mvit-v2-s-validated.txt`
- `docs/e1_mvit_v2_s_video.md`

同时把包版本提升到 `0.2.14`，并在 `pyproject.toml` 注册 cache、training 和 release CLI。既有 baseline 代码、Stage 0、E1/T1 manifests、cache、checkpoint 和预测没有改写。

## 复现命令

构建全量缓存：

```bash
PYTHONPATH=src python -m physbelief.vision.mvit_v2_s_cache build
```

执行单折三个 seed 的正式训练：

```bash
PYTHONPATH=src python -m physbelief.experiments.e1_mvit_v2_s train-fold-all \
  --fold dev_fold_00 \
  --device cuda:0 \
  --allow-formal-training
```

构建与复验统一发布：

```bash
PYTHONPATH=src python -m physbelief.evaluation.e1_mvit_v2_s build
PYTHONPATH=src python -m physbelief.evaluation.e1_mvit_v2_s verify
```

## 科学边界

1. 结果来自七名参与者的 development cross-validation，没有独立最终测试参与者。
2. Benchmark 使用连续 16 帧；它符合冻结 observation protocol，但不复现 Kinetics 预训练数据的原始时间采样分布。
3. MViT、SlowFast、R(2+1)D、TSM、V-JEPA 和静态模型不是严格等参数、等预训练或等算力系统。
4. 当前 Gaussian head 不满足非负物理支持域，也不表达精确零点质量。
5. Cov80 接近名义值没有消除参与者异质性或逐样本过度自信的可能性。
6. 缓存 direct/cache 在不同 batch size 下通过容差但不逐位一致；效率记录也依赖当前硬件和并发负载。

本阶段到此结束。没有根据 Validation 结果改变 token selection、temporal input、head、训练预算或 calibration，也没有启动 E2–E6 或额外 MViT 变体。
