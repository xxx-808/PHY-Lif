# E1 ResNet-50 Static RGB Gaussian Baseline

完成日期：2026-11-14  
协议：`e1_resnet50_static_protocol_v1_frozen`  
发布：`e1-resnet50-static-release-v1`  
范围：七名参与者的 Development Cross-Validation；没有独立最终测试参与者。

## 结论

ResNet-50 Static RGB Gaussian 的 7 folds × 3 seeds 共 21 个正式 Run 已全部完成，失败数为 0。模型只读取物理 observation cutoff `t` 的 Camera d RGB，经冻结的官方 TorchVision ResNet-50 `IMAGENET1K_V2` 提取 2048 维 global-average-pooled feature，再训练与 DINOv2 Static 相同拓扑的 `2048→256→128→2` Gaussian head。

在 Reference `(H=9,W=9)` Natural Support 上，ResNet-50 的 episode → seed → Validation participant 宏平均 CRPS 为 `4.1483 N`，DINOv2 Static 为 `4.1578 N`，差为 `-0.0095 N`。ResNet-50 只在 3/7 名参与者上更好；10,000 次参与者 bootstrap 95% 区间为 `[-0.2620, 0.2315] N`，LOPO 范围为 `[-0.1040, 0.0939] N`。两者总体 CRPS 接近，不能宣称 ResNet-50 稳定优于 DINOv2 Static。

ResNet-50 的 Cov80 更接近 0.80，Width80 更窄，Median MAE 也更低；IS80 和 NLL 则更差，说明更窄的分布伴随较重的未覆盖误差惩罚。两种连续 Gaussian 都向负载荷区域分配较多概率质量，ResNet-50 的 `P(Y<0)` 还略高。

## 结果

以下只使用 raw Validation 预测；Calibration 预测未进入训练、checkpoint selection 或主要指标。CRPS、MAE、Width80、IS80、NLL 和 `P(Y<0)` 越低越好。

| Model | CRPS (N) | Median MAE (N) | Cov80 | Width80 (N) | IS80 (N) | NLL | P(Y<0) |
|---|---:|---:|---:|---:|---:|---:|---:|
| ResNet-50 Static RGB Gaussian | **4.1483** | **5.3079** | **0.8003** | **11.4211** | 32.5827 | 6.4453 | 0.2662 |
| DINOv2 Static RGB Gaussian | 4.1578 | 5.5433 | 0.8243 | 13.5920 | **31.0290** | **4.8987** | **0.2488** |

这里的加粗仅标出两行中的较优数值。Cov80 以接近名义 0.80 为目标；ResNet-50 的数值更接近目标。

## 配置审计与公平性

| 项目 | ResNet-50 Static | DINOv2 Static | 判定 |
|---|---|---|---|
| 原始输入 | Camera d cutoff 帧 `t` | 同一 Camera d cutoff 帧 `t` | Matched |
| 任务/样本 | Reference `(9,9)`；167,123 Natural cutoff；434 episodes | 相同 | Matched |
| 折与 seeds | 7 个 participant-independent folds；`0/1/2` | 相同 | Matched |
| 目标标准化 | 每折 Train-only mean/std | 相同 | Matched |
| Gaussian head | `input→256→128→2`、GELU、dropout 0.1、softplus scale + 0.001 | 相同拓扑 | Matched |
| 训练 | AdamW、lr `1e-3`、batch 2048、weight decay `1e-4`、最多 25 epochs、patience 5、grad clip 1.0、无 scheduler | 相同 | Matched |
| checkpoint selection | raw Validation CRPS | 相同 | Matched |
| 评价 | raw Newton-unit distribution；episode → seed → participant | 相同统一口径 | Matched |
| Backbone | ResNet-50，ImageNet-1K supervised | DINOv2 ViT-S/14，LVD-142M self-supervised | Model-specific |
| Representation | 2048-D GAP，head 557,698 参数 | 384-D normalized CLS，head 131,714 参数 | Model-specific |
| 预处理 | bilinear short-edge 232、center crop 224 | bicubic short-edge 256、center crop 224 | Model-specific, justified |
| Cache | canonical FP32，约 1.1 GiB | historical FP16 | Model-specific |

两者不是 matched-pretraining 或 matched-capacity 实验。预训练数据、目标、架构、feature dimension、head 参数量和预处理视野均不同，因此比较结果属于标准系统 baseline 对照，不能把差异单独归因于 CNN 与 ViT 架构。

现有协议以每折 Validation 参与者的 CRPS 选择最佳 epoch，同时也在该参与者上报告开发结果。这是已经冻结的 Development Cross-Validation 规则，会使结果承担模型选择偏差，不能当作独立 held-out test。本次没有新增 Calibration/Test 泄漏，也没有根据最终 ResNet-50 分数调整超参数。

## 实现与预训练身份

- Encoder：[resnet50.py](../src/physbelief/vision/resnet50.py)
- Feature config：[resnet50_imagenet1k_v2_global.yaml](../configs/features/resnet50_imagenet1k_v2_global.yaml)
- Experiment config：[e1_resnet50_static.yaml](../configs/experiments/e1_resnet50_static.yaml)
- Training runner：[e1_resnet50.py](../src/physbelief/experiments/e1_resnet50.py)
- Release evaluator：[e1_resnet50.py](../src/physbelief/evaluation/e1_resnet50.py)
- Tests：[test_resnet50_baseline.py](../tests/vision/test_resnet50_baseline.py)

固定权重为 TorchVision `ResNet50_Weights.IMAGENET1K_V2`：

```text
URL: https://download.pytorch.org/models/resnet50-11ad3fa6.pth
bytes: 102,540,417
SHA-256: 11ad3fa62ca79e40addfd354a8ec4b7c75143b3038b8d2a807fbc68deab379ca
torchvision: 0.26.0+cu128
```

权重通过标准 `torchvision.models.resnet50(weights=None)` strict load，随后只把 `fc` 替换为 `Identity`。Backbone 23,508,032 个参数全部冻结并处于 eval；head 的实际可训练参数为 557,698。编码器不会隐式下载权重或回退到随机初始化。

## 缓存、输入权限与 preflight

共享缓存位于：

```text
artifacts/E1/e1-resnet50-static-v1/shared/feature_cache/
└── resnet50_imagenet1k_v2_gap_fp32_v1/
```

全量缓存包含 434 个 sequence、177,539 个 Stage 0 joint-valid 帧和 2048 维 FP32 feature，实际占用约 1.1 GiB。全量验证结果：

- 源 RGB parquet 行引用、frame identity、文件 SHA-256 和数组有限性失败数为 0；
- 167,123 个 Forecast 授权历史与 205,385 个 revision 历史均没有缺帧或越过 cutoff；
- 177,539 个 feature vector 全部唯一，2048 个维度均有非零变化；
- 128 个真实帧重复前向逐元素一致，shape 为 `[128,2048]`；
- encoder 处于 eval、可训练 backbone 参数为 0；
- smoke training 的 location、scale、loss 和梯度有限，scale 严格为正，checkpoint 恢复逐张量一致。

Static dataset 仍加载协议授权的 16 帧历史以验证边界，但模型输入明确取 `history[-1:]`，只保留 cutoff 帧。模型不读取压力历史、participant ID feature、future RGB 或未来载荷统计。

## 正式训练

| 项目 | 结果 |
|---|---:|
| 正式 Run | 21/21 |
| 失败/partial | 0 |
| 最佳 epoch 范围 / 中位数 | 2–10 / 4 |
| Attempted / optimizer steps | 12,590 / 12,463 |
| 非有限梯度 skip | 127（1.009%） |
| 累计 GPU elapsed | 894.17 s（0.248 GPU-hours） |
| 峰值 CUDA allocated / reserved | 77,794,816 / 109,051,904 bytes |

所有 Run 均因 patience 早停，没有触及 25 epochs 上限。127 次 skip 是 FP16 autocast GradScaler 在 unscale 后显式检测到非有限梯度而跳过 optimizer update；每次事件及 scale before/after 均写入 `metrics.json`。没有非有限 loss、checkpoint 参数或预测进入发布。

21 个 Run 使用同一 canonical config hash：

```text
e7e78bd96803ed3499d5bebb4fbd5f679fc1de068299dd177e7b69c609a748b3
```

同一 source snapshot hash：

```text
e4ce7134e0ff837f04cb94990cb2aeb534ba1271c84a964a6a41ad80611e6384
```

当前主工作区没有 Git metadata，因此 source identity 使用 147 个源码/配置文件的逐文件 SHA-256 snapshot；没有虚构 commit。

## 冻结评价与审计

每行预测以独立 Gaussian 闭式公式重新计算 CRPS，并独立计算 normalized Newton-unit NLL、中心 80% interval、标准 Interval Score 和 `Φ((0-μ)/σ)`。结果如下：

| 检查 | 结果 |
|---|---|
| Validation prediction files | 21 |
| 含 seed 重复的预测行 | 501,369 |
| 唯一物理 cutoff | 167,123 / 167,123 |
| Episodes / participants | 434 / 7 |
| Cutoff、target window、fold、seed、participant identity | PASS |
| Checkpoint 参数量、有限性与 strict reload | PASS |
| Calibration 进入主要指标 | 0 |
| Stored vs independent CRPS 最大误差 | `2.13e-14 N` |
| Stored vs independent NLL 最大误差 | `2.27e-13` |
| Stored vs independent `P(Y<0)` 最大误差 | `2.22e-16` |
| Release checksum | 7/7 files PASS |

新增 ResNet 定向测试为 `3 passed`；包含既有模型与数据链的完整回归为 `238 passed, 22 warnings`。warnings 均来自既有 DINOv2 xFormers 缺失提示以及官方 V-JEPA/PyTorch 弃用提示，没有测试失败。

T1.2.5 的 GMM row-level CRPS 审计失败不涉及本次两个 Gaussian 模型。DINOv2 Static 的独立 CRPS 审计 mismatch 为 0；ResNet-50 的新独立审计也通过。

## 产物与复现命令

正式 Run：

```text
artifacts/E1/e1-resnet50-static-v1/models/static_rgb/<fold>/seed_<seed>/
```

每个 Run 包含 `best.pt`、`validation_raw.parquet`、`calibration_raw.parquet`、`training_history.json`、`metrics.json`、`result.json` 和 `run.json`。

机器可读发布：

```text
artifacts/E1/e1-resnet50-static-release-v1/
```

缓存构建与验证：

```bash
PYTHONPATH=src python -m physbelief.vision.cli build \
  --config configs/features/resnet50_imagenet1k_v2_global.yaml
PYTHONPATH=src python -m physbelief.vision.cli validate \
  --config configs/features/resnet50_imagenet1k_v2_global.yaml
```

单折三 seed 正式训练：

```bash
PYTHONPATH=src python -m physbelief.experiments.e1_resnet50 train-fold-all \
  --config configs/experiments/e1_resnet50_static.yaml \
  --fold dev_fold_00 --device cuda --allow-formal-training
```

发布重建与复验：

```bash
PYTHONPATH=src python -m physbelief.evaluation.e1_resnet50 build
PYTHONPATH=src python -m physbelief.evaluation.e1_resnet50 verify
```

本结果只支持七名开发参与者上的比较。未来独立参与者 test 到位前，不得写成最终泛化性能。
