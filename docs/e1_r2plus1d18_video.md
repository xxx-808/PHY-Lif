# E1 R(2+1)D-18 Frozen Video Gaussian Baseline

完成日期：2026-11-15  
协议：`e1_r2plus1d18_video_protocol_v1_frozen`  
发布：`e1-r2plus1d18-video-release-v1`  
实现版本：`physbelief-bench 0.2.11`  
范围：E1 Reference `(H=9,W=9)`、Natural Support、七参与者开发交叉验证。

## 结论

R(2+1)D-18 基线已经完成实现、全量特征缓存、21 个正式 Run 和统一评价。模型使用 TorchVision 官方 `r2plus1d_18` 与 `R2Plus1D_18_Weights.KINETICS400_V1`，移除 400 类分类层并冻结全部 31,300,125 个 backbone 参数。每个合法 16 帧 RGB 历史产生一个 512 维 pooled video feature，仅训练项目既有的 `512→256→128→2` Gaussian head，共 164,482 个参数。

Reference Natural Support 的 episode→seed→Validation participant 宏平均 CRPS 为 `3.9435 N`。它低于 ResNet-50 Static RGB 和 DINOv2 Static RGB，但高于 Frozen V-JEPA 2.1。结果支持传统监督视频预训练表征具有额外开发集预测价值；不能据此宣称它在独立参与者上优于图像基线，也不能把不同 backbone 的差异解释为单一架构因素。

## 官方模型与输入

| 项目 | 冻结值 |
|---|---|
| 实现 | `torchvision.models.video.r2plus1d_18` |
| 权重 | `R2Plus1D_18_Weights.KINETICS400_V1` |
| 权重文件 | `r2plus1d_18-91a641e6.pth` |
| Bytes | 126,162,996 |
| SHA-256 | `91a641e6c2ab531d1aca5f4321b4d802ec5c3babc15df855cdb6e39c6a1107c8` |
| Torch / TorchVision | `2.11.0+cu128` / `0.26.0+cu128` |
| 输入 | `[B,3,16,112,112]` |
| 视频特征 | classifier 前 global spatiotemporal pooled 512 维向量 |
| Backbone 参数 | 31,300,125，全部冻结并保持 eval mode |
| Gaussian head | 164,482 个可训练参数 |

输入严格使用截至 `observation cutoff` 的连续 16 帧 Camera d RGB，采样 stride 为 1，按时间正序排列。`history_end_frame == cutoff_frame`，没有 padding、重复帧、时间插值或未来 RGB。目标仍为 cutoff 后 `+1…+9` 的 published load 均值。

空间变换直接采用官方权重 transform：bilinear resize 到 `128×171`、center crop `112×112`、转 float，并使用 mean `[0.43216,0.394666,0.37645]` 与 std `[0.22803,0.22145,0.216989]`。sequence 内对重叠窗口复用逐帧变换；该优化与 TorchVision 对完整 clip 的官方 transform 逐元素一致，最大误差为 0。

## 缓存与数据权限验收

共享缓存位于：

```text
artifacts/E1/e1-r2plus1d18-video-v1/shared/feature_cache/
└── r2plus1d18_k400_clip16_gap_fp32_v1/
```

- 167,123 个唯一 physical cutoff，覆盖 434 个 sequence；不按 fold 或 seed 复制。
- 每个分片保存 participant、sequence、cutoff、16 个 frame ID、源 RGB Parquet 行引用、源历史 SHA-256 和一个 512 维 FP32 feature。
- 434 个分片共 321,190,794 bytes；8 张 RTX 4090 构建用时 416.996 秒，失败数 0。
- 全量审计检查 167,123 个特征和 2,673,968 个源帧引用；身份、帧顺序、cutoff 对齐、源行引用、历史哈希、形状及有限性失败均为 0。
- 从三名参与者各取一个与构建一致的 16-clip 批次重新执行 direct forward。48/48 行与 FP32 cache 逐元素完全相同，max/mean absolute error 和 relative L2 均为 0。

缓存用于避免七折三 seed 重复运行冻结 backbone。它不改变样本资格、输入权限、目标或训练评价协议。

## 正式训练协议

每折保持 5 Train / 1 Validation / 1 Calibration 参与者，seeds 为 `0/1/2`。Train-only target mean/std 同时反变换 Gaussian location 和 scale 到牛顿。训练使用 AdamW、学习率 `3e-4`、weight decay `1e-4`、batch 512、constant-free Gaussian NLL、FP16 autocast 与 GradScaler、最多 25 epochs、patience 5，并以 raw Validation CRPS 选择 checkpoint。Calibration 不参与拟合、标准化、早停或主要评价；没有 dispersion scaling。

这些设置与 Frozen V-JEPA 2.1 video Gaussian head 协议一致。R(2+1)D-18 的 backbone 推理已在缓存阶段完成，因此正式训练只读取 512 维特征。没有为该模型执行超参数搜索。

## Reference Natural Support 结果

以下七项均来自 21 个冻结 Validation raw prediction 文件，按 episode→seed→participant 聚合。Median MAE 使用 Gaussian median；IS80 是标准中心 80% Interval Score；NLL 是牛顿单位下完整 normalized density。

| Model | CRPS ↓ | Median MAE ↓ | Cov80 | Width80 (N) ↓ | IS80 (N) ↓ | NLL ↓ | P(Y<0) ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| R(2+1)D-18 Video Gaussian | **3.9435** | **5.2844** | **0.8254** | **13.8442** | **29.1440** | **4.4263** | **0.2660** |

独立评分复算覆盖 21 个文件和 501,369 条含 seed 重复的预测行。CRPS、MAE、NLL 和负质量相对冻结列的最大误差不超过 `2.28e-13`；样本、参与者、fold、目标窗口和 target tolerance 失败数为 0。

## 与冻结基线的关系

| 对照 | R(2+1)D − 对照 CRPS (N) | R(2+1)D 胜出参与者 |
|---|---:|---:|
| Causal Time-only Gaussian | -0.7978 | 7/7 |
| ResNet-50 Static RGB Gaussian | -0.2048 | 6/7 |
| DINOv2 Static RGB Gaussian | -0.2143 | 5/7 |
| Frozen V-JEPA 2.1 Video Gaussian | +0.6503 | 1/7 |

R(2+1)D 相对两种静态图像表征的平均 CRPS 更低，但参与者方向并非全部一致。V-JEPA 在平均值和 6/7 参与者上更好。预训练数据、输入分辨率、backbone 容量、表征学习目标和 head 输入维度均不同，因此这些是系统级开发比较，不是严格的单因素消融或等算力比较。

## 训练稳定性与计算

- 计划与完成：21/21；失败或 partial Run 为 0。
- 20 个 Run 因 patience 早停，1 个达到 25 epochs；completed epochs 范围 6–25，中位数 11。
- 共 55,591 次 step 尝试、55,456 次 optimizer update、135 次显式非有限梯度 skip，skip 比例 `0.243%`。没有非有限 loss、checkpoint 或预测进入发布。
- 累计训练 elapsed time 为 2,599.9 秒，即 0.722 GPU-hours；七折并行运行，因此该数值不是 wall time。
- 单 Run 最大 CUDA allocated/reserved 约 25.7/31.5 MB；backbone 已冻结并缓存。
- participant 内三 seed CRPS 标准差均值为 `0.0502 N`，最大为 `0.1992 N`。
- 21 个 checkpoint 总计 13,885,893 bytes，均由共享训练器 strict reload 后生成正式预测。

## 测试与验收

新增定向测试覆盖：协议身份、官方权重 strict load、classifier 移除、512 维 feature、冻结参数、eval/BatchNorm running state、确定性推理、官方预处理、时间顺序、错误 clip 长度、512 维 cutoff store、16 帧 cutoff 数据契约，以及 Gaussian head 的参数量、梯度和正 scale。

- R(2+1)D 定向测试：`6 passed`。
- R(2+1)D + ResNet 联合回归：`9 passed`。
- 全仓回归：`244 passed, 22 warnings`；warnings 均来自既有 DINOv2 xFormers 缺失和 V-JEPA/PyTorch 弃用提示。
- 新增文件 Ruff：通过。
- 发布文件 SHA-256：10 个文件复验失败数 0。

## 产物与复现

正式 Run：

```text
artifacts/E1/e1-r2plus1d18-video-v1/models/video_pooled/
└── dev_fold_00…06/seed_0…2/
```

机器可读发布：

```text
artifacts/E1/e1-r2plus1d18-video-release-v1/
```

构建缓存：

```bash
PYTHONPATH=src python -m physbelief.vision.r2plus1d18_cache build \
  --project-root . --raw-data-root ../Phy-data \
  --devices cuda:0,cuda:1,cuda:2,cuda:3,cuda:4,cuda:5,cuda:6,cuda:7
```

训练单折三 seeds：

```bash
PYTHONPATH=src python -m physbelief.experiments.e1_r2plus1d18 train-fold-all \
  --fold dev_fold_00 --device cuda:0 --allow-formal-training
```

统一评价与复验：

```bash
PYTHONPATH=src python -m physbelief.evaluation.e1_r2plus1d18 build
PYTHONPATH=src python -m physbelief.evaluation.e1_r2plus1d18 verify
```

## 研究边界

本结果属于七参与者 development cross-validation，没有独立最终测试参与者。连续 Gaussian 仍在负载荷区域分配约 26.60% 概率质量，也没有表达精确零点质量。当前实验只评价冻结 Kinetics-400 表征与既有 Gaussian head；没有 backbone fine-tuning、额外时序模块、模型专属校准或超参数搜索。
