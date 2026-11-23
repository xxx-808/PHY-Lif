# E1 Official TSM-ResNet50 Frozen Video Gaussian Baseline

完成日期：2026-11-15  
协议：`e1_tsm_resnet50_video_protocol_v1_frozen`  
发布：`e1-tsm-resnet50-video-release-v1`  
实现版本：`physbelief-bench 0.2.12`  
范围：E1 Reference `(H=9,W=9)`、Natural Support、七参与者开发交叉验证。

## 结论

TSM-ResNet50 基线已经完成官方模型集成、全量视频特征缓存、21 个正式 Run 和统一评价。模型使用 MIT Han Lab 原始 offline RGB TSM-ResNet50，配置为 16 segments、`shift_div=8`、`blockres`、双向 temporal shift、无 temporal pooling、无 non-local，并加载官方 Kinetics-400 checkpoint。全部 23,508,032 个 backbone 参数冻结；每个 16 帧历史生成一个 2,048 维平均共识表征，只训练项目共享的 Gaussian MLP head，共 557,698 个参数。

Reference Natural Support 的 episode→seed→Validation participant 宏平均 CRPS 为 `4.4239 N`。它优于 Time-only，但未优于 ResNet-50 Static、DINOv2 Static、R(2+1)D-18 或 V-JEPA。TSM 的 NLL 为 `7.6862`，明显高于其 CRPS 排名所暗示的表现，说明部分预测分布存在过度自信尾部。结果不支持“加入标准 TSM shift 后必然优于匹配静态 ResNet-50”的解释。

## 官方来源与 checkpoint

| 项目 | 冻结值 |
|---|---|
| 论文 | Lin, Gan, Han, *TSM: Temporal Shift Module for Efficient Video Understanding*, ICCV 2019 |
| 官方仓库 | `https://github.com/mit-han-lab/temporal-shift-module` |
| 固定 revision | `1f6a834b02120441d99fa706b7a13ccc5293c6fa` |
| 许可证 | MIT License |
| 官方 checkpoint | `TSM_kinetics_RGB_resnet50_shift8_blockres_avg_segment16_e50.pth` |
| 官方 URL | `https://hanlab18.mit.edu/projects/tsm/models/TSM_kinetics_RGB_resnet50_shift8_blockres_avg_segment16_e50.pth` |
| Bytes | 97,587,673 |
| SHA-256 | `fb1f718819b94efc2dd71125e76b7ce64c529bc15eafbe81fc091ab1faef16c7` |
| Checkpoint 张量 | 320；318 个 backbone 参数/buffer 严格恢复，2 个 `new_fc` 分类器张量排除 |

固定官方源码的 `ops/temporal_shift.py`、`ops/models.py` 和 `ops/basic_ops.py` SHA-256 已写入 encoder 配置。当前实现使用现代 TorchVision ResNet-50 重建相同 `blockres` 模块位置：16 个 bottleneck 的 `conv1` 前均执行官方 out-of-place shift。除 400 类 `new_fc` 外，所有 checkpoint key、shape、参数和 BatchNorm buffer 必须完全匹配；不存在 `strict=False`、ImageNet 权重替代或随机 backbone 回退。

## 架构与 Temporal Shift

输入先保持 `[B,T,C,H,W]`，进入 2D backbone 前展平为 `[B*T,C,H,W]`。每个 shift 操作按 `B` 和 `T=16` 恢复时间分组：

```text
fold = C // 8
first fold       ← 下一帧 activation，末端补零
second fold      ← 前一帧 activation，首端补零
remaining 3/4 C  ← 不移动
```

shift 只位于 residual branch 的第一层卷积之前，不修改 identity shortcut。最终每帧经过 ResNet-50 spatial global pooling 得到 2,048 维表征，再按 16 帧平均，最后输入共享 `2048→256→128→2` Gaussian head。没有 GRU、Transformer、3D convolution、optical flow 或额外 attention。

合成张量测试与官方 shift 定义逐元素一致，并确认两个 batch sample 不交换信息。三名参与者的真实 clip 在正序与倒序下均产生不同表征，relative L2 为 `0.0135–0.0515`，说明 temporal shift 实际参与推理。

## 输入与预处理

每个样本严格读取截至 cutoff 的连续 16 帧 Camera d RGB：

```text
I[t-15], …, I[t]
```

`history_end_frame == cutoff_frame`，采样 stride 为 1。目标仍是 Reference `(9,9)` 的 cutoff 后 `+1…+9` published load 均值。模型输入不含压力历史、future RGB、target、participant ID 或其他传感器。

空间变换与原始 TSM ResNet 配置一致：RGB、短边 resize 到 256、bilinear interpolation、center crop `224×224`、ImageNet mean/std。所有帧使用同一个确定性中心 crop。下游连续 16 帧窗口不同于 Kinetics 预训练的 uniform segment sampling；为了保持 benchmark 样本身份，本实验没有改写下游时间采样。

## 缓存与完整性

缓存位于：

```text
artifacts/E1/e1-tsm-resnet50-video-v1/shared/feature_cache/
└── tsm_resnet50_k400_segment16_shift8_blockres_avg_fp32_v1/
```

- 167,123 个唯一 physical cutoff，434 个 sequence，不按 fold 或 seed 复制。
- 每行保存 participant、sequence、cutoff、16 个 frame ID、源 Parquet 行、源历史 SHA-256 和 2,048 维 FP32 feature。
- 434 个 feature shards 共 1,260,052,622 bytes；8 张 RTX 4090 构建耗时 511.17 秒，失败数 0。
- 全量审计检查 167,123 个特征及 2,673,968 个源帧引用；身份、帧顺序、cutoff、源行、历史哈希、形状和有限性失败数均为 0。
- 三名参与者的 12 个真实 clip 重新 direct-forward。因正式 cache batch 为 32、诊断时 GPU 资源竞争改用 batch 4，结果不逐位相同；最大绝对误差 `4.31e-4`、平均绝对误差 `4.00e-5`、最大 relative L2 `2.06e-4`、最小 cosine `0.999999982`，通过项目既有 cache 数值容差。

缓存保存的是完整 TSM 前向后的 clip representation，不是独立 ResNet 单帧特征平均，因此不会消除 pretrained temporal interaction。

## 正式训练协议

每折保持 5 Train / 1 Validation / 1 Calibration 参与者，seeds 为 `0/1/2`。Train-only target mean/std 同时反变换 Gaussian location 和 scale 到牛顿。训练使用 AdamW、学习率 `3e-4`、weight decay `1e-4`、batch 512、constant-free Gaussian NLL、FP16 autocast 与 GradScaler、最多 25 epochs、patience 5，并以 raw Validation CRPS 选择 checkpoint。Calibration 不参与训练、标准化、早停或主要评价，不执行 dispersion scaling。

正式矩阵 21/21 完成，失败数 0。21 个 Run 使用同一 source snapshot：

```text
2d654e31bc3ba9791c4ce557a5401026da4407c1c70282106349b6d585154747
```

所有 Run 均因 patience 正常早停；completed epochs 为 6–18，中位数 11，best epoch 为 1–13，中位数 6。共 54,669 次 step 尝试、54,532 次 optimizer update、137 次显式非有限梯度 skip，比例 `0.251%`；没有非有限 checkpoint 或预测进入发布。累计训练记录为 0.809 GPU-hours，最大 CUDA allocated/reserved 约 45.5/69.2 MB。训练期间 GPU 与另一用户作业共享，因此耗时不能用于严格等算力比较。

21/21 个 `physbelief-run-provenance-v2` 记录的 checkpoint、Validation/Calibration 预测、训练曲线和结果文件集合已按 bytes、SHA-256 与 canonical set hash 重新计算，失败数为 0。当前工作区没有主仓库 Git metadata，因此源码身份由逐文件 hash 和上述 source snapshot 固定，不能虚构 Git commit。

## Reference Natural Support 结果

以下来自 21 个冻结 Validation raw prediction 文件，按 episode→seed→participant 聚合。Median MAE 使用 Gaussian median；IS80 是标准中心 80% Interval Score；NLL 是牛顿单位下完整 normalized density。

| Model | CRPS ↓ | Median MAE ↓ | Cov80 | Width80 (N) ↓ | IS80 (N) ↓ | NLL ↓ | P(Y<0) ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| TSM-ResNet50 Video Gaussian | **4.4239** | **5.8018** | **0.8105** | **13.7718** | **33.9038** | **7.6862** | **0.2546** |

独立评分复算覆盖 21 个文件和 501,369 条含 seed 重复的预测行。CRPS、MAE、NLL 和负质量相对冻结列的最大误差分别为 `2.84e-14`、`0`、`4.55e-13` 和 `2.22e-16`；样本、参与者、fold、目标边界和 target tolerance 失败数为 0。

## 匹配比较

差值为 `TSM − comparator`，负值有利于 TSM。bootstrap 只重采样七名开发参与者，不能解释为总体显著性推断。

| 对照 | Δ CRPS (N) | TSM 胜出参与者 | Participant bootstrap 95% |
|---|---:|---:|---:|
| Causal Time-only Gaussian | -0.3173 | 5/7 | [-0.7926, 0.1326] |
| DINOv2 Static RGB Gaussian | +0.2661 | 1/7 | [0.0877, 0.4861] |
| ResNet-50 Static RGB Gaussian | +0.2756 | 1/7 | [0.0931, 0.5493] |
| R(2+1)D-18 Video Gaussian | +0.4804 | 1/7 | [0.0158, 0.8966] |
| Frozen V-JEPA 2.1 Video Gaussian | +1.1307 | 0/7 | [0.7161, 1.5618] |

TSM 相对 Time-only 的 LOPO CRPS 差始终为负，但参与者 bootstrap 区间跨 0。相对 ResNet-50 Static 的匹配比较最接近检验 temporal shift 的实际增量；TSM 平均更差 `0.2756 N`，只有 1/7 人改善。由于两者预训练数据分别为 Kinetics-400 与 ImageNet-1K V2，仍不是单独改变 temporal shift 的严格消融。

## 公平性与解释边界

| 系统 | 输入 | 分辨率 | 预训练 | 表征 | 主要限制 |
|---|---:|---:|---|---:|---|
| ResNet-50 Static | 1 帧 | 224 | ImageNet-1K V2 | 2048 | 无视频建模 |
| TSM-ResNet50 | 16 帧 | 224 | Kinetics-400 | 2048 | 2D residual shift + average consensus |
| R(2+1)D-18 | 16 帧 | 112 | Kinetics-400 | 512 | 分解 3D convolution |
| V-JEPA 2.1 ViT-B | 16 帧 | 384 | 大规模视频自监督 | 768 | 模型容量和预训练规模更大 |

四者使用相同 Reference sample identities、七折、seeds、Train-only target normalization、Gaussian head类型和 raw Validation CRPS checkpoint selection。backbone、预训练数据、分辨率、表征维度和计算成本并不匹配，因此跨 backbone 比较是系统级结果。TSM 失败不能推断 temporal information 对任务无用，也不能根据结果事后改用 8 segments、单向 shift、不同 placement 或 full fine-tuning。

连续 Gaussian 仍给负载荷区域分配 `25.46%` 平均概率质量，也没有精确零点质量。NLL 高于其他主要基线，后续若诊断其尾部，应只读分析冻结预测，不能据此重调当前协议。

## 测试、产物与复现

定向测试覆盖官方 checkpoint 严格恢复、分类器排除、16 个 residual shift、官方 shift 合成 oracle、batch 隔离、冻结参数与 BatchNorm、确定性推理、时间倒序响应、16 帧与 cutoff 契约、2,048 维 cache store，以及 Gaussian head 梯度、参数量和正 scale。

- TSM 定向测试：`7 passed`。
- 全仓回归：`251 passed, 22 warnings`；warnings 来自既有 DINOv2 xFormers 缺失和 V-JEPA/PyTorch 弃用提示。
- 新增文件 Ruff：通过。
- 最终发布 SHA-256：9 个受保护文件复验失败数 0。

正式 Run：

```text
artifacts/E1/e1-tsm-resnet50-video-v1/models/video_pooled/
└── dev_fold_00…06/seed_0…2/
```

机器可读发布：

```text
artifacts/E1/e1-tsm-resnet50-video-release-v1/
```

```bash
# 缓存
PYTHONPATH=src python -m physbelief.vision.tsm_resnet50_cache build \
  --project-root . --raw-data-root ../Phy-data \
  --devices cuda:0,cuda:1,cuda:2,cuda:3,cuda:4,cuda:5,cuda:6,cuda:7

# 单折三个 seeds
PYTHONPATH=src python -m physbelief.experiments.e1_tsm_resnet50 \
  train-fold-all --fold dev_fold_00 --device cuda:0 --allow-formal-training

# 统一评价与复验
PYTHONPATH=src python -m physbelief.evaluation.e1_tsm_resnet50 build
PYTHONPATH=src python -m physbelief.evaluation.e1_tsm_resnet50 verify
```

这些结果属于七参与者 development cross-validation，没有独立最终测试参与者。Validation 同时用于 checkpoint selection 和开发结果报告，因此存在开发阶段选择偏差；不得将本结果写成独立 held-out test 表现。
