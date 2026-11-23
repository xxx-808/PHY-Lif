# E1 SlowFast R50 Video Gaussian Baseline

完成日期：2026-11-16  
任务：E1 Reference `(H=9,W=9)`，Natural Support  
训练产物：`artifacts/E1/e1-slowfast-r50-video-v1/`  
评估发布：`artifacts/E1/e1-slowfast-r50-video-release-v1/`  
实现版本：`physbelief-bench 0.2.13`

## 结论

官方 PyTorchVideo SlowFast R50 8×8 Kinetics-400 已完成短视频适配、全量缓存、7 folds × 3 seeds 正式训练和统一评价。21/21 个 Run 完成，发布审计与 10 个受保护文件的 SHA-256 复验全部通过。

模型严格使用截至 observation cutoff 的 16 个连续 Camera d RGB 帧。Fast Pathway 使用全部 16 帧；Slow Pathway 使用 endpoint-inclusive 索引 `[0,5,10,15]`。官方 Slow/Fast 残差结构、4 个 Fast-to-Slow lateral fusion 模块和预训练参数保持不变。只移除 Kinetics-400 分类读出，并在两个最终 pathway feature 上分别执行非学习的自适应全局平均池化，拼接为 2,304 维特征。

Reference Natural Support 的 episode → seed → Validation participant 宏平均 CRPS 为 **3.4974 N**。相对 Time-only、DINOv2 Static、ResNet-50 Static、R(2+1)D-18 和 TSM-ResNet50，SlowFast 在 7/7 名 Validation 参与者上均改善 CRPS。它相对 V-JEPA 2.1 的平均 CRPS 高 `0.2041 N`，仅 3/7 人更好，参与者 bootstrap 区间跨 0；因此不能宣称 SlowFast 优于当前 V-JEPA 系统。

## 官方来源、权重与架构身份

| 项目 | 固定值/验收结果 |
|---|---|
| 官方实现 | PyTorchVideo `slowfast_r50` |
| 官方仓库 | `https://github.com/facebookresearch/pytorchvideo` |
| 固定 revision | `2ac6ed361309cb25144636ad82dd8bd6a4970e0c` |
| 源码状态 | clean；tracked source tree SHA-256 `2402a950118924db5ea36cb1e57fb96688712c9bd1e89f5968c9d3d4eba7db5b` |
| Checkpoint | `SLOWFAST_8x8_R50.pyth` |
| 权重 URL | `https://dl.fbaipublicfiles.com/pytorchvideo/model_zoo/kinetics/SLOWFAST_8x8_R50.pyth` |
| 权重 bytes | `277,138,115` |
| 权重 SHA-256 | `454f39e1c1f985df2bee2aa27887ed53ff56e74ed8b8cca11203a1a1264d7cc2` |
| Checkpoint 身份 | SlowFast、ResNet-50、Kinetics-400、400 classes、`alpha=4`、`beta_inverse=8`、fusion kernel 7 |
| 加载状态 | 全部参数和 buffer strict load；missing/unexpected keys 均为 0 |
| 原官方模型参数 | 34,566,488，含 K400 classifier |
| 下游 backbone 参数 | 33,644,488，全部冻结 |
| Gaussian head 参数 | 623,234，全部可训练 |
| 下游总参数 | 34,267,722，其中 623,234 可训练 |

Checkpoint 内嵌配置确认原生模型使用 Fast 32 帧、Slow 8 帧及 Kinetics temporal sampling。分类器没有用于下游特征，400 维 action logits 也没有进入预测 head。

## 原生输入与 PhysBelief 短视频适配

| 项目 | 原生 SlowFast R50 8×8 | PhysBelief E1 适配 |
|---|---|---|
| Fast Pathway | 32 帧 | 16 个连续授权帧 |
| Slow Pathway | 8 帧 | 4 帧，索引 `[0,5,10,15]` |
| 时间覆盖 | Kinetics sampling rate 2 | Benchmark 固定的连续 16 帧历史 |
| 最终 pooling | 原分类 head 的固定时空 pooling | 两 pathway 独立 `AdaptiveAvgPool3d((1,1,1))` |
| 输出 | 400 类 logits | Slow 2,048 + Fast 256 = 2,304 维特征 |
| 下游 readout | K400 classifier | 共享 Gaussian MLP `2304→256→128→2` |

短视频输入保持 `[slow, fast]` 顺序和 `[B,C,T,H,W]` layout。16/4 输入通过全部官方 stem、四个 residual stages 和四个 lateral fusion 模块；各 fusion 的时间维对齐通过 hooks 和单元测试确认。原生 32/8 输入下，自适应池化表示与官方固定池化的最大绝对差为 `3.58e-6`，低于预设 `1e-5` 容差。

该适配保留了预训练 backbone 的结构与权重，但改变了 temporal input length 和分类专用 pooling。它不等同于原始 Kinetics 推理协议。

## 输入权限与预处理

每个样本只读取 T1/E1 manifest 授权的 16 个连续 Camera d RGB 历史帧，最后一帧等于 physical observation cutoff。输入不含压力历史、future RGB、participant ID feature、depth、pose、contact label 或 target-derived metadata。

预处理固定为：

1. RGB `uint8 HWC` 转为 `[0,1]` float；
2. clip 内所有帧共享同一 deterministic spatial transform；
3. bilinear antialias resize，使短边为 256；
4. center crop 为 `256×256`；
5. 使用 mean `(0.45,0.45,0.45)`、std `(0.225,0.225,0.225)` 标准化；
6. 组织为 `[B,3,16,256,256]`，再形成 Fast 16 帧和 Slow 4 帧输入。

## 全量冻结特征缓存

缓存 ID：`slowfast_r50_k400_fast16_slow4_gap_fp32_v1`。

| 项目 | 结果 |
|---|---:|
| 唯一 physical cutoff | 167,123 |
| Sequence shards | 434 |
| 已核对 source-frame references | 2,673,968 |
| 每条 feature | FP32 `[2304]` |
| Feature shard bytes | 968,303,366 |
| 完整缓存目录 bytes | 976,676,324 |
| 构建 elapsed time | 554.68 s |
| 构建失败 | 0 |
| Cutoff/source/history/shape/finite 审计失败 | 0 |

缓存由完整 SlowFast backbone 和 lateral fusion 输出生成，不缓存分离且绕过 fusion 的 pathway 表示。构建使用 CUDA FP16 autocast，最终 canonical feature 以 FP32 保存。三个参与者各 64 条、共 192 条 direct-forward/cache roundtrip 全部逐元素一致，max/mean absolute error 和 relative L2 均为 0。

时间顺序诊断将三段合法 clip 倒序。ordered/reversed representation 的 relative L2 为 `0.0337–0.1591`，三段均发生变化；这证明实现对顺序有响应，但不构成 pathway 重要性的因果消融。

记录的 554.68 秒来自 8 GPU 并行缓存构建，折算约 301 clips/s，只描述该次执行环境，不作为不同 backbone 的严格效率比较。

## Gaussian head 与训练协议

Head 复用既有 heteroscedastic Gaussian 实现：

```text
2304-D frozen SlowFast representation
→ Linear 2304→256 → activation/dropout
→ Linear 256→128 → activation/dropout
→ location + softplus(raw scale) + 1e-3
```

每折只用 5 名 Train 参与者拟合 target mean/std；Validation 用于 raw CRPS checkpoint selection；Calibration 预测单独导出，但 calibration method 固定为 `none`，不参与训练、标准化、模型选择或主指标。训练使用 AdamW、learning rate `3e-4`、weight decay `1e-4`、batch 512、constant-free Gaussian NLL、gradient clip 1.0、最多 25 epochs、patience 5 和 seeds `0/1/2`。

| 训练项目 | 结果 |
|---|---:|
| 正式矩阵 | 7 folds × 3 seeds = 21/21 |
| 失败/partial Run | 0 |
| Early stop / 完成最大 epoch | 20 / 1 |
| Best epoch min/median/max | 1 / 8 / 24 |
| Attempted optimizer steps | 68,780 |
| Successful optimizer steps | 68,637 |
| Non-finite-gradient skips | 143（0.208%） |
| 累计 Run elapsed time | 3,632.31 s（1.009 GPU-hours） |
| Head training peak CUDA allocated/reserved | 49,449,472 / 69,206,016 bytes |

训练 elapsed time 是逐 Run 记录的和；七折曾并行执行，不能解释为 wall time，也不能作为等算力比较。143 次 skip 是 FP16 autocast GradScaler 路径检测到非有限梯度后的合法 optimizer-step skip；没有非有限预测进入发布。

21 个 Run 共享主工作区 file-level source snapshot：

```text
c2d2346673c69a7e111b924fc2e2754e53a27f8d3e233bf551739e3119c1f3a4
```

主工作区没有 Git metadata，因此 Run provenance 明确记录 `git.available=false`，没有虚构 commit。独立的官方 PyTorchVideo clone 则固定并验证了上述 revision 和 clean 状态。

## Reference Natural Support 正式结果

下表使用冻结的 `episode → seed → Validation participant` 宏平均。MAE 使用 predictive median；NLL 是牛顿单位下的完整 normalized density；IS80 是标准中心 80% Interval Score。

| Model | CRPS ↓ | Median MAE ↓ | Cov80 | Width80 (N) ↓ | IS80 (N) ↓ | NLL ↓ | P(Y<0) ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| SlowFast R50 Video Gaussian | **3.4974** | **4.6347** | 0.7975 | **10.2213** | **25.3435** | 6.2721 | 0.2405 |

统一审计读取 21 个 Validation 文件、501,369 行含 seed 重复预测，对应 167,123 个唯一 cutoff、434 个 episode 和 7 名 Validation 参与者。逐行独立复算相对存储结果的最大误差为：CRPS `2.84e-14`、MAE `0`、NLL `4.55e-13`、负质量 `2.22e-16`。身份失败为 0，Calibration 进入主指标数为 0。

Cov80 接近 0.8，但总体 NLL `6.2721` 明显高于 V-JEPA、R(2+1)D、Static DINOv2 和非视觉基线。参与者之间的覆盖率和 NLL 有差异，因此不能仅依据总体 coverage 宣称模型已经良好校准。Gaussian 仍向负载荷区域分配 `24.05%` 的平均概率质量，也没有精确零点质量。

## 身份匹配的 CRPS 对照

差值为 `SlowFast − comparator`；负值有利于 SlowFast。区间是 10,000 次参与者 bootstrap，LOPO 为每次去除一名参与者后的差值范围。七个参与者簇数量有限，区间只作开发阶段描述。

| Comparator | Δ CRPS (N) | SlowFast 胜出 | 95% participant bootstrap | LOPO range |
|---|---:|---:|---:|---:|
| Causal Time-only Gaussian | -1.2439 | 7/7 | [-1.5164, -0.9392] | [-1.3716, -1.1458] |
| DINOv2 Static RGB Gaussian | -0.6605 | 7/7 | [-1.0087, -0.3313] | [-0.7527, -0.5257] |
| ResNet-50 Static RGB Gaussian | -0.6509 | 7/7 | [-0.8864, -0.4002] | [-0.7353, -0.5648] |
| R(2+1)D-18 Video Gaussian | -0.4461 | 7/7 | [-0.6337, -0.2730] | [-0.5130, -0.3710] |
| TSM-ResNet50 Video Gaussian | -0.9266 | 7/7 | [-1.3157, -0.5475] | [-1.0401, -0.7712] |
| Frozen V-JEPA 2.1 Video Gaussian | +0.2041 | 3/7 | [-0.0504, +0.5093] | [+0.0770, +0.2728] |

SlowFast 的结果支持“预训练多速率视频表示在当前开发集上提供了静态图像和部分常规视频模型之外的信息”。这些系统的预训练目标、数据、输入采样、空间分辨率、backbone 容量和 head 参数量并不完全匹配，差值不能归因于 temporal architecture 这一个因素。

## 正确性与回归测试

新增定向测试：`tests/vision/test_slowfast_r50_baseline.py`。

实际执行结果：

- SlowFast 定向测试：`7 passed`；
- 全仓回归：`258 passed`，0 failed，37 warnings；
- 新增 Python 文件 Ruff：通过；
- `python -m compileall`：通过；
- 新发布：10/10 个受保护文件 SHA-256 通过；
- ResNet-50、R(2+1)D-18、TSM-ResNet50 和 V-JEPA 对照发布重新复验，失败数均为 0。

测试覆盖官方 checkpoint strict load、R50/双 pathway/fusion 身份、16/4 pathway packing、短视频 forward、fusion hooks、2,304 维特征、原生 pooling 等价、backbone 冻结与 BatchNorm 稳定、head gradient、正 scale、真实历史权限、缓存 roundtrip、训练 smoke、checkpoint restore 和统一 evaluator 接入。

## 新增与修改文件

主要实现与配置：

- `src/physbelief/vision/slowfast_r50.py`
- `src/physbelief/vision/slowfast_r50_cache.py`
- `src/physbelief/experiments/e1_slowfast_r50.py`
- `src/physbelief/evaluation/e1_slowfast_r50.py`
- `configs/features/slowfast_r50_kinetics400_video.yaml`
- `configs/experiments/e1_slowfast_r50_video.yaml`
- `tests/vision/test_slowfast_r50_baseline.py`
- `requirements/e1-slowfast-r50-validated.txt`
- `docs/e1_slowfast_r50_video.md`

同时把包版本提升到 `0.2.13`，并在 `pyproject.toml` 注册 cache、training 和 release CLI。既有 baseline、Stage 0、E1/T1 manifests 和历史预测没有改写。

## 复现命令

构建全量缓存：

```bash
PYTHONPATH=src python -m physbelief.vision.slowfast_r50_cache build
```

执行单折三个 seed 的正式训练：

```bash
PYTHONPATH=src python -m physbelief.experiments.e1_slowfast_r50 train-fold-all \
  --fold dev_fold_00 \
  --device cuda:0 \
  --allow-formal-training
```

构建与复验统一发布：

```bash
PYTHONPATH=src python -m physbelief.evaluation.e1_slowfast_r50 build
PYTHONPATH=src python -m physbelief.evaluation.e1_slowfast_r50 verify
```

## 科学边界

1. 结果来自七名参与者的 development cross-validation，没有独立最终测试参与者。
2. 原生 Kinetics 输入覆盖更长时间；当前连续 Fast16/Slow4 会改变预训练时的 motion-duration 分布。
3. SlowFast、TSM、R(2+1)D、V-JEPA 和静态模型不是严格等参数、等预训练或等算力系统。
4. 当前 Gaussian head 不满足非负物理支持域，也不表达精确零点质量。
5. Cov80 接近名义值没有消除 NLL 尾部和参与者异质性问题。
6. 缓存及训练效率记录依赖当前硬件与并发负载，不能作为标准化吞吐结论。

本阶段到此结束。没有根据 Validation 结果改变 temporal sampling、pooling、head、训练预算或 calibration，也没有启动额外 SlowFast 变体。
