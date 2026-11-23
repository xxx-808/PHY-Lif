# E1 VideoMAE ViT-B Video Gaussian Baseline

完成日期：2026-11-20  
任务：E1 Reference `(H=9,W=9)`，Natural Support  
实现版本：`physbelief-bench 0.2.15`  
训练产物：`artifacts/E1/e1-videomae-vitb-video-v1/`  
评估发布：`artifacts/E1/e1-videomae-vitb-video-release-v1/`

## 结果

VideoMAE ViT-B 的全量冻结特征缓存、7 folds × 3 seeds 正式训练与统一评价已完成，21/21 Run 完成、失败数为 0。模型使用指定的自监督预训练 encoder，对全部未遮蔽的最终 token 取均值，仅训练共享 Gaussian head。

| Model | CRPS (N) ↓ | Median MAE (N) ↓ | Cov80 | Width80 (N) ↓ | IS80 (N) ↓ | NLL ↓ | P(Y<0) ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| VideoMAE ViT-B Video Gaussian | **3.8609** | **5.2261** | 0.8467 | 15.1717 | 28.2435 | 3.6070 | 0.2657 |

以上使用 `Sample → Episode → Seed → Validation Participant → Macro-average` 聚合。Gaussian 的 location 等于 predictive median；NLL 使用牛顿单位下的完整 normalized density。IS80 使用中心区间 `[q0.1,q0.9]`，宽度之外的上下尾误差乘以 `2/0.2=10`。负载荷概率质量为 `Φ(-μ/σ)`。

VideoMAE 相对 Time-only 的 CRPS 改善 `0.8804 N`，7/7 人同方向；相对 DINOv2 Static、ResNet-50、R(2+1)D 和 TSM 的平均 CRPS 也更低，但参与者稳定性各不相同。其 CRPS 高于 MViT `0.2388 N`、SlowFast `0.3635 N`、V-JEPA `0.5677 N`。这些是七参与者开发交叉验证结果，没有独立最终测试参与者。

## 模型与预训练权重

使用 [MCG-NJU/videomae-base 的固定模型卡](https://huggingface.co/MCG-NJU/videomae-base/blob/dc740ceda42fce44faed2ea03c6d447db72f6af9/README.md) 指定的 Kinetics-400 自监督 1600 epoch 预训练权重。

| 项目 | 固定配置或实测结果 |
|---|---|
| 模型 | Hugging Face `VideoMAEModel`，ViT-Base |
| Repository revision | `dc740ceda42fce44faed2ea03c6d447db72f6af9` |
| 实现版本 | Transformers `4.38.2`；torch `2.11.0+cu128` |
| 权重文件 | `artifacts/E1/shared/encoders/videomae_vitb/weights/model.safetensors` |
| 权重 bytes | 376,873,760 |
| 完整 SHA-256 | `bc053ca2840a038b1068269a4eec06ca569689e9a1ed9376a5b2b8a111be5290` |
| 权重核对 | 与固定 revision 的远端 LFS SHA-256 和 bytes 一致 |
| 模型配置 | 12 layers、12 heads、hidden 768、patch 16、tubelet 2 |
| Backbone 参数 | 86,227,200，全部冻结且处于 eval mode |
| 训练参数 | 共享 Gaussian MLP `768→256→128→2`，230,018 |
| 下游总参数 | 86,457,218 |
| 权重许可证标识 | `cc-by-nc-4.0` |

184 个 encoder state tensors 已逐一与 checkpoint 的 `videomae.*` 参数核对，全部相等；missing keys、mismatched keys 和 loading errors 均为 0。排除的键仅属于 reconstruction decoder、mask token 和 encoder-to-decoder projection。checkpoint 的架构标识为 `VideoMAEForPreTraining`，没有使用 classification-finetuned checkpoint。

完整的模型配置、处理器配置、远端权重身份和 Transformers 源文件哈希保存在 `official_model_identity.json`、feature config 和 cache metadata 中。

## 输入与表征

任务与观察窗口保持 E1 协议：

\[
X_t=I_{t-15:t},\qquad Y_t=\frac{1}{9}\sum_{k=1}^{9}F_{\mathrm{pub}}(t+k).
\]

每个样本使用截至 physical observation cutoff 的 16 个连续 Camera d RGB 帧，按时间升序排列。压力仅用于标签和评价。模型输入不含未来 RGB、压力历史、participant identity 或目标派生信息。

`AutoImageProcessor` 从固定 checkpoint 目录读取官方配置，实际执行 RGB uint8 → PIL bilinear 短边 resize 224 → center crop 224 → 除以 255 → ImageNet mean `(0.485,0.456,0.406)` / std `(0.229,0.224,0.225)` normalization。与独立处理器调用逐元素一致，并通过 RGB 通道与时间顺序检查。

```text
[B,16,3,224,224]
→ frozen VideoMAEModel(pixel_values=video, bool_masked_pos=None)
→ last_hidden_state [B,1568,768]
→ FP32 mean over all 1568 tokens
→ [B,768]
→ shared Gaussian head
```

保留 checkpoint 自带的 final LayerNorm；配置中的 `use_mean_pooling=false` 控制这层官方 normalization，均值读出在 encoder 输出之后执行。没有新增 trainable normalization、projection、GRU 或 attention。VideoMAE 的这条编码路径没有 CLS token，也没有读取 decoder 输出。

共享缓存引擎内部组织 `[B,C,T,H,W]`；一个只做维度转置的适配器在 Hugging Face 调用前转换为 `[B,T,C,H,W]`。每个 clip 的 16 帧与时间顺序保持一致。连续帧采样符合 Benchmark 协议，但时间密度不同于原始 Kinetics 视频采样。

## 冻结缓存与工程验收

缓存路径：`artifacts/E1/e1-videomae-vitb-video-v1/shared/feature_cache/videomae_vitb_k400_clip16_mean_fp32_v1/`。

| 项目 | 结果 |
|---|---:|
| 唯一 physical cutoff / sequence shards | 167,123 / 434 |
| Source-frame references 复核 | 2,673,968 |
| Feature dtype / shape | FP32 `[768]` |
| Feature shard bytes | 490,793,040 |
| 缓存目录文件总 bytes | 499,166,180 |
| 提取阶段 elapsed time | 961.19 s，8 GPU 并行；索引收尾复核另计 |
| 提取 microbatch | 8，官方 eager attention + FP16 autocast |
| 最大 CUDA allocated / reserved | 2,493,706,240 / 3,548,381,184 bytes |
| 提取失败 / source-history 失败 | 0 / 0 |

按 sequence 分片、原子写入并共享缓存，每个 physical cutoff 只存一条 pooled feature。全量复核确认 cutoff、16 帧连续历史、Stage 0 RGB 源行引用、内容身份、shape、有限值和 shard/index/inventory hash 均有效。

真实授权 RGB clip 的 forward 检查得到 `[1,16,3,224,224] → [1,1568,768] → [1,768]`，输出有限、重复推理一致，独立均值读出最大差为 0。encoder state hash 在检查前后相同，encoder 无梯度，Gaussian head 梯度有限。

Direct/cache 验收覆盖三名参与者各 8 条，共 24 个 clip：全部逐元素一致，max/mean absolute error 和 relative L2 均为 0，通过运行前冻结的容差。逐位一致的声明仅限这 24 个检查样本。三段倒序 clip 的 representation relative L2 为 `0.0055–0.1595`，确认提取路径对时间顺序有响应。

隔离 smoke 使用 512 个 Train 样本、两 epoch，完成两次有效 optimizer update，skip 为 0；checkpoint 恢复、Validation/Calibration 导出、独立评分核对与 artifact hash 均通过。smoke 分数未进入正式结果。

## 正式训练与 provenance

训练完全复用 `E1VisualTrainer` 和现有 Gaussian 参数化：Train-only target mean/std、AdamW、learning rate `3e-4`、weight decay `1e-4`、batch 512、dropout 0.1、constant-free Gaussian NLL、gradient clip 1.0、最多 25 epochs、patience 5，以 raw Validation CRPS 选 checkpoint。Gaussian scale 为 `softplus(raw)+1e-3`，location 与 scale 同时反标准化到牛顿单位。Calibration 单独保存，method 固定为 `none`。

| 项目 | 结果 |
|---|---:|
| 正式矩阵 / 失败 | 7 folds × 3 seeds = 21/21 / 0 |
| 早停 / 达到最大 epoch | 20 / 1 |
| Best epoch min / median / max | 1 / 6 / 21 |
| Attempted / successful optimizer steps | 67,036 / 66,945 |
| FP16 GradScaler non-finite-gradient skips | 91，约 0.136% |
| 非有限 loss / prediction | 0 / 0 |
| 累计 Run elapsed time | 2,791.20 s，约 0.775 GPU-hours |
| Head training 最大 allocated / reserved | 29,919,744 / 33,554,432 bytes |

共享 trainer 的实际训练路径为 FP16 autocast + GradScaler。skip 为检测到非有限 unscaled gradient 后跳过的 optimizer update。累计 Run elapsed time 是七折并行任务各自记录之和，不等于 wall time，也不是与其他系统的等算力比较。

正式配置在启动前于 `2026-11-20T21:41:08.814936+00:00` 冻结并保存副本，canonical hash 为 `58c991f73c48900d4624218f6eec0341d29ae2fc1b4b33bb29f9b6b654d9cdc9`。21 个 Run 均使用同一份配置与 180 个文件组成的源码 snapshot：

```text
a59fb028504f8653a3e8cb502ca26d0883042f9685240af604f738bd237039ce
```

Run 采用 `physbelief-run-provenance-v2`，包含准确的 VideoMAE implementation、权重、模型/处理器与依赖身份。主工作区没有 Git metadata，明确记录 `package:0.2.15;git:unavailable`；源码身份由逐文件 SHA-256 保存。

## 参与者配对比较

差值为 `VideoMAE − comparator`，负值有利于 VideoMAE。每个模型先在同一 Validation 参与者内汇总 episode 和 seed。95% 区间来自 10,000 次 participant bootstrap；LOPO 为去除任一参与者后的差值范围。这些区间仅描述七人开发集。

| Comparator | Δ CRPS (N) | VideoMAE 胜出 | Bootstrap 95% | LOPO range |
|---|---:|---:|---:|---:|
| Gaussian Prior | -1.0225 | 7/7 | [-1.3790, -0.6975] | [-1.1352, -0.8824] |
| Causal Time-only | -0.8804 | 7/7 | [-1.2284, -0.5564] | [-0.9966, -0.7446] |
| DINOv2 Static RGB | -0.2969 | 6/7 | [-0.5916, +0.0487] | [-0.4367, -0.1947] |
| ResNet-50 Static RGB | -0.2874 | 6/7 | [-0.5533, +0.0735] | [-0.4467, -0.2185] |
| R(2+1)D-18 | -0.0826 | 5/7 | [-0.1928, +0.0303] | [-0.1169, -0.0504] |
| TSM-ResNet50 | -0.5630 | 6/7 | [-0.9325, -0.1062] | [-0.7515, -0.4402] |
| SlowFast R50 | +0.3635 | 0/7 | [+0.1821, +0.5577] | [+0.2886, +0.4184] |
| MViT v2-S | +0.2388 | 2/7 | [+0.0135, +0.5121] | [+0.1309, +0.3028] |
| Frozen V-JEPA 2.1 | +0.5677 | 0/7 | [+0.2874, +0.8692] | [+0.4603, +0.6552] |

平均 Cov80 为 84.67%，参与者间有明显异质性。NLL 低于 MViT 和 SlowFast，并不表示所有样本或参与者都已校准。模型仍向负载荷分配平均 26.57% 的概率质量，也没有精确零点质量。

不同系统的预训练目标、数据、输入采样、容量和 head 输入维度不完全匹配；这些比较不能把性能差异单独归因于 masked video pretraining。当前结果未触发 VideoMAE 特定调参或额外训练。

## 发布验收与已知限制

- 定向测试 `6 passed`；全仓回归 `270 passed, 38 warnings, 0 failed`；新增代码 Ruff 与 compile 检查通过。
- 正式评价读取 21 个 Validation 文件、501,369 行含 seed 重复预测，对应 167,123 个 cutoff、434 个 episode 和 7 名参与者；Calibration 进入主指标数为 0。
- 逐行独立复算相对存储分数的最大误差：CRPS `2.13e-14 N`、MAE `0`、NLL `5.68e-14`、负概率质量 `2.22e-16`；身份失败数为 0。
- 147 个 Run artifact hash 通过，21 个 checkpoint strict reload 通过；16 个发布文件及 checksum table 的哈希复验通过。
- 237 个受检查的既有源码、配置、benchmark 清单和 release/cache 身份文件无意外变化；包版本 metadata 更新单独登记。ResNet、R(2+1)D、TSM、SlowFast、MViT、V-JEPA 与 T1.2.5 发布 checksum 均通过。
- 历史 T1.2.5 的 GMM 行级 CRPS 容差失败状态继续保留；本报告使用的 Gaussian reference 结果通过其独立评分检查。VideoMAE 新预测也通过独立复算。

处理器文件保留旧 `feature_extractor_type` 字段，Transformers 会提示自动选择 `VideoMAEImageProcessor`；实际类与变换已验证，没有改写官方配置。测试中的其余 warning 包括既有 xFormers 缺失、官方代码和 PyTorch API 弃用提示。

独立最终测试、Gaussian 非负支持域和跨系统等算力比较仍超出当前结果的证据范围。

## 文件与复现命令

新增主要文件：

- `src/physbelief/vision/videomae.py`、`videomae_cache.py`
- `src/physbelief/experiments/e1_videomae.py`
- `src/physbelief/evaluation/e1_videomae.py`
- `configs/features/videomae_vitb_pretrained_video.yaml`
- `configs/experiments/e1_videomae_vitb_video.yaml`
- `tests/vision/test_videomae_baseline.py`
- `scripts/check_e1_videomae.py`
- `requirements/e1-videomae-validated.txt`
- `docs/e1_videomae_vitb_video.md`

`pyproject.toml` 与包版本更新到 `0.2.15`，新增 VideoMAE CLI 与依赖 extra。缓存提取复用现有 cutoff cache 引擎，训练复用共享 trainer，评分和 episode 聚合复用已有 E1 evaluator；既有 baseline 实现未修改。

```bash
# 已有固定 revision 的权重和处理器文件后执行工程检查
PYTHONPATH=src USE_TF=0 python scripts/check_e1_videomae.py

# 全量共享缓存和 direct/cache 验收
PYTHONPATH=src USE_TF=0 python -m physbelief.vision.videomae_cache build --batch-size 8
PYTHONPATH=src USE_TF=0 python -m physbelief.vision.videomae_cache compare --batch-size 8

# 训练单折全部三个 seed
PYTHONPATH=src USE_TF=0 python -m physbelief.experiments.e1_videomae train-fold-all \
  --fold dev_fold_00 --device cuda:0 --allow-formal-training

# 构建与复验正式发布
PYTHONPATH=src python -m physbelief.evaluation.e1_videomae build
PYTHONPATH=src python -m physbelief.evaluation.e1_videomae verify
```

训练入口检查 `engineering/readiness.json` 中的 gate 和 config hash。正式执行前的配置副本、时间戳、测试、权重身份、原始 forward 与 smoke 证据保存在训练目录的 `engineering/`。已完成 canonical cache 受保护，重建应使用独立输出目录；复现训练也应使用独立 artifact root 并生成对应 readiness 记录，保留本次冻结产物。
