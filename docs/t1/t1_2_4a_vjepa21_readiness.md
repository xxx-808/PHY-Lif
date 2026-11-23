# T1.2.4-A Official V-JEPA 2.1 Video Encoder Readiness Audit

完成日期：2026-11-13  
发布：`t1-2-4a-vjepa21-readiness-v1`  
实现版本：`physbelief-bench 0.2.9`  
阶段状态：**READY，12/12 completion gates 通过**

## 结论

T1.2.4-A 已完成官方 V-JEPA 2.1 ViT-B/16 384 视频编码器的来源、权重、许可证、输入协议、预处理、冻结推理、任务 head、缓存设计、资源和 provenance 验收。官方 checkpoint 已按固定 revision 的构造函数 strict-load；真实的 16 帧 RGB clip 可以完成前向，输出 4,608 个 768 维时空 token。当前实现对全部 token 做均值池化，并接项目定义的 Gaussian MLP head；只完成前向、loss、反向传播和有限梯度 smoke test，没有训练 forecasting 模型。

T1 目标定义的复核发现了一处既有文档错误：正确目标为

\[
Y_{t,H,W}=\frac{1}{W}\sum_{k=H-W+1}^{H}F_{\mathrm{pub}}(t+k),
\]

而不是从 `t+H+1` 开始的窗口。五份冻结 task manifest、T1.2.3-B 的 105 个预测文件和 E1 `(9,9)` 参考均使用了正确边界，因此这是文档修正，不要求重新生成 manifest、重训或重新评分。

本阶段只建立 readiness。五项任务的 105 个未来 Run 仍标记为 `formal_training_allowed: false`，没有模型性能结果，也没有修改任何既有 Stage 0、E1 或 T1 发布。

## 1. T1 目标定义核对

冻结公式与实际边界如下：

| Task | H | W | 目标相对 cutoff 的实际范围 |
|---|---:|---:|---|
| `ref_h09_w09` | 9 | 9 | `+1 … +9` |
| `h18_w09` | 18 | 9 | `+10 … +18` |
| `h30_w09` | 30 | 9 | `+22 … +30` |
| `h09_w01` | 9 | 1 | `+9` |
| `h09_w03` | 9 | 3 | `+7 … +9` |

全量核对结果：

- 五份 task manifest 的目标重新从 Stage 0 标签计算，最大绝对误差为 `0 N`。
- T1.2.3-B 的 105 个 Validation 预测文件共 2,467,785 行，目标边界失败数为 0。
- E1 `(9,9)` 参考共 167,123 行，目标边界失败数为 0。
- 预测文件中的目标值曾经过 float32 label tensor，再写入 double 列；相对权威 manifest 的最大误差分别约为 `3.81e-6 N` 和 `3.80e-6 N`，低于明确记录的 `1e-5 N` 存储容差。

错误表述已在 `docs/t1/t1_2_3b_dinov3_forecasting.md` 中更正。冻结数据和历史预测没有改写。

## 2. 官方模型、checkpoint 与许可证

| 项目 | 固定值/结果 |
|---|---|
| 官方仓库 | `https://github.com/facebookresearch/vjepa2.git` |
| 固定 revision | `204698b45b3712590f06245fbfba32d3be539812` |
| 官方构造函数 | `src.hub.backbones.vjepa2_1_vit_base_384` |
| Checkpoint | `vjepa2_1_vitb_dist_vitG_384.pt` |
| Checkpoint key | `ema_encoder` |
| Bytes | 1,664,223,428 |
| SHA-256 | `848a77c33cc9e6649ed2119c9bea1e2c569bcdab9539ff3e7c02ccc2959ddf4d` |
| Strict load | 通过 |
| 随机权重回退 | 禁止且未发生 |
| Encoder 参数量 | 86,833,152，全部冻结 |

固定源码包含 173 个 tracked files，内容集合 SHA-256 为：

```text
76df7b5065eecbc2c059b5baf236b8533ba676d59634696b2e9cc7be949d997d
```

模型为 ViT-B，embedding dimension 768、12 blocks、12 attention heads、patch size 16、tubelet size 2。源码主体使用 MIT License；三个数据增强/worker 文件保留 Apache 2.0 条款。再分发代码或衍生材料时需保留对应版权与许可证通知，研究引用按官方 README 的要求执行。

## 3. 视频输入与预处理协议

正式输入契约为：

```text
16 个连续 Camera d RGB 帧
→ [B, 3, 16, 384, 384]
→ 冻结 V-JEPA 2.1 ViT-B/16
→ [B, 4608, 768] 时空 token
```

4,608 个 token 对应 8 个 temporal tubelets 与 `24×24` spatial grid。16 帧正好被 tubelet size 2 划分，不需要 temporal padding、重复帧或时间插值。官方 K400 和 SSv2 的 ViT-B/384 evaluation 配置也使用 16 帧输入。

预处理直接复用固定官方源码的 `evals.hub.preprocessor.vjepa2_preprocessor(crop_size=384)`：

1. 输入按时间顺序排列的 16 个 RGB `uint8 HWC` 帧；
2. 短边 resize 到 438，bilinear interpolation；
3. center crop 到 `384×384`；
4. 转为 `[3,16,384,384]` float tensor；
5. 使用 ImageNet mean/std 标准化。

帧采样固定为 Stage 0 已授权的、截至 `observation_cutoff_frame` 的连续 16 帧，step 为 1。输入不包含压力历史、target、future RGB 或 participant ID feature。代表性实际读取确认 `history_end_frame == observation_cutoff_frame`、帧号连续且未来 RGB 使用为 false；协议层继续由 T1-v2 manifest 与 `Stage0Dataset` 的历史授权检查约束所有后续样本。

## 4. Forecasting adaptation

首版任务适配采用：

```text
[4608, 768] official video tokens
→ 对全部时间与空间 token 取均值
→ 768 维 clip representation
→ MLP 768→256→128→2
→ Gaussian location + positive scale
```

该池化是 PhysBelief 的 forecasting adaptation，不是 Meta 官方 probe 的复现。模型不再追加 GRU，避免把视频 encoder 的时序表示与额外循环网络同时作为首版变量。Gaussian head 有 230,018 个可训练参数，backbone 可训练参数为 0。

合成真实维度输入完成了 Gaussian constant-free NLL、反向传播、有限梯度和正 scale 检查。未来训练仍应使用每个 task/fold 的 Train-only target mean/std，把均值与标准差同时还原到牛顿单位，以 raw Validation CRPS 选择 checkpoint，并保持 Calibration 与模型选择隔离。

## 5. 代表性数值等价与时间顺序响应

本阶段从三名参与者各取一个合法 16 帧 clip，执行直接前向与代表性 cache roundtrip：

- FP32 direct output 与 FP32 cache reload 逐元素完全相同。
- FP16 candidate 的最小 cosine similarity 为 `0.999999985`。
- 最大 relative L2 为 `0.0002594`。
- 最大 absolute error 为 `0.005774`，平均 absolute error 约 `4.0e-5–5.3e-5`。
- FP16 candidate 通过预注册阈值，但没有替换 canonical FP32 设计。
- 将 16 帧倒序后，pooled feature 的 relative L2 为 `0.0139–0.1018`，三组均不相等，确认编码结果对时间顺序有响应。

这些结果只证明三段代表性 clip 的数值路径和时序响应正确，不构成 167,123 个 cutoff 的全量等价声明。

## 6. 缓存与资源设计

V-JEPA 输入是完整 16 帧 clip，因此缓存键不能退化为单帧 frame ID。冻结设计为：

```text
(participant, sequence, physical_observation_cutoff)
→ ordered 16 frame IDs + source RGB row references
→ one pooled 768-D clip feature
```

相同物理 cutoff 在五项任务中共享一份不可变特征，不按 task、fold 或 seed 复制。canonical dtype 为 FP32；分片采用临时 Parquet 写入后在同一文件系统原子 rename，并记录内容哈希。

未来全量 cache 覆盖 167,123 个唯一 physical cutoff。只计 768 维 feature values 时，预计 FP32 约 513,401,856 bytes（489.6 MiB），FP16 约 256,700,928 bytes（244.8 MiB）。本阶段只创建三条代表性 cache 记录，没有构建全量 cache。

单 clip 实测峰值 CUDA allocated 为 524,935,168 bytes，reserved 为 658,505,728 bytes。一个原始 FP32 预处理 clip 为 28,311,552 bytes；完整 token 输出为每 clip 14,155,776 bytes。因此正式 cache 只保存 pooled feature，不保存全部 token。

## 7. 五任务与未来训练矩阵

| Task | H | W | Folds | Seeds | 未来 Run |
|---|---:|---:|---:|---:|---:|
| `ref_h09_w09` | 9 | 9 | 7 | 3 | 21 |
| `h18_w09` | 18 | 9 | 7 | 3 | 21 |
| `h30_w09` | 30 | 9 | 7 | 3 | 21 |
| `h09_w01` | 9 | 1 | 7 | 3 | 21 |
| `h09_w03` | 9 | 3 | 7 | 3 | 21 |
| **合计** |  |  |  |  | **105** |

五项任务均使用各自 Natural Support 进行未来训练与主要评价，Common Support 只用于跨任务敏感性分析。`ref_h09_w09` 也需要新训练，因为现有 E1/DINOv2 和 T1.2.3-B/DINOv3 checkpoint 不能替代 V-JEPA 模型。

当前矩阵保持 `formal_training_allowed: false`。进入 T1.2.4-B 前还需单独冻结训练执行协议、是否先生成全量 cache、训练资源预算和 formal run 的 provenance 记录。

## 8. Provenance、测试与非变更验收

运行环境记录包括 torch 2.11.0+cu128、torchvision 0.26.0+cu128、timm 0.4.5、einops 0.8.1、OpenCV headless 4.10.0.84、CUDA/cuDNN、GPU 和 attention backend。当前未安装 xFormers、flash-attn 或 decord；目标推理路径使用 `Stage0Dataset` 与 Pillow 解码不可变 JPEG payload，因此 decord 不是本阶段阻塞项。

测试结果：

- V-JEPA 2.1 定向测试：20 passed。
- 全仓回归：217 passed，0 failed，22 warnings。
- 新增代码 Ruff 检查通过。

warnings 来自既有 DINOv2 环境缺少 xFormers、官方 V-JEPA 源码的 TorchScript deprecation 和 PyTorch SDP future warning；没有测试失败。

以下内容的修改前后 fingerprint 或发布哈希均保持一致：

- Stage 0 与 benchmark samples；
- E1 development release；
- T1 temporal protocol v2；
- DINOv2 global CLS 与 prefix-token cache；
- T1.2.1-B/C、T1.2.2-A/B、T1.2.3-A/B 发布。

本阶段没有正式训练、重新评分或改写历史 checkpoint/prediction。

## 9. Completion gate

| # | Requirement | 状态 |
|---:|---|---|
| 1 | T1 target definitions reconciled | PASS |
| 2 | Official pretrained checkpoint verified | PASS |
| 3 | Official video inference passed | PASS |
| 4 | Valid 16-frame protocol established | PASS |
| 5 | Temporal preprocessing and sampling frozen | PASS |
| 6 | No future leakage | PASS |
| 7 | Feature numerical checks passed | PASS |
| 8 | Forecasting head smoke passed | PASS |
| 9 | Five task configurations valid | PASS |
| 10 | Provenance and resources recorded | PASS |
| 11 | Automated tests passed | PASS |
| 12 | Historical releases unchanged | PASS |

结果：`12 PASS / 0 FAIL`，整体状态 `ready`。

## 10. 已知边界

1. 全量 167,123-clip cache 尚未生成，当前数值等价只覆盖三段代表性 clip。
2. mean spatiotemporal token pooling 是项目适配，不能写成官方 probe 的复现。
3. 本环境没有 decord；当前 JPEG 数据路径不依赖它。
4. 没有正式 head training 或预测，因此不能报告 forecasting 性能，也不能提前比较 V-JEPA 与 DINOv2/DINOv3。

## 产物与命令

机器可读发布：

```text
artifacts/T1/t1-2-4a-vjepa21-readiness-v1/
```

包含目标定义核对、官方模型/checkpoint/许可证审计、视频预处理、时间兼容性、观察权限、head model card、缓存设计、代表性数值比较、资源估算、五任务矩阵、provenance、测试、non-mutation、未决事项和 completion gate。

构建：

```bash
PYTHONPATH=src python -m physbelief.evaluation.t1_vjepa21_readiness build \
  --test-result /tmp/t1_2_4a_tests.json
```

复验：

```bash
PYTHONPATH=src python -m physbelief.evaluation.t1_vjepa21_readiness verify
```

官方参考：

- [Meta V-JEPA 2 官方仓库](https://github.com/facebookresearch/vjepa2)
- [官方 README](https://github.com/facebookresearch/vjepa2/blob/main/README.md)
- [官方 LICENSE](https://github.com/facebookresearch/vjepa2/blob/main/LICENSE)

