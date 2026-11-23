# T1.2.4-B0 V-JEPA 2.1 全量视频特征缓存

完成日期：2026-11-13  
发布：`t1-2-4b0-vjepa21-cache-v1`  
实现版本：`physbelief-bench 0.2.10`  
状态：**COMPLETE，14/14 completion gates 通过**

## 结论

T1.2.4-B0 已完成 167,123 个唯一物理 observation cutoff 的 canonical FP32 V-JEPA 2.1 视频特征缓存。缓存覆盖 7 名参与者和 434 个 sequence；每个 cutoff 只保留一个 768 维 mean-pooled clip feature，不按 task、fold、role 或 seed 复制。该阶段没有训练 forecasting head、没有访问 Validation 性能，也没有修改既有科学结果。

缓存位于：

```text
artifacts/T1/shared/feature_cache/
└── vjepa21_vitb384_clip16_meanpool_fp32_v1/
```

独立审计发布位于：

```text
artifacts/T1/t1-2-4b0-vjepa21-cache-v1/
```

## 冻结输入与表示

- 官方 V-JEPA 2.1 ViT-B/16 384，revision `204698b45b3712590f06245fbfba32d3be539812`。
- Checkpoint SHA-256：`848a77c33cc9e6649ed2119c9bea1e2c569bcdab9539ff3e7c02ccc2959ddf4d`。
- 每个样本使用截至 physical cutoff 的 16 个连续 Camera d RGB 历史帧，按时间顺序输入。
- 官方预处理产生 `[B,3,16,384,384]`；encoder 输出 `[B,4608,768]` token；项目适配对全部 token 求均值得到 768 维表示。
- Backbone 的 86,833,152 个参数保持冻结并处于 eval mode；canonical cache 存储 FP32。

## 全量缓存与资源记录

| 项目 | 实际值 |
|---|---:|
| 唯一 physical cutoff | 167,123 |
| Sequence shard | 434 |
| 参与者 | 7 |
| 每个 cutoff 的源帧 | 16 |
| 已核对源帧引用 | 2,673,968 |
| Feature dimension | 768 |
| Feature shard bytes | 489,114,739 |
| 抽取 wall time | 3,852.05 s |
| 实际聚合吞吐 | 43.385 clips/s |
| Worker | 7 |
| Batch size | 2 |
| 抽取失败 | 0 |

资源 pilot 比较 batch size 1/2/4/8；按吞吐与显存余量选择 batch 2。正式提取使用 sequence 级分片、原子写入和有界 JPEG 解码缓存。两次受控重启后，日志记录恢复时已有 414 个 shard；最终 434 个 shard 均重新校验完整性与 SHA-256，没有以 partial cache 冒充完成状态。

## 数值、身份与权限验收

- 五个 T1 task manifest 全部可解析到同一 canonical cache；七折 Train/Validation/Calibration 角色映射失败数为 0。
- 167,123 个 physical cutoff 无缺失、无重复、无额外身份。
- 所有 feature 均为有限 FP32 `[768]`。
- 逐条核对 history frame 序列、RGB Parquet 行引用、source-history hash 与 cutoff 对齐，失败数为 0。
- 独立选择三名参与者的 6 个 clip，使用与正式抽取相同的 deterministic batch=2 前向；direct output 与 cache reload 逐元素完全一致，最大绝对误差为 0。
- 该比较与 T1.2.4-A 的三段样本不同；没有声称对 167,123 个 clip 全部重新执行 encoder 前向。

## Head 集成与非变更

五项任务分别使用全域确定性样本完成 cache lookup、`[B,768]` 输入、Gaussian head 前向、constant-free NLL、反向传播、正尺度检查以及 Train-only 标准化到牛顿单位的反变换。Head 有 230,018 个可训练参数；optimizer step 和 epoch training 均为 0。

全仓 221 项自动测试通过。Stage 0、benchmark samples、E1、T1 protocol、两类 DINOv2 cache、DINOv3 cache、T1.2.1/2.2/2.3 和 T1.2.4-A 发布在抽取前后内容身份保持不变。原始 `../Phy-data` 未修改。

## Completion gate

14 项要求全部通过：官方 encoder、16 帧授权、资源 pilot、全 cutoff 覆盖、无缺失/重复、五任务解析、七折角色、FP32/768/有限值、direct/cache 等价、分片恢复、head smoke、provenance、自动测试和历史非变更。

复验命令：

```bash
PYTHONPATH=src python -m physbelief.evaluation.t1_vjepa21_cache verify
```

本阶段只冻结输入基础设施。正式 forecasting 训练必须使用独立的 T1.2.4-B 协议与产物命名空间。
