# E1.2 视觉编码与特征缓存

状态：**Global DINOv2 特征基础设施、全量缓存和最终验证均已完成；E1.2 Global 路径通过验收。空间特征仍按计划留待 Global baseline 开发结果决定。**

## 首版 Encoder 决策

首版固定为官方 `dinov2_vits14`：

| 项目 | 固定值 |
|---|---|
| 架构 | DINOv2 ViT-S/14 distilled，21M 参数 |
| 输出 | 最后一层归一化 CLS token，即 `x_norm_clstoken` |
| 特征维度 | 384 |
| 缓存精度 | little-endian FP16 |
| 源码 | `https://github.com/facebookresearch/dinov2.git` |
| 源码提交 | `7764ea0f912e53c92e82eb78a2a1631e92725fc8` |
| 权重 | 官方 `dinov2_vits14_pretrain.pth` |
| 权重字节数 | 88,283,115 |
| 权重 SHA-256 | `b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9` |

ViT-S/14 的 384 维 FP16 向量对应 177,539 帧时，纯特征数据约为 136.35 MB（约 130.03 MiB），另加 Parquet 索引和重复元数据。768 维是 ViT-B/14 的维度；首版选择 ViT-S/14 以降低一次性编码成本。

官方来源：

- [DINOv2 官方仓库和模型入口](https://github.com/facebookresearch/dinov2)
- [官方模型卡](https://github.com/facebookresearch/dinov2/blob/main/MODEL_CARD.md)
- [官方确定性评价预处理](https://github.com/facebookresearch/dinov2/blob/main/dinov2/data/transforms.py)

## 固定预处理

首版采用官方分类评价变换：

1. 输入解码为 RGB uint8；
2. 双三次插值，将短边缩放到 256；
3. 中心裁剪 224×224；
4. 除以 255 转换为 float32；
5. 使用 ImageNet mean `[0.485, 0.456, 0.406]` 和 std `[0.229, 0.224, 0.225]` 标准化；
6. Frozen DINOv2 输出 384 维归一化 CLS token；
7. 写入缓存时转换为 FP16，读取模型时恢复为 float32。

JPEG 解码与固定 PIL 预处理分别使用 8 个 CPU worker；worker 只并行执行逐帧确定性操作，不改变帧顺序或像素变换。worker 数、batch size 与实际运行库版本都进入缓存元数据，避免混用不同生成配置。

该中心裁剪策略会舍弃 16:9 图像两侧内容，是 Global baseline 的已知限制。是否增加固定、无标签的空间 patch-token 表征将在 Global 特征开发验证后决定。空间策略不得使用压力、深度、手部姿态、传感器标签或未来帧定位区域。

## 缓存组织

```text
artifacts/E1/e1-protocol-v1/shared/feature_cache/dinov2_vits14_global/
├── cache_metadata.json
├── build_report.json
├── feature_manifest.parquet
├── validation_report.json
└── features/<participant>/<sequence>.parquet
```

每个序列文件逐帧记录：

- participant、sequence、frame；
- encoder name/version、preprocessing version；
- feature dtype/dimension 和 FP16 payload；
- 原始 RGB Parquet 路径、row group、row index 和稳定 source reference。

元数据文件记录数据版本、源码提交、权重来源与 SHA-256、预处理、Python/NumPy/PyArrow/PyTorch/CUDA 版本、设备和 autocast 设置。每个序列使用临时文件写入并原子替换，已完成序列可断点跳过。

本仓库的首轮实机验证固定使用 PyTorch 2.11.0（CUDA 12.8）。实际版本和设备会写入缓存元数据；新环境应通过 `pip install -e ".[vision]"` 安装仓库声明的固定版本。

## 最终实机结果

正式缓存使用一张 NVIDIA GeForce RTX 4090、batch size 64、8 个 JPEG decode worker 和 8 个固定预处理 worker 构建：

| 项目 | 结果 |
|---|---:|
| 序列 | 434 |
| 帧级特征 | 177,539 |
| 特征维度/存储 | 384 / little-endian FP16 |
| 构建耗时 | 1,107.51 秒 |
| 缓存目录实际字节数 | 131,076,161 |
| 缓存文件数 | 439 |
| 最终验证失败 | 0 |
| 唯一特征向量 | 177,539（100%） |
| 零方差特征维度 | 0 |

最终验证还遍历了 1,169,861 条 forecast manifest 记录和 1,725,234 条 revision manifest 记录。去除跨折重复后，167,123 个 forecast 授权历史和 205,385 个 revision 授权历史都能解析为完整 16 帧缓存输入，非法历史数均为 0。

64 帧真实 batch 连续编码两次逐位相同，最大绝对差为 0；其 FP16 payload SHA-256 与正式缓存对应帧一致。完整结果分别保存在 `encoder_validation.json`、`build_report.json` 和 `validation_report.json`。

本仓库的首轮实机验证固定使用 PyTorch 2.9.1。由于主机 Python 缺少 `venv` 模块，依赖安装在 Git 忽略的 `.e1deps/` 中；命令通过 `PYTHONPATH=.e1deps:src` 显式启用该环境。

## 权限与一一对应

缓存覆盖 Stage 0 frame table 中全部 `joint_valid` 帧，而不是只覆盖某一个折或某一个样本。缓存中存在一帧并不代表任意样本可以读取该帧。

模型读取必须调用 `FeatureCache.load_history(sample)`：

1. 先调用 Stage 0 的 `resolve_rgb_history_bounds()`；
2. 要求 `history_end_frame` 严格等于该样本的授权 cutoff；
3. 只按 `[history_start_frame, history_end_frame]` 查缓存；
4. 返回帧号、特征和独立的 observation/decision time；
5. E4 No-new 仍使用 `observation_cutoff_frame`，不会因较晚的 decision time 读取新特征。

完整验证会逐序列比较缓存帧键与 Stage 0 帧键，检查原始 Parquet 定位、encoder 元数据、feature shape/finite 值、manifest 行数以及每个缓存文件 SHA-256。它还会用真实 forecast 样本和 E4 `no_new` 样本调用 `FeatureCache.load_history()`，确认 observation cutoff、decision time 与 target start 的边界；并汇总唯一向量比例、向量范数和逐维标准差作为特征质量诊断。

## 命令

配置文件为 `configs/features/dinov2_vits14_global.yaml`。

显式准备固定源码和权重，不会运行编码：

```bash
PYTHONPATH=src python3 -m physbelief.vision.cli prepare \
  --config configs/features/dinov2_vits14_global.yaml
```

准备与本机加速器匹配的 PyTorch 环境后构建缓存：

```bash
PYTHONPATH=src python3 -m physbelief.vision.cli verify-encoder \
  --config configs/features/dinov2_vits14_global.yaml

PYTHONPATH=src python3 -m physbelief.vision.cli build \
  --config configs/features/dinov2_vits14_global.yaml
```

`verify-encoder` 从首个 Stage 0 序列读取一个固定的完整缓存 batch（当前为 64 帧）真实 RGB，两次编码并记录 shape、有限值、逐位一致性、最大绝对差、特征 SHA-256 与实际软硬件版本。使用与正式缓存相同的 batch size，可同时检查批处理数值路径和缓存 FP16 payload。

`--sequence-limit N` 只用于工程 pilot，生成报告会将 `complete_dataset` 标记为 false。

多 GPU 构建使用确定性的序列分片：每个 worker 传入相同的 `--shard-count` 和不同的 `--shard-index`，并通过 `CUDA_VISIBLE_DEVICES` 绑定设备。每个 worker 只写自己负责的序列及独立 shard manifest。全部 worker 完成后，必须再运行一次不带分片参数的 `build`；该步骤会校验并跳过已有序列，生成唯一的 `feature_manifest.parquet` 和 `complete_dataset: true` 报告，随后才能执行全量验证。

全量验证：

```bash
PYTHONPATH=src python3 -m physbelief.vision.cli validate \
  --config configs/features/dinov2_vits14_global.yaml
```

缓存生成不会隐式下载源码或权重。`prepare`、`build` 和 `validate` 是独立步骤。

## 当前验收状态

| 验收项 | 状态 |
|---|---|
| 帧键、源定位和缓存 schema | 已通过合成数据测试 |
| 同一缓存供不同模型读取 | 已由统一 `FeatureCache` 接口固定 |
| 缓存读取不重复解码 RGB | 已实现；读取仅访问特征 Parquet |
| cutoff 和 E4 No-new 权限 | 已实现并有回归测试 |
| 原始 RGB 回读接口 | 保留在 `Stage0Dataset` |
| 官方源码与权重固定 | 已完成，位于 Git 忽略的 artifact 目录 |
| 全量 434 序列、177,539 帧特征 | 已生成；`complete_dataset: true` |
| 固定硬件上的重复编码一致性 | 已通过；64 帧两次编码逐位一致 |
| 全量帧键、来源、payload 与 manifest | 已通过；177,539 帧、失败数 0 |
| 全部 forecast/revision 授权历史覆盖 | 已通过；非法历史数 0 |
| Global + Spatial 是否必要 | **待 Global baseline 开发验证** |

E1.2 Global 路径现已完成。该结论只覆盖视觉编码与缓存阶段；进入 E1.3 前仍需遵守总计划中的 E1.0、E1.1 阶段门禁。
