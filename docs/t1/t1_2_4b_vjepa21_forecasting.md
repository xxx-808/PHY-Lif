# T1.2.4-B Official V-JEPA 2.1 Frozen Video Forecasting

完成日期：2026-11-14  
协议：`t1_2_4b_vjepa21_protocol_v1_frozen`  
发布：`t1-2-4b-vjepa21-forecast-v1`  
训练实现版本：`physbelief-bench 0.2.10`  
范围：七名参与者的开发交叉验证；没有独立最终测试参与者。

## 结论

T1.2.4-B 的 105 个正式训练 Run 已全部完成，统一发布的 16/16 项验收门通过。模型使用官方 V-JEPA 2.1 ViT-B/16 384 冻结视频编码器，把截至 observation cutoff 的 16 个连续 RGB 帧编码为 4,608 个时空 token，并读取 T1.2.4-B0 冻结的 768 维全 token mean-pooling FP32 cache。每个 task/fold/seed 只训练 230,018 参数的 Gaussian MLP head。

V-JEPA 在五项任务的 Natural Support 上均优于 task-matched Time-only、DINOv2 Static/GRU 和 DINOv3 GRU。相对 Time-only 的 participant-macro CRPS 改善为 `0.535–1.448 N`，五项任务均为 7/7 Validation 参与者改善。相对 DINOv3 的改善为 `0.299–0.839 N`，四项新任务为 6/7 人改善，reference 为 7/7。

V-JEPA 与已有最强模型的关系随任务和载荷区域变化。相对 DINOv2 GMM，它在两个长时距任务的总体 CRPS 分别高 `0.129/0.217 N`，在两个短窗口任务分别低 `0.128/0.249 N`；但在 `>1 N` 区域，四个新任务都优于 GMM。相对 DINOv2 Adapted GRU，`h18_w09` 总体略差，其余三个新任务更好，但参与者区间并非全部排除零。结果支持视频预训练表征对未来载荷预测具有强开发集价值，也支持其高载荷行为比冻结单帧特征更好；不能据此宣称它在独立参与者上已经稳定优于所有模型。

## 冻结任务与模型

任务目标保持：

\[
Y_{t,H,W}=\frac{1}{W}\sum_{k=H-W+1}^{H}F_{\mathrm{pub}}(t+k).
\]

五项任务为 `(H,W)=(9,9)`、`(18,9)`、`(30,9)`、`(9,1)` 和 `(9,3)`。每项任务使用各自 Natural Support 训练与主要评价，Common Support 只用于跨任务敏感性分析。每折保持 5 Train / 1 Validation / 1 Calibration 参与者，seeds 为 `0/1/2`；Calibration 不参与训练、标准化、早停或主要评价。

固定输入与 head：

```text
16 个截至 cutoff 的连续 RGB 历史帧
→ frozen official V-JEPA 2.1 ViT-B/16 384
→ 4608 × 768 spatiotemporal tokens
→ mean pool all tokens（冻结 cache）
→ 768→256→128→2 Gaussian MLP
```

目标均值与标准差仅用该折 Train 拟合；Gaussian location 和 scale 同时还原到牛顿单位。训练采用 AdamW、constant-free Gaussian NLL、FP16 autocast 与 GradScaler，最多 25 epochs，以 raw Validation CRPS 早停，不做 dispersion scaling。

## Natural Support 主要结果

CRPS、MAE、NLL 和 Width 越低越好；Coverage 应和名义比例共同解读。

| Task | CRPS ↓ | MAE ↓ | NLL | Coverage 50/80/90% | 80% Width (N) | `P(Y<0)` |
|---|---:|---:|---:|---:|---:|---:|
| `ref_h09_w09` | **3.2932** | **4.4874** | 3.4245 | .530/.822/.861 | 11.4516 | .2573 |
| `h18_w09` | **4.1038** | **5.5140** | 3.9070 | .520/.817/.848 | 14.2135 | .2603 |
| `h30_w09` | **4.3531** | **5.8837** | 3.9195 | .559/.818/.849 | 15.3987 | .2609 |
| `h09_w01` | **3.8323** | **5.2242** | 3.8773 | .559/.825/.858 | 13.5711 | .2717 |
| `h09_w03` | **3.6777** | **5.0358** | 3.7093 | .531/.827/.861 | 12.7724 | .2593 |

80% 区间覆盖率为 `0.817–0.827`，整体接近名义值且轻微过覆盖。50% 和 90% 区间也没有出现此前冻结 GRU Gaussian 的严重欠覆盖，但该结论仍是参与者宏平均。Gaussian 继续在负半轴分配约 `25.7%–27.2%` 的概率质量，非负支持域与精确零点结构没有解决。

Common Support CRPS 分别为 reference `3.4567`、`h18_w09 4.2073`、`h30_w09 4.3531`、`h09_w01 4.0264`、`h09_w03 3.8626`。相对 `(9,9)`，长时距和更短聚合窗口仍更难；这些差异同时包含目标分布和有效 cutoff 条件变化，不能解释为单一 H/W 的因果效应。

## 配对比较

下表报告 `V-JEPA − comparator` 的 Natural Support participant-macro CRPS 差；负值有利于 V-JEPA。区间是 10,000 次参与者 bootstrap，仅作七人开发集描述。

| Task | 对照 | CRPS 差 (N) | V-JEPA 胜出参与者 | 95% participant bootstrap |
|---|---|---:|---:|---:|
| `ref_h09_w09` | Time-only | -1.4480 | 7/7 | [-1.6059, -1.2758] |
|  | DINOv2 Static | -0.8646 | 7/7 | [-1.1803, -0.5641] |
|  | DINOv2 GRU | -0.8220 | 7/7 | [-1.0380, -0.5571] |
|  | DINOv2 GMM K=3 | -0.5222 | 6/7 | [-0.7583, -0.2629] |
|  | DINOv3 GRU | -0.8393 | 7/7 | [-1.1674, -0.5447] |
| `h18_w09` | Time-only | -0.7112 | 7/7 | [-0.8666, -0.5518] |
|  | DINOv2 Static | -0.2051 | 6/7 | [-0.4344, 0.0874] |
|  | DINOv2 GRU | -0.3703 | 6/7 | [-0.6004, -0.0666] |
|  | DINOv2 GMM K=3 | +0.1288 | 2/7 | [-0.0546, 0.3633] |
|  | Adapted DINOv2 GRU | +0.0375 | 4/7 | [-0.2437, 0.3532] |
|  | DINOv3 GRU | -0.2994 | 6/7 | [-0.5478, -0.0087] |
| `h30_w09` | Time-only | -0.5346 | 7/7 | [-0.7838, -0.3218] |
|  | DINOv2 Static | -0.2900 | 6/7 | [-0.5377, 0.0374] |
|  | DINOv2 GRU | -0.3951 | 6/7 | [-0.7129, -0.0131] |
|  | DINOv2 GMM K=3 | +0.2166 | 2/7 | [-0.0408, 0.5139] |
|  | Adapted DINOv2 GRU | -0.2093 | 6/7 | [-0.4277, 0.0506] |
|  | DINOv3 GRU | -0.3063 | 6/7 | [-0.5659, 0.0791] |
| `h09_w01` | Time-only | -1.0866 | 7/7 | [-1.2117, -0.9613] |
|  | DINOv2 Static | -0.5076 | 6/7 | [-0.7424, -0.2282] |
|  | DINOv2 GRU | -0.4754 | 6/7 | [-0.6915, -0.2187] |
|  | DINOv2 GMM K=3 | -0.1284 | 6/7 | [-0.2889, 0.0937] |
|  | Adapted DINOv2 GRU | -0.0837 | 3/7 | [-0.4276, 0.2838] |
|  | DINOv3 GRU | -0.5264 | 6/7 | [-0.7768, -0.2426] |
| `h09_w03` | Time-only | -1.2175 | 7/7 | [-1.3258, -1.0839] |
|  | DINOv2 Static | -0.6075 | 6/7 | [-0.8767, -0.2888] |
|  | DINOv2 GRU | -0.6196 | 6/7 | [-0.9587, -0.3015] |
|  | DINOv2 GMM K=3 | -0.2493 | 6/7 | [-0.5184, 0.0317] |
|  | Adapted DINOv2 GRU | -0.0967 | 3/7 | [-0.4090, 0.1750] |
|  | DINOv3 GRU | -0.6111 | 6/7 | [-0.9198, -0.2906] |

V-JEPA 相对 Time-only 的 participant-level mean Skill Score 在五项任务依次为 `31.63%`、`15.87%`、`11.86%`、`23.19%` 和 `25.60%`。随预测时距增加，视觉收益下降但仍保持 7/7 参与者同方向。

## 载荷区域诊断

最关键的变化出现在 `>1 N` 区域。四项新任务中，V-JEPA 相对 Time-only 的 CRPS 差为：

| Task | vs Time-only | vs DINOv3 | vs DINOv2 GMM | vs Adapted DINOv2 |
|---|---:|---:|---:|---:|
| `h18_w09` | -0.0394 | -0.5742 | -0.4143 | -0.1381 |
| `h30_w09` | +0.0256 | -0.5254 | -0.4185 | -0.7277 |
| `h09_w01` | -0.3970 | -0.6935 | -0.9382 | -0.2629 |
| `h09_w03` | -0.6050 | -0.9629 | -1.1831 | -0.4201 |

V-JEPA 在 `>1 N` 区域对 DINOv3、GMM 和 Adapted DINOv2 的四项差值全部为负，参与者胜出通常为 5–7/7。相对 Time-only，两个短窗口任务清楚改善；`h18_w09` 差异很小，`h30_w09` 略差且区间跨零。因此可以说视频表征显著缓解了高载荷退化，但不能说所有预测时距都已稳定超过非视觉基线。

零和低载荷行为并非全面占优。相对 GMM，V-JEPA 在 `(0,1] N` 的四项新任务均较差 `0.64–0.75 N`，精确零区域也有三项较差。V-JEPA 的总体改善来自更均衡的载荷区表现，尤其是高载荷，而 GMM 仍更擅长零与低载荷分布。

## NLL 与不确定性诊断

Pooled prediction-row NLL 中位数为 `2.50–2.95`；P99 为 `20.69–24.06`。最高 1% 样本占总 NLL 的 `12.8%–20.0%`，明显低于此前冻结 GRU 中最高约 61% 的极端集中。各任务 σ 中位数为 `3.16–5.31 N`，`|error|/σ` P99 为 `6.16–6.64`。仍存在过度自信尾部，但没有出现冻结 GRU 那种由极小 σ 样本主导平均 NLL 的同等程度失稳。

最极端单样本 NLL 仍可达到约 `598–2,045`，所以不能只依据参与者宏平均 NLL 宣称完全校准。逐样本极端记录保存在 `extreme_confident_failures.parquet`。

## 训练、完整性与 provenance

- 正式矩阵：5 tasks × 7 folds × 3 seeds = **105/105 Run**；失败和 partial Run 均为 0。
- Validation 与 Calibration 各 105 个预测文件、各 2,467,785 行；Calibration 未进入主要指标。
- 共 283,384 次训练 step 尝试、282,829 次 optimizer 更新、555 次非有限梯度 skip；skip 比例约 `0.196%`。没有非有限预测进入发布。
- 所有 105 个 Run 因 patience 早停；最佳 epoch 范围 1–20，中位数 6。
- Run 记录累计 elapsed time 为 24,284 秒（约 6.75 GPU-hours）；五个 task 并行运行，因此不等于 wall time。最大 CUDA allocated/reserved 约 28.5/32 MiB，因为训练只读取冻结的 768 维特征。
- 105/105 个 Validation 预测与匹配 DINOv2 预测的 physical cutoff、目标和 fold/seed 身份一致。
- 105 个 Run 使用同一 source snapshot：`e8df26c69dde8d1dd792c4b704a5901ce42b4f36ffcffe8c5ee8aee3f769091e`。
- 全仓自动测试 227 项通过；22 条 warning 是既有 xFormers 缺失和官方 V-JEPA/PyTorch 弃用提示。
- 16/16 acceptance gates 和 25 个发布文件 SHA-256 复验通过。

当前工作区没有主仓库 Git metadata；Run 通过逐文件 source snapshot、配置 hash、依赖环境、checkpoint 和预测 hash 记录代码身份。

## 协议打包时间边界

五份 `t1_2_4b_vjepa21_protocol_v1_frozen` 配置在正式训练启动前完成并通过 gate。独立的 `t1-2-4b-protocol-v1` 发布目录是在训练结束后的统一评估阶段打包，而不是训练前生成。105 个不可变 `run.json` 中记录的配置 SHA-256 和 canonical hash 均与当前五份冻结配置完全一致，因此可以证明训练使用的协议内容；不能把后打包的目录时间戳描述为训练前 protocol release。

本阶段没有独立 pilot 选模。发布使用一个预先完成的正式 Run 做工程执行审计，验证 checkpoint 恢复、重复推理、split identity、Train-only 标准化与逐样本评分；该审计没有改变模型、超参数或结果选择。

## 发布产物与复验

机器可读发布：

```text
artifacts/T1/t1-2-4b-vjepa21-forecast-v1/
```

包含 run/prediction index、Natural/Common episode 与 participant 汇总、Time-only Skill Score、总体与载荷分层配对比较、NLL 尾部、极端过度自信样本、训练遥测、匹配身份、执行审计、前序发布验证和 SHA-256 清单。

```bash
PYTHONPATH=src python -m physbelief.evaluation.t1_vjepa21 build \
  --test-result /tmp/t1_2_4b_tests.json
PYTHONPATH=src python -m physbelief.evaluation.t1_vjepa21 verify
```

本结果仍是七名开发参与者的交叉验证，不得称为独立最终测试表现。后续若研究 V-JEPA head 的分布形式、时空 pooling 或 backbone 适配，应分别冻结新协议，不能根据当前 Validation 结果事后选择设计。
