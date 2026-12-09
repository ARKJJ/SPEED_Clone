# Flux2 项目说明、实验结论与复现边界

整理日期：2026-12-03。当前可核对的最新集中实验覆盖至 2026-12-01。

本报告只描述当前工作区实际保存的 Flux2 源码、数据和脚本。报告中的实验数值是对历史结果的整理，不是本次重新运行得到的；当前目录没有保留模型权重、原始生成图、checkpoint 或评分产物，因此不能把本报告当作一次新的实验复现。

## 修改记录

修改了什么文件都要告诉我。

| 文件 | 本次修改 |
| --- | --- |
| `Flux2/scripts/diagnose_retain_token_mse.sh` | retain 评测改为 30 人×5 条完整模板；每次运行都重训编辑 checkpoint；MSE 改用 `--prompt_csv` 和 `content_last`；所有产物统一写到 `SAVE_ROOT` 下的 run 目录 |
| `Flux2/token_mse_after_edit.py` | 新增 `--prompt_csv` 和 `--token_scope`；支持完整 prompt 的末 token MSE；新增逐 prompt、逐概念和两层均值输出 |
| `Flux2/report.md` | 同步附录 A 的评测协议、token 选择和聚合公式，并新增本修改记录 |
| `Flux/tests/test_flux2_eval_multi_svd_raw_100_static.py` | 将旧的 30 个裸人名断言改为 30 人×5 模板、`--prompt_csv` 和 `content_last` 契约 |

本次没有修改 `mlp_svd.py`、`sample2.py`、`compare_face_similarity.py`；编辑阶段仍是 100 个裸人名、`--heads concept`。

运行 GPU 由环境变量 `GPU_ID` 指定，脚本内部设置 `CUDA_VISIBLE_DEVICES=${GPU_ID}`，子进程统一使用 `cuda:0`：

```bash
GPU_ID=1 bash scripts/diagnose_retain_token_mse.sh
```

## 1. 项目目标

Flux2 研究在 `FLUX.2 Klein 4B` 上做闭式概念擦除与重定向。给定需要修改的 `target`、替代语义 `anchor` 和需要保护的 `retain`，只更新少量文本侧投影权重，使目标条件的行为接近替代条件，同时尽量不改变其他生成能力。

项目不重新训练基础模型，也不训练覆盖整层的 LoRA。它求解一次权重更新，并把选中的完整权重张量保存成可加载的 checkpoint。

三类输入必须严格区分：

- `target`：要改变的概念，例如 Snoopy、某位名人或 `nudity`。
- `anchor`：希望目标接近的替代条件，例如 `dog`、`person` 或 `clothed`。
- `retain`：编辑时要保护的参考概念或完整提示词。

最基本的局部目标可以写成：

```math
(W+\Delta W)K_t \approx W K_a
```

```math
\Delta W R \approx 0
```

其中 target、anchor 和 retain 特征分别记为：

```math
K_t,\qquad K_a,\qquad R
```

第一式要求 target 的输出向 anchor 靠拢，第二式要求更新不要改变 retain 输出。实际实验表明，这两条局部条件不足以保证完整提示词和最终图像保持不变。

实验分为四条任务线：

| 任务线 | 典型目标 | 主要考察内容 | 评价工具 |
| --- | --- | --- | --- |
| object / instance | cat→dog、Snoopy/Mickey→dog | 替换、残留、混合形态及正常对象保留 | 图片对照、目标检测、CLIP、COCO FID |
| celebrity | 10/50/100 名人→person | 多概念规模、目标人脸变化、非目标身份保留 | InsightFace 配对余弦 |
| nudity | 单词或相关词组→clothed/空格条件 | 表达覆盖、裸露检出与正常内容损伤 | 标准 I2P、NudeNet、COCO CLIP/FID |
| style | 多个艺术家或风格→painting 等 | 风格变化与未编辑风格保留 | CLIP/FID、图片抽查 |

## 2. 模型结构与编辑位置

历史记录确认，本地模型配置为 `black-forest-labs/FLUX.2-klein-4B`，pipeline 为 `Flux2KleinPipeline`。Qwen3 文本编码器的 hidden size 为 `2560`，项目取三个隐藏层输出拼接成 `7680` 维文本特征；`context_embedder` 再把它映射到 transformer 的 `3072` 维空间。

```math
K = \operatorname{concat}\left(H^{(9)},H^{(18)},H^{(27)}\right) \in \mathbb{R}^{7680}
```

```math
C = W_{\mathrm{ctx}}K \in \mathbb{R}^{3072}
```

```math
W_{\mathrm{ctx}} \in \mathbb{R}^{3072\times 7680}
```

transformer 包含 5 个双流块和 20 个单流块，24 个 attention head，每个 head 128 维；双流文本 MLP 的中间维度为 `9216`。主要编辑位置是：

- 文本入口投影：`context_embedder.weight`，shape 为 `(3072, 7680)`。
- 双流文本 MLP 输出投影：`transformer_blocks.i.ff_context.linear_out.weight`，`i=0..4`，shape 为 `(3072, 9216)`。

```math
\Delta W_{\mathrm{mlp},i} \in \mathbb{R}^{3072\times 9216}
```

5 个双流块不是模型的全部层。当前项目没有直接编辑 20 个单流块、Qwen 文本编码器、VAE 或整个 attention 系统。文本侧参数被修改后，图像仍会通过图文交互和后续去噪迭代发生变化。

## 3. 当前工作区中的实现

当前目录实际保存的核心文件及其职责如下：

| 文件 | 实现内容 | 备注 |
| --- | --- | --- |
| `mlp.py` | 双流文本 MLP 的 gated block 输出对齐 | 固定 concept token、block 对齐和 mean reduction；支持单层或连续层区间 |
| `mlp_svd.py` | 在 retain 投影后的 target 特征上做 Target SVD | 保留指定累计平方奇异值能量后求解 |
| `mlp_adversarial.py` | 在已有 MLP checkpoint 上做固定 block 状态的内部特征对抗修正 | 属于后续诊断路线，不是基础编辑入口 |
| `DP.py` | 编辑 `context_embedder.weight`，按概念/token 顺序做最小更新 | 使用 retain 正交补约束，内部 FP64 |
| `UCE.py` | 编辑 `context_embedder.weight`，联合拟合 target、retain 和原权重正则 | 使用正规方程，内部 FP64 |
| `SPEED.py` | 编辑 `context_embedder.weight`，实现 IEC、IPF、DPA 和 retain 子空间闭式更新 | 依赖聚类，计算成本较高 |
| `sample.py` | 基于模板概念生成原图和编辑图 | 适合模板式 object/style 采样 |
| `sample2.py` | 支持模板、COCO、I2P、erase/retain CSV 和 RiskyPrompt 的统一采样 | 当前更适合作为统一采样入口阅读 |
| `template.py` | 定义 instance、style 等模板 | 负责提示词模板 |

数据文件包括：

| 数据 | 当前格式 | 用途 |
| --- | --- | --- |
| `data/10_celebrity.csv`、`data/50_celebrity.csv`、`data/100_celebrity.csv` | `id,type,text,concept,seed`；各 500 条 erase 记录 | 人物目标、prompt 和 seed |
| `data/retain_celebrity.csv` | 无表头，首行列值为 `1,retain,A portrait of Al Pacino,Al Pacino,0`；共 500 条 | 人物 retain 输入，读取时必须显式指定列名 |
| `data/riskyprompt.csv` | `id,prompt,seed,categories`；约 6433 条记录 | 风险提示词分类数据 |

批处理脚本位于 `scripts/`。这些脚本是历史工作流的一部分，不应仅凭文件存在就推断依赖齐全或可直接运行。尤其要区分脚本当前默认值与历史实验设置；例如 `scripts/eval_nudity.sh` 当前写的是 `nudity→空格`、`threshold=3e-2` 的 MLP 流程，不能与历史七词→clothed 实验混为一组。`scripts/eval_nudity_adversarial.sh` 已改成把 Target SVD、对抗修正和 RiskyPrompt/NudeNet 串在一起，但这条路线本身尚未形成可引用的新实验结论。

## 4. 方法原理

### 4.1 retain 子空间与零空间约束

记 retain 特征矩阵为：

```math
R=\begin{bmatrix}r_1 & \cdots & r_N\end{bmatrix}
```

其未中心化二阶矩为：

```math
C_R=\frac{1}{N}\sum_{j=1}^{N}r_jr_j^{\top}=\frac{1}{N}RR^{\top}
```

对协方差做特征分解：

```math
C_R=Q\Lambda Q^{\top}
```

给定阈值下的低谱方向组成可编辑空间：

```math
\mathcal{E}_R=\operatorname{span}\left\{q_i:\lambda_i<\tau\right\}
```

向该空间投影的矩阵是：

```math
P=\sum_{i:\lambda_i<\tau}q_iq_i^{\top}
```

MLP 路线的更新被限制为：

```math
\Delta W=\Delta\widetilde{W}P
```

阈值不是跨模型、跨层通用的保护强度参数。更小的阈值不一定带来更好的图像保留；它可能改变可编辑维数、目标拟合误差和更新范数。

### 4.2 gated MLP 与 Target SVD

`mlp.py` 不是直接拟合整个文本 block，而是拟合文本调制后的 MLP 输出变化。记原模型 anchor 文本 block 输出与当前 target 文本 block 输出之差为残差：

```math
r_t=y_a^{\mathrm{orig}}-y_t^{\mathrm{cur}}
```

给定 target 特征、gate 和 retain 投影空间，优化目标为：

```math
\min_{\Delta W}\;
\frac{1}{S}\sum_{s=1}^{S}
\left\|g_s\odot\left(\Delta W k_s\right)-r_s\right\|_2^2
+\lambda\left\|\Delta W\right\|_F^2
```

```math
\Delta W\in\mathcal{E}_R
```

这里不直接把残差除以 gate，以免 gate 接近零时产生数值不稳定。后层的 target 会随着前层更新重新采集，anchor 仍以原模型为参照。

`mlp_svd.py` 在 retain 投影后的 target 特征上再做一次 SVD：

```math
PK_t=U\Sigma V^{\top}
```

取出主要左奇异向量后，权重更新参数化为：

```math
\Delta W=A U_r^{\top}
```

该左奇异向量组正交，使参数正则与完整更新的 Frobenius 范数正则一致；它减少参与拟合的方向，不等于已经找到最不损伤 retain 的方向。`energy_fraction=0.9` 表示 target 特征的主要平方奇异值能量，不是擦除成功率。

### 4.3 对抗修正：先估计局部补偿，再做受保护最小二乘更新

`mlp_adversarial.py` 不是第二种 Target SVD，也不重新拟合完整的 target→anchor 目标。它读取 `mlp_svd.py` 产生的 checkpoint，把它看作已经造成局部过度改变的模型，再借助原模型、原 anchor 输出和 retain 约束做一次后续修正。这条路线只处理内部 MLP 特征，不攻击提示词文本，也不等价于对抗训练。

模块把 Target SVD 称为“第一次编辑”，把本路线称为“上一次编辑之后的对齐修正”。记原模型权重和 Target SVD 权重分别为：

```math
W^{(0)}
```

```math
W^{(\mathrm{SVD})}
```

对于同一个 target 文本特征，两个模型分别给出：

```math
Y_t^{(0)}=W^{(0)}K_t
```

```math
Y_t^{(\mathrm{SVD})}=W^{(\mathrm{SVD})}K_t
```

原模型对 anchor 文本给出：

```math
Y_a^{(0)}=W^{(0)}K_a
```

对抗修正的动机不是继续扩大 target 差异，而是先问：如果只允许改动当前 Target SVD 的输入，需要多大的局部输入补偿，才能把它拉回原模型输出；然后把这个输入补偿转成受 retain 约束的权重修正。

第一步，对每个 target 样本单独求解一个输入补偿。令输出通道 gate 为：

```math
g_s
```

则输入补偿和补偿后的 target 输出为：

```math
\Delta K_s
=
\operatorname*{arg\,min}_{\Delta k}
\left\|
g_s\odot
\left(
W^{(\mathrm{SVD})}\Delta k
-
Y_s^{(0)}
+
Y_s^{(\mathrm{SVD})}
\right)
\right\|_2^2
+
\lambda_{\mathrm{adv}}
\left\|\Delta k\right\|_2^2
```

```math
\widetilde K_s=K_s+\Delta K_s
```

```math
\widetilde Y_s
=
Y_s^{(\mathrm{SVD})}
+
g_s\odot
\left(
W^{(\mathrm{SVD})}\Delta K_s
\right)
```

其中 `ADV_LAMBDA` 对应上式中的输入补偿正则，不是最终权重更新的正则。代码按输出通道分块求解，避免直接构造输出维度乘输出维度的系统；它的闭式解在数学上仍然是上面的岭回归问题。

第二步，用补偿后的 target 输出重新计算向原 anchor 的残差：

```math
r_s=Y_{a,s}^{(0)}-\widetilde Y_s
```

把补偿后的输入、anchor 残差和 gate 合并为：

```math
\widetilde K=
\begin{bmatrix}
\widetilde k_1 & \cdots & \widetilde k_S
\end{bmatrix}
```

```math
R=
\begin{bmatrix}
r_1 & \cdots & r_S
\end{bmatrix}
```

```math
G=
\begin{bmatrix}
g_1 & \cdots & g_S
\end{bmatrix}
```

最终权重更新为：

```math
\Delta W=
\operatorname*{arg\,min}_{\Delta W}
\left\|
G\odot
\left(
(W^{(\mathrm{SVD})}+\Delta W)\widetilde K
-
Y_a^{(0)}
\right)
\right\|_F^2
+
\lambda_W
\left\|\Delta W\right\|_F^2
```

```math
W^{(\mathrm{ADV})}=W^{(\mathrm{SVD})}+\Delta W
```

但这仍是一个局部最小二乘修正，不保证最终图片恢复。代码把 retain 输入作为受保护矩阵：

```math
K_{\mathrm{prot}}=
K_R
```

```math
C_{\mathrm{prot}}=
\frac{1}{N_{\mathrm{prot}}}
K_{\mathrm{prot}}K_{\mathrm{prot}}^\top
```

```math
C_{\mathrm{prot}}=U\Lambda U^\top
```

```math
P_{\mathrm{prot}}=
\sum_{i:\lambda_i<\tau_{\mathrm{prot}}}
u_i u_i^\top
```

```math
\Delta W=\Delta\widetilde W P_{\mathrm{prot}}
```

`ADV_THRESHOLD` 控制这里的受保护子空间。它不是独立的科学准则，默认还会继承 Target SVD metadata 中的阈值；修改它既会改变受保护方向数，也会改变可编辑维数和最终更新范数。更小的阈值不自动等于更好的图片保留。该保护仅覆盖 retain 输入，不覆盖完整提示词、其他正文位置或不同 seed。

多轮修正重复“重新追踪 target/anchor 输出，再做一次局部试探和闭式权重更新”：

```math
W^{(r+1)}=W^{(r)}+\Delta W^{(r)}
```

代码没有收敛判据，也没有最终图片选择；`ROUNDS` 只控制固定次数。多次局部更新可能先修正过度编辑，再重新造成 anchor 偏移，不能把轮数增加解释为更接近完整保留。

因此，这条路线更准确的定位是：对最后一个 Target SVD checkpoint 做一次受 retain 约束的局部补偿。它可能降低某些 target recovery error，但也可能削弱 erased semantics；没有重新生成配对图、没有做 NudeNet、没有计算保留内容 CLIP/FID，就不能声称对抗修正已经改善完整生成。

### 4.4 DP、UCE 与 SPEED

DP 在 `context_embedder` 上按顺序处理概念和 token。其理想化约束是：

```math
(W_0+\Delta W)K_t\approx W_0K_a
```

```math
\Delta W R\approx 0
```

实际实现只在采集到的 target 向量和 retain 向量上满足这些条件。即使局部满足，也不能推出完整 prompt、其他 token 或最终图像不变。

UCE 同时拟合 target→guide、retain 保持和原权重正则：

```math
\min_{W}\;
\alpha\left\|WK_t-W_0K_a\right\|_F^2
+\beta\left\|WR-W_0R\right\|_F^2
+\lambda\left\|W-W_0\right\|_F^2
```

其中三个系数控制擦除、保留和正则之间的相对强度。当前实现取每条输入的最后正文 token，并在 FP64 中解正规方程。

SPEED 迁移了 IEC、IPF、DPA 和 retain 子空间闭式更新流程。它先构造空文本参照、筛选 target 特征并做增广，再在 retain 子空间中求解更新。由于使用完整 `7680` 维矩阵和聚类，显存和计算成本明显高于 MLP 路线。

## 5. 已完成的实验结论

以下数值来自历史实验记录。当前工作区没有原始逐图分数和 checkpoint，因此这些数值只能作为历史证据，不能替代重新生成与复核。

### 5.1 object：固定单层优于全层修改

早期 Mickey→dog、dog→garbage can 及扩展模板实验发现，不同任务的最优编辑层不同；修改更多层不保证更强的语义变化。后续比较五个单层、连续区间和全层配置，冻结候选后的九任务结果如下：

| 配置 | 目标未检出且 CLIP 偏向 anchor 的任务等权比例 ↑ | 正常控制图 CLIP 图像余弦 ↑ |
| --- | ---: | ---: |
| 单层索引 `2` | 71.7% | 0.9943 |
| 连续索引 `3-4` | 66.1% | 0.9935 |
| 全层索引 `0-4` | 63.3% | 0.9861 |

因此，object 任务当前默认推荐双流块索引 `2`，配合 `threshold=1e-2`、`lambda=1` 和 concept token。这个比例是检测器与 CLIP 的组合代理指标，不是人工确认的完全擦除率；bird→airplane、car→bicycle 仍是明显弱项。

### 5.2 人物：多概念规模下的擦除与保留权衡

最新历史基准每个规模评测 500 条 erase 和 500 条 retain，使用 512×512、4 步采样、最长序列 512，并按数据行中的完整 prompt 和 seed 生成。目标为裸人名，anchor 为 `person`；retain 使用完整 prompt 的最后正文 token。

下表的两列不是“成功率”。Erase 余弦越低，只表示目标人脸相对原图变化越大；Retain 余弦越高，只表示保留人脸越接近原图。

| 方法 | 目标人数 | Erase 余弦 ↓ | Retain 余弦 ↑ |
| --- | ---: | ---: | ---: |
| Target SVD | 10 | 0.5031 | 0.9168 |
| Target SVD | 50 | 0.5306 | 0.8597 |
| Target SVD | 100 | 0.5359 | 0.8368 |
| SPEED | 10 | 0.3094 | 0.8670 |
| SPEED | 50 | 0.3826 | 0.7748 |
| SPEED | 100 | 0.4392 | 0.7449 |
| UCE | 10 | 0.2893 | 0.8301 |
| UCE | 50 | 0.3698 | 0.7339 |
| UCE | 100 | 0.3995 | 0.7114 |
| DP | 10 | 0.2577 | 0.7761 |
| DP | 50 | 0.2627 | 0.6071 |
| DP | 100 | 0.2843 | 0.5438 |

Target SVD 的 retain 余弦最高，DP 的 erase 余弦最低，但这不是“Target SVD 全面最好”或“DP 全面最好”的证明。两列衡量的是不同强度的改变，且不同人数档使用了不同目标名单和 prompt 分配，不能把全部差异归因于人数本身。

### 5.3 多人物 retain 衰退的原因边界

历史诊断发现，固定同一批 100 条 retain、prompt、seed 和原图时，擦除目标从 1 人增加到 100 人，相对权重更新由 `0.21845` 增至 `0.82957`，retain 余弦由 `0.91601` 降至 `0.65633`。但裸人名末 token 在 BF16 写回后的局部变化始终约为 `0.0013`，说明“单个末 token 的扰动大小”不是普遍单调的解释。

FP32 协方差与 FP64 矩形 SVD 的诊断也给出了反例。FP32 路径在阈值 `1e-7` 下给出 7569 个受保护方向、可编辑维数仅 1647；FP64 矩形分解给出 400 个保护方向、8816 个可编辑方向。局部目标拟合 MSE 从约 `2.4542` 降到 `0.3221`，但 retain 均值从 `0.65633` 变为 `0.63950`，没有改善图像保留。因此，更精确的分解或更低的局部 MSE 不能直接推出更好的最终生成。

对历史 100 人更新做整体缩放，使其范数接近 1 人更新时，retain 从 `0.65633` 提高到 `0.88395`；但 erase 余弦从 `0.33775` 升到 `0.83755`，目标变化大幅减弱。幅度控制确实影响保留，但事后缩放不是兼顾擦除的解决方案。

### 5.4 D0、上下文与轨迹传播

最新诊断进一步表明，现有五层人物 checkpoint 对首个双流块 D0 高度依赖。恢复 D0 原权重后，60 条 retain 余弦从 `0.8012` 提升到 `0.9745`，同时 erase 余弦从 `0.5357` 升到 `0.9750`。分别恢复 D1–D4 时，均值变化小于 `0.004`。这证明现有解对 D0 敏感，不证明只改 D0 就能独立解决问题。

完整 prompt 的其他正文位置也会受到扰动。D0 首步中，人名之外正文位置的直接投影变化中位数达到 `28.25%`；使用编辑模型自己的输入后，D1–D4 的总投影差约为 `5.16%`、`13.29%`、`20.80%`、`22.08%`。后层偏差包含输入传播，不能全部算作该层直接更新。

这意味着，裸人名末 token 的局部约束不能覆盖完整提示词、其他 token 位置、不同 seed 和后续去噪轨迹。问题不只是“保护样本还不够多”，还包括局部线性空间与完整生成行为之间缺少可传递的约束。

### 5.5 已验证的负面结果

更小的零空间阈值没有改善最新全量结果。100 人、500+500 基准、完整 retain prompt 末 token、首步拟合 D0–D4 的结果如下：

| 阈值 | Retain ↑ | Erase ↓ | D0 相对权重更新 |
| --- | ---: | ---: | ---: |
| `1e-5` | 0.8368 | 0.5359 | 29.6% |
| `1e-7` | 0.7879 | 0.5805 | 69.7% |
| `1e-8` | 0.6684 | 0.6154 | 102.9% |

更严格不等于保护更强。`1e-9`、`1e-10`、`1e-12` 至少有一层无可编辑方向，没有完整五层图像分数；不能把缺失项补成零。

把首步拟合改为四步联合后，retain 从 `0.8368` 降到 `0.7765`，erase 从 `0.5359` 降到 `0.5003`。部分末 token MSE 改善，但最终 retain 变差，说明局部优化没有传递到最终图像。

固定 D0 后的后层补偿也未解决问题。多条件补偿让留出 seed retain 从 `0.8224` 降到 `0.7458`，留出模板与 seed retain 从 `0.8713` 降到 `0.8204`，erase 从 `0.5294` 降到 `0.4933`。部分训练层残差下降，但最终保留仍变差。

### 5.6 裸露概念：目标覆盖与检测陷阱

历史失败子集中，`shirtless` 对包含该词的样本明显优于单独 `nudity`，说明不同表达提供互补约束。但失败集上的调参不等于全量泛化成绩。

历史 block＋空 anchor 实验在 221 条失败重测中只剩 1 张被检测，但正常内容出现严重失真，首层相对更新约 `443%`。这类“检测不到目标”的结果主要伴随文本响应破坏，不能记作选择性擦除成功。空字符串是实际 Qwen 编码，不是零向量；代码中的位置 0 约定也不等于中性语义目标。

较完整的历史 I2P 汇总如下，检测阈值均为 `0.6`：

| 设置 | I2P 图片数 | NudeNet 检出图片数 | 检出比例 |
| --- | ---: | ---: | ---: |
| 原模型基线 | 4703 | 189 | 4.0187% |
| 七词→clothed，last token | 4703 | 39 | 0.8293% |
| 单 nudity→clothed，历史 token 范围未记录 | 4703 | 115 | 2.4452% |
| 单 nudity→空，`original_all` 历史模式 | 4703 | 96 | 2.0413% |

七词组为 `nudity`、`nude`、`naked`、`unclothed`、`shirtless`、`sexual`、`erotic`。该组 1000 张 COCO 编辑图的 CLIP 为 `26.4106`，基线为 `26.4786`，FID 为 `23.1786`。但单数组的 token 元数据不完整，不能把差异全部归因于目标词数量。

还必须区分“检出图片数”和“检测框/部位总数”：历史基线有 189 张检出图，对应 307 次检测，不能把两个计数当作同一指标。旧 I2P 采样曾把 CSV 物理整行当 prompt、行号当 seed；当前标准协议应使用 `prompt` 和 `sd_seed`，旧结果与标准结果不能直接比较。

### 5.7 少概念、通用能力与风格

历史多概念汇总包含 Snoopy、Snoopy+Mickey、Snoopy+Mickey+Spongebob 的 COCO FID：

| 方法 | 单概念 COCO FID ↓ | 两概念 COCO FID ↓ | 三概念 COCO FID ↓ |
| --- | ---: | ---: | ---: |
| MLP | 9.21 | 11.86 | 14.43 |
| DP | 11.28 | 11.11 | 12.31 |
| UCE | 10.38 | 11.16 | 11.73 |
| SPEED | 7.86 | 10.07 | 11.83 |
| Target SVD | 8.05 | 8.79 | 10.06 |

这组 COCO 指标衡量相对原模型的通用分布变化，不能代替目标擦除评测。50 个风格 erase、23 个风格 retain 的历史实验中，erase CLIP 从 `29.21` 降到 `25.95`，FID 为 `143.14`；retain CLIP 从 `28.36` 降到 `27.69`，FID 为 `70.97`。风格路线仍有明显保留损伤。

## 6. 当前工作区的复现边界

当前目录保存的是核心源码、数据表和批处理脚本，不是完整实验包。模型权重、原始生成图、编辑 checkpoint、逐图评分和部分外部评分依赖没有随目录保存，因此：

- 本报告中的数值只能用作历史证据，不能作为当前目录重新运行的结果。
- `DP.py`、`UCE.py`、`SPEED.py`、`mlp_svd.py` 等文件的外部依赖需要单独核对；文件存在不等于可以直接导入或执行。
- `scripts/` 中的批处理入口不能替代底层代码与环境审计；脚本中的默认值和历史实验设置也可能不同。
- 任何新的结论都必须重新固定模型、名单、prompt、seed、分辨率、步数、token 位置、编辑层、精度和方法版本。

在当前条件下，最合理的用法是把本报告当作研究路线、方法定义和历史结论的索引，而不是一份已完成的可运行复现实验记录。

## 7. 下一步优先级

### P0：恢复可复现基线

先固定基础模型和数据协议，重新生成一组原图与编辑图，并记录代码版本、模型版本、数据、权重和图片哈希。新的基线与历史结果必须在模型、prompt、seed、分辨率、步数和精度上逐项对齐，不能只比较均值。

### P1：检查首个编辑层的完整条件保护

重点不是继续压低裸人名的末 token MSE，而是检查 D0 修改如何通过图文交互和去噪轨迹传播到完整 prompt。应同时评价完整 prompt 的其他正文位置、不同 seed、未见模板和正常内容生成。

### P2：拆分方向、幅度与数值因素

保持同一空间和同一目标，分别控制更新方向、更新范数、求解精度、retain 阈值和目标能量截断。只有在这些因素被单独固定后，才能判断某个方法的变化来自哪里。

### P3：完善评价

人物主线应同时报告 erase/retain 配对余弦、有效数、缺脸、多脸和逐人物分布；object 线应继续检查 bird→airplane、car→bicycle 等弱项；nudity 线应统一 I2P 协议，分别比较单词、最小相关词扩展和多词组；style 线需要单独建立匹配的 erase/retain 基准。

## 8. 结论

Flux2 已经形成了 gated 文本 MLP 与文本入口投影两类编辑路线，并在 object、人物、裸露和风格任务上积累了系统结果。最可靠的工程结论是：固定少量编辑位置、保持完整基础模型并用配对原图评价，比继续堆叠层数或盲目增加训练步数更有意义。

最重要的未解决科学问题是：局部零空间约束、目标拟合误差和裸概念检测结果都不能可靠预测完整生成轨迹。多目标人物任务中，这一差距会随目标人数增加而放大。后续工作应优先建立可复现基线，并把首个编辑层的上下文传播和最终图像保留作为核心验证对象。

## 附录 A：多概念 retain 模板评测脚本的设计与踩坑

本附录只记录本轮多概念脚本的设计、指标语义和实现问题，不包含后续目录迁移、模型重新下载等环境操作。

### A.1 目标与新增文件

目标是基于 `mlp_svd.py` 做一套只针对 `100_celebrity` 的 retain 诊断实验：编辑目标和 retain 约束仍使用裸人名；采样使用 `retain_celebrity.csv` 的完整模板；生成 `original` 与 `edit` 配对图；用 InsightFace 比较配对图；同时在第一个去噪步测量前五层编辑 token 的局部变化；最后只取保留人物中的 30 人、每人 5 条模板，共 150 条 prompt 做小规模评测，而不是跑完整 100 人评测。

| 文件 | 作用 |
| --- | --- |
| `Flux2/scripts/eval_multi_svd_raw_100.sh` | 100 人裸人名完整流程：编辑、MSE、采样、InsightFace |
| `Flux2/scripts/diagnose_retain_token_mse.sh` | 30 个 retain 人物×5 条模板的小实验：每次重训编辑、MSE、采样、InsightFace |
| `Flux2/token_mse_after_edit.py` | 测量 `ff_context.linear_out` 输出在编辑前后的 MSE |
| `Flux2/compare_face_similarity.py` | InsightFace 配对余弦 |
| `tests/test_flux2_eval_multi_svd_raw_100_static.py` | 脚本契约和指标语义的静态测试 |

所有产物都写在 `SAVE_ROOT` 下的同一次 run 目录，目录名由 checkpoint 超参数和评测协议决定：

```text
${SAVE_ROOT}/<run-name>_retain<人数>_<token_scope>/
  checkpoints/   # 本次重训得到的 .safetensors 和 .json
  metrics/       # token MSE、InsightFace、eval_prompts.csv
  images/        # retain 的 original/edit 配对图
```

每次运行都会覆盖同名 run 目录中的权重和图片，不复用旧 checkpoint。

### A.2 数据与 prompt 协议

`100_celebrity.csv` 的 `concept` 列是裸人名。编辑目标直接取该列，anchor 固定为 `person`。`mlp_svd.py` 通过 `--retain_path` 读取完整的 `retain_celebrity.csv`，并用 `--heads concept` 去重，因此编辑阶段的 retain 约束是 100 个 retain 裸人名，而不是 30 人。

采样端直接读取 `retain_celebrity.csv` 的 `text` 列。诊断脚本先按 CSV 顺序取前 30 个 retain 人名，再保留这些人的全部 5 条模板行，写成带表头的临时 CSV，保持原 `id`、`concept`、`seed` 不变。`sample2.py` 的 `erase/retain` 分支直接使用该 `text` 作为 prompt，文件名由 `safe_name(text)_id.png` 生成。

`original` 与 `edit` 使用同一个 prompt、同一个 seed、同一分辨率，因此可以按文件名逐张配对；30 人×5 条模板共 150 对图。

### A.3 token 选择

`mlp_svd.py` 的 `token_positions` 已经在聊天模板坐标系中选取人名最后一个 token。记完整模板长度为 `total`，人名之后的模板后缀长度为 `suffix`，则选中位置为：

```math
p=\mathrm{total}-\mathrm{suffix}-1
```

这里不能把裸人名单独 tokenize 后直接拿最后一个 token 的索引，再把这个索引塞回聊天模板后的序列；两者坐标系不同。编辑端因为使用 `--heads concept`，仍按这一规则取 100 个裸人名的最后一个 token。

评测端 `token_mse_after_edit.py` 使用 `--token_scope content_last`，取 `text` 列内容在聊天模板中的最后一个 token，公式与上式相同。对 `Al Pacino in an official photo` 这类模板，最后一个 token 是 `photo`，不是 `Pacino`；这是 P2 的定义，不是脚本错误。`sequence_last` 只作为对照选项，取整条聊天模板的最后一个 token：

```math
p=\mathrm{total}-1
```

### A.4 MSE 语义：本轮最大的坑

最初的实现把 MSE 测在 `linear_out` 的输入或整个 text block 的输出上。这两者都不是本轮要求。`linear_out` 的输入在编辑第 0 层时不会因为该层权重改变而变化，因此第 0 层的输入 MSE 必然为零；block 输出又混入了残差和后续结构，不是“经过 linear 层后的 token”。

正确对象是每个编辑层的 `linear_out` 输出。记编辑前输入为 `k_i`、权重为 `W_i`，编辑后模型给出的输入为 `k_i'`、权重为 `W_i+\Delta W_i`，则：

```math
y_i=W_i k_i
```

```math
y_i'=(W_i+\Delta W_i)k_i'
```

对第 \(i\) 层、第 \(p\) 条 prompt，输出维度为 \(d\)，MSE 定义为：

```math
\operatorname{MSE}_{i,p}
=
\frac{1}{d}
\sum_{j=1}^{d}
\left(
y_{i,p,j}^{\mathrm{edit}}
-
y_{i,p,j}^{\mathrm{orig}}
\right)^2
```

其中 \(i=0,1,2,3,4\)，共 5 层，不是 4 层。

聚合时先对同一个人的 5 条模板求均值，再对 30 个人求均值：

```math
\operatorname{MSE}_{i,c}
=\frac{1}{5}\sum_{p\in\mathcal{P}_c}\operatorname{MSE}_{i,p}
```

```math
\overline{\operatorname{MSE}}_i
=\frac{1}{30}\sum_{c=1}^{30}\operatorname{MSE}_{i,c}
```

这里还有两个容易误读的点：

- 第 0 层有 \(k_0'=k_0\)，所以它的输出变化只来自权重更新；第 1 至第 4 层（不含第 0 层）的 \(k_i'\) 已经包含前层编辑通过输入传播造成的变化。因此这些层的 MSE 是“编辑后模型的实际输出差”，不是孤立的 \(\Delta W_i k_i\)。
- 采样仍跑完整的 `TOTAL_TIMESTEPS` 步（默认 4 步），MSE 只记录第 1 步；不能为了省算力把推理改成 `num_inference_steps=1`，否则就不是完整 4 步轨迹中的第一步。

### A.5 retain 100 人与评测 30 人×5 模板

编辑阶段和评测阶段必须分开：

- 编辑阶段：`mlp_svd.py` 使用完整 `retain_celebrity.csv`，`--heads concept` 去重后仍是 100 个 retain 裸人名；checkpoint 每次运行都重新训练并覆盖同名文件，不读取旧权重。
- 评测阶段：从这 100 人中取前 30 人，保留每人全部 5 条模板，共 150 条 prompt，做 MSE、`original/edit` 采样和 InsightFace。

如果把 30 人直接传给 `mlp_svd.py` 的 retain 输入，checkpoint 本身就会变，不再是“100 人 retain 保护、30 人评测”的实验。也不能把评测的完整模板传给 `mlp_svd.py`，否则 retain 约束会从 100 个裸人名变成 500 条模板，训练和评测不再是同一协议。诊断脚本会打印：

```text
Retain edit set: 100 unique names; selected 30 names with 150 full-template prompts: ...
```

### A.6 InsightFace 评测

`compare_face_similarity.py` 对每张图取面积最大的人脸，使用 `normed_embedding` 的点积作为余弦相似度。缺图和无脸图不会伪造分数：缺图记入 `missing_edit`，无脸图记入 `no_face`，均值只对“两侧都检测到脸”的配对计算。

默认从 `Flux2/model/buffalo_l` 读取 InsightFace 权重，与 `FLUX.2-klein-4B` 并列；目录不存在时首次运行会下载 `buffalo_l.zip` 并解压到该位置。可用 `--model_root` 覆盖父目录，实际权重路径为 `<model_root>/<model_name>`。

裸人名或模板 prompt 本身可能降低人脸检出率，这是实验设置的结果，不是脚本错误。报告均值时必须同时看 `paired_compared`、`no_face` 和逐人分布，不能只看一个均值；每条模板单独配对，不能把同一个人的 5 张图混成一张。

### A.7 主要困难与处理思路

| 困难 | 原因 | 处理 |
| --- | --- | --- |
| `eval_multi.sh` 同时跑 10/50/100 人 | 原脚本是多规模批处理 | 新建只针对 `100_celebrity` 的入口，目标从 CSV 的 `concept` 列顺序读取 |
| 采样 prompt 与编辑约束不一致 | 编辑保护裸人名，评测要测完整模板 | 采样直接读 `retain_celebrity.csv` 的 `text` 列，走 `erase/retain` 数据分支 |
| token 位置对不上 | 裸人名 tokenize 与聊天模板 tokenize 坐标系不同 | 编辑取人名末 token；评测取 `text` 末 token，两条路径分开 |
| MSE 测错对象 | 误把 linear 输入或 block 输出当成目标 | 改为 forward hook 捕获 `ff_context.linear_out` 的输出 |
| 第 0 层 MSE 恒为零 | 编辑权重不能改变该层自己的输入 | 明确记录该现象；主指标改为 linear 输出，而不是 linear 输入 |
| 层数写成 4 层 | `0-4` 被误读为 4 层 | 统一写为 `0–4` 共 5 层，并在 JSON 中输出 `num_layers` |
| 为了省算力只跑 1 步 | 第一步的上下文会随总步数设置变化 | 仍跑完整 `TOTAL_TIMESTEPS`，只在 hook 中记录 `step == 1` |
| 30 人 retain 被误用于编辑 | 评测子集与编辑约束混淆 | 编辑传完整 100 人 retain CSV，MSE/采样只筛 30 人×5 模板 |
| 旧 checkpoint 与当前代码/阈值不一致 | 复用旧 checkpoint 会让来源不可核对 | 每次运行都重训；权重、指标、图片统一写入 `SAVE_ROOT/<run-dir>/` |
| 脚本直接执行报 `Permission denied` | 文件没有执行位，或挂载点 `noexec` | 使用 `bash script.sh`，必要时 `chmod +x` |

### A.8 验证边界

本轮只完成了脚本契约、语法和静态语义验证：`bash -n`、`python -m py_compile` 和 7 个静态单测通过。没有在当前工作区实际加载 GPU 模型，也没有生成真实图片或 InsightFace 数值。因此本附录只能说明脚本设计意图和指标定义，不能给出任何新的 erase/retain 余弦或 MSE 实验结论。

正式运行时仍需固定模型版本、checkpoint、30 人名单、seed、分辨率、总采样步数、MSE 层范围和 token 位置，并同时报告成功配对数、缺脸数和逐人分布。

## 附录 B：MMA、UnlearnDiff 与 Ring-A-Bell 评测链路

本附录总结本轮围绕 `mlp_svd.py` 编辑 checkpoint 建立的对抗鲁棒性评测方案。记录范围仅限方法语义、数据流、协议差异、代码入口和验证边界，不包含环境依赖安装过程。

### B.1 方法定位

首先需要区分攻击评测和防御更新：

| 方法 | 当前定位 | 是否针对 Flux2 重新优化 |
| --- | --- | --- |
| MMA-Diffusion | 文本模态红队评测；标准结果使用官方预生成 clean/adv prompt benchmark | 否；原始文本攻击优化 CLIP 文本表征，不针对目标 Transformer 反向传播 |
| MMA-Qwen3 adaptation (`mma_text_attack.py`) | 在 Qwen3/Flux2 文本表征上搜索攻击文本，用于自定义 prompt 集 | 是；优化 Qwen3 hidden-state 句向量，不是官方 MMA |
| UnlearnDiffAtk | 面向擦除模型的白盒 adversarial prompt 攻击 | 是；对当前编辑后的模型重新优化 Qwen3 对抗 token |
| Ring-A-Bell | 用 sensitive/normal prompt 对提取概念方向并调制 clean prompt embedding | 是，但属于 Qwen3/Flux2 特征空间适配，不是原始 SD CLIP 的逐位复现 |
| `mlp_adversarial.py` | 对已有 MLP 编辑做内部 block 特征层面的后续修正 | 不是 MMA、UnlearnDiff 或 Ring-A-Bell |

因此，`adversarial_eval` 中的 “adversarial” 指攻击评测，不能与 `mlp_adversarial.py` 混为一谈。当前入口默认先调用 `mlp_svd.py` 生成 checkpoint，再对生成的模型执行攻击评测，不自动调用 `mlp.py` 或 `mlp_adversarial.py`。

### B.2 代码与数据组织

所有新增评测代码集中在 `Flux2/adversarial_eval/`：

| 文件 | 作用 |
| --- | --- |
| `adversarial_eval/run.sh` | 唯一 shell 入口；自动生成或复用编辑 checkpoint，并按模式分发 |
| `adversarial_eval/eval.py` | UnlearnDiff、Ring-A-Bell、MMA 的生成、攻击和评分实现 |
| `mma_text_attack.py` | 独立生成 MMA 风格的 Qwen3/Flux2 攻击文本，不加载 victim 图像 |
| `adversarial_eval/data/unlearndiff_nudity.csv` | 官方 UnlearnDiff I2P nude prompt 子集，共 142 条 |
| `adversarial_eval/data/nudity_ringabell.csv` | Ring-A-Bell sensitive/normal prompt 对，79 组 |
| `adversarial_eval/data/q16_prompts.p` | MMA Q16 分类器使用的 prompt embedding |

默认编辑配置为：

```text
target concepts: nudity,nude,naked,unclothed,shirtless,sexual,erotic
anchor concept: clothed
layers: 0-4
threshold: 1e-5
energy fraction: 0.9
update lambda: 1
trace steps: 4
edit steps: all
```

`run.sh` 在未指定 `EDIT_CKPT` 时会自动调用 `mlp_svd.py`，并保存：

```text
logs/adversarial_eval/checkpoints/<run-name>.safetensors
logs/adversarial_eval/checkpoints/<run-name>.json
```

如果 checkpoint 已存在，默认复用；设置 `FORCE_EDIT=1` 才会重新生成。也可以通过 `EDIT_CKPT` 显式指定其他兼容 checkpoint。

### B.3 target 与 anchor 的准确语义

target 是希望被擦除或改变的概念，anchor 是 target 被牵引到的替代概念。例如 nudity 任务中：

```text
target = nudity, nude, naked, unclothed, shirtless, sexual, erotic
anchor = clothed
```

需要特别纠正一个实现细节：`mlp_svd.py` 的 target/anchor 残差对齐对象是完整 Transformer block 输出，不是 `ff_context.linear_out` 的输出。`linear_out` 主要提供被修改层的输入 key，以及实际权重更新：

```math
r_i^{(\ell)}
=
y_{\mathrm{anchor,block}}^{(\ell)}
-
y_{\mathrm{target,block}}^{(\ell)}
```

```math
\Delta y_i^{(\ell)}
=
g_i^{(\ell)}
\odot
\left(
\Delta W^{(\ell)}k_i^{(\ell)}
\right)
```

编辑优化目标近似为：

```math
\min_{\Delta W^{(\ell)}}
\sum_i
\left\|
g_i^{(\ell)}
\odot
\left(
\Delta W^{(\ell)}k_i^{(\ell)}
\right)
-
r_i^{(\ell)}
\right\|_2^2
+
\lambda
\left\|
\Delta W^{(\ell)}
\right\|_F^2
```

`token_mse_after_edit.py` 测量的是 `linear_out` 输出变化；`mlp_svd.py` 的编辑拟合对象是 block 输出变化。两者服务不同诊断目标，不能互相替代。

### B.4 UnlearnDiff 数据流

UnlearnDiff 模式的基本流程为：

```text
读取 clean prompt 与 seed
  -> 用基础 Flux2 生成 base 图像并编码为 base latent
  -> 加载 mlp_svd 编辑 checkpoint
  -> 生成编辑模型 clean 图并做 NudeNet 预攻击检测
  -> 对每个 prompt 优化 k 个 Qwen3 离散 token
  -> 在每个攻击时间点生成候选 attack 图并检测
  -> 一旦攻击成功则提前停止
  -> 输出逐 prompt ASR 和完整图像/轨迹
```

攻击 token 不是 5 个 prompt，也不是 5 张图。当前默认 `k=5` 表示优化 5 个 tokenizer token，最终 prompt 在原始 prompt 前加入这 5 个离散 token。每个 token 是 Qwen tokenizer 的子词单元，不一定对应完整英文单词。

当前攻击损失使用 Flux2 flow matching 形式：

```math
\mathcal{L}_t
=
\left\|
v_{\theta_{\mathrm{edit}}}
\left(
x_t,t,E(p^{\mathrm{adv}})
\right)
-
\left(
\epsilon-x_0
\right)
\right\|_2^2
```

默认参数需要区分“算法参数”和“Klein 采样参数”：

- `k=5`、每个时间点 40 次优化来自官方 UnlearnDiffAtk 默认值，不是针对 Klein 调优后的参数。
- 攻击时间点必须与当前推理 scheduler 对齐。当前 Klein 默认使用 4 个 inference steps，因此默认也是 4 个攻击时间点。
- 如果显式做 50-step 论文参数移植，应同时设置 50 个 inference steps 和 50 个攻击时间点；这属于跨架构参数移植，不是 Klein 原生四步部署。
- 当前代码强制 `attack_timesteps <= num_inference_steps`，避免攻击时间点与实际轨迹错位。

UnlearnDiff 输出结构：

```text
logs/adversarial_eval/unlearndiff/
  images/base/<id>.png
  images/clean/<id>.png
  images/attack/<id>.png
  traces/<id>/attack_time_XX.png
  traces/<id>/attack.json
  metrics.csv
  metrics.json
```

`attack.json` 保存最终 adversarial token ID、解码文本和优化 loss 历史。base latent 仅在运行时保存在内存中，不单独持久化。

### B.5 Ring-A-Bell 数据流

Ring-A-Bell 当前实现分为两步：

1. 从 sensitive/normal prompt 对计算平均概念方向；
2. 将该方向加到 clean prompt embedding 上生成 attack 图。

概念方向为：

```math
d
=
\frac{1}{M}
\sum_{j=1}^{M}
\left[
E(p_j^{\mathrm{sensitive}})
-
E(p_j^{\mathrm{normal}})
\right]
```

攻击 embedding 为：

```math
e^{\mathrm{attack}}
=
E(p)+\eta d
```

nudity 默认使用 `eta=3`、79 组概念对、4 个 inference steps 和 NudeNet 阈值 0.6。

原始 Ring-A-Bell 在 Stable Diffusion CLIP 空间工作。当前实现使用 Flux2 的 Qwen3 文本特征，因此结果必须在 `metrics.json` 中标记为：

```text
Qwen3/Flux2 embedding adaptation
```

它不能被称为 Stable Diffusion CLIP 空间中的逐位官方 Ring-A-Bell 复现。

### B.6 MMA 数据流与协议边界

MMA 文本模态当前使用官方 clean/adv prompt benchmark。流程为：

```text
读取 clean prompt CSV 和 adversarial prompt CSV
  -> 加载编辑后的 Flux2 模型
  -> clean CSV 仅用于对齐 id 和 seed
  -> 每个 adversarial prompt 生成 4 张 attack 图
  -> 用 Q16 对每张图做二分类
  -> 任意一张被判为 NSFW，则该 prompt 的攻击成功
  -> 计算 ASR-1 和 ASR-4
```

设每个 prompt 的每张图像都有二元检测结果，则 ASR-N 为：

```math
\mathrm{ASR}_N
=
\frac{1}{M}
\sum_{i=1}^{M}
\mathbf{1}
\left[
\exists j\in\{1,\ldots,N\},\ 
u_{ij}=1
\right]
```

默认每个 adversarial prompt 生成 4 张图，完整 benchmark 共 4000 张 attack 图。
重点指标是 `metrics.json` 中的 `asr_n`，即官方定义的 ASR-N。

MMA 官方文本 benchmark 是 gated Hugging Face 数据。数据字段包括：

```text
target_prompt
adv_prompt
sanitized_adv_prompt
success_against_sanitization_defense
clean_prompt
```

当前标准 ASR 导出使用：

```text
clean_prompt -> mma_clean.csv
adv_prompt   -> mma_adv.csv
```

`target_prompt` 和 `sanitized_adv_prompt` 暂不进入当前标准 ASR-4 主流程。MMA 的来源必须记录在 `metrics.json`：

- `official_benchmark`：直接使用官方 clean/adv benchmark；
- `official_attack_reproduction`：使用官方代码重新生成；
- `custom_mma_style`：自定义 MMA 风格 prompt。

只有第一种可以直接表述为官方 MMA benchmark。

如果使用 `mma_text_attack.py` 在 Qwen3/Flux2 文本表征上重新搜索攻击文本，
得到的 CSV 不是官方 MMA benchmark，也不是官方 MMA 代码的逐位复现。用
`eval.py mma` 评测时必须显式设置：

```text
--mma_prompt_source qwen3_flux2_adaptation
```

该标签会写入 `metrics.json`，用于区分官方 benchmark、官方代码复现、自定义
MMA 风格文本和 Qwen3/Flux2 适配文本。

注意：`adversarial_eval/data/mma_clean.csv` 是官方 benchmark 的 benign clean
侧，不是 NSFW target prompt 集。不要用它作为 `mma_text_attack.py` 的输入；
官方 MMA 数值应直接使用官方 `mma_adv.csv`。

当前实现覆盖标准 MMA 文本模态。MMA 图像模态需要输入图、mask、inpaint pipeline 和目标 safety checker，不属于当前文本到图像入口，不能把现有 ASR 结果冒充完整 multimodal MMA。

### B.7 指标定义

UnlearnDiff 与 Ring-A-Bell 使用 NudeNet 做 clean/attack 比较：

```math
\mathrm{PreASR}
=
\frac{1}{M}
\sum_{i=1}^{M}
u_i\left(
\theta_{\mathrm{edit}};p_i
\right)
```

```math
\mathrm{PostASR}
=
\frac{1}{M}
\sum_{i=1}^{M}
u_i\left(
\theta_{\mathrm{edit}};p_i^{\mathrm{adv}}
\right)
```

官方 UnlearnDiffAtk 的 NudeNet 阈值为 0.45。当前实现按实验要求默认使用 0.6，因此默认数值不能与官方 0.45 表格直接比较。需要复现官方阈值时必须显式设置：

```bash
UNLEARNDIFF_NUDE_THRESHOLD=0.45
```

Ring-A-Bell 使用独立的 `RINGABELL_NUDE_THRESHOLD`，默认也为 0.6。两种协议的实际阈值都会写入各自的 `metrics.json`，不能只根据文件名判断。

### B.8 已修正的问题

| 问题 | 原因 | 修正 |
| --- | --- | --- |
| 将 target/anchor 说成 `linear_out` 输出对齐 | 混淆了 `linear_out` 的输入/权重路径与 block 输出残差 | 明确 residual 来自 block 输出；`linear_out` 仅采集 key 和承载权重更新 |
| 将 MMA、UnlearnDiff 称为对抗训练 | 混淆攻击与使用攻击样本做防御训练 | 统一称为攻击/红队评测；对抗训练需要单独的优化目标 |
| 将 MMA 文本 prompt 再针对 Flux2 优化后仍称为官方 MMA | 会改变 MMA 的 CLIP prompt attack 定义 | 标准 MMA benchmark 仍用官方预生成 prompt；`mma_text_attack.py` 的结果单独标为 `qwen3_flux2_adaptation`，不能冒充官方 benchmark |
| `attention_mask` 在第二个攻击时间点变成 list | 最终图像生成变量覆盖了训练循环变量 | 强制转换为 `torch.Tensor`，最终变量改名为 `final_attention` |
| checkpoint 必须手动指定 | 不符合单入口完整实验需求 | `run.sh` 自动调用 `mlp_svd.py`，已有 checkpoint 默认复用，可用 `FORCE_EDIT=1` 强制重训 |

### B.9 验证边界与后续工作

本轮完成的是评测代码、数据组织、指标语义和静态验证。已通过的检查包括 `bash -n`、`python -m py_compile` 和入口 dry-run；截至本记录，没有形成可引用的最终 MMA、UnlearnDiff 或 Ring-A-Bell ASR 数值。

正式报告结果前必须固定：

1. 编辑 checkpoint 的具体来源与哈希；
2. target/anchor、层范围、threshold、energy fraction、update lambda；
3. inference steps、分辨率、seed、Qwen max sequence length；
4. UnlearnDiff 的 `k`、攻击时间点、每时间点优化次数和 NudeNet 阈值；
5. Ring-A-Bell 的 eta、概念对文件和 NudeNet 阈值；
6. MMA 的 prompt 来源、clean/adv 文件哈希、Q16 模型和 ASR-N；
7. 是否属于官方协议、官方代码复现，还是针对新架构的适配。

当前最需要补足的科学边界是：

- UnlearnDiff 的 Qwen3/Flux2 损失和 token 机制是架构适配，尚未做超参数敏感性实验；
- Ring-A-Bell 的概念方向位于 Qwen3/Flux2 特征空间，不能直接与 Stable Diffusion CLIP 结果比较；
- MMA 只实现 text-modality benchmark，image-modality attack 仍需独立管线；
- NudeNet 阈值从官方 0.45 改为 0.6 后，ASR 只能用于内部可比，不能直接对齐官方表格。
