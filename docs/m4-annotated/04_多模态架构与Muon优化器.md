# 04 · 多模态架构与 Muon 优化器（2.2 Multimodal Architecture · 2.3 Muon Optimizer · 2.4 Additional Architectural Details）

> 🔗 全文定位：本章是模型架构章的后半部分，承接 §2.1（分片 03）给出的主干骨架——MSA2 稀疏注意力与 MoE——补齐最后三块拼图：§2.2 解决"图像/视频如何变成 token、以什么算力成本进入语言主干"（多模态接口）；§2.3 解决"用什么优化器在有限算力下把这套参数练好"（Muon 及其三项适配）；§2.4 再补四个工程细节（模态分离的 MoE 负载均衡、量化感知训练 QAT、草稿模型、位置编码）。它们分别向后文的系统/推理基础设施章节（分片 05–07）与训练配方章节（分片 08 起）埋伏笔：QAT 决定部署精度，草稿模型决定推理速度，Muon 决定训练算力效率。

## 📖 本节导读

这一节回答三个问题：**(1) M4 怎么"看"**——图像/视频经一个约 631M 参数的 ViT 编码，经"时间+空间"两级 token 压缩后，作为普通 token 插进文本序列，交给共享语言主干处理；**(2) M4 怎么"练"**——优化器不用业界默认的 AdamW 而用 Muon，并对缩放、参数范围、正交化粒度做了三项定制，还修了一个"少数层更新迈不动步"的隐患；**(3) M4 怎么"省"**——MoE 负载均衡按模态分开做、训练中后期直接按 FP4/FP8 量化（QAT）、挂一个五层 dense 草稿模型加速推理、位置编码统一为部分旋转的 1D RoPE + YaRN。带着这个问题去读：**每个设计和"标准做法"差在哪里，省下了什么、换来了什么？** 本章是全书"算力受限下的模型-系统协同设计"叙事在架构侧最密集的一次落子。

## 📄 校对后原文

> 🛠 **校对说明**（本分片的 MinerU 修复项）：
> - 本分片**未发现伪标题**（没有句子被误判为 `##` 的情况）；仅将 2.4.1–2.4.4 的标题从 `##` 降为正确的 `####` 层级（原 MinerU 输出里它们与 2.4 平级）。
> - **阅读顺序修复**：MinerU 把公式 (9) 排在了 Figure 5 图注之后，已归位到引入它的句子（"...over the selected experts:"）之后。Figure 5 由两个子图文件组成，已对照原始 jpg 确认：`37678d6d…` 为左图（F(σ) 映射曲线）、`a2db6e82…` 为右图（三调度在 1 附近的精度），图片引用路径原样保留。该图实际对应 §2.3 "Small singular values" 一段（PDF 中的浮动插图落在了 2.4.1 页面）。
> - 本分片**没有表格**（文中提到的 Table 3 在附录 C，不在本分片），无需还原表格结构。
> - 公式 LaTeX 仅清理 OCR 产生的字符间空格（如 `$1 0 0 0 0 ^ {- 2 j / 2 6}$` → `10000^{-2j/26}`），数学内容未改动。

### 2.2. Multimodal Architecture

**【总览：原生多模态、共享主干】**

M4 is a **native multimodal model jointly trained on text, images, and videos from the outset of pre-training**. Its visual pathway processes images and videos within a unified spatiotemporal framework. It supports dynamic input resolutions, uses a Vision Transformer (ViT) with cross-frame attention and 3D rotary position embeddings, and compresses visual tokens along both spatial and temporal dimensions. The resulting continuous visual embeddings are interleaved with text embeddings in a single input sequence and processed by a shared backbone (Figure 4).

**【动态分辨率输入】**

Dynamic-Resolution Input. We support dynamic-resolution inputs for images and videos. During training, each image or sampled video frame is resized to approximately preserve its aspect ratio, subject to a data-source-specific maximum pixel budget. The resized height and width are aligned to multiples of 28 pixels, corresponding to the $14 \times 14$ patch size and the $2 \times 2$ spatial merge window.

**【视觉编码器规格】**

Vision Encoder. Our MiniMax ViT follows the backbone dimensions of ViT-H (Dosovitskiy et al., 2021) and contains **approximately 631M parameters**. Its Transformer blocks use GELU feed-forward layers, with pre-LayerNorm and residual connections around both the attention and feed-forward sublayers. The linear projections in both sublayers include biases. The encoder uses **neither absolute positional embeddings nor a class token**.

**【段划分：双向注意力只发生在段内】**

Self-attention is bidirectional within each visual segment. Each image forms one segment, while videos are partitioned into segments containing **at most $F_{\max} = 4$ compressed frames**, corresponding to at most 8 sampled input frames. A video segment also does not cross boundaries with text or images. All patches within a segment attend jointly across spatial locations and temporal groups, enabling cross-frame interactions while preventing attention across segment boundaries. For frames sharing a resized resolution of $H \times W$, each segment contains at most $F_{\text{max}}(H/14)(W/14)$ encoder patches. Segments are packed with explicit boundaries and processed using variable-length attention, allowing different resolutions and frame counts within the same batch.

**【3D RoPE：时间/高/宽三个轴各占 26 维】**

3D Rotary Position Embedding. Each encoder patch is assigned a coordinate $(t, h, w)$, where h and w denote its spatial indices on the 14-pixel patch grid, and t denotes the index of its compressed frame within the visual segment. Static images use t = 0, while video segments use consecutive temporal indices starting from zero. We apply RoPE to queries and keys along the temporal, height, and width axes. Within each 80-dimensional attention head, **26 rotary dimensions are allocated to each axis, while the remaining 2 dimensions are left unchanged**. Each axis uses the frequencies

$$
\theta_{j} = 10000^{-2j/26}, \qquad j = 0, \ldots, 12,\tag{7}
$$

with rotation angles $t\theta_{j}$, $h\theta_{j}$, and $w\theta_{j}$ for the corresponding coordinate axes. **This formulation makes the positional contribution to query–key interactions depend on relative temporal and spatial offsets.** Computing rotations directly from grid coordinates supports variable resolutions and aspect ratios without interpolating learned positional embeddings. Temporal indices restart at each segment boundary, while cross-segment ordering is preserved through the placement of visual embeddings in the language-model input sequence.

**【时间压缩：两帧"焊"成一帧】**

Spatio-Temporal Token Compression. Temporal compression takes place at the encoder input. Within each video segment, we group consecutive sampled frames into pairs, repeating the final frame if the frame count is odd. For a static image, we form a pair from two copies of the image. At each spatial patch location, we flatten the RGB values in the $2 \times 14 \times 14$ spatiotemporal volume and apply a bias-free linear projection. This projection is **equivalent to a 3D convolution with kernel size and stride $2 \times 14 \times 14$**. The encoder represents each frame pair as a single grid of patch embeddings, which we call a compressed frame.

**【空间压缩：2×2 融成一个 token】**

Spatial compression takes place at the encoder output. Patches are serialized in $(t, h_{\mathrm{blk}}, w_{\mathrm{blk}}, h_{m}, w_{m})$ order, where $(h_{m}, w_{m})$ indexes a position within a $2 \times 2$ merge window. The four outputs for each window are therefore consecutive. A GELU MLP projects each encoder output $h_{i}$ to the language-model width. We concatenate the four projected vectors and fuse them with a second GELU MLP, giving

$$
\mathbf{z}_{i} = \mathrm{MLP}_{\mathrm{proj}}(\mathbf{h}_{i}), \qquad \mathbf{e}_{m} = \mathrm{MLP}_{\mathrm{merge}}\big([\mathbf{z}_{4m}, \ldots, \mathbf{z}_{4m+3}]\big).\tag{8}
$$

**【成本闭环：4×/8× 缩减与解码器接口】**

Each fused embedding corresponds to a $28 \times 28$ input region in an image or the same region across two video frames. Relative to one token per $14 \times 14$ patch per input frame, this gives a **$4\times$ reduction for images and an $8\times$ reduction for full video frame pairs**. In the decoder sequence, the fused embeddings fill the visual placeholder positions in order. Image boundary special tokens delimit the visual token sequence of each image or compressed video frame. **We omit textual video timestamps during pretraining.** The decoder applies its standard 1D RoPE across the full sequence, including visual segments and intervening text.

### 2.3. Muon Optimizer

**【总述：全程 Muon + 三项适配】**

We use **Muon** (Jordan et al., 2024) throughout training, adapting its update scaling, parameter selection, and matrix orthogonalization to our training setup. These adaptations ensure stable updates across the model's heterogeneous parameter groups and yield stronger downstream performance.

**【更新缩放与注意力稳定】**

Update Scaling and Attention Stability. We scale the orthogonalized update for each $m \times n$ matrix by $0.2\sqrt{\max(m, n)}$ (Liu et al., 2025). This targets the update root-mean-square (RMS) magnitude of approximately 0.2 observed for our AdamW (Loshchilov and Hutter, 2019) parameters, facilitating hyperparameter tuning. We combine Muon with per-head QK-Norm (Henry et al., 2020) to normalize query and key magnitudes.

**【参数选择：谁用 Muon、谁用 AdamW】**

Parameter Selection. Muon updates all two-dimensional matrix parameters **except embeddings, the language-model heads, and ViT parameters**. These exceptions and non-matrix parameters use AdamW. We initialize M4's vision encoder with a ViT pretrained using AdamW. During pretraining, we retain AdamW for the ViT, as **switching to Muon degrades downstream performance**.

**【语义矩阵边界：先拆开、再正交化、再拼回】**

Semantic Matrix Boundaries. We separate the QKV projections by head, MLP fc1 into gate and up projections, MTP embedding-hidden fusion projection into embedding projection and hidden projection, and the MSA2 index-query projection by head. Each block is orthogonalized and rescaled using its own dimensions before being reassembled.

**【小奇异值：自研 10 步牛顿-舒尔茨调度】**

Small singular values. Even with 10 Polar Express iterations (Amsel et al., 2026) under TF32, the update RMS in a few early and late layers remains substantially below 0.2. Their momentum matrices contain very small normalized singular values that the iteration does not bring sufficiently close to 1. We develop a 10-step Newton-Schulz schedule (Table 3 in Appendix C) that **amplifies these smaller singular values while retaining comparable accuracy near 1**. Figure 5 compares this schedule with Polar Express and the hybrid schedule used in DeepSeek-V4 (DeepSeek-AI, 2026a). The new schedule **maps normalized singular values as small as $10^{-5}$ close to 1** and brings the observed update RMS of all Muon parameters close to 0.2.

### 2.4. Additional Architectural Details

#### 2.4.1. Modality-Separated MoE Load Balancing

**【文本路由：无辅助损失的偏置均衡】**

Text Routing and Stateful Load Balancing. For text tokens, M4 uses per-expert routing biases to balance expert loads (Wang et al., 2024). Let $s_{i,e} = \sigma(\ell_{i,e})$ denote the bias-free affinity of token i for expert e. The router selects k experts according to the bias-adjusted scores $s_{i,e} + b_{e}$, while the routing weights are computed by renormalizing the bias-free scores over the selected experts:

$$
\mathcal{E}_{i} = \mathrm{TopK}_{e}\big(s_{i,e} + b_{e}, k\big), \qquad g_{i,e} = \gamma \frac{s_{i,e}}{\sum_{e' \in \mathcal{E}_{i}} s_{i,e'}}, \quad e \in \mathcal{E}_{i}.\tag{9}
$$

**【Figure 5（实际对应 §2.3）：三种 NS 调度的对比】**

![](images/37678d6d195979194cb91e0265e275dc1a35d62673ba28cf120c9b2959ee7fb7.jpg)

![](images/a2db6e8273af582c22db54845705b63d2c43729e1d9c2f6af7b70f816b650a70.jpg)  
Figure 5 | Left: the M4 schedule maps singular values as small as $10^{-5}$ close to 1. Right: precision around one is similar for all three schedules under TF32.

**【偏置更新：有符号失衡计数器】**

We further regulate the update magnitude of $b_{e}$ using a bounded signed imbalance counter. If the imbalance persists in the same direction across consecutive steps, the counter increases and the update step grows up to a preset cap. When the direction reverses, we apply a corrective update and reset the counter.

**【视觉路由：块内"专家选 token"】**

Block-Wise Expert Choice for Vision. The similarity among visual tokens can cause them to share routing destinations and concentrate on a small subset of experts, creating **expert hotspots**, especially during long-context training. We address this issue through block-wise expert-choice routing, which bounds each expert's visual load while avoiding causal leakage. A visual block B is defined as a maximal contiguous span of visual tokens. Within each block, every expert independently selects the $c_{B}$ tokens with the highest bias-free affinity scores. The selected scores are normalized over experts for each token:

$$
c_{\mathcal{B}} = \min\left(\left\lceil \frac{k|\mathcal{B}|}{E} \right\rceil, |\mathcal{B}|\right), \quad \mathcal{S}_{e} = \mathrm{TopK}_{i \in \mathcal{B}}\big(s_{i,e}, c_{\mathcal{B}}\big), \quad g_{i,e}^{\mathrm{EC}} = \gamma \frac{s_{i,e}}{\sum_{e' : i \in \mathcal{S}_{e'}} s_{i,e'}}, \quad i \in \mathcal{S}_{e}.\tag{10}
$$

**【模态分离：视觉不进负载统计】**

Gates for unselected token–expert pairs are zero. To prevent visual token distributions from perturbing the text routing state, **only text tokens contribute to the expert load statistics** that drive the bias update $b_{e}$ and the auxiliary load-balancing loss.

#### 2.4.2. Quantization Aware Training

**【总策略：训练即部署】**

We apply quantization-aware training (QAT) **starting from the 1M-token mid-training stage and continuing through SFT and RL**. Training forward passes, RL rollouts, and inference deployment share the same quantization scheme, allowing the model to adapt to low-precision computation throughout these stages.

**【线性层：专家 FP4、其他 FP8、反向 BF16】**

Linear transformations in routed MoE experts use block-scaled FP4 quantization. We use one-dimensional (1D) block-wise quantization without randomized Hadamard transforms. Supported non-routed-expert linears in the FP8 scope include attention projections and shared-expert linears. For FP4 linears, per-token scaling and FP4 packing are fused to avoid intermediate memory traffic. **Linear layers execute BF16 backward GEMMs using dequantized forward operands.** This keeps backward computation consistent with the quantized forward pass.

**【稀疏注意力：故意让"选 token"暴露在量化误差下】**

Sparse attention uses FP8 E4M3 qkv without block scaling. Both indexer queries and keys undergo block-scaled FP4 quantization. Their dequantized representations are used for BF16 score computation, **exposing sparse selection to index quantization error during training**. For the value gradient, backward reconstructs the probability operand P from recomputed scores, log-sum-exp, and replayed scaling statistics, reproducing forward scaling and FP8 rounding. We use a forward-backward precision-matching idea similar to that in Attn-QAT (Zhang et al., 2026a).

#### 2.4.3. Draft Model

**【先 MTP、后 DSpark：草稿模型两步走】**

We equip M4 with a single multi-token prediction (MTP) module that is trained from scratch jointly with the main model, following the MTP design of our MiniMax-M2 series (Chen et al., 2026), **to speed up the convergence of the main model**. We then replace the MTP module with a **five-layer dense DSpark draft model** (Cheng et al., 2026), which is trained jointly with the main model from the 1M-token long-context training stage through all post-training stages. Following DeepSeek-V4.1-Flash (DeepSeek-AI, 2026b), **the gradients of the DSpark loss are not backpropagated into the main model**, so that the draft model is optimized independently and cannot perturb the representations learned by the main model.

#### 2.4.4. Positional Encoding

**【统一 1D 位置 + 部分旋转 + YaRN】**

All text and visual tokens use **unified 1D positions** in the language-model backbone, with RoPE (Su et al., 2023) applied to a subset of channels in each head while leaving the remaining channels position-free. For long-context extension, we rescale rotary frequencies using YaRN (Peng et al., 2024). **We omit YaRN's attention temperature scaling** because the number of tokens selected by MSA2 does not grow with sequence length. In addition, the Main Branch and the Index Branch share the same rescaled frequencies.

## 🔑 术语注释（逐词）

### 多模态与视觉部分

| 术语 | 白话解释 | 在本文中的意义 |
|---|---|---|
| Native multimodal（原生多模态）| 模型从预训练第一天起就把文本+图像+视频混在一起训练，而不是"先训纯文本 LLM 再外挂视觉" | M4 的定位声明；视觉 token 与文本共享同一个主干（Figure 4） |
| Visual pathway（视觉通路）| 从图像/视频到"能插进语言序列的向量"的整条处理线 | 本节 §2.2 的主角：编码 → 压缩 → 拼接进序列 |
| ViT（Vision Transformer）| 把图像切成小块（patch）当作"词"喂给 Transformer 的视觉模型 | M4 的视觉编码器是一个约 631M 参数的 ViT |
| ViT-H | Dosovitskiy 等 2021 年提出的大规格 ViT（隐维 1280） | 本文 MiniMax ViT 沿用其骨干维度，参数量约 631M |
| Patch（图像块）| 图像切分的最小方格，本文 14×14 像素一块 | 视觉 token 的原子单位；坐标 (h,w) 就定义在 14 像素网格上 |
| Unified spatiotemporal framework（统一时空框架）| 图像和视频用同一套"帧网格"表示，图像视为单帧特例 | 一条视觉通路同时服务图和视频，不另做两套系统 |
| Dynamic-Resolution Input（动态分辨率输入）| 不强制固定分辨率，保持长宽比缩放，只设最大像素上限 | 相对"固定 224/336 正方形"的老做法，布局不变形；高宽对齐到 28 像素 |
| Pixel budget（像素预算）| 每个数据源允许的最大像素量 | 直接给视觉 token 总数封顶 → 控制算力，是"算力受限"叙事的落点 |
| Cross-frame attention（跨帧注意力）| 视频不同帧的 patch 之间互相看 | 在"视觉段"内实现，段间切断注意力 |
| RoPE（旋转位置编码）| 按位置对 query/key 做旋转，点积只依赖相对位置 | 大模型位置编码的事实标准（Su et al., 2023）；视觉侧用 3D 版、主干用 1D 版 |
| 3D RoPE（三维旋转位置编码）| 把时间 t、高 h、宽 w 三个轴分别旋转编码进 q/k | 替代绝对位置嵌入表，任意分辨率/长宽比即插即用 |
| Absolute positional embedding（绝对位置嵌入）| 为每个位置学一张查表向量 | 本文明确不用：固定尺寸的表会锁死分辨率（换尺寸得插值） |
| Class token（CLS token）| 原版 ViT 拼在序列开头、用于分类的可学习 token | 本文不用：没有分类任务，token 直接交给语言模型 |
| Bidirectional self-attention（双向自注意力）| 段内每个 token 能看到所有其他 token（非因果）| 视觉不是自回归生成的对象，双向是 ViT/ViT 类编码器的常规选择 |
| Visual segment（视觉段）| 注意力隔离单元：1 张图=1 段；视频每段 ≤4 个压缩帧 | 给视觉注意力的算力封顶；段不与文本/图像交叉 |
| $F_{\max} = 4$ | 段内最大压缩帧数 | 对应最多 8 个采样输入帧（时间上 2 帧并 1 压缩帧） |
| Variable-length attention / packing（变长注意力与打包）| 不同长度的段拼进同一 batch，注意力互相隔离 | 分辨率、帧数不同的段可以混批训练，不浪费算力 |
| Compressed frame（压缩帧）| 相邻两帧经 2×14×14 投影融合出的一个帧网格 | 时间压缩的产物，是编码器实际处理的时间单位 |
| 3D convolution（kernel=stride=2×14×14）| 三维卷积：时间、高、宽一步分别跨 2、14、14 | 数学上等价于"摊平两帧 RGB + 无偏置线性投影"，是最省写法的时间下采样 |
| 2×2 spatial merge window（空间合并窗口）| 编码器出口把相邻 2×2=4 个 patch 的输出融成 1 个 token | 空间 4× 降 token 的来源；(h_m, w_m) 是窗内坐标 |
| $\mathrm{MLP}_{\mathrm{proj}}$ / $\mathrm{MLP}_{\mathrm{merge}}$ | 两个 GELU MLP：前者把 ViT 宽度投到语言模型宽度，后者融合 4 个向量 | 公式 (8) 定义的"视觉→语言"接口 |
| Placeholder（视觉占位符）| 文本序列里预留给视觉 token 的空位 | 融合后的视觉嵌入按顺序填入，主干无需任何特殊机制 |
| Image boundary special tokens（图像边界特殊符号）| 标记每张图/压缩帧视觉序列首尾的特殊 token | 也是 §2.4.1 划分"视觉块"（maximal contiguous span）的依据 |
| 省略 textual video timestamps | 预训练时不把"第 1 帧、第 2 帧…"之类的文字时间戳写进序列 | 省文本 token；时序信息完全交给 3D RoPE 和序列顺序（原文未解释动机 ⚠️ 此处为我的推断） |
| Decoder 1D RoPE | 语言主干对整条序列（含视觉段）统一用一维 RoPE | "视觉 token 当普通 token"的关键：主干不需要为视觉定制位置系统 |

### Muon 优化器部分

| 术语 | 白话解释 | 在本文中的意义 |
|---|---|---|
| Muon | 2024 年提出的二维权重矩阵优化器：把动量矩阵正交化后再用于更新 | 本文训练全程的主优化器；同算力收敛更快（背景：Moonlight/Kimi K2 已验证，⚠️"省算力"是背景结论，本节未直接展开） |
| AdamW | 带解耦权重衰减的 Adam：逐元素维护一阶/二阶矩 | 业界默认优化器；本文用于嵌入层、语言模型输出头、ViT 和所有非矩阵参数 |
| Orthogonalization（矩阵正交化）| 把更新矩阵变换成各奇异值都≈1 的矩阵（近似 U·Vᵀ）| 让更新在所有方向均匀"用力"，是 Muon 比 AdamW 高效的核心机制 |
| Newton–Schulz iteration（牛顿-舒尔茨迭代）| 用矩阵多项式迭代逼近正交化（无需完整 SVD，可在低精度下跑）| Muon 的实现核心；本文自研了新的 10 步调度（附录 C Table 3） |
| Polar Express | Amsel 等 2026 提出的、有收敛保证的 NS 步长调度 | 本文的对照组之一；10 步迭代仍压不动 1e-5 量级的小奇异值 |
| Singular value（奇异值）| 矩阵在各方向上的"伸缩强度" | 动量矩阵里小到 1e-5 的归一化奇异值是"更新迈不动步"的元凶 |
| RMS（root mean square，均方根）| 平方平均，衡量更新步长的整体大小 | 全节验收标准：所有 Muon 参数的更新 RMS 都要≈0.2（与 AdamW 对齐） |
| $0.2\sqrt{\max(m,n)}$ 缩放 | 按矩阵较大边长的平方根缩放正交化后的更新 | 对齐 AdamW 的更新 RMS≈0.2 → 学习率等超参可直接沿用 AdamW 调好的值（Liu et al., 2025 做法） |
| QK-Norm（per-head）| 对每个注意力头的 q、k 向量做归一化 | 抑制 Muon 偏大且均匀的更新造成的 attention logits 膨胀（Henry et al., 2020） |
| TF32 | NVIDIA 的 19 位张量浮点格式（10 位尾数）| NS 迭代的运行精度；小奇异值压不到位与它的舍入误差有关 |
| Momentum matrix（动量矩阵）| 优化器中累积历史梯度的矩阵 | Muon 正交化的对象；其奇异值谱决定更新形态 |
| Embeddings / LM head | 词嵌入矩阵 / 输出词表 logits 的投影矩阵 | 被排除在 Muon 之外继续用 AdamW（业界同样处理；具体原因原文未说 ⚠️） |
| Semantic Matrix Boundaries（语义矩阵边界）| 按"语义子块"而非整个融合矩阵做正交化与缩放 | 本文适配点之三：QKV 按头拆、fc1 拆 gate/up、MTP 融合投影拆两半、MSA2 索引 query 按头拆 |
| QKV projection（按头拆分）| 注意力里生成 query/key/value 的投影，通常合成一个大矩阵存储 | 拆开后每个头用自己的尺寸正交化，缩放因子更准 |
| Gate / up projection（fc1 拆分）| SwiGLU 型 FFN 第一层里的两个并行升维投影 | 合并正交化会混淆两者的奇异值谱，故拆开分别处理 |
| MTP embedding-hidden fusion projection | MTP 模块把"词嵌入 + 主模型隐状态"融合的投影 | §2.4.3 的 MTP 模块在此处被拆成 embedding 侧与 hidden 侧分别正交化 |

### MoE 与负载均衡部分

| 术语 | 白话解释 | 在本文中的意义 |
|---|---|---|
| MoE（Mixture-of-Experts，混合专家）| 把 FFN 换成多个"专家"子网络，路由器为每个 token 选 top-k 个 | 主干的核心结构（§2.1 引入）；本文按模态分两套路由策略 |
| Routed experts / shared experts | 被路由器选中的专家 / 每层常驻、人人可用的共享专家 | FP4 量化给 routed experts；FP8 给注意力投影和 shared experts（§2.4.2） |
| Routing bias $b_e$（路由偏置）| 每个专家一个标量偏置，只影响"是否被选中"，不影响门控权重大小 | 无辅助损失的负载均衡（Wang et al., 2024，DeepSeek 系做法） |
| Affinity $s_{i,e} = \sigma(\ell_{i,e})$ | 路由器对"token i 契合专家 e"的无偏置打分，过 sigmoid 归到 (0,1) | 选择用 $s+b$，门控权重用 $s$ 重归一（式 9/10）——偏置不污染前向数值 |
| TopK routing（token-choice）| 每个 token 挑得分最高的 k 个专家 | 文本 token 用它；视觉 token 改用 expert-choice（下一条） |
| $\gamma$（门控缩放系数）| 专家输出门控的全局乘子 | 式 (9)(10) 中出现；具体取值/定义见 §2.1（本分片未展开） |
| Expert-choice routing（专家选择路由）| 方向反过来：每个专家主动挑自己最想要的 c 个 token | 专家负载被数学上强制均衡；本文限制在"视觉块"内部做（Zhou et al. 2022 提出的一般机制，⚠️ 出处为背景知识） |
| Visual block（视觉块）| 序列中一段最大的连续视觉 token | 专家选择与"模态分离"统计的边界单位；依赖图像边界特殊符号的存在 |
| Expert hotspot（专家热点）| 相似 token 一窝蜂挤进同几个专家，其余专家闲置 | 视觉 token 高度相似导致；长上下文训练时更严重 |
| Causal leakage（因果泄漏）| 路由决策依赖了位置更靠后的 token 的信息 | 全局专家选择在自回归模型里的隐患；限制在视觉块内选择即可规避（块内视觉 token 本为双向注意力 ⚠️ 后半句为我的推断） |
| Auxiliary load-balancing loss（辅助负载均衡损失）| 强制专家负载均衡的额外损失项 | 只由文本 token 驱动；视觉不参与，防止把为文本调好的 $b_e$ 带偏 |
| Bounded signed imbalance counter（有符号失衡计数器）| 跨 step 维护的有符号计数：失衡同向持续则步长加大（封顶），反向则纠偏清零 | 给偏置均衡加了个"控制器"，防抖且能在持续失衡时加大力度 |

### 量化（QAT）部分

| 术语 | 白话解释 | 在本文中的意义 |
|---|---|---|
| QAT（Quantization-Aware Training，量化感知训练）| 训练时就按部署精度做量化前向，让权重在低精度下"练着适应" | 从 1M token 中训阶段开始贯穿 SFT/RL；训练=部署，量化掉点提前兜底 |
| Mid-training / SFT / RL | 中期训练（长上下文等）/ 监督微调 / 强化学习 | QAT 覆盖的三个阶段；分别在分片 08、后训练与 RL 章节（分片 10/11）展开 |
| RL rollout | RL 训练中用当前策略采样生成轨迹的过程 | 与训练前向、部署共用同一量化方案，采样精度不失真 |
| FP4 | 4 位浮点格式（如 E2M1） | routed MoE 专家的线性层用它——参数量最大的部分拿最大的量化收益 |
| FP8 E4M3 | 8 位浮点：1 符号 + 4 指数 + 3 尾数 | 稀疏注意力的 qkv、注意力投影、shared experts 用它 |
| Block-scaled quantization（分块缩放量化）| 每块数据配一个缩放因子再量化，扛离群值 | 本文用一维（1D）分块，且不做随机 Hadamard 变换 |
| Randomized Hadamard transform（随机哈达玛变换）| 用随机旋转混合向量维度、抹平离群值的预处理 | 本文 FP4 不用它（省一步预处理/算子；取舍原因原文未说 ⚠️） |
| Per-token scaling + packing fused | 逐 token 缩放与 FP4 打包融合进一个算子 | 内核层优化：避免中间张量反复读写显存 |
| BF16 / GEMM | brain-float 16 位浮点 / 通用矩阵乘 | 反向传播用 BF16 GEMM（基于反量化后的前向操作数），稳定性优先 |
| Dequantization（反量化）| 量化值 × 缩放因子还原为高精度数值 | FP4 负责存储/带宽收益，计算时还原到可用精度 |
| Indexer / Index Branch | MSA2 稀疏注意力里"挑出值得精算的 token"的轻量分支 | 索引 q/k 用 FP4、分数用 BF16 计算；与 Main Branch 共享 YaRN 频率（§2.4.4） |
| log-sum-exp / P（softmax 概率）| 注意力归一化分母 / 归一化后的注意力概率 | 反向时重算分数、log-sum-exp 并重放缩放统计，按前向 FP8 舍入重建 P |
| Forward-backward precision matching | 反向传播精确复现前向的缩放与舍入 | Attn-QAT（Zhang et al., 2026a）的思路；消除"训练前向=部署前向但反向更精"导致的失配 |

### 草稿模型与位置编码部分

| 术语 | 白话解释 | 在本文中的意义 |
|---|---|---|
| Draft model（草稿模型）| 推理时先快速猜出若干个候选 token 的小模型，主模型一次并行验证 | 本文=五层 dense 的 DSpark，与主模型联合训练但梯度不回传 |
| Speculative decoding（投机解码）| "小模型草稿 + 大模型验证"的推理加速方法，可大幅降低每 token 时延 | ⚠️ 此节未明说用途，属背景推断；draft model + DeepSeek-V4.1-Flash 谱系强烈指向该用途，收益在推理章节（分片 07）兑现 |
| DSpark | MiniMax 的草稿模型（Cheng et al., 2026）| 从 1M 长上下文训练阶段起与主模型同训直到后训练结束 |
| MTP（Multi-Token Prediction，多 token 预测）| 主干之外挂一个模块，同时预测未来多个 token | 先当"训练加速器"（促收敛，DeepSeek-V3 起验证的做法），后被 DSpark 取代 |
| 梯度不回传（stop-gradient）| DSpark 的损失只更新草稿模型自己，不流入主模型 | 草稿优化独立化，不会扰动主模型学到的表征（DeepSeek-V4.1-Flash 做法） |
| YaRN | 长上下文的 RoPE 频率重标定方法（Peng et al., 2024）| 主干 1D RoPE 外推到 1M 上下文；本文省去其配套的注意力温度缩放 |
| Attention temperature scaling | YaRN 配套的注意力温度因子，抑制长序列下 logits 方差膨胀 | 被省略：MSA2 选中 token 数不随序列长度增长，方差源头已被掐掉 |
| Partial RoPE / position-free channels | 只对每头部分通道做旋转，其余通道不带位置信息 | 主干 q/k 的编码方式；与视觉侧的 3D RoPE 并存（⚠️ 与 GPT-NeoX 系"部分旋转"同类） |
| 1M-token context | 100 万 token 的上下文窗口 | 约相当于数千页文档；扩展过程在分片 08 展开 |

## ✍️ 逐段解读

### 1. 开篇总览：原生多模态、共享主干（§2.2 第 1 段）
> **"M4 is a native multimodal model jointly trained on text, images, and videos from the outset of pre-training. ... processed by a shared backbone (Figure 4)."**
- **白话解释**：M4 不是"文本模型 + 外挂视觉模块"的两段式产物，而是预训练第一天起就把三种模态混在一起练；视觉走一条独立的 ViT 通路，产出的连续向量像普通 token 一样插进文本序列，由同一个语言主干处理。
- **为什么重要（vs 标准做法）**：很多主流多模态模型走"先训纯文本 LLM，再接投影层做对齐微调"（LLaVA 类）或给视觉单独配解码器；"native + joint"让模态间表征共享更彻底，避免后期对齐的适配损失，代价是预训练数据与算力管线复杂得多。
- **前后关联**：为 §2.4.4（视觉 token 在主干里用什么位置编码）和后文评测章节的多模态成绩单埋伏笔；"压缩视觉 token"直接服务全书"算力受限"主线。

### 2. 动态分辨率输入（§2.2 Dynamic-Resolution Input）
> **"each image or sampled video frame is resized to approximately preserve its aspect ratio, subject to a data-source-specific maximum pixel budget. The resized height and width are aligned to multiples of 28 pixels..."**
- **白话解释**：图片/视频帧不强制缩到固定尺寸，保持长宽比缩放即可，只要不超该数据源允许的像素上限；高、宽都取整到 28 的倍数。
- **为什么重要（vs 标准做法）**：早期 CLIP/ViT 系把图压成固定 224/336 正方形，长图、文档截图会被压变形、小字尽毁；动态分辨率保布局。"28 = 14（patch）× 2（合并）"保证 patch 网格和 2×2 融合窗口都能整除对齐；"像素预算按数据源设定"等于给每个数据源的视觉 token 数封顶 → 算力可控。
- **前后关联**：28 的来历在本节末尾的 token 压缩段闭环；像素预算呼应 §2.2 末的 4×/8× 缩减账。

### 3. 视觉编码器规格：631M 的 ViT-H（§2.2 Vision Encoder）
> **"Our MiniMax ViT follows the backbone dimensions of ViT-H ... approximately 631M parameters. ... The encoder uses neither absolute positional embeddings nor a class token."**
- **白话解释**：视觉编码器 = 一个 ViT-H 规格的 Transformer（约 631M 参数），块内是常规配置（GELU 前馈、pre-LayerNorm、残差、投影带偏置），但砍掉了原版 ViT 的两样东西：绝对位置嵌入表、CLS 分类 token。
- **为什么重要（vs 标准做法）**：原版 ViT 是为图像分类设计的，位置靠可学习的绝对位置嵌入表、分类靠 CLS token；这里没有分类任务，位置信息改由 3D RoPE 承担（下一段），去掉固定长度的位置表正是支持任意分辨率的前提。
- **前后关联**：为下一段 3D RoPE 铺垫；"ViT 参数不走 Muon"在 §2.3 再次出现，两处呼应。

### 4. 段划分：双向注意力只发生在段内（§2.2 Vision Encoder 后半）
> **"Self-attention is bidirectional within each visual segment. Each image forms one segment, while videos are partitioned into segments containing at most $F_{\max} = 4$ compressed frames... Segments are packed with explicit boundaries and processed using variable-length attention..."**
- **白话解释**：视觉 token 内部是双向注意力（看整张图没问题），但被限制在"视觉段"内：一图一段；视频切成若干段，每段最多 4 个压缩帧（=8 个采样帧）；段与段、段与文本之间互不"对视"。不同长度的段打包进同一 batch（变长注意力），互不浪费。
- **为什么重要（vs 标准做法）**：若让整段视频所有帧互相看，注意力开销随帧数平方增长，长视频会爆算力；分段=给视觉注意力成本封顶（每段最多 $F_{\max}(H/14)(W/14)$ 个 patch）。双向注意力是视觉编码器的常规选择（图像不是自回归生成的对象，不需要因果掩码）。
- **前后关联**：8 帧↔4 压缩帧的换算依赖下面的时间压缩设计；"段=连续视觉 token 区间"正是 §2.4.1 里"视觉块"的定义基础。

### 5. 3D RoPE 的坐标与维度分配（§2.2 3D Rotary Position Embedding 前半）
> **"Each encoder patch is assigned a coordinate $(t, h, w)$... Within each 80-dimensional attention head, 26 rotary dimensions are allocated to each axis, while the remaining 2 dimensions are left unchanged."**
- **白话解释**：给每个视觉 patch 发一个三维坐标 (t, h, w)——时间、行、列；RoPE 按这三个轴分别旋转 q/k。每个 80 维注意力头里，26 维给时间、26 给高、26 给宽，剩 2 维不旋转（3×26+2=80）。
- **为什么重要（vs 标准做法）**：视频天然是三维网格，把三个轴分别编进旋转角，"query-key 点积只依赖相对时空偏移"——第 5 帧看第 3 帧，与具体帧号无关、只与差值有关，这正是视频时序理解需要的性质。（80 维/头与 ViT-H 的 1280 隐维÷16 头一致 ⚠️ 头数为此推断，原文未写。）
- **前后关联**：频率定义见下一段公式 (7)；与 §2.4.4 主干的 1D RoPE 形成对照——编码器 3D、主干 1D，因为跨段的时序顺序已由"视觉 token 在序列中的摆放位置"表达。

### 6. 公式 (7)：多尺度频率与相对偏移（§2.2 3D RoPE 后半）
> **"$\theta_{j} = 10000^{-2j/26}$ ... This formulation makes the positional contribution to query–key interactions depend on relative temporal and spatial offsets."**
- **白话解释**：每个轴用 13 个频率（j=0…12），从 $10000^0$ 到 $10000^{-24/26}$，像一组快慢不同的"时钟指针"；旋转角 = 坐标 × 频率。
- **为什么重要**：直接从网格坐标算旋转角，不需要学一张固定尺寸的位置嵌入表 → 任意分辨率/长宽比即插即用，这正是上一段"没有绝对位置嵌入"的补偿机制。时间索引在段边界重置为 0：段内相对时序有效，段与段之间的先后顺序交给它们在语言序列中的位置表达。
- **前后关联**：与 §2.4.4 对照：视觉 3D RoPE 不需要外推技巧（分辨率总在 patch 网格内），文本 1D RoPE 才需要 YaRN 来撑 1M 上下文。

### 7. 时间压缩：两帧"焊"成一帧（§2.2 Compression 前半）
> **"we group consecutive sampled frames into pairs... flatten the RGB values in the $2 \times 14 \times 14$ spatiotemporal volume and apply a bias-free linear projection. This projection is equivalent to a 3D convolution with kernel size and stride $2 \times 14 \times 14$."**
- **白话解释**：进 ViT 之前，先把相邻两帧焊成一张：在每个空间位置，把两帧的 RGB（2×14×14 的小立方体）摊平后过一个无偏置线性层——数学上等价于"核=步长=2×14×14 的 3D 卷积"。两帧 → 一个"压缩帧"。奇数帧就重复最后一帧凑对；静态图直接复制两份。
- **为什么重要（vs 标准做法）**：时间压缩放在编码器**入口**是最便宜的位置——ViT 的注意力直接少算一半的帧 token（很多视频模型把时间融合放在编码器内部或出口）。凑对/复制的处理统一了张量形状，是纯工程上的整洁。
- **前后关联**：解释了 $F_{\max}=4$ 压缩帧 ↔ 8 采样帧的换算；与下一段的空间压缩合计出 8× 缩减。

### 8. 空间压缩：2×2 融成一个 token（§2.2 Compression 后半 + 公式 8）
> **"Spatial compression takes place at the encoder output... $\mathbf{z}_{i} = \mathrm{MLP}_{\mathrm{proj}}(\mathbf{h}_{i}), \qquad \mathbf{e}_{m} = \mathrm{MLP}_{\mathrm{merge}}\big([\mathbf{z}_{4m}, \ldots, \mathbf{z}_{4m+3}]\big)$"**
- **白话解释**：ViT 输出端，把 2×2 相邻的 4 个 patch 输出按固定顺序串起来（序列化顺序保证同一窗口的 4 个输出相邻），先各自用 $\mathrm{MLP}_{\mathrm{proj}}$ 投影到语言模型宽度，再把 4 个向量拼接后过 $\mathrm{MLP}_{\mathrm{merge}}$ 融成 1 个 token。
- **为什么重要（vs 标准做法）**：2×2→1 的空间合并（pixel shuffle/merge 类操作）是多模态模型的常见做法，收益是 4× 降 token；放在**出口**做是因为融合需要看完整上下文后才有意义——与放在入口的时间压缩形成"入口管时间、出口管空间"的分工。
- **前后关联**：公式 (8) 就是视觉→语言的接口定义；每个融合 embedding 覆盖 28×28 像素区域（14×2），数字在此闭环。

### 9. 成本闭环：4×/8× 缩减与解码器接口（§2.2 末段）
> **"this gives a $4\times$ reduction for images and an $8\times$ reduction for full video frame pairs. ... We omit textual video timestamps during pretraining. The decoder applies its standard 1D RoPE across the full sequence..."**
- **白话解释**：一张图每 28×28 像素出一个 token（对比"每 14×14 一个 token"省 4×）；视频再乘上时间 2× 共省 8×。视觉 token 按"视觉占位符"顺序填进文本序列，每张图/压缩帧首尾有边界特殊符号；预训练不写文字时间戳；主干对整条序列（含视觉段）统一用 1D RoPE。
- **为什么重要**：算力的账在这里闭环——视觉 token 数 ≈ 像素预算 ÷ 784（28²），两级压缩直接决定多模态训练/推理成本。"视觉 token 当普通 token + 统一 1D RoPE"是"原生多模态"的关键：主干不需要为视觉做任何特殊机制。省去时间戳文本让时序完全由 3D RoPE/序列顺序承担（⚠️ 原文未解释动机，此为推断）。
- **前后关联**："连续视觉 token 区间 + 边界符号"被 §2.4.1 直接用作视觉块的定义；混合序列由 §2.1 的 MSA2/MoE 统一处理。

### 10. Muon 总述：全程主优化器 + 三项适配（§2.3 第 1 段）
> **"We use Muon (Jordan et al., 2024) throughout training, adapting its update scaling, parameter selection, and matrix orthogonalization to our training setup."**
- **白话解释**：训练全程用 Muon 优化器，但对它的更新缩放、参数选择、正交化粒度三处做了适配，以保证在 2.74T 参数的异构参数群上更新稳定。
- **为什么重要（vs 标准做法）**：AdamW 是业界默认；Muon 的卖点是同样的算力收敛更快（背景：Moonlight、Kimi K2 等已在大规模训练中验证 ⚠️ 背景知识，本节未展开）——对以算力为主要约束的 MiniMax 正中下怀。本文贡献不在发明 Muon，而在把它调到能稳定服务超大规模混合参数群。注意"yield stronger downstream performance"是厂商自述，本节未附对比实验数字。
- **前后关联**：下面四段逐一展开三项适配 + 一个长尾问题修复。

### 11. 更新缩放与 QK-Norm（§2.3 Update Scaling）
> **"We scale the orthogonalized update for each $m \times n$ matrix by $0.2\sqrt{\max(m, n)}$ ... We combine Muon with per-head QK-Norm ... to normalize query and key magnitudes."**
- **白话解释**：正交化后的更新矩阵按 0.2×√max(m,n) 缩放，使更新 RMS ≈ 0.2，正好对齐 AdamW 参数的更新 RMS；再配 per-head QK-Norm 把 q/k 的幅度归一。
- **为什么重要（vs 标准做法）**：对齐 RMS 的意义非常实际——学习率等超参可以直接沿用 AdamW 已调好的值，不必从头调一遍（这是 Liu et al. 2025/Moonlight 的做法）。QK-Norm 是给 Muon 配的"稳定器"：正交化更新的步子比 AdamW 更均匀且偏大，attention logits（q·k）容易飘，归一化 q/k 就稳住了。
- **前后关联**：0.2 这个数在最后一段成为验收标准（所有 Muon 参数更新 RMS 都要回到 0.2 附近）。

### 12. 参数选择：谁用 Muon、谁用 AdamW（§2.3 Parameter Selection）
> **"Muon updates all two-dimensional matrix parameters except embeddings, the language-model heads, and ViT parameters. ... we retain AdamW for the ViT, as switching to Muon degrades downstream performance."**
- **白话解释**：Muon 只管二维权重矩阵；嵌入层、语言模型输出头、ViT 参数排除在外——这些例外和非矩阵参数（偏置、norm 等）继续用 AdamW。视觉编码器从 AdamW 预训练权重初始化，预训练中也保持 AdamW；试过换 Muon，下游性能变差，所以不换。
- **为什么重要（vs 标准做法）**：这是一条诚实披露的消融式经验。可能的原因（⚠️ 推断，原文未解释）：ViT 权重已在 AdamW 的优化轨迹上收敛，换优化器的"水土不服"会破坏已收敛的解；嵌入/输出头的结构特殊（输出头直接决定 logits 尺度），Moonlight、Kimi K2 等同样把它们留给 AdamW。
- **前后关联**：回应本章开头"stable updates across heterogeneous parameter groups"；ViT 与优化器的分离也让 §2.4.2 的量化策略可以独立于优化器讨论。

### 13. 语义矩阵边界：先拆开、再正交化（§2.3 Semantic Matrix Boundaries）
> **"We separate the QKV projections by head, MLP fc1 into gate and up projections, MTP embedding-hidden fusion projection into embedding projection and hidden projection, and the MSA2 index-query projection by head."**
- **白话解释**：不把整个融合权重矩阵直接拿去正交化，而是先按语义拆成小矩阵（QKV 按注意力头、fc1 拆成 gate/up 两支、MTP 的融合投影拆成 embedding 侧与 hidden 侧、MSA2 的索引 query 按头），每个小矩阵用**自己的尺寸**独立正交化+缩放，再拼回去。
- **为什么重要（vs 标准做法）**：朴素 Muon 对整个矩阵正交化；但 QKV 是异构子矩阵拼的、fc1 是 gate/up 拼的——合并后奇异值谱互相"串味"，√max(m,n) 缩放因子也不再匹配每个子块。按语义块拆，每块的更新 RMS 都能按自己的尺寸对齐 0.2，更新更均匀。
- **前后关联**：MSA2 index-query projection 的存在呼应 §2.1 的索引分支；MTP 融合投影呼应 §2.4.3 的草稿模块——优化器细节与架构细节互相咬合。

### 14. 小奇异值：自研 10 步 NS 调度（§2.3 Small singular values + Figure 5）
> **"Even with 10 Polar Express iterations under TF32, the update RMS in a few early and late layers remains substantially below 0.2. ... The new schedule maps normalized singular values as small as $10^{-5}$ close to 1..."**
- **白话解释**：Muon 的正交化靠牛顿-舒尔茨（NS）多项式迭代把动量矩阵的奇异值"压平"到 1。他们发现即使用 10 步 Polar Express（有收敛保证的 NS 调度），少数头尾层的动量矩阵里有小到 1e-5 的奇异值压不动 → 这些层更新 RMS 远低于 0.2，等于"步子迈不动、学不动"。于是自研一个 10 步 NS 调度，把小奇异值放大到接近 1、同时在 1 附近保持与另两种调度相当的精度（Figure 5：左图看"小 σ 能不能拉到 1"，右图看"1 附近精度有没有变差"）。
- **为什么重要**：这是容易漏掉的"长尾 bug"——不按层统计更新 RMS 就发现不了。放任的话，头尾层实际学习率远低于标称，训练不均衡。与 DeepSeek-V4 混合调度的并列对比是少见的跨厂商工程细节披露；对比图只覆盖奇异值映射本身，"更强下游性能"仍无实验数字支撑（厂商自述）。
- **前后关联**：验收标准就是第 11 块定的 RMS≈0.2；具体调度表在附录 C Table 3（分片 17）。

### 15. 文本路由：无辅助损失的偏置均衡（§2.4.1 Text Routing + 式 9）
> **"For text tokens, M4 uses per-expert routing biases to balance expert loads (Wang et al., 2024). ... The router selects k experts according to the bias-adjusted scores $s_{i,e} + b_{e}$, while the routing weights are computed by renormalizing the bias-free scores..."**
- **白话解释**：文本 token 的 MoE 路由 = DeepSeek 系"无辅助损失的负载均衡"：每个专家有一个偏置 $b_e$，选择时看 $s+b$（谁被选中受偏置影响），但门控权重 $g$ 用**无偏置**的 $s$ 在被选中专家间重归一（式 9）——偏置只管"选谁"，不影响"选中后输出多大"。
- **为什么重要（vs 标准做法）**：经典做法是加辅助负载均衡损失（aux loss），但 aux loss 会与主损失打架、要调权重；偏置方案不动主损失。注意 $g$ 里还有一个全局缩放 $\gamma$（取值见 §2.1，本分片未展开 ⚠️）。
- **前后关联**：$b_e$ 如何更新见下一块；"只统计文本 token"的分离设计见第 17 块——小节标题"Modality-Separated"的"分离"即由此而来。

### 16. 偏置更新：有符号失衡计数器（§2.4.1 第 3 段）
> **"We further regulate the update magnitude of $b_{e}$ using a bounded signed imbalance counter. If the imbalance persists in the same direction across consecutive steps, the counter increases and the update step grows up to a preset cap."**
- **白话解释**：$b_e$ 的更新幅度由一个跨 step 维护的"有符号计数器"调节：失衡朝同一方向持续，计数累加、步长加大（有上限）；一旦方向反转，做一次纠偏更新并把计数清零。
- **为什么重要（vs 标准做法）**：相当于给负载均衡装了个简单控制器——比"每步固定步长"更抗抖动（不会因偶发波动来回震荡），又能在真实持续失衡时加大力度。这是对 Wang et al. 2024 方案的一个增量改造。
- **前后关联**：计数器统计的"负载"只来自文本 token（下一块），模态隔离保证它不被视觉流量带偏。

### 17. 视觉路由：块内专家选择（§2.4.1 Block-Wise Expert Choice + 式 10）
> **"The similarity among visual tokens can cause them to ... concentrate on a small subset of experts, creating expert hotspots... every expert independently selects the $c_{B}$ tokens with the highest bias-free affinity scores."**
- **白话解释**：视觉 token 彼此长得很像，用"token 挑专家"的常规路由会挤进同几个专家形成热点。改成"专家挑 token"（expert-choice）：把连续的视觉 token 划成块 $\mathcal{B}$，每个专家在块内挑自己最想要的 $c_{\mathcal{B}} = \min(\lceil k|\mathcal{B}|/E \rceil, |\mathcal{B}|)$ 个 token（平均每个 token k 份容量，块太小时封顶到块大小），被选中的 (token, 专家) 对按 $s$ 在"选中它的专家们"之间重归一作门控（式 10），没被选中的对门控为 0。
- **为什么重要（vs 标准做法）**：token-choice（标准路由）下专家负载靠"劝"（辅助损失/偏置），expert-choice 下负载靠"数学保证"（每专家恰好 $c_{\mathcal{B}}$ 个）。同时它绕开了 EC 的两个坑：(1) 全局 EC 在自回归模型里有因果泄漏（token 是否被选中取决于排在其后 token 的分数），限定在视觉块内选择就避开了——块内视觉 token 本来就是双向注意力，不存在因果问题（⚠️ 后半句为我的推断）；(2) 热点问题被容量上限直接封死。
- **前后关联**：视觉块的存在依赖 §2.2 的图像边界特殊符号；"长上下文训练时更严重"呼应分片 08 的 1M 训练阶段。

### 18. 模态分离：视觉不进负载统计（§2.4.1 末段）
> **"To prevent visual token distributions from perturbing the text routing state, only text tokens contribute to the expert load statistics that drive the bias update $b_{e}$ and the auxiliary load-balancing loss."**
- **白话解释**：两套路由共用同一批专家，但负载统计（驱动 $b_e$ 更新和辅助损失的信号）只算文本 token；视觉流量不参与。
- **为什么重要**：若视觉 token 混进统计，它的高度相似分布会把为文本调好的路由状态带偏——文本的均衡是为文本分布调的。这就是小节标题"Modality-Separated"的完整含义：**路由机制分开、统计信号分开，只有专家参数共享**。
- **前后关联**：与第 15–17 块合起来构成完整的"分模态 MoE 管线"；也回应 §2.1 引入 MoE 时"谁负责均衡"的悬念。

### 19. QAT 总策略：训练即部署（§2.4.2 第 1 段）
> **"We apply quantization-aware training (QAT) starting from the 1M-token mid-training stage and continuing through SFT and RL. Training forward passes, RL rollouts, and inference deployment share the same quantization scheme..."**
- **白话解释**：从 1M 上下文中训阶段开始（贯穿 SFT、RL），训练前向、RL 采样、线上部署用同一套低精度量化方案，让模型全程"在低精度里练着适应"。
- **为什么重要（vs 标准做法）**：常规流程是 BF16 训练 → 部署时再量化（PTQ），量化损失没人兜底；QAT 让权重在训练中就学会在 FP4/FP8 下保持精度，同时低精度 GEMM 直接省训练与采样的算力/带宽——训练侧省的钱和部署侧省的钱是同一笔。阶段选择也讲究：预训练早期模型变化剧烈，低精度可能伤收敛；中训起模型已相对稳定（⚠️ 阶段选择原因原文未明说，此为推断）。
- **前后关联**：1M 中训阶段=分片 08 的长上下文阶段；RL 采样一致性呼应 RL 章节；部署细节在推理章节（分片 07）兑现。

### 20. 线性层量化：专家 FP4、其他 FP8、反向 BF16（§2.4.2 第 2 段）
> **"Linear transformations in routed MoE experts use block-scaled FP4 quantization. ... Linear layers execute BF16 backward GEMMs using dequantized forward operands."**
- **白话解释**：量化分三档：参数量最大的 routed MoE 专家线性层用 FP4（1D 分块缩放、不做随机 Hadamard 变换）；注意力投影、共享专家等非路由线性层用 FP8；反向 GEMM 用 BF16（基于前向反量化后的操作数）。
- **为什么重要（vs 标准做法）**：把最高压缩（FP4）给参数量占比最大的部分 = 收益最大化；FP8 留给对精度更敏感的注意力通路。Hadamard 变换是低比特量化对付离群值的常用预处理，他们省掉了它（可能因为分块缩放已够、或省算力，⚠️ 原文未说原因）。"缩放+打包融合"避免中间张量反复读写显存，是内核级优化。"BF16 反向"是精度折中：反向梯度对数值误差更敏感，太省会伤稳定性。
- **前后关联**：routed/shared expert 的分工来自 §2.1 的 MoE 结构；FP4/FP8 的选择与下一块稀疏注意力的处理形成完整量化地图。

### 21. 稀疏注意力量化：让选择暴露在量化误差下（§2.4.2 第 3 段）
> **"Both indexer queries and keys undergo block-scaled FP4 quantization. ... exposing sparse selection to index quantization error during training. ... backward reconstructs the probability operand P ... reproducing forward scaling and FP8 rounding."**
- **白话解释**：稀疏注意力（MSA2）的 qkv 用 FP8 E4M3（不分块缩放）；索引器（负责挑"哪些 token 值得精算"）的 q/k 用 FP4，反量化后在 BF16 里算分数——故意让"选哪些 token"这个硬决策在训练时就吃到量化误差。value 的反向更讲究：重算分数与 log-sum-exp、重放缩放统计，把前向 softmax 概率 P 按**前向同样的 FP8 舍入**重建出来，做到前向-反向逐位匹配（Attn-QAT 思路）。
- **为什么重要（vs 标准做法）**：稀疏选择是硬决策，选错=丢信息；如果训练时索引是高精度、部署时是 FP4，选择行为会漂移——把误差提前暴露给模型是最稳的做法。前向-反向精度匹配则解决另一经典失配：反向若用"比前向更精确"的 P，训练/部署仍然不一致。
- **前后关联**：indexer/Main Branch/Index Branch 的结构定义在 §2.1（分片 03）；§2.4.4 的"两分支共享 YaRN 频率"正是为了让索引分数与主分支注意力在位置语义上说同一种语言。

### 22. 草稿模型：先 MTP、后 DSpark（§2.4.3）
> **"We equip M4 with a single multi-token prediction (MTP) module ... to speed up the convergence of the main model. We then replace the MTP module with a five-layer dense DSpark draft model ... the gradients of the DSpark loss are not backpropagated into the main model..."**
- **白话解释**：训练期先挂一个 MTP 模块（预测未来多个 token），帮助主模型收敛（DeepSeek-V3 起验证的技巧）；到 1M 长上下文阶段起，把 MTP 换成一个 5 层 dense 的 DSpark 草稿模型，与主模型同训直到后训练结束；DSpark 的损失**不回传**进主模型，草稿独立优化。
- **为什么重要（vs 标准做法）**：MTP 是"训练加速器"，DSpark 是"推理加速器"——投机解码里小模型快速猜 k 个 token、主模型一次并行验证，能显著降低每 token 解码时延（⚠️ 投机解码用途本节未明说，属背景推断；"draft model"+DeepSeek-V4.1-Flash 谱系强烈指向此用途）。不回传梯度=草稿只学"模仿主模型分布"，其损失绝不会污染主模型表征。草稿从 1M 阶段才开始训：前期序列短、主模型分布剧烈变化，跟训意义小（⚠️ 推断）。
- **前后关联**：MTP 的融合投影在 §2.3 语义拆分里出现过；DSpark 的部署收益在推理章节（分片 07）兑现。

### 23. 位置编码：统一 1D + 部分旋转 + YaRN（§2.4.4）
> **"All text and visual tokens use unified 1D positions ... RoPE applied to a subset of channels ... We omit YaRN's attention temperature scaling because the number of tokens selected by MSA2 does not grow with sequence length."**
- **白话解释**：主干里文本和视觉 token 统一用一维位置编号；RoPE 只作用于每头的部分通道（部分旋转，其余通道"无位置"）。长上下文用 YaRN 重标定旋转频率；但**去掉**了 YaRN 配套的注意力温度缩放——因为 MSA2 选中的 token 数不随序列变长而增长，logits 不会因长度膨胀。主分支与索引分支共用同一套缩放后频率。
- **为什么重要（vs 标准做法）**：部分旋转（部分通道无位置）是 GPT-NeoX 系以来的常见技巧（⚠️ 类比属背景知识）；对多模态的好处是视觉 token 零额外设计——天然获得与文本一致的相对位置。YaRN 的温度缩放本是补偿"序列变长 → attention logits 方差变大"的经验修正，MSA2 的稀疏选择把方差源头掐掉了，于是可以省——这是"架构选择反过来简化训练配方"的协同设计实例。双分支共享频率保证索引分支打分与主分支注意力位置语义一致。
- **前后关联**：呼应 §2.2 末"decoder 1D RoPE across the full sequence"；MSA2 结构见 §2.1（分片 03）；1M 扩展过程在分片 08。

## 📌 小结

- **本节核心贡献**：给"算力受限"在架构侧交出三层答案——(1) **视觉侧**：动态分辨率 + 段内双向注意力 + 入口时间压缩/出口空间压缩的两级 token 压缩（图片 4×、视频 8×），把多模态成本钉死在可控范围；(2) **优化器侧**：Muon 全程主导，配三项适配（对齐 AdamW 的 0.2√max(m,n) 缩放、按语义块拆分正交化、嵌入/输出头/ViT 除外）+ 自研 10 步 NS 调度修掉"头尾层迈不动步"的长尾；(3) **部署侧**：QAT 让训练/RL/部署共用同一套 FP4/FP8 方案，五层 dense 草稿模型接手推理加速且梯度不回传。
- **关键数字/结论**：ViT ≈ 631M（ViT-H 规格）；高宽对齐 28 像素 = 14 patch × 2 merge；段内 ≤4 压缩帧 = 8 采样帧；80 维头 = 26×3 轴旋转 + 2 维不动（式 7）；每 token 覆盖 28×28 区域，图片 4×、视频 8× 缩减（式 8）；Muon 更新缩放 0.2√max(m,n)、目标 RMS≈0.2；NS 调度把 1e-5 量级奇异值拉到 ≈1（Figure 5）；专家选择容量 $c_{\mathcal{B}} = \min(\lceil k|\mathcal{B}|/E \rceil, |\mathcal{B}|)$（式 9/10）；QAT 自 1M 中训阶段贯穿 SFT/RL；草稿模型 = 5 层 dense DSpark，损失不回传主模型。
- **读者带走的一句话**：这一章每个"看起来怪"的设计——分段双向注意力、两段式 token 压缩、按语义块正交化、按模态分开做负载均衡、故意让稀疏选择吃量化误差——都是同一个决策函数的输出：**在算力预算内，把钱花在对最终能力最有效的地方**。
