# 11 · 多教师蒸馏 MOPD（6.3. Multi-Teacher On-Policy Distillation）

> 🔗 **全文定位**：本节兑现 6.2.1 埋下的伏笔——"所有专家策略最终要合并成单一统一模型"。6.2 用 28 条领域专家轨道把各领域的**上限**尽量抬高，本节用多教师 on-policy 蒸馏（MOPD）把这些专家的成果**低成本地装回**一个统一模型：学生自己采样轨迹，对应领域的专家只批改、不生成。本节开头就点名 MOPD "可以直接跑在 Forge（6.4）上"，为下一节的基建章节引流；结尾"合并模型是下一轮迭代的更强基座"则揭示整条后训练流水线是个可迭代的飞轮。它也是全文"算力受限下的模型-系统协同设计"叙事的又一落点：sampled-token supervision、分阶段视野扩展、专家只做前向打分——每一步设计都在省算力。

## 📖 本节导读

本节讲 M4 如何把 6.2 练出的几十个领域专家"合并"成一个模型。核心机制一句话：**学生按当前策略自己采样轨迹（这就是 on-policy），对应领域的专家在学生的上下文里给同样的 token 打分，两者的 log 概率差经截断后就是逐 token 的稠密训练信号**，再套用 6.2 的 CISPO 目标直接更新学生。三个实际挑战各配一节对策：专家路由与混合配比（6.3.2）、优化稳定性——把 Muon 动量系数 β 从 0.95 降到 0.80 并给出数学解释（6.3.3）、分阶段视野扩展——先只训轨迹前缀，用 10–15% 的 GPU 时关掉八成与专家的差距（6.3.4），最后由自适应多阶段工作流统一调度、专家可中途热插拔（6.3.5）。带着三个问题去读：**蒸馏和 RL 到底什么关系、怎么分工？为什么要"多个教师 + 路由"而不是一个大教师？"on-policy"在这里到底指什么、带来什么好处和代价？**

## 🧰 背景铺底：蒸馏 vs RL 最小知识包（先读这个再看原文）

原文默认你懂蒸馏黑话，这里先把概念铺平（均为领域通用背景知识，非本节原文内容）：

- **知识蒸馏（knowledge distillation）**：让"学生"模型去模仿"教师"模型的知识/行为。经典做法是**离线蒸馏**——教师在固定数据上生成/标注，学生照抄做 SFT 式训练。痛点：学生训练时见到的状态分布来自教师（或旧数据），部署后学生自己走出的分布与之错配（exposure bias，"教师的世界我到不了"）。
- **On-policy 蒸馏**：反过来——**学生自己采样，教师当面批改**。学生在自己真正会走到的状态上，逐 token 询问教师"你会给我这个 token 多少概率"，按分歧更新自己。论文引用的 Agarwal et al., 2024（GKD）就是这一方向的代表性工作；本节把它推到"几十个领域教师"的规模。
- **RL（6.2）vs 蒸馏的分工**（⚠️ 此分工表述为我的归纳，原文未如此明说，但与 6.2/6.3 的结构完全一致）：
  - RL：奖励来自**环境结果**（测试通过与否），信号**稀疏**（一条轨迹一个分）、训练贵且不稳，但**上限高**——能超越任何教师数据、发现新行为；
  - 蒸馏：信号**稠密**（每个 token 都有反馈）、训练便宜稳定收敛快，但**上限受教师封顶**——学生最多学到教师会的。
  - M4 的组合拳：**RL 负责把各领域上限打上去（6.2），蒸馏负责把上限便宜地搬下来、合并进一个模型（6.3）**。
- **"on-policy"在本节的三层含义**：①数据由当前学生策略生成（不是固定数据集、不是教师生成）；②教师在**学生的上下文**里评分（不是让学生在教师的上下文里模仿教师的动作）；③代价——学生每更新一步数据分布就漂移一次（异步 rollout），优化动态因此特殊（6.3.3 的 β 问题），轨迹尾部还会漂出专家的舒适区（6.3.4 的 OOD 问题）。

## 📄 校对后原文

> 校对说明：本分片无"句子被误判为标题"的伪标题问题；无表格；两条图表引用（Figure 18、Figure 19 的 images/...）与全部 LaTeX 公式**原样保留**（含 MinerU 排版空格）；MinerU 的零散断行已按逻辑重新分段；每段英文前加中文小标题。Figure 18 的图在原 PDF 中排在 6.3.2 区块（正文在 6.3.3 引用它），保留原位。

### 6.3. Multi-Teacher On-Policy Distillation

**【开场：28 个专家练完了，怎么装回一个模型？】**

After training a portfolio of domain-specialized experts, we use multi-teacher on-policy distillation (MOPD) (Agarwal et al., 2024; LLM-Core Xiaomi, 2026; Ma et al., 2026) to consolidate their capabilities into a single model. **In MOPD, the student generates trajectories on-policy, while the corresponding domain expert serves as a teacher by scoring the same sampled actions under the same interaction context.** Using this log-probability gap as a dense token-level signal allows MOPD to run directly on Forge (Section 6.4) and rapidly integrate expert models trained with distinct RL recipes. **At low training cost, the consolidated model matches expert performance and even surpasses individual experts in several domains, serving as a stronger base for the next iteration.**

**【三大挑战：异构性、长轨迹、多教师不稳定】**

Scaling this procedure to a large and heterogeneous expert portfolio presents three practical challenges. First, domains and reasoning-effort levels differ substantially in learning difficulty, trajectory length, and token consumption, requiring explicit expert routing and careful control of the training mixture. Second, long-horizon trajectories are expensive to generate, score, and optimize, while their most informative supervision may occur at different stages of interaction. Third, simultaneous supervision from multiple experts can produce unstable optimization dynamics, including oscillations in the expert–student log-probability gap.

**【本节路线图】**

We first introduce the base MOPD recipe in Section 6.3.1. Section 6.3.2 describes how we route examples to specialized experts and balance their training contributions. Section 6.3.3 presents the techniques used to stabilize MOPD training, while Section 6.3.4 introduces staged horizon expansion for efficient long-context consolidation. Finally, Section 6.3.5 summarizes the adaptive workflow that coordinates these components throughout training.

#### 6.3.1. Base MOPD Recipe

**【配方核心：学生采样轨迹，专家在同一上下文里给同样的 token 打分】**

MOPD uses sampled-token supervision on student-generated trajectories. The student first samples trajectories $\{y_i\}_{i=1}^G \sim \pi_{\text{roll}}(\cdot | x)$. For a sample from domain $d$ , the corresponding expert $E_d$ evaluates the same sampled tokens under the same contexts $(x, y_{<t})$ , which include the prompt, previous model outputs, tool responses, and environment observations. We first compute the raw expert-student log-probability gap

$$
\Delta_ {t} ^ {(d)} = \log \pi_ {E _ {d}} (y _ {t} | x, y _ {<   t}) - \log \pi_ {\mathrm{roll}} (y _ {t} | x, y _ {<   t}).\tag{32}
$$

**【把 gap 截断成蒸馏优势】**

The token-level distillation advantage is obtained by clipping this gap:

$$
A _ {t} ^ {(d)} = \mathrm{clip} \left(\Delta_ {t} ^ {(d)}, - c _ {A} ^ {-}, c _ {A} ^ {+}\right),\tag{33}
$$

where $c_{A}^{-} > 0$ and $c_{A}^{+} > 0$ are fixed hyperparameters controlling the lower and upper clipping bounds, respectively. **Clipping prevents a small number of tokens with unusually large expert–student discrepancies from dominating the update.** Apart from this clipping operation, the log-probability gap is used without normalization or centering.

**【训练目标：CISPO 换个优势信号即可】**

**The base recipe does not require the expert to generate trajectories, produce full-vocabulary logits, or combine the distillation signal with an outcome-based task advantage.** We optimize the clipped token-level advantage using CISPO (MiniMax, 2025):

$$
\mathcal {L} _ {\mathrm{MOPD}} (\theta) = - \mathbb {E} _ {x, \{y _ {i} \} _ {i = 1} ^ {G} \sim \pi_ {\mathrm{roll}} (\cdot | x)} \left[ \frac {1}{\sum_ {i = 1} ^ {G} | y _ {i} |} \sum_ {i = 1} ^ {G} \sum_ {t = 1} ^ {| y _ {i} |} \operatorname{sg} \left[ \min \left(r _ {i, t} (\theta), c\right) \right] A _ {i, t} ^ {(d)} \log \pi_ {\theta} (y _ {i, t} \mid x, y _ {i, <   t}) \right],\tag{34}
$$

where $r_{i,t}(\theta)$ and c are defined as in Equations 21 and 22. That is, MOPD minimizes the negative CISPO objective with the task advantage replaced by the clipped distillation advantage $A_{i,t}^{(d)}$ . This one-sided cap limits large importance weights without imposing a lower clipping bound.

**【sampled-token supervision：可扩展性的命门】**

**Sampled-token supervision is central to MOPD's scalability.** It avoids expert rollout, which would require every expert to operate a separate environment fleet, and avoids materializing or communicating a vocabulary-sized expert distribution. **Frozen experts instead score completed student trajectories through batched prefill.** This allows experts to improve the student on states that the student itself visits while providing a measurable convergence signal at the token, domain, and reasoning-effort levels.

#### 6.3.2. Expert Routing and Mixture Balancing

**【路由：每个样本只有一个老师】**

Each training example is routed to the expert associated with its domain, and only that expert scores the student trajectory. A sampling weight determines how frequently each domain is selected for rollout. Within each domain, the proportions of different reasoning effort levels are configured separately. **Importantly, sampling frequency does not directly determine a domain's influence on optimization.** Environment failures, expert scoring failures, truncation, and sample filtering can all reduce the number of trajectories that reach training. **Under token level aggregation, domains with longer retained trajectories also contribute more valid training tokens, even when trajectory counts are balanced.**

![](images/a2401abbaaf8b2ff666f1e1cb5500edcc5d20cddb7f19b7cbc8adbcd5200ced0.jpg)  
Figure 18 | Mean expert-student log-probability gap during MOPD under different Muon momentum coefficients $\beta$ . A large momentum ( $\beta = 0.95$ ) causes a sharp early drop and converges to a worse plateau, whereas $\beta = 0.80$ recovers rapidly and reaches a much smaller steady-state gap. Reducing $\beta$ further to 0.50 brings no additional gain in the final plateau.

**【准入权重怎么定：看专家三个指标 + 学生吸收难度】**

We set the entry weight of each domain based on four signals. The first three characterize the corresponding expert, including its improvement on its own domain, its OOD performance, and its token efficiency. The fourth measures how much gradient budget the student requires to acquire the target capability. **A valuable expert whose capability is difficult for the student to absorb may require a larger share of training tokens. By contrast, an expert whose capability transfers quickly and reliably should not consume unnecessary gradient budget.**

#### 6.3.3. Optimization and Training Stability in MOPD

**【监控仪表盘：token/领域/档位三层的 gap；Muon β 要调小】**

We track optimization dynamics in MOPD through the expert-student log-probability gap $\Delta_t^{(d)}$ in Equation 32 at the token, domain, and reasoning effort levels. Unlike SFT on a fixed offline dataset, **MOPD optimizes against a shifting distribution produced by asynchronous student rollouts. On-policy RL updates are also much more selective, so many parameter matrices and singular directions carry little task signal and should ideally remain close to the SFT initialization.** In this regime, we find that the default Muon momentum coefficient $\beta = 0.95$ can produce severe early overshoot and a lower steady-state ceiling, which we address by reducing $\beta$ to 0.80.

**【Muon 的更新"只保方向不保大小"——所以信号质量体现在方向结构上】**

Muon normalizes the Nesterov-adjusted momentum matrix (Nesterov, 1983) and drives active singular values toward unity through Newton–Schulz iterations (Jordan et al., 2024; Liu et al., 2025), fixing the overall update scale at each step. Consequently, signal quality is reflected primarily in the update's directional structure rather than its raw magnitude. Conceptually, for a given weight matrix, the stochastic gradient at optimizer step s can be written as

$$
g _ {s} = \mu_ {s} ^ {\mathrm{signal}} + \mu_ {s} ^ {\mathrm{bias}} + \xi_ {s},\tag{35}
$$

where $\mu_{s}^{signal}$ is the shifting learning signal, $\mu_{s}^{bias}$ captures weak systematic operator or engineering bias, and $\xi_{s}$ is zero-mean sampling noise. This structure explains two failure modes of large momentum.

**【失败模式一：噪声压太狠，弱偏置被放大成"集体漂移"】**

First, $\beta = 0.95$ suppresses isotropic sampling variance too aggressively. Lowering this noise floor in a normalized update allows weak persistent biases $\mu_{s}^{bias}$ along otherwise neutral directions to stand out and be amplified by Newton–Schulz into coherent parameter drift. On noise-dominated matrices, although smaller momentum increases instantaneous directional noise, it reduces temporal correlation between successive normalized updates, resulting in greater step-to-step cancellation and less cumulative random-walk displacement. **Lowering $\beta$ from 0.95 to 0.80 predicts a 100-step pure-noise displacement ratio of $0.466\times$ , closely matching the $0.464\times$ ratio measured across all 64 router layers in our MOPD runs.**

**【失败模式二：大动量撞上异步 rollout 的滞后——过冲了很难回头】**

Second, large momentum compounds the lag of asynchronous rollouts when the student policy is changing rapidly. Unlike offline supervised learning, where overshooting an optimum generates a direct restoring gradient, **overshoot in on-policy distillation can be difficult to reverse. Once excess inertia pushes the student into a degraded rollout regime or perturbs domain-irrelevant parameters, the experts only score the student's newly visited states and provide weak corrective signal elsewhere.** As shown in Figure 18, the $\beta = 0.95$ run experiences a sharp early drop in the mean log-probability gap and settles near $-0.060$ , failing to reach the $-0.048$ plateau achieved with $\beta = 0.80$ .

**【为什么 β=0.80 就够"短记忆"：Nesterov lookahead 的数学（式 36）】**

Notably, $\beta = 0.80$ already makes the Muon update substantially less persistent than standard momentum at the same nominal $\beta$ , because Muon applies Nesterov lookahead before orthogonalization. With momentum $m_{s} = \beta m_{s-1} + (1 - \beta) g_{s}$ , the orthogonalized update is computed from

$$
u _ {s} = (1 - \beta) g _ {s} + \beta m _ {s} = (1 - \beta^ {2}) g _ {s} + \beta^ {2} m _ {s - 1}.\tag{36}
$$

**The current gradient therefore receives linear weight $1 - \beta^{2}$ rather than $1 - \beta$ . At $\beta = 0.80$ , $g_{s}$ already carries 36% of the linear weight and 74% of the variance energy, leaving a short effective memory that largely eliminates the inertia-induced overshoot and drift seen at $\beta = 0.95$ while preserving basic variance smoothing.** Consequently, reducing $\beta$ further to 0.50—even though it raises the current-step variance share to 96.4%—yields no additional gain in the converged gap: as shown in Figure 18, $\beta = 0.80$ and $\beta = 0.50$ reach essentially the same plateau.

#### 6.3.4. Efficient MOPD through Staged Horizon Expansion

**【先训前缀：三个动机】**

We adopt staged horizon expansion in MOPD, beginning training on a truncated trajectory prefix for both student rollouts and expert scoring (Wang et al., 2026). Three considerations motivate this design. **First, in long-horizon tasks, the log-probability gap between the expert and the student is concentrated in the early steps**, where the student's context remains closely aligned with states the expert itself would visit and the expert's predictions are well calibrated. Learning this initial segment already recovers the bulk of the expert's performance in most settings. **Second, because MOPD samples trajectories from the student while scoring tokens under the student's interaction context, minor deviations in actions and environment outputs accumulate across turns, causing later contexts to drift increasingly out of distribution (OOD) for the expert.** On these drifted tails, the expert's log probabilities become unreliable, introducing systematic context bias rather than zero-mean noise. Under token-level aggregation, training on full trajectories from the outset allows these biased tail tokens to dominate the gradient signal, diluting clean updates from early steps and plateauing the student's performance prematurely. **Third, truncating rollouts avoids noisy long-tail generation and shortens sequence lengths across rollout, expert prefill, and optimization, packing significantly more updates into each GPU hour instead of spending most compute on unreliable tails.**

**【什么时候扩视野：专家的能力长在"结尾"】**

Once the prefix stage converges, we assess each domain to determine whether an extended training horizon is warranted. **Horizon extension is typically required when the expert relies on structured behaviors near the end of a trajectory, such as final checks or verification.** Since the student has already mastered the earlier portion of the trajectory, longer rollouts remain better aligned with the expert's distribution, and continued training at the expanded horizon quickly approaches the expert's performance in relatively few steps.

![](images/ae6a0116976dc9ecd6f88fc82cd6294235c40d7a1608a3f155e831527f595123.jpg)  
Figure 19 | Staged horizon expansion versus full-length MOPD on three representative benchmarks: DeepSWE v1.1, ProgramBench, and AutomationBench. Vertical dotted lines mark horizon expansions, and horizontal dash-dotted lines indicate domain expert performance. Staged expansion closes most of the gap during the initial prefix stage and approaches or slightly exceeds the expert ceiling using only a fraction of the GPU hours required by full-length training.

**【图 19 的数字账：两成算力关八成差距】**

Figure 19 compares staged horizon expansion with full-length training from the start on three representative benchmarks: DeepSWE v1.1 (Huang et al., 2026), ProgramBench (Yang et al., 2026), and AutomationBench (Shepard and Salimans, 2026). **Before the first horizon expansion, the prefix stage already closes roughly 80% or more of the gap to the expert across these benchmarks while using roughly 10% to 15% of the GPU hours required for full-length training.** Subsequent horizon expansions recover the remaining tail behaviors and bring the student close to or slightly above the domain expert within 40% of the full-length budget. In contrast, full-length training improves much more slowly and remains below the expert ceiling on DeepSWE v1.1 and ProgramBench, even after consuming more than 2.5× the compute used by staged expansion.

#### 6.3.5. Adaptive MOPD Workflow

**【自适应多阶段工作流：专家可以中途换人，合并不用推倒重来】**

Building on staged horizon expansion, we run MOPD as an adaptive multi-stage workflow rather than a single run with a fixed configuration. At the start of each stage, we select the student initialization, the set of active domain experts, the training data, the training horizon, and the domain sampling weights based on the capabilities that remain to be consolidated. During training, we monitor benchmark performance, log-probability gaps to the experts, trajectory retention rates, and effective training token shares across domains. These signals guide stage transitions, where we refresh the data mixture, adjust sampling weights, extend the training horizon, and refine optimization settings. **Because experts participate only through forward token scoring, newly trained or upgraded domain experts can also be added or swapped in across stages as independent RL tracks progress, without restarting consolidation from scratch.** This iterative workflow allows the consolidation strategy to evolve alongside both the student and the expert portfolio, avoiding a fixed mixture or training schedule that may be inefficient across heterogeneous domains.

## 🔑 术语注释（逐词）

| 术语 | 白话解释 | 在本文中的意义 |
|---|---|---|
| 蒸馏（Distillation） | 让学生模型模仿教师模型的知识/行为 | 本节主题：把领域专家的能力合并进一个学生 |
| 离线蒸馏（offline distillation） | （背景）教师在固定数据上生成/标注，学生照抄 | MOPD 的对照面：分布错配、信号受数据集限制 |
| On-policy distillation | 学生自己采样轨迹、教师逐 token 批改的蒸馏范式 | MOPD 的核心范式；论文引 Agarwal et al., 2024（GKD）为源头工作 |
| MOPD（Multi-Teacher On-Policy Distillation） | 多教师 on-policy 蒸馏：多个领域专家同时当老师，按领域路由批改 | 6.2.1 预告的 "Scale-In MOPD" 合并阶段就是它（⚠️ 6.3 正文未复用 "Scale-In" 一名，对应关系为合理推断） |
| multi-teacher（多教师） | 不止一个教师模型，每个领域一个专家当老师 | 回应 6.2 的 28 专家组合；路由保证"谁的地盘谁批卷" |
| student（学生模型） | 被合并训练的统一模型 | MOPD 里采样轨迹、被更新的一方 |
| teacher / domain expert（教师/领域专家） | 6.2 训出的领域特化模型；⚠️ 不是 MoE 里的专家 FFN | 冻结参数，只做前向打分 |
| on-policy | 数据由当前策略自己生成 | 本节核心概念；三层含义见"背景铺底" |
| trajectory（轨迹 y） | 学生在环境里完整跑一遍的记录：读题→思考→调工具→交付 | 蒸馏的原料；式(32) 的 y |
| π_roll | 采样轨迹用的（学生）策略 | 式(32)(34) 的采样来源 |
| interaction context（交互上下文 (x, y_<t)） | 打分时看到的全部上文：提示词、模型历史输出、工具返回、环境观测 | "同一上下文"是 on-policy 批改的关键 |
| log-probability gap（对数概率差 Δ） | 专家与学生给同一 token 的 log 概率之差（式32） | 蒸馏信号的原始形态；也是训练稳定性的监控仪表 |
| dense token-level signal | 每个 token 都有反馈的稠密信号 | 与 RL 的稀疏结果奖励相对；蒸馏"保效率"的来源 |
| distillation advantage（蒸馏优势 A^{(d)}） | gap 截断后的逐 token 优势（式33） | 代入 CISPO 替换任务优势 |
| clip（截断，c_A^- / c_A^+） | 把 gap 限制在固定上下界内 | 防分歧异常大的 token 主导更新；与 6.2 CISPO 的 clip 同思想 |
| normalization / centering（归一化/中心化） | 对信号做均值/尺度校准 | 本配方明确不做——gap 原始尺度直接用 |
| sampled-token supervision | 只对"学生实际采到的 token"打分监督 | 可扩展性的命门：不用全词表、不用教师生成 |
| full-vocabulary logits | 整个词表的概率分布 | 明确不需要——省通信与显存 |
| batched prefill | 把整条轨迹一次性前向读入、顺路打分 | 教师的全部工作量：一次 prefill |
| expert rollout / environment fleet | 教师自己下场生成轨迹 / 为此配一套环境集群 | 明确避免——几十个专家各配一套环境不可承受 |
| CISPO | 6.2.2 的 RL 算法（式21/22） | 式(34) 原样复用，只换优势来源 |
| importance ratio r_{i,t}(θ) | 新旧策略对同一 token 的概率比（式22） | 式(34) 中的 r；比值过大要截断 |
| one-sided cap（单侧上限 c） | 重要性比值只设上限、不设下限 | 防大比值 token 劫持更新 |
| stop-gradient（sg[·]） | 截断梯度流动，把表达式当常数系数 | 式(34) 中被截断的权重不参与求导 |
| outcome-based task advantage | 基于"任务做没做成"的优势信号 | 基础配方明确不与之混合——纯蒸馏信号 |
| Forge | 6.4 的后训练基建框架 | "MOPD 可直接跑在 Forge 上"——本节给 6.4 引流的伏笔 |
| expert routing（专家路由） | 每条样本只交给所属领域的专家打分 | 多教师协作的前提：防跨领域信号污染 |
| sampling weight（采样权重） | 各领域被抽中做 rollout 的频率 | 注意：频率 ≠ 影响力（见 token-level aggregation） |
| mixture balancing / entry weight | 领域实际训练贡献的控制 / 准入权重 | 四信号：专家本域提升、OOD 表现、token 效率 + 学生梯度预算 |
| OOD（out-of-distribution） | 分布外：上下文漂到教师没见过的区域 | 6.3.4 尾部失真的根源；也是准入权重的评估维度 |
| token efficiency（token 效率） | 专家完成任务的 token 消耗水平 | 准入权重信号之三 |
| gradient budget（梯度预算） | 学生吸收某能力所需的训练量 | 第四信号：难消化的好教师多排课 |
| reasoning-effort levels | 6.2.3 引入的思考档位（标量 b） | 领域内档位配比单独配置；gap 也按档位监控 |
| trajectory retention rate（轨迹留存率） | 轨迹存活到训练的比率 | 环境故障/截断/过滤都会损耗它；6.3.5 的监控项 |
| token-level aggregation | 按 token 数聚合梯度 | 长轨迹天然权重大——配比漂移的机制 |
| SFT | 监督微调：固定离线数据集上的模仿训练 | 对照面：MOPD 的数据分布是漂移的 |
| shifting distribution / asynchronous rollouts | 学生边训边采、数据分布持续漂移 | on-policy 优化动态特殊性的来源 |
| selective updates（选择性更新） | RL 式更新只触动少数真正携带任务信号的方向 | "多数参数应留在 SFT 初始化附近"的依据 |
| Muon | 对二维权重矩阵做正交化更新的优化器（6.2.2 同款） | 本节调的是它的动量系数 β |
| momentum coefficient β | 动量的指数衰减系数；越大记忆越长 | 默认 0.95 在 on-policy 蒸馏里过冲 → 降到 0.80 |
| Nesterov momentum / lookahead | 先"看一眼"未来梯度再更新的动量变式（1983） | Muon 在正交化前做 lookahead → 当前梯度权重变成 1-β²（式36） |
| Newton–Schulz iterations | 近似矩阵正交化的迭代算法 | 把活跃奇异值推向 1 → 更新大小固定、方向承载信息 |
| singular values / directions（奇异值/方向） | 矩阵的谱结构与对应方向 | "中性方向上的漂移"的单位；RL 更新里多数方向无信号 |
| isotropic sampling variance | 各方向均匀的采样噪声 | β=0.95 把它压太狠 → 弱偏置露头（失败模式一） |
| systematic bias（μ^bias） | 弱但持续的系统性偏置（优化器/工程偏差） | 被 Newton–Schulz 放大成连贯参数漂移的元凶 |
| zero-mean noise（ξ_s） | 零均值采样噪声 | 适度噪声是弱偏置的掩蔽物 |
| random-walk displacement（随机游走位移） | 纯噪声下参数累计游走的位移量 | β 0.95→0.80 预测 0.466× vs 实测 0.464× |
| router layers（64 层） | MoE 的路由层（第 2 章架构） | 实测位移比的统计对象（64 个 router 层） |
| degraded rollout regime（退化 rollout 区） | 学生被惯性推进"乱采轨迹"的状态 | 过冲难回头的机制（失败模式二） |
| steady-state gap（稳态 gap） | 收敛后平均 gap 的平台值 | -0.060（β=0.95） vs -0.048（β=0.80） |
| variance energy / linear weight | 论文对更新中方差占比/线性权重的口径 | β=0.80：当前梯度 36% 线性权重 / 74% 方差能量 |
| staged horizon expansion（分阶段视野扩展） | 先训截断前缀、收敛后再逐步扩长 | 10–15% GPU 时关 ≥80% 差距；40% 预算近/超专家 |
| horizon（视野） | 一次 rollout 的轨迹长度上限 | 与 6.2.4 的 horizon mixing 共享此概念 |
| trajectory prefix（轨迹前缀） | 截断保留的前段 | 专家打得准的区间；训练从这开始 |
| context drift（上下文漂移） | 动作/环境输出的小偏差逐轮累积 | 尾部上下文对专家 OOD → 打分系统性失真 |
| systematic context bias vs zero-mean noise | 有毒的系统性偏置 vs 良性的零均值噪声 | 尾部 token 属于前者——必须少训甚至不训 |
| GPU hours（GPU 时） | GPU×小时的算力计量 | 图 19 效率对比的单位 |
| DeepSWE v1.1 / ProgramBench / AutomationBench | 编码/程序/自动化 agent 基准 | 图 19 的三个评测基准（与 6.2.5 图 17 重合） |
| adaptive MOPD workflow（自适应工作流） | 多阶段自适应调度：每阶段重选专家集/数据/视野/权重 | 把合并从"一次运行"变成"持续演化的流程" |
| forward token scoring（前向打分） | 专家只做一次前向、输出采样 token 的 log 概率 | 专家可中途热插拔的根本原因 |
| expert hot-swap（专家热切换） | 训练中途加入/替换教师模型 | 本节提出可行性，6.4.1 的秒级切换把它落地 |

## ✍️ 逐段解读

### ① 6.3 开场 · MOPD 在流水线中的位置：RL 提上限、蒸馏做合并
> 原文关键句："At low training cost, the consolidated model matches expert performance and even surpasses individual experts in several domains, serving as a stronger base for the next iteration."
- **白话解释**：6.2 练出的 28 个领域专家各管一摊，MOPD 把他们的能力蒸馏进一个学生。机制一句话：学生自己采样轨迹（on-policy），对应领域的专家在**同样的上下文**里给**同样的 token**打分，log 概率差就是逐 token 的稠密监督。
- **为什么重要**：这就是"蒸馏 vs RL 的分工"的原文落点——RL 用稀疏的环境奖励把各领域上限打高（贵但能超越数据），蒸馏用稠密的教师打分把成果便宜地搬运合并（便宜但受教师封顶）。合并模型"追平专家、部分领域反超"说明多教师互补有增益；"更强基座"说明这套流水线可迭代——练完合并，合并完再当下一轮的起点。
- **前后关联**：兑现 6.2.1 的伏笔（"consolidated into a single unified model in the Scale-In MOPD stage"，本节即该合并阶段）；"runs directly on Forge (Section 6.4)"给下一节引流；⚠️ "surpasses in several domains" 未给具体领域与数值（厂商自述）。

### ② 6.3 · 三大挑战 → 本节结构
> 原文关键句："domains and reasoning-effort levels differ substantially in learning difficulty, trajectory length, and token consumption, requiring explicit expert routing and careful control of the training mixture."
- **白话解释**：把蒸馏从玩具规模推到"几十个教师"的规模会撞三堵墙：①各领域难度/轨迹长度/token 消耗天差地别 → 要路由 + 配比控制；②长轨迹贵，而且有用的监督藏在交互的不同阶段 → 要省着训；③多个教师同时施教 → 优化不稳（expert–student gap 震荡）。
- **为什么重要**：这三堵墙正好对应 6.3.2 / 6.3.4 / 6.3.3——先记住问题清单，后面读起来有地图。
- **前后关联**：6.3.2 解 ①，6.3.3 解 ③，6.3.4 解 ②，6.3.5 把三者拧成一个工作流。

### ③ 6.3.1 · "on-policy" 的确切含义（式 32）
> 原文关键句："the student generates trajectories on-policy, while the corresponding domain expert serves as a teacher by scoring the same sampled actions under the same interaction context."
- **白话解释**：式(32)：Δ = 专家给这个 token 的 log 概率 − 学生自己给这个 token 的 log 概率，在同一个上下文 (x, y_<t)（含提示词、模型历史输出、工具返回、环境观测）里算。on-policy = **数据由当前学生自己生成；教师不写一个字，只批改学生自己写的"作业"**。
- **为什么重要**：本节最核心的概念。经典蒸馏是"学生抄教师的作业"（离线、固定数据，分布错配）；MOPD 是"教师当面批改学生自己写的作业"——学生学的全是自己真正会走到的状态，没有分布错配；教师也只需读卷打分，不用自己下场做题。
- **前后关联**："教师只打分不生成"是 6.3.1 可扩展性的根、6.4 Expert Nodes 设计的前提；"在学生上下文里评分"埋下 6.3.4 尾部 OOD 的隐患。

### ④ 6.3.1 · 把 gap 截断成蒸馏优势（式 33）
> 原文关键句："Clipping prevents a small number of tokens with unusually large expert–student discrepancies from dominating the update."
- **白话解释**：把 gap 硬截到 [-c_A^-, c_A^+] 区间当优势 A：专家比学生更偏爱的 token → 正优势 → 加大概率；专家觉得不行的 token → 负优势 → 压低概率。除截断外不做归一化/中心化，gap 原始值直接用。
- **为什么重要**：逐 token 稠密信号 + 一次简单截断 = 便宜且稳；截断防的是"个别分歧巨大的 token 一家独大"。⚠️ 原文只说"不做归一化/中心化"，未解释为何 gap 原始尺度可直接用（此处作者默认 gap 自带信息量，为我的推断）。
- **前后关联**：与 6.2 CISPO 的 clip 思想同源（防劫持）；A 将代入式(34) 当优势。

### ⑤ 6.3.1 · 目标函数 = CISPO 换个信号源（式 34）
> 原文关键句："MOPD minimizes the negative CISPO objective with the task advantage replaced by the clipped distillation advantage."
- **白话解释**：式(34) 就是 6.2 的 CISPO 目标（式21/22）把任务优势 A 换成蒸馏优势 A^{(d)}——重要性比值 r、单侧上限 c、stop-gradient、按总 token 归一化全部原样复用。
- **为什么重要**：工程上的聪明之处：不发明新算法，只换信号源。RL 与蒸馏共用同一套训练机器（同一个 trainer、同一套代码），切换成本≈0——这也直接解释了为什么 MOPD "runs directly on Forge"。
- **前后关联**：直接复用 6.2.2 的式(21)(22)；"one-sided cap"与 6.2.2 的描述一致。

### ⑥ 6.3.1 · 为什么不需要专家生成、不需要全词表 logits
> 原文关键句："It avoids expert rollout, which would require every expert to operate a separate environment fleet, and avoids materializing or communicating a vocabulary-sized expert distribution."
- **白话解释**：两个"不需要"省了大钱：①教师不用生成轨迹——否则几十个专家每个都得配一套环境集群（工具沙箱、浏览器……）；②教师不用输出全词表分布——只需对学生采中的那些 token 算 log 概率，通信量从"词表大小×序列长"降到"序列长"。教师的全部工作 = 对完成的轨迹做一次 batched prefill。
- **为什么重要**：这是"多教师"在经济上可行的前提——教师只批卷不下场，稠密信号 + 便宜打分 = 效率来源；也是本节标题里 "on-policy" 相对传统蒸馏的最大工程红利。
- **前后关联**："token、domain、reasoning-effort 三层收敛信号"预告 6.3.3 的监控仪表盘；教师侧的算力形态（批量 prefill、可时间复用）正是 6.4.1 Expert Nodes + 秒级热切换的设计输入。

### ⑦ 6.3.2 · 路由：一个样本只有一个老师
> 原文关键句："Each training example is routed to the expert associated with its domain, and only that expert scores the student trajectory."
- **白话解释**：每条样本路由到它所属领域的专家，只有这位专家打分；每个领域被抽中 rollout 的频率由采样权重决定，领域内 reasoning-effort 档位配比单独配置。
- **为什么重要**：回答"为什么要多教师 + 路由混合"：专家是领域特化的（6.2 分轨的目的就是不串味），让编码专家批财务卷 = 让外语老师改数学题，信号是噪声甚至有害。路由保证"谁的地盘谁批卷"。⚠️ 原文未讨论"多教师加权联合打分"等替代方案，从分轨动机反推，逐领域单独打分是自然选择（此处为我的推断）。
- **前后关联**：分工逻辑呼应 6.2.1 分轨动机；档位配比呼应 6.2.3 的 reasoning-effort 控制。

### ⑧ 6.3.2 · 采样频率 ≠ 影响力（隐性配比漂移）
> 原文关键句："sampling frequency does not directly determine a domain's influence on optimization... domains with longer retained trajectories also contribute more valid training tokens, even when trajectory counts are balanced."
- **白话解释**：给某领域 30% 采样配额，不代表它占 30% 梯度——环境故障、专家打分失败、截断、样本过滤都会让轨迹半路夭折；而且按 token 聚合时，长轨迹天然贡献更多有效 token。配比会悄悄漂移。
- **为什么重要**：所有"按 token 训练"的多任务系统的通病：**计数平衡 ≠ token 平衡 ≠ 梯度平衡**。不监控这个，混合就在你看不见的地方漂。
- **前后关联**：引出下一单元"准入权重"的四个信号；6.3.5 监控的 "effective training token shares" 就是治这个的仪表。

### ⑨ 6.3.2 · 准入权重的四个信号
> 原文关键句："A valuable expert whose capability is difficult for the student to absorb may require a larger share of training tokens. By contrast, an expert whose capability transfers quickly and reliably should not consume unnecessary gradient budget."
- **白话解释**：每个领域的准入权重看四个信号：教师侧三个——本领域提升幅度、OOD 表现（泛化）、token 效率；学生侧一个——吸收这个能力需要多少梯度预算。难消化的好老师多排课，一学就会的老师别浪费课时。
- **为什么重要**：把"课程表"变成显式优化对象——配比不是拍脑袋的静态超参，而是由师生双方状态共同决定的动态量。
- **前后关联**：教师侧三个指标都是 6.2 RL 轨道的产出；这些权重在 6.3.5 的阶段切换里持续调整。

### ⑩ 6.3.3 · on-policy 蒸馏的优化动态为什么特殊
> 原文关键句："Unlike SFT on a fixed offline dataset, MOPD optimizes against a shifting distribution produced by asynchronous student rollouts. On-policy RL updates are also much more selective, so many parameter matrices and singular directions carry little task signal and should ideally remain close to the SFT initialization."
- **白话解释**：两个"不同于"：①不同于 SFT——数据分布随学生更新而漂移（异步 rollout）；②RL 式更新很有**选择性**——多数参数矩阵/奇异方向没什么任务信号，最好留在 SFT 初始化附近别动。这种 regime 下，Muon 默认动量 β=0.95 会严重早期过冲、稳态上限更低 → 降到 0.80。
- **为什么重要**：一句话点破本节核心调参洞察：on-policy 训练里"动量"是双刃剑——**记忆太长会把过时的信号连同噪声一起惯性放大**。
- **前后关联**：回应挑战③（gap 震荡）；"留在 SFT 初始化附近"的愿望与 6.2.2 的 ε 设计哲学（压噪声不压信号）同调；β=0.95→0.80 的证据在 Figure 18。

### ⑪ 6.3.3 · Muon 的更新结构：方向承载信息（式 35）
> 原文关键句："signal quality is reflected primarily in the update's directional structure rather than its raw magnitude."
- **白话解释**：Muon 用 Newton–Schulz 迭代把 Nesterov 调整后的动量矩阵正交化，活跃奇异值都被推向 1——每步更新**大小被固定**，信息只能装在**方向**里。式(35) 把梯度分解成 μ^signal（漂移的学习信号）+ μ^bias（弱系统性偏置）+ ξ（零均值噪声）。
- **为什么重要**：这个分解是理解两个失败模式的钥匙：在归一化更新里，噪声"大小"被压平，方向成了唯一自由度——**噪声压得太干净，反而让弱偏置在方向上露头**。
- **前后关联**：Muon 与预训练、6.2.2 同款；Newton–Schulz/正交化在本文预训练章节已出现（⚠️ 具体小节编号此处未给）。

### ⑫ 6.3.3 · 失败模式一：噪声压太狠 → 弱偏置放大成漂移
> 原文关键句："Lowering this noise floor in a normalized update allows weak persistent biases along otherwise neutral directions to stand out and be amplified by Newton–Schulz into coherent parameter drift."
- **白话解释**：β=0.95 把各向同性采样方差压得太狠——归一化更新里噪声地板一低，本该被噪声淹没的"弱但持续"的偏置就在中性方向上显形，被 Newton–Schulz 放大成连贯的参数漂移。噪声主导的矩阵上，小动量反而好：相邻步方向相关性低、互相抵消，累计"随机游走位移"更小。理论预测 β 0.95→0.80 使 100 步纯噪声位移比 0.466×，实测 64 个 router 层平均 0.464×——理论与实测对上了。
- **为什么重要**：反直觉但深刻的教训：**在正交化更新里，"干净"不等于"稳"，适度噪声是弱偏置的掩蔽物**。0.466 vs 0.464 的吻合也展示了作者把调参经验上升为可预测理论的做法。
- **前后关联**：router 层 = MoE 路由层（第 2 章架构）；与单元⑭的 Nesterov 数学互为表里。

### ⑬ 6.3.3 · 失败模式二：过冲难回头（Figure 18）
> 原文关键句："Once excess inertia pushes the student into a degraded rollout regime or perturbs domain-irrelevant parameters, the experts only score the student's newly visited states and provide weak corrective signal elsewhere."
- **白话解释**：大动量还会放大异步 rollout 的滞后：学生快速变化时，动量积累的是"过时梯度"的惯性。离线监督里过冲了会有直接的恢复梯度；on-policy 蒸馏里过冲难回头——学生一旦被惯性推进"退化 rollout 区"，专家只批改它**新走到的地方**，别处没有纠错信号。图 18：β=0.95 早期 gap 骤降、卡在 -0.060；β=0.80 收敛到 -0.048（更接近 0 = 学生更贴专家）。
- **为什么重要**：这是 on-policy 训练特有的"不可逆性"：**数据分布由你自己生成，走歪了连纠错数据都没了**。也解释了图 18 里 "sharp early drop" 为什么是坏事。
- **前后关联**：回应挑战③；⚠️ gap 的符号方向（|gap| 越小 = 越贴专家）为我的推断，原文只给数值与 "much smaller steady-state gap" 的定性说法；图 18 为厂商自述曲线。

### ⑭ 6.3.3 · Nesterov lookahead 的"短记忆"（式 36）
> 原文关键句："The current gradient therefore receives linear weight 1 − β² rather than 1 − β. At β = 0.80, g_s already carries 36% of the linear weight and 74% of the variance energy."
- **白话解释**：Muon 在正交化前做 Nesterov lookahead，代入化简得 u_s = (1-β²)g_s + β²m_{s-1}：当前梯度的线性权重是 1-β²（β=0.80 时 = 0.36 = 36%）而非普通动量的 1-β（= 20%）；按论文的方差口径当前梯度占 74% 方差能量——**等效记忆很短**，消掉 β=0.95 的惯性过冲又保留基本方差平滑。再降到 β=0.50（当前步方差占比 96.4%）也无额外收益：图 18 里 0.80 与 0.50 的平台基本重合。
- **为什么重要**：给出"为什么 0.80 是甜点"的定量逻辑——不是网格搜索拍出来的，而是更新结构的数学后果；也示范"过犹不及"：0.50 没坏处但也没收益。
- **前后关联**：β=0.80 贯穿 MOPD 训练；⚠️ 74%/96.4% 的方差口径论文未给推导过程，照录原文。

### ⑮ 6.3.4 · 分阶段视野扩展：三个动机
> 原文关键句："the log-probability gap between the expert and the student is concentrated in the early steps" / "later contexts to drift increasingly out of distribution (OOD) for the expert" / "packing significantly more updates into each GPU hour"
- **白话解释**：先只训轨迹前缀（学生 rollout 与专家打分都截断）。三个理由：①差距集中在前段——学生早期上下文还贴近专家自己会走的状态，专家打分准，学会这段就拿到大部分性能；②on-policy 的代价在此兑现——动作和环境输出的小偏差逐轮累积，尾部上下文对专家越来越 OOD，专家 log 概率开始"系统性跑偏"（systematic bias，不是零均值噪声）；按 token 聚合时这些有毒尾部会稀释前段干净更新，让学生过早平台化；③截断让 rollout/专家 prefill/优化三处序列全变短，每小时 GPU 塞进更多次更新。
- **为什么重要**：②是全节最精彩的系统洞察：**on-policy 是双刃剑——前段专家打得准（单元③的好处），尾部专家打不准（同一机制的代价）**。分阶段扩展 = 只在专家"看得准"的区间训练。
- **前后关联**：回应挑战②（长轨迹贵）；bias/noise 的区分呼应单元⑫的式(35) 分解框架。

### ⑯ 6.3.4 · 什么时候扩视野
> 原文关键句："Horizon extension is typically required when the expert relies on structured behaviors near the end of a trajectory, such as final checks or verification."
- **白话解释**：前缀阶段收敛后逐领域评估要不要扩视野。典型需要扩的情况：专家的能力长在轨迹**末尾**——最后检查、验证这类结构化行为。此时学生前段已熟练，扩长后 rollout 仍贴专家分布，很快逼近专家。
- **为什么重要**：给出可操作判据："信息在不在尾部"。结尾有收尾动作的任务（写完代码跑测试、交付前自查）必须扩；纯前段任务不必浪费算力。
- **前后关联**：与 6.2.4 的"分段训练 + prompt pool"同属"视野工程"；图 19 验证其有效性。

### ⑰ 6.3.4 · 图 19 的数字账
> 原文关键句："the prefix stage already closes roughly 80% or more of the gap to the expert across these benchmarks while using roughly 10% to 15% of the GPU hours required for full-length training."
- **白话解释**：在 DeepSWE v1.1、ProgramBench、AutomationBench 三个基准上：前缀阶段用全长 **10–15%** 的 GPU 时关掉 **≥80%** 的差距；扩视野后用 **40%** 预算逼近或略超专家；而全长训练慢得多，在 DeepSWE v1.1 和 ProgramBench 上花了 **2.5×** 算力仍未摸到专家天花板。
- **为什么重要**：本节最重要的一组数字——"两成算力关八成差距"，全文"算力受限"叙事最直接的证据之一。
- **前后关联**：⚠️ 图 19 为厂商自述训练曲线（正文给数字但未给第三方对照）；三个基准与 6.2.5 图 17 重合，可对照阅读；"接近或略超专家"与单元①"部分领域反超"互相印证。

### ⑱ 6.3.5 · 自适应工作流：专家中途换人
> 原文关键句："Because experts participate only through forward token scoring, newly trained or upgraded domain experts can also be added or swapped in across stages as independent RL tracks progress, without restarting consolidation from scratch."
- **白话解释**：MOPD 不是一次跑完的固定配置，而是多阶段自适应工作流：每阶段开跑前重选学生初始化、活跃专家集、数据、视野、采样权重；训练中监控基准分、expert–student gap、轨迹留存率、各领域有效 token 份额，据此刷新混合、调权重、扩视野、改优化设置。关键工程性质：**专家只做前向打分 → 新专家/升级版专家可中途加入或替换，合并不用推倒重来**。
- **为什么重要**：把"教师池"变成动态资源——RL 轨道那边随时有新专家毕业，蒸馏这边随时换上新教材；师生两条线解耦并行，流水线才能飞轮起来。
- **前后关联**："forward token scoring only"再次兑现 6.3.1 的设计红利；专家热切换的**系统实现**（秒级、delta 传输）正是 6.4.1 Checkpoint Service 的核心剧情——下一节展开。

## 📌 小结

- **本节核心贡献**：① MOPD 配方——学生 on-policy 采样、领域专家逐 token 批改、log-prob gap 截断为优势、CISPO 目标原样复用（教师不生成、不输出全词表、不混结果奖励）；② 路由 + 四信号准入权重控制多教师混合（采样频率 ≠ 影响力）；③ on-policy regime 下的稳定性：Muon β 0.95→0.80，两条失败模式（噪声压太狠放大弱偏置；大动量 × 异步滞后过冲难回头）+ Nesterov lookahead 的数学解释；④ 分阶段视野扩展：先训专家"看得准"的前缀，再按需扩长；⑤ 自适应多阶段工作流：专家只做前向打分，可中途热插拔。
- **关键数字/结论**：β=0.95 稳态 gap -0.060 vs β=0.80 的 -0.048；纯噪声 100 步位移比预测 0.466× vs 实测 0.464×（64 个 router 层）；β=0.80 时当前梯度占 36% 线性权重 / 74% 方差能量，β=0.50（96.4%）无额外收益；前缀阶段用 10–15% GPU 时关 ≥80% 差距、40% 预算近/超专家，全长训练花 2.5× 算力仍未达专家天花板（DeepSWE v1.1 / ProgramBench）。⚠️ 以上实验数字均来自厂商自述曲线，未附第三方对照。
- **读者带走的一句话**：**RL 负责把上限打上去，蒸馏负责把上限便宜地搬下来**——让学生自己做题、专家只批卷；批卷只批"专家看得准"的前缀；动量调短记忆，别让惯性把策略带偏；教师池当动态资源，随时换人不用重来。
