# 09 · MSynth 任务合成（6 Post-Training & 6.1 MSynth: Scalable, Standardized, and Comprehensive RL Task Synthesis）

> 🔗 全文定位：本节是第 6 章 Post-Training 的开场 + 第一根支柱。第 5 章中期训练刚把模型塑造成"会 agentic 交互的 SFT 起点"，第 6 章的任务是把 RL 算力可靠地兑换成 agentic 能力；而 RL 要跑起来，第一个问题就是**可验证的训练任务从哪儿来**——MSynth 回答它。它与 6.2（领域专家 RL）、6.3（MOPD 合并）、6.4（Forge 基础设施）并列：MSynth 供"燃料"，后两者管"算法"与"发动机"。

## 📖 本节导读

先回答家长式问题：**为什么 RL 后训练需要"任务合成"？** 因为这里的 RL（RLVR 式：带可验证奖励）不读标准答案文本，而是"做题→判分→改进"——判分必须客观可执行（测试套件、断言、评分细则），所以每个训练任务都要自带"题目 + 可运行环境 + 判题器"三件套。互联网上没有现成的这种题库，把真实世界场景规模化地改造成三件套，就是任务合成（MSynth）。它靠三层保证质量与多样性：① Harbor 标准格式统一所有任务；② 标准管道供广度 + 三条定向管道补短板/还原真实失败；③ Mill 用"出题人盲做→解题人盲试→审题人盲审"的自动化循环把误判（FN/FP）和作弊漏洞洗出去。带着三个问题读：① 一道"好任务"的标准是什么？② FN 和 FP 分别怎么污染 RL 信号？③ 编码案例里每一步分别防什么错？

## 📄 校对后原文

## 6 Post-Training

**【开场：后训练围绕 RL 规模化设计，三大支柱】**

Post-training for M4 is engineered around RL scaling: reliably and predictably turning post-training compute into frontier agentic intelligence on a 2.74T-parameter model. Sustaining RL gains at this scale depends on co-designing three tightly coupled pillars across data, algorithms, and infrastructure: comprehensive automated RL task synthesis (MSynth), a two-stage training paradigm combining domain-specialized RL with multi-teacher on-policy distillation (MOPD), and robust, high-efficiency infrastructure (Forge). We organize these pillars across four subsections:

- **MSynth: Scalable, Standardized, and Comprehensive RL Task Synthesis (Section 6.1).** Sustained RL scaling hinges on a large, comprehensive, and high-quality supply of training tasks. To this end, we build MSynth, a fully automated task synthesis system spanning all target domains. MSynth centers on a standard pipeline that mines diverse real-world scenarios into large-scale, standardized Harbor-format (Harbor Framework Team, 2026) RL tasks, followed by an automated downstream refinement loop (Mill) that iteratively reduces task and verifier false positives and false negatives while closing reward-hacking loopholes. Complementing this broad backbone, MSynth integrates three targeted pipelines: synthesizing tasks for underperforming categories, extracting failure patterns from de-identified online trajectories to construct new task seeds, and reconstructing real failure scenarios directly from opt-in internal workspace snapshots, each passed through Mill for the same automated verification and refinement. Because every pipeline executes end to end without manual bottlenecks, MSynth scales verifiable RL data continuously alongside training compute.

- **Domain-Specialized Reinforcement Learning (Section 6.2).** To push capability ceilings across diverse agentic scenarios without cross-domain interference, we first train 28 domain-specialized RL experts in parallel (DeepSeek-AI, 2025b; GLM-5 Team et al., 2026; Kimi Team et al., 2025a; MiniMax, 2025). Running long-horizon RL across 28 specialized tracks on a 3T-class model poses major challenges in training stability, token efficiency, and training efficiency. We introduce targeted algorithmic optimizations to overcome these bottlenecks, achieving smooth, non-saturating capability gains with markedly stronger token efficiency across individual specialist domains.

- **Multi-Teacher On-Policy Distillation (Section 6.3).** To unify these specialists into a single general-purpose model, we next consolidate their capabilities via multi-teacher on-policy distillation (MOPD) (DeepSeek-AI, 2025c; LLM-Core Xiaomi, 2026; Ma et al., 2026). Merging 28 domain experts on a 3T-class model introduces severe challenges in cross-domain generalization, optimization stability, and distillation efficiency. Our algorithmic optimizations consolidate all 28 experts into one generalizable model that matches or slightly exceeds individual specialist ceilings at a fraction of standard distillation compute.

- **Forge: Robust and High-Efficiency Post-Training Infrastructure (Section 6.4).** Executing million-token, multi-turn rollouts alongside 28 specialized experts on a 2.74T model far exceeds conventional synchronous RL loops. Built for stability, efficiency, and flexibility, Forge unifies predictive rollout scheduling, in-place prefill/decode hot-switching, and Fast MegaEngine long-tail decoding with bidirectional rollout-training co-optimization (Tree-MSA, rollout-driven EPLB, DSpark with RAR, and a shared Vision Encoder). A unified memory-plane Checkpoint Service further powers delta-based expert hot-switching and fine-grained online fault tolerance, while its integrated agent execution layer (AFlow) onboards arbitrary external harnesses and sandboxes without modification, sustaining high cluster utilization across diverse accelerators.

**【为什么这套设计能"持续"扩展 RL】**

Built for Continuous RL Scaling. Together, MSynth, our two-stage domain-specialized RL and MOPD paradigm, and Forge are built for continuous RL scaling, and M4 represents only the beginning of this trajectory. Across all 28 expert tracks and MOPD consolidation, **M4's post-training RL consumed only 21% of the pre-training compute budget**, yet performance across core agentic benchmarks continues to climb steadily without clear signs of saturation. Crucially, these three pillars jointly remove the structural bottlenecks that typically stall RL scaling: MSynth continuously expands high-quality verifiable tasks while converting real-world failures into targeted training fuel; domain-specialized RL pushes specialist frontiers across diverse domains while MOPD consolidates them with near-zero capability loss, supporting expansion from 28 to hundreds of expert tracks as well as multi-cycle RL-and-distillation iterations; and Forge sustains robust, high-efficiency RL execution across heterogeneous accelerator pools. As illustrated in Figure 2, with all three pillars working in concert, investing additional RL compute can continue to drive healthy, non-saturating intelligence gains well into the unexplored compute regime.

### 6.1 MSynth: Scalable, Standardized, and Comprehensive RL Task Synthesis

#### 6.1.1 System Overview

**【RL 扩展需要源源不断的"可验证任务"；Harbor 三件套定义】**

Sustained RL scaling requires a continuous, high-throughput supply of verifiable tasks that cover broad real-world competence while actively targeting frontier capability gaps. To achieve this without manual bottlenecks, we build MSynth, a fully automated, end-to-end RL task synthesis system spanning all target agentic domains. Across every domain, MSynth represents tasks in a standardized Harbor format (Harbor Framework Team, 2026) formalized as a self-contained **(Query, World, Verifier) triplet**: the Query states the user objective in natural, solution-agnostic terms; the World provides an isolated, reproducible execution environment (such as a container image, workspace snapshot, virtual desktop, or multi-service network) containing all accessible files, tools, and states; and the Verifier grades the final state or deliverable via executable assertions, test suites, or fine-grained rubrics while remaining strictly hidden from the policy during rollout.

**【三大组件：标准管道 + 三条定向管道 + Mill 精炼环】**

As depicted in Figure 14, MSynth is organized into three tightly coupled architectural components:

1. Standard Pipeline (Broad Backbone): Continuously mines diverse real-world scenarios and provisions executable sandboxes to generate large-scale, standardized Harbor-format candidate tasks.

2. Three Targeted Pipelines (Gap-Driven Complement): Close the data-model feedback loop by generating targeted Harbor candidates from three complementary sources: (i) synthesizing tasks for underperforming capability categories, (ii) extracting recurring failure patterns from de-identified online trajectories to construct new task seeds, and (iii) reconstructing real failure scenarios directly from opt-in internal workspace snapshots.

3. Mill (Unified Automated Refinement Loop): Every candidate task, whether produced by the standard pipeline or any of the three targeted pipelines, passes through Mill for uniform verification and iterative refinement. Driven by an automated, context-isolated Author → Solver → Reviewer loop, Mill iteratively narrows the task-verifier gap while systematically reducing both false negatives (legitimate solutions rejected due to ambiguous specifications, flaky environments, or overly brittle assertions) and false positives (incorrect or shortcut solutions accepted due to weak tests, reward leakage, or reward-hacking loopholes) before promoting tasks into the RL training pool.

![](images/add28e6eec40380dc14a024331b9d8e191bd121065e94b1676afd94a46772a37.jpg)  
Figure 14 | Overview of the MSynth RL task synthesis system. Left (Coverage): Four agentic domains (Coding, Cowork, Computer Use, and Cybersecurity) are standardized in Harbor format as (Query, World, Verifier) triplets. Center (Synthesize): A broad Standard Pipeline mines real-world scenarios, while three Targeted Pipelines synthesize tasks from weak categories, de-identified online failure patterns, and opt-in internal workspace snapshots. Right (Refine): All candidates pass through Mill, a context-isolated Author → Solver → Reviewer loop that reduces false negatives (FN) and false positives (FP) before promotion to the RL training pool. A continuous feedback loop routes newly observed failure signals back into the targeted pipelines.

**【全自动 = 任务供给随算力同步扩展】**

Because upstream sourcing, targeted seed generation, Harbor packaging, and Mill refinement all run end to end without manual bottlenecks, MSynth scales verifiable RL training data continuously alongside training compute.

#### 6.1.2 Multi-Domain Coverage

**【四个领域共享同一套管道，差别在环境与验证信号】**

All target domains in our post-training suite follow this same MSynth pipeline, sharing the standardized Harbor interface and Mill refinement loop while adapting their execution worlds and verification signals to domain-specific needs. In Coding, tasks are built from real-world repositories, pull requests, and coding-agent failure trajectories and graded by deterministic test suites (detailed in Section 6.1.3). In Cowork, agents complete professional workflows across file systems, runtimes, and office applications, verified via executable state assertions for objective checks and fine-grained rubrics for open-ended deliverables. In Computer Use, environments span interactive full-stack websites across diverse verticals alongside Linux, macOS, and Windows virtual desktops hosting a wide range of professional applications, supporting both GUI and hybrid actions with user-simulator clarification. In Cybersecurity, MSynth provisions multi-language containers covering CLI tools, web services, microservices, databases, and Active Directory networks to train end-to-end workflows (including code auditing, reverse engineering, cryptanalysis, and threat hunting) with expert-grounded executable verifiers (Bhatt et al., 2023; Zhang et al., 2025).

![](images/13b903b6ffa7abf16404af8bdcbdc989f0fba4af7203309caa244f2f7bbf051c.jpg)  
Figure 15 | Detailed workflow of the Mill refinement loop. Mill holds the problem statement (instruction.md) and base image (environment/) fixed while refining the verifier (tests/) and proof artifacts (traps/, alternatives/) across four automated stages. (1) Requirement-Driven Authoring builds a blind alternative before aligning tests and crafting single-requirement traps. (2) Mechanical Validation runs an agent-free gate checking reference reproducibility, no-op failure, trap rejection (false positives, FP ↓), and alternative acceptance (false negatives, FN ↓), triggering in-attempt repair on mismatch. (3) Blind Rollout Review audits verifier-blind Solver rollouts with an isolated Reviewer to grade each trial as correct, FN, or FP. (4) State-Controlled Iteration routes bounded attempts into clean, usable, disputed, or unsolvable outcomes to promote verified tasks or discard unrecoverable ones.

#### 6.1.3 Case Study: Automated Coding Task Synthesis via MSynth

**【案例目的：把图 14/15 的每个模块在 Coding 域走一遍】**

To illustrate how each module in Figure 14 operates in practice, we walk through the Coding instantiation of MSynth across the standard pipeline, the three targeted pipelines, and the shared Mill refinement loop.

**【标准管道①：从 PR 湖"捞题"，切分参考解与测试】**

Standard Pipeline: Large-Scale Repository Mining and Harbor Packaging. Backed by a curated multi-language GitHub repository and pull-request lake, the standard pipeline turns real-world PRs into executable Harbor candidates through four stages: curation, environment and signal verification, specification synthesis, and anti-hack packaging (Pan et al., 2024; Yang et al., 2024). It first filters active repositories and merged PRs with balanced sampling, builds per-repository base images using randomized workspace paths (preventing overfitting to fixed directory layouts), and splits each PR cleanly at the file level into a reference code patch and a candidate test patch.

**【标准管道②：多沙盒验证，提取 F2P/M2P/P2P 测试信号】**

On each pre-fix commit, an environment agent provisions dependencies and test-parsing scripts; repeated multi-sandbox runs then filter out flaky tests and unstable setups while classifying deterministic fail-to-pass (F2P), newly added missing-to-pass (M2P), and pass-to-pass (P2P) transitions with PR-relevance checks.

**【标准管道③④：题面合成与防作弊打包】**

Next, a specification agent aligns issue descriptions with verified test coverage to write solution-agnostic, leak-free problem statements, followed by semantic-preserving multilingual and stylistic augmentation. Each instance is finally packaged into Harbor format with pre-rollout Git history sanitization and isolated dual-container grading to guard test paths against tampering. While this upstream pipeline scales runnable environments and passing oracles reliably, residual specification-verifier gaps and subtle reward-hacking surfaces remain for Mill to resolve.

**【定向管道：三条反馈驱动的合成通道】**

Targeted Pipelines: Three Feedback-Driven Synthesis Channels. Complementing uniform repository mining, MSynth runs three parallel targeted pipelines (Figure 14, lower left), each outputting standardized Harbor candidates for Mill.

**【通道一：弱项类别合成】**

Weak-Category Synthesis closes systematic gaps across specific coding task types and technical domains (such as multi-file refactoring, performance optimization, codebase migration, or underrepresented language ecosystems) that are sparsely covered under natural PR frequencies. The pipeline first profiles policy performance by task taxonomy and ecosystem to pinpoint underperforming categories, then queries the curated repository and PR data lake specifically for codebases and historical changes matching those profiles. Reusing the same automated environment provisioning, deterministic F2P/M2P/P2P signal extraction, solution-agnostic query synthesis, and anti-hack Harbor packaging as the standard pipeline, it concentrates synthesis throughput on challenging, under-covered workflows before forwarding candidates to Mill.

**【通道二：线上失败模式挖掘】**

Online Failure-Pattern Mining converts recurring errors from de-identified external deployments into verifiable tasks despite the absence of container snapshots (as external usage runs inside diverse third-party harnesses). The pipeline first abstracts recurring failures into textual pattern seeds summarizing the trigger context and expected behavior, then samples pre-built lake repositories passing an active repo-fit check that verifies concrete code triggers and publicly grounded constraints. An authoring agent constructs a complete Harbor task on each fitting repository (with script or rubric verifiers, alternative solutions, and a trap reproducing the mistake), followed by mechanical validation and target-model trigger calibration: **tasks where repeated policy rollouts do not reproduce the mistake are discarded directly rather than made artificially harder**, and surviving candidates pass a pattern-alignment review before entering Mill.

**【通道三：工作区快照重放】**

Workspace Snapshot Replay, in contrast to trajectory-only online data, leverages opt-in internal coding feedback where the initial workspace snapshot is available under compliance safeguards. Rather than abstracting a failure pattern and transferring it onto a different public repository, this pipeline filters and annotates raw trajectories to isolate genuine coding failures, directly restores the captured workspace snapshot as the initial Harbor container image (sanitizing sensitive or solution-leaking artifacts), and synthesizes a solution-agnostic specification together with executable behavioral and regression verifiers anchored in the restored environment. This preserves complex local dependency trees, build configurations, and workspace states that cannot be faithfully recreated from trajectory logs alone.

**【定向题必须与大盘混训，防分布偏移】**

Empirically, training exclusively on narrow targeted batches risks distribution shift and regression on broad coding competence; we therefore co-train Mill-verified targeted tasks with the broad standard-pipeline pool so targeted fixes reinforce overall generalization.

**【Mill：统一自动验证与精炼；改动权限设计】**

Mill: Unified Automated Verification and Refinement. All Harbor candidates from the standard and targeted pipelines converge into Mill (Figure 14, right; detailed in Figure 15), whose core objective is to narrow the task-verifier gap, reduce both false negatives and false positives, and eliminate reward-hacking loopholes before RL training. To preserve task authenticity while achieving this goal, Mill holds upstream problem statements and base container images fixed, permitting edits to the verifier and proof deliveries (alternatives and traps) alongside guarded adjustments to execution hooks or reference patches only when they contradict the specification.

**【Mill 阶段①②：Author 盲写独立解 + 机械门槛】**

Refinement proceeds through four automated stages with strict context isolation across the Author, Solver, and Reviewer agents: requirement-driven authoring, mechanical validation, blind rollout review, and state-controlled iteration. In each attempt, the Author first inspects only the problem statement and base repository to decompose explicit and implied requirements and implement an independent alternative solution, before opening the original tests and reference patch to refine behavioral checks, restore untouched baseline regression tests, and build single-requirement traps. Every revision must pass an agent-free Mechanical Gate verifying repeated reference passes, no-op failure, complete trap rejection (suppressing false positives), and alternative acceptance (suppressing false negatives), with any mismatch triggering an in-attempt repair turn back to the Author.

**【Mill 阶段③：盲 rollout 审阅】**

Validated candidates then undergo multiple independent, verifier-blind Solver rollouts, audited by a Reviewer that sees only the task as executed (with no access to traps, alternatives, or author reports) and replays candidate patches against a structured defect and shortcut taxonomy (spanning unsolvable specs, leakage, broken or flaky verifiers, over- or under-constrained checks, and history or test tampering) to grade each trial as correct, false negative, or false positive.

**【Mill 阶段④：状态机控制与坏题淘汰】**

Finally, a rule-based Controller classifies each attempt over a bounded number of rounds as clean (delivered immediately), usable (checkpointed as a fallback while retrying for clean), disputed (sent to a fresh Author sandbox with review findings, misgraded trials, and earlier attempts), or unsolvable (rejected); candidates that remain unsolvable or disputed after the final attempt are discarded unless a usable fallback exists, and persistently unsolved tasks are filtered out before entering the RL training pool.

## 🔑 术语注释（逐词）

| 术语 | 白话解释 | 在本文中的意义 |
|---|---|---|
| Post-Training（后训练） | SFT 之后的训练阶段，本文以 RL 为主线 | 第 6 章主题；起点=第 5 章 Stage 3 的 SFT 产物 |
| RL（Reinforcement Learning，强化学习） | 模型在任务上反复"尝试→拿奖励→更新"的学习方式 | 后训练的核心手段；跑在 28 条领域专家轨道上 |
| RLVR（可验证奖励的 RL） | 用"客观判分"（测试/断言/细则）当奖励的 RL | 本文通篇用 verifiable tasks/verifiable rewards 表述，未出现 RLVR 缩写（⚠️RLVR 为社区通称） |
| Verifiable task（可验证任务） | 自带判题器、奖励可自动计算的任务 | MSynth 的产物；RL 数据供给的单位 |
| RL scaling（RL 规模化） | 把后训练算力"可靠、可预期"地换成能力提升 | 第 6 章开场的第一句话；三支柱共同服务的目标 |
| Harbor format | 任务标准格式规范（引 Harbor Framework Team, 2026） | MSynth 所有域统一使用的任务表示（Standardized 的落点） |
| Query | 三件套之一：自然语言题面，"solution-agnostic"（不限定解法） | 用户的任务目标；不暗示标准答案长什么样 |
| World | 三件套之一：隔离、可复现的执行环境（容器/快照/虚拟桌面/多服务网络） | 任务里所有可访问的文件、工具与状态 |
| Verifier（判题器） | 三件套之一：用可执行断言/测试套件/评分细则给最终状态或交付物打分 | rollout 期间对策略模型严格保密——防作弊的第一道闸 |
| Rollout | 模型"试玩一次任务"的完整过程（含所有工具调用） | RL 里生成经验样本的动作；Forge 优化的主要负载 |
| Policy（策略） | 被训练的模型本体 | "verifier hidden from the policy"即判题器对被训模型保密 |
| Executable assertions（可执行断言） | 程序化检查"最终状态对不对"的代码 | Cowork 等域的客观题判分手段 |
| Fine-grained rubrics（细粒度评分细则） | 把开放性产出拆成多条可核对标准的评分表 | 开放性交付物（如文档）的判分手段 |
| False negative（FN，假阴性） | 好解被判错：题面含糊、环境抖动、断言太脆 | "冤枉好学生"——惩罚正确行为，污染 RL 信号 |
| False positive（FP，假阳性） | 坏解/投机解被判对：测试太弱、答案泄漏、有漏洞 | "放过坏学生"——奖励作弊行为，比 FN 更危险 |
| Reward hacking（奖励作弊/钻空子） | 模型找到"刷分不干活"的捷径 | Mill 要堵的漏洞；判题器保密+陷阱测试都是防它 |
| Reward leakage（奖励泄漏） | 答案线索从题面/环境泄进验证信号 | FP 的一种成因 |
| Task-verifier gap（题-判落差） | 题面要求与判题器实际检查的内容不一致 | Mill 的核心目标就是缩小它 |
| RL training pool（RL 训练池） | 通过 Mill 验证、可进入 RL 训练的任务集合 | 所有管道的最终出口 |
| Standard Pipeline（标准管道） | 常年从真实场景大规模"捞题"的主干管道 | Broad Backbone：供广度 |
| Targeted Pipelines（定向管道） | 三条补短板的并行管道（弱项/线上失败/内部快照） | Gap-Driven Complement：供针对性 |
| Mill | 所有候选题必过的自动精炼环（名字来自"磨坊"） | 统一验证+迭代精炼；压 FN/FP、堵作弊漏洞 |
| Author → Solver → Reviewer | Mill 内三个角色：出题、解题、审题；上下文严格隔离 | 互相看不到对方的中间产物——流程可信度的根基 |
| Mechanical Gate（机械门槛） | 不用 agent、纯机械的判题器自检 | 参考解可复现通过、空提交必须失败、陷阱全拒、替代解全收 |
| No-op failure（空操作失败） | "什么都不做"的提交必须不通过 | 防止"躺平得分"的 FP |
| Trap（single-requirement trap，单一需求陷阱） | 专门针对某个单一需求的错误实现设计的测试，必须被拒绝 | 每个陷阱只测一件事，用来抓 FP（投机解蒙混过关） |
| Alternative solution（替代解） | Author 独立写的"第二份标准答案" | 防判题器只适配参考答案（抓 FN） |
| Verifier-blind / blind rollout（盲试） | Solver 做题时看不到判题器 | 模拟真实 RL rollout 的信息条件 |
| Defect and shortcut taxonomy | 结构化的"缺陷与投机分类学"：无解题、泄漏、坏判题器、过紧/过松、改历史/改测试 | Reviewer 给每次尝试定级（correct/FN/FP）的检查清单 |
| State-Controlled Iteration（状态受控迭代） | 规则控制器在有限轮数内管理每次尝试的归宿 | 四态：clean/usable/disputed/unsolvable |
| In-attempt repair（尝试内修复） | 机械校验不过时，把该次尝试打回 Author 修一轮 | 迭代精炼的具体机制 |
| F2P（fail-to-pass） | 修复前失败、修复后通过的测试 | 判"会不会修 bug" |
| M2P（missing-to-pass） | PR 新增的、原先不存在通过概念的测试 | 判"新功能的测试能否通过" |
| P2P（pass-to-pass） | 修复前后都必须通过的测试 | 判"有没有改坏别的东西"（回归） |
| PR-relevance check | 检查测试信号确实与该 PR 相关 | 防测试与题目无关导致信号噪声 |
| Pre-fix commit（修复前提交） | PR 合并之前的代码状态 | 在它上面装依赖、跑测试、提取 F2P/M2P/P2P |
| Flaky test（不稳定测试） | 同一代码时而通过时而失败的测试 | RL 最怕奖励噪声，必须在多沙盒复跑中筛掉 |
| Repository / PR lake（仓库/PR 湖） | 精选的多语言 GitHub 仓库与 PR 数据湖 | 标准管道与弱项合成的共同原料库 |
| Balanced sampling（均衡采样） | 挑活跃仓库与已合并 PR 时刻意保持分布均衡 | 防数据偏向某类语言/某类项目 |
| Randomized workspace paths（随机化路径） | 每个仓库镜像用随机工作区目录名 | 防模型背目录结构（反过拟合/反背题） |
| Specification synthesis（题面合成） | 用 agent 把 issue 与已验证测试覆盖对齐，写出题面 | 题面质量决定任务公平性 |
| Solution-agnostic / leak-free | 题面不限定解法、不泄漏答案 | 防泄漏 FP；不限定解法保任务开放性 |
| Semantic-preserving augmentation（保义增广） | 同义改写、多语言/风格变换，语义不变 | 扩数据量与表述多样性 |
| Git history sanitization（Git 历史清洗） | 打包前清洗仓库历史 | 防历史提交里藏着答案线索 |
| Dual-container grading（双容器判题） | 判题在隔离的双容器中执行 | 防模型篡改测试路径 |
| Weak-Category Synthesis（弱项合成） | 按任务分类×生态统计模型表现，给弱项定向造题 | "模型哪里弱就补哪里的题" |
| Online Failure-Pattern Mining（线上失败挖掘） | 把去标识化的真实失败抽象成模式种子→找到能触发它的仓库造题 | 外部部署无容器快照时的折中方案 |
| De-identified（去标识化） | 抹去用户/公司身份信息 | 用线上数据造题的合规前提 |
| Pattern seed（模式种子） | 概括"触发场景+期望行为"的文字化失败模式 | 从真实错误到可验证任务的中间表示 |
| Repo-fit check（仓库适配检查） | 验证候选仓库里"真的存在能触发该错误的代码" | 模式迁移不过关就不造题 |
| Trigger calibration（触发校准） | 让目标模型反复试玩，确认错误可复现 | 复现不出该错误的题直接丢弃，不人为加难 |
| Workspace Snapshot Replay（快照重放） | 直接把内部工作区快照还原成 Harbor 初始镜像 | 保留依赖树/构建配置等"日志无法忠实重建"的真实状态 |
| Opt-in（用户主动同意） | 数据仅在用户同意+合规保障下使用 | 快照重放的合规边界 |
| Distribution shift（分布偏移） | 训练分布与真实能力需求分布脱节 | 只练定向题的风险；所以必须与标准池混训 |
| Co-train（混训） | 定向题与标准池混合训练 | "补短板"以"不丢大盘"为约束 |
| Domain-specialized RL experts（领域专家） | 先分科并行训练的 28 个单科 RL 模型 | 避免跨域干扰；6.2 展开 |
| MOPD（Multi-Teacher On-Policy Distillation） | 多教师在线蒸馏：学生自己 rollout、多个老师给反馈的合并方法 | 把 28 个专家合并回一个通用模型；6.3 展开 |
| Forge | 后训练基础设施（6.4） | 扛住百万 token、多轮、多专家并发的 rollout |
| Forge 组件合集 | Tree-MSA、rollout-driven EPLB、DSpark with RAR、Fast MegaEngine、AFlow、memory-plane Checkpoint Service | 分别管注意力调度/专家负载/训练加速/长尾解码/外部 harness 接入/专家热切换与容错 |
| Coding / Cowork / Computer Use / Cybersecurity | MSynth 覆盖的四大 RL 域 | 同一套 Harbor+Mill 管道，不同的 World 与验证信号 |
| User-simulator clarification（用户模拟器追问） | Computer Use 环境里模拟用户向 agent 追问澄清 | 让 GUI 任务更接近真实交互 |
| Active Directory（AD 域） | 微软企业级域管理网络环境 | Cybersecurity 域的容器环境之一，用于训练企业内网攻防场景 |
| Non-saturating（非饱和） | 能力随算力持续上升、不出现平台期 | 本节的关键主张；评测曲线见后文评测章节 |
| 21% compute budget | 28 条专家轨道+MOPD 合并的总 RL 算力 = 预训练预算的 21% | "小算力换大能力"叙事的核心数字 |

## ✍️ 逐段解读

### 第 6 章开场：RL 规模化与三支柱
> 原文关键句：
> *"Post-training for M4 is engineered around RL scaling: reliably and predictably turning post-training compute into frontier agentic intelligence on a 2.74T-parameter model."*
- **白话解释**：后训练的主线是 RL 规模化——关键是"可靠、可预期"地把算力兑换成能力。三支柱=数据（MSynth）、算法（分科 RL+MOPD 两阶段）、基础设施（Forge），4 个小节展开。
- **为什么重要**：这是全文"算力受限下的模型-系统协同设计"在后训练的翻版——三根柱子缺一根，算力就兑换不动（没题/合并塌/跑不动）。
- **前后关联**：承接第 5 章 SFT 起点；MSynth 为 6.2 供任务，6.2 的专家再由 6.3 MOPD 合并，6.4 Forge 支撑全过程。

### MSynth 概述（四支柱列表之一）
> 原文关键句：
> *"MSynth centers on a standard pipeline that mines diverse real-world scenarios into large-scale, standardized Harbor-format RL tasks, followed by an automated downstream refinement loop (Mill)..."*
- **白话解释**：RL 需要大量高质量可验证任务；MSynth=标准管道（真实场景→Harbor 任务）+ Mill（自动精炼：压 FN/FP、堵 reward-hacking）+ 三条定向管道（弱项/线上失败/内部快照）。
- **为什么重要**：任务供给是 RL 扩展的第一瓶颈；"全自动化、无人工瓶颈"意味着任务产量能随算力一起涨——标题里 Scalable 的兑现。
- **前后关联**：为 6.2 的 28 条专家轨道持续供料。

### 领域专家 RL（四支柱列表之二）
> 原文关键句：
> *"we first train 28 domain-specialized RL experts in parallel ... Running long-horizon RL across 28 specialized tracks on a 3T-class model poses major challenges in training stability, token efficiency, and training efficiency."*
- **白话解释**：先并行训 28 个"单科专家"避免跨域干扰；3T 级（≈2.74T，全文口径一致 ⚠️原文后文以 3T-class 泛指该量级）模型跑长程 RL 有稳定性/token 效率/训练效率三大难题，靠针对性算法优化解决。
- **为什么重要**："先分科"是 RL 的经典选择——多个领域混在一个 RL 循环里容易互相拖累。
- **前后关联**：6.2 讲分科训练；6.3 讲合并；"非饱和增益"的说法在 6.2 有数据支撑（厂商自述）。

### MOPD（四支柱列表之三）
> 原文关键句：
> *"consolidate all 28 experts into one generalizable model that matches or slightly exceeds individual specialist ceilings at a fraction of standard distillation compute."*
- **白话解释**：用多教师在线蒸馏把 28 个专家合并回一个通用模型；宣称以小得多的蒸馏算力达到或略超各专家上限。
- **为什么重要**：合并最容易"合并完变平庸"（跨域泛化、优化稳定、蒸馏效率三大难题）；这句是强主张，实证在 6.3 的实验部分。
- **前后关联**：与 6.2 形成"分—合"两阶段；直接回应用户"一个模型干活"的真实需求。

### Forge（四支柱列表之四）
> 原文关键句：
> *"Executing million-token, multi-turn rollouts alongside 28 specialized experts on a 2.74T model far exceeds conventional synchronous RL loops."*
- **白话解释**：百万 token、多轮、多专家并发 rollout，传统同步 RL 循环撑不住；Forge 集成预测式调度、prefill/decode 原地热切换、长尾解码加速、双向 rollout-训练协同优化，外加 memory-plane Checkpoint Service（delta 专家热切换+细粒度容错）与 AFlow（免改造接入任意外部 harness）。
- **为什么重要**：RL 的大头算力在"生成 rollout"，基础设施效率决定同样算力能换多少有效样本。
- **前后关联**：百万 token 负载来自 5.2 Stage 2；外部 harness 接入呼应 5.1 的多 harness 训练。

### Built for Continuous RL Scaling：21% 与"无饱和"
> 原文关键句：
> *"M4's post-training RL consumed only 21% of the pre-training compute budget, yet performance across core agentic benchmarks continues to climb steadily without clear signs of saturation."*
- **白话解释**：28 条专家轨道+MOPD 合并的 RL 总算力只有预训练预算的 21%，核心 benchmark 仍在涨。
- **为什么重要**：三支柱各自拆掉一个 RL 扩展的结构性瓶颈——任务供给（MSynth）、合并损失（MOPD）、执行效率（Forge）；"支持从 28 扩到数百条专家轨道、多轮 RL-蒸馏迭代"是可扩展性的具体含义。
- **前后关联**：具体 benchmark 曲线见后文评测章节；注意"well into the unexplored compute regime / 非饱和"属厂商对其训练曲线的自述与前瞻判断，无对照实验支撑。

### Harbor 三件套：RL 任务的"最小完备定义"（6.1.1）
> 原文关键句：
> *"MSynth represents tasks in a standardized Harbor format formalized as a self-contained (Query, World, Verifier) triplet..."*
- **白话解释**：为什么 RL 需要任务合成？RLVR 式 RL 靠"判题器"给奖励，所以每个任务必须自带三件套——Query（自然语言题面，不限定解法）、World（隔离可复现的执行环境：容器/快照/虚拟桌面/多服务网络）、Verifier（可执行断言/测试套件/评分细则，rollout 期间对模型严格保密）。
- **为什么重要**：互联网上没有现成的"带沙盒+判题器"的题库；把真实场景规模化改造成三件套，RL 才能全自动跑起来——这就是 MSynth 存在的理由。
- **前后关联**：三件套定义贯穿 6.1 全节；"Verifier 保密"是防 reward-hacking 的第一道闸，后面 Mill 的陷阱测试是第二道。

### 三大组件与 FN/FP 定义（6.1.1）
> 原文关键句：
> *"Mill iteratively narrows the task-verifier gap while systematically reducing both false negatives ... and false positives ... before promoting tasks into the RL training pool."*
- **白话解释**：组件 1 标准管道供广度；组件 2 三条定向管道由"数据-模型反馈环"驱动补短板；组件 3 Mill 用上下文隔离的 Author→Solver→Reviewer 循环，把所有候选题统一精炼后才放进 RL 训练池。
- **为什么重要**：FN=好解被判错（题面含糊/环境抖动/断言太脆），FP=坏解被判对（测试太弱/答案泄漏/有漏洞）——FN 惩罚正确行为、FP 奖励作弊，两类错误都会直接污染 RL 信号。
- **前后关联**：覆盖面细节在 6.1.2，全流程案例在 6.1.3。

### 图 14（MSynth 总览图）图注
> 原文关键句：
> *"Left (Coverage): Four agentic domains ... are standardized in Harbor format as (Query, World, Verifier) triplets. Center (Synthesize): ... Right (Refine): All candidates pass through Mill..."*
- **白话解释**：图分三段：左=四个域（Coding、Cowork、Computer Use、Cybersecurity）标准化成三件套；中=标准管道+三条定向管道产题；右=Mill 压 FN/FP 后晋级 RL 训练池。
- **为什么重要**：图注末句点出闭环——"新观测到的失败信号回流定向管道"，即"真实失败→新任务"的飞轮。
- **前后关联**：6.1.3 的编码案例就是把这张图逐模块走一遍。

### 全自动 = 随算力扩展（6.1.1 收尾）
> 原文关键句：
> *"Because upstream sourcing, targeted seed generation, Harbor packaging, and Mill refinement all run end to end without manual bottlenecks, MSynth scales verifiable RL training data continuously alongside training compute."*
- **白话解释**：取材、种子生成、Harbor 打包、Mill 精炼四环全自动，无人工卡点。
- **为什么重要**：人工出题是业界 RL 数据最常见的瓶颈；这句把"Scalable"落到机制上而非口号。
- **前后关联**：呼应第 6 章开场"task supply 随算力持续扩张"。

### 四大域覆盖：同一管道，不同判分（6.1.2）
> 原文关键句：
> *"All target domains ... follow this same MSynth pipeline, sharing the standardized Harbor interface and Mill refinement loop while adapting their execution worlds and verification signals to domain-specific needs."*
- **白话解释**：Coding 用真实仓库/PR/失败轨迹+确定性测试；Cowork 用文件系统/运行时/办公软件的状态断言+开放产出的评分细则；Computer Use 用全栈网站+Linux/macOS/Windows 虚拟桌面、GUI 与混合动作+用户模拟器追问；Cybersecurity 用多语言容器（CLI/web/微服务/数据库/AD 域）+专家锚定的可执行验证器。
- **为什么重要**：接口统一、判分按域定制——这正是标题"Standardized + Comprehensive"两个词的含义。
- **前后关联**：Cyber 验证器设计引用外部工作（Bhatt et al., 2023; Zhang et al., 2025）；Coding 域在 6.1.3 展开。

### 图 15（Mill 四阶段流程图）图注
> 原文关键句：
> *"Mill holds the problem statement (instruction.md) and base image (environment/) fixed while refining the verifier (tests/) and proof artifacts (traps/, alternatives/)..."*
- **白话解释**：Mill 固定题面文件与基础镜像，只精炼判题器（tests/）与证明工件（陷阱 traps/、替代解 alternatives/）；四阶段=需求驱动出题→机械校验→盲 rollout 审阅→状态受控迭代。
- **为什么重要**：文件名级细节（instruction.md、environment/、tests/、traps/、alternatives/）说明 Harbor 任务就是一组约定目录结构的工程工件，可直接复现。
- **前后关联**：与 6.1.3 的 Mill 段落一一对应。

### 案例开场（6.1.3）
> 原文关键句：
> *"we walk through the Coding instantiation of MSynth across the standard pipeline, the three targeted pipelines, and the shared Mill refinement loop."*
- **白话解释**：本小节把图 14 的每个模块在 Coding 域落一遍：标准管道→三条定向管道→Mill。
- **为什么重要**：Coding 的判题器最"硬"（测试套件即判题器），最适合看清"造题-验题"全流程（⚠️为何选 Coding 作案例原文未明说，此为我的推断）。
- **前后关联**：下文按四块展开。

### 标准管道①：取材与切分（curation）
> 原文关键句：
> *"It first filters active repositories and merged PRs with balanced sampling, builds per-repository base images using randomized workspace paths ..., and splits each PR cleanly at the file level into a reference code patch and a candidate test patch."*
- **白话解释**：从精选的多语言 GitHub 仓库+PR 湖出发，四阶段造题；均衡采样挑活跃仓库与已合并 PR；每个仓库做基础镜像并用随机化工作区路径（防背目录结构）；把 PR 按文件干净地切成"参考代码补丁"（标准答案）与"候选测试补丁"（判题器）。
- **为什么重要**：PR 天然自带"题目（issue+改动）+答案（补丁）+判题（测试）"，是把真实世界转成 RL 任务的理想原料；路径随机化这种细节都是反背题设计。
- **前后关联**：切出的测试补丁进入下一步的信号验证。

### 标准管道②：多沙盒验证与 F2P/M2P/P2P（environment & signal verification）
> 原文关键句：
> *"repeated multi-sandbox runs then filter out flaky tests ... while classifying deterministic fail-to-pass (F2P), newly added missing-to-pass (M2P), and pass-to-pass (P2P) transitions with PR-relevance checks."*
- **白话解释**：在每个"修复前提交"上装依赖与测试解析脚本；同一配置跑多个沙盒筛掉"时灵时不灵"的不稳定测试；把测试归类为 F2P（修完才过）、M2P（PR 新增测试）、P2P（必须一直过），并核对与 PR 的相关性。
- **为什么重要**：这三类测试构成判题器骨架——F2P/M2P 判"会不会修"，P2P 判"有没有改坏别的"；多沙盒复跑保证信号确定性，RL 最怕奖励噪声。
- **前后关联**：这套信号分类在弱项合成管道中被原样复用。

### 标准管道③：题面合成（specification synthesis）
> 原文关键句：
> *"a specification agent aligns issue descriptions with verified test coverage to write solution-agnostic, leak-free problem statements, followed by semantic-preserving multilingual and stylistic augmentation."*
- **白话解释**：题面 agent 把 issue 描述与已验证的测试覆盖对齐，写出"不限定解法、不泄漏答案"的题面，再做保义的多语言/风格增广。
- **为什么重要**：题面质量决定任务公平——泄漏答案→FP，含糊不清→FN；增广在语义不变的前提下扩多样性。
- **前后关联**：题面与判题器的残余落差，明确留给 Mill 处理。

### 标准管道④：防作弊打包与遗留问题（anti-hack packaging）
> 原文关键句：
> *"packaged into Harbor format with pre-rollout Git history sanitization and isolated dual-container grading ... residual specification-verifier gaps and subtle reward-hacking surfaces remain for Mill to resolve."*
- **白话解释**：打包前清洗 Git 历史（防历史里藏答案线索），判题放隔离双容器（防篡改测试路径）；但上游管道仍会留下"题-判落差"与隐蔽作弊面。
- **为什么重要**：论文诚实承认"造题容易出好题难"——上游只能保证环境能跑、判题器能过，公平性要靠 Mill。
- **前后关联**：自然引出 Mill。

### 定向管道总起
> 原文关键句：
> *"Complementing uniform repository mining, MSynth runs three parallel targeted pipelines ..., each outputting standardized Harbor candidates for Mill."*
- **白话解释**：三条并行通道，都产出标准 Harbor 候选交给 Mill；共同点是由"数据-模型反馈环"驱动——模型哪里弱、哪里错，就造哪里的题。
- **为什么重要**：标准管道只覆盖"真实世界自然发生"的场景，定向管道补的是"该练但自然出现太少"的场景。
- **前后关联**：三条通道分别见下三个单元。

### 通道一：弱项类别合成（Weak-Category Synthesis）
> 原文关键句：
> *"The pipeline first profiles policy performance by task taxonomy and ecosystem to pinpoint underperforming categories, then queries the curated repository and PR data lake specifically for codebases and historical changes matching those profiles."*
- **白话解释**：真实 PR 天然偏科（多文件重构、性能优化、代码库迁移、小众语言生态很少见）；先按任务分类×生态统计模型表现找弱项，再到仓库/PR 湖定向找匹配代码库，复用标准管道全套流程造题。
- **为什么重要**：RL 只会在"有训练任务"的方向上变强——弱项没有题就永远不会好；这是"定向供血"。
- **前后关联**：回应 6.1.1 的"actively targeting frontier capability gaps"。

### 通道二：线上失败模式挖掘（Online Failure-Pattern Mining）
> 原文关键句：
> *"tasks where repeated policy rollouts do not reproduce the mistake are discarded directly rather than made artificially harder"*
- **白话解释**：外部部署在第三方 harness 里、拿不到容器快照，所以先把反复出现的错误抽象成"模式种子"（触发场景+期望行为），再到预置仓库湖里过"repo-fit 检查"（真有代码能触发、约束有公开依据），出题 agent 造完整任务（验证器+替代解+复现该错误的陷阱）；再让目标模型反复试玩——复现不出该错误的题直接丢弃。
- **为什么重要**："复现不出就丢"很关键：硬加难度的题只会教模型乱试，教不会它别犯真实错误。
- **前后关联**：与通道三互补——一个"模式迁移"，一个"原景重放"。

### 通道三：工作区快照重放（Workspace Snapshot Replay）
> 原文关键句：
> *"directly restores the captured workspace snapshot as the initial Harbor container image ... This preserves complex local dependency trees, build configurations, and workspace states that cannot be faithfully recreated from trajectory logs alone."*
- **白话解释**：内部编码反馈（opt-in 同意+合规保障）里有工作区快照：先筛标注原始轨迹、隔离真实编码失败，直接把快照还原成 Harbor 初始镜像（清洗敏感与泄答案内容），在"原生环境"里合成题面与行为/回归验证器。
- **为什么重要**：复杂依赖树、构建配置、工作区状态在"只有轨迹日志"时无法忠实重建——环境保真度决定任务真实性。
- **前后关联**：与通道二的差别就是"有没有原始环境"；合规边界=opt-in+清洗。

### 混训防偏移
> 原文关键句：
> *"training exclusively on narrow targeted batches risks distribution shift and regression on broad coding competence; we therefore co-train Mill-verified targeted tasks with the broad standard-pipeline pool..."*
- **白话解释**：只练定向题会分布偏移、大盘能力回退，所以定向题必须与标准池混训，让"补短板"同时强化泛化。
- **为什么重要**：这是配比思想从 5.2（自然/轨迹混比）延续到 RL 数据——补短板永远以不丢大盘为约束。
- **前后关联**：与 08 分片 Stage 1 的配比理由同构，值得对照读。

### Mill 总起：改动权限设计
> 原文关键句：
> *"Mill holds upstream problem statements and base container images fixed, permitting edits to the verifier and proof deliveries (alternatives and traps) alongside guarded adjustments to execution hooks or reference patches only when they contradict the specification."*
- **白话解释**：所有候选题汇入 Mill；题面与基础镜像冻结，只能改判题器与证明工件（替代解、陷阱），执行钩子/参考补丁仅在与题面矛盾时才可"有守卫地"调整。
- **为什么重要**：保持任务真实性——"改判题器去适配题，而不是改题去适配判题器"，把全部修正压力放在判题侧。
- **前后关联**：四阶段流程与图 15 一一对应。

### Mill 阶段①：Author 盲写独立解（requirement-driven authoring）
> 原文关键句：
> *"the Author first inspects only the problem statement and base repository ... and implement an independent alternative solution, before opening the original tests and reference patch to refine behavioral checks ... and build single-requirement traps."*
- **白话解释**：Author 先"盲做"：只看题面和基础仓库，拆解显式+隐含需求、写一个独立替代解；然后才允许打开原始测试与参考补丁，精化行为检查、恢复未动过的基线回归测试、构造单一需求陷阱。
- **为什么重要**：先盲做再对答案——若先看测试再出题，测试会围着参考解转，测不出含糊题面（FN）；独立替代解是"第二把尺子"防判题器只适配参考答案。
- **前后关联**：单一需求陷阱=每个陷阱只测一个需求，专抓 FP。

### Mill 阶段②：机械门槛（mechanical validation）
> 原文关键句：
> *"an agent-free Mechanical Gate verifying repeated reference passes, no-op failure, complete trap rejection ..., and alternative acceptance ..., with any mismatch triggering an in-attempt repair turn back to the Author."*
- **白话解释**：每次修改必须过"无 agent 的机械门槛"四项：参考解反复通过、空提交必须失败（no-op failure）、所有陷阱必须被拒（压 FP）、替代解必须被收（压 FN）；不匹配就打回 Author 修一轮。
- **为什么重要**：先用零成本机械检查杀掉最蠢的错误（判题器连标准答案都判不过/空提交都能过），再消耗 agent 资源。
- **前后关联**：通过后才进入盲 rollout 审阅。

### Mill 阶段③：盲 rollout 审阅（blind rollout review）
> 原文关键句：
> *"multiple independent, verifier-blind Solver rollouts, audited by a Reviewer that sees only the task as executed ... and replays candidate patches against a structured defect and shortcut taxonomy ... to grade each trial as correct, false negative, or false positive."*
- **白话解释**：多个独立 Solver 盲试（看不到判题器），Reviewer 只看"任务实际执行的样子"（看不到陷阱/替代解/出题报告），按缺陷与投机分类学（无解题、泄漏、坏判题器、过紧/过松的检查、改历史/改测试）给每次尝试定级 correct/FN/FP。
- **为什么重要**：Solver 盲试模拟真实 RL rollout 条件；三角色信息互相隔离（context isolation）是整个流程可信度的根基。
- **前后关联**：分类学每一条都对应一种 FN/FP/reward-hacking 成因。

### Mill 阶段④：状态机与坏题淘汰（state-controlled iteration）
> 原文关键句：
> *"a rule-based Controller classifies each attempt over a bounded number of rounds as clean ..., usable ..., disputed ..., or unsolvable ...; ... persistently unsolved tasks are filtered out before entering the RL training pool."*
- **白话解释**：规则控制器在有限轮数内定态：clean（直接交付）、usable（先存档兜底再冲 clean）、disputed（带审阅发现与错判记录去新 Author 沙盒重试）、unsolvable（拒绝）；最终仍 unsolvable/disputed 的除非有 usable 兜底否则丢弃。
- **为什么重要**："淘汰坏题"与"产出好题"同样重要——宁可少一道题，也不让有争议的判题器污染 RL 信号。
- **前后关联**：闭环终点：争议/失败暴露的问题回流出题管道（图 14 的反馈环）。

## 📌 小结

- **本节核心贡献**：MSynth 把"RL 后训练的任务从哪来"变成一条标准化流水线——Harbor 三件套（Query/World/Verifier）统一任务表示；标准管道供广度、三条定向管道（弱项合成/线上失败挖掘/快照重放）供针对性；Mill 用上下文隔离的 Author→Solver→Reviewer 四阶段循环把 FN、FP、reward-hacking 压下去并淘汰坏题；全程无人工瓶颈，任务供给随算力同步扩展。
- **关键数字/结论**：4 个 RL 域（Coding/Cowork/Computer Use/Cybersecurity）；3 条定向管道；Mill 4 阶段；编码信号三分类 F2P/M2P/P2P；28 条专家轨道、MOPD 合并；RL 算力=预训练预算的 21%。
- **读者带走的一句话**：RL 后训练的燃料不是现成的——要"把真实世界规模化改造成题目+环境+判题器"，再用"出题人盲做、解题人盲试、审题人盲审"的自动化流水线，把题目洗到判分可信为止。
