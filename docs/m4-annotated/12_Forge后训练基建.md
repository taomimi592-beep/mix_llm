# 12 · Forge 后训练基建（6.4. Forge: Robust and High-Efficiency Post-Training Infrastructure）

> 🔗 **全文定位**：本节是第 6 章的"工厂篇"：6.2 讲 RL 配方、6.3 讲 MOPD 合并配方，本节回答"这些配方怎么在 2.74T 参数的模型上量产"。前两节埋的每颗种子都在这里发芽——MOPD 的"专家只做前向打分"长成了 Expert Nodes 的秒级热切换；RL 每步更新权重长成了 Checkpoint Service 与全量 reprefill 的编排；长尾轨迹长成了 Fast MegaEngine 快车道。它大量回引前文组件（MSA2 = 2.1、DSpark = 2.4.3、上下文并行 = 3.2.3、Fast MegaEngine = 3.3.5），是"算力受限下的模型-系统协同设计"这一核心叙事的收口章节：模型侧的每个设计选择，都在系统侧兑现成真金白银的算力。

## 📖 本节导读

本节讲 Forge 后训练基建 + AFlow agent 执行框架。核心结论：RL 后训练系统难，难在**生成与训练耦合**——权重每步更新（旧 KV cache 全作废、负载每步重摆、每步同步存档不可行）、长轨迹贵到不能因单机故障丢弃、还要同时伺候几十种外部 agent harness 和沙箱。Forge 的解法是"四平面解耦 + 预报式调度"：控制面（RL Scheduler）基于"RL 是封闭系统、未来负载可预报"的洞察提前切角色（5–10 秒 P/D 热切换）；计算面 rollout/trainer 共池互转、EPD 分离、专家节点分时复用；权重状态面（Checkpoint Service / Storage Pool / Standby Pool）让 3T 参数专家 10 秒内热切换；任务执行面（AFlow）用零侵入网关把任意黑盒 harness 接进训练。再加双向协同四件套（Tree-MSA 前缀树训练、rollout 驱动 EPLB、DSpark 在线共训 + RAR、共享视觉编码器）与四层容错。带着三个问题读：**为什么 RL 训练系统比预训练和纯推理服务都难？Forge 的"预报"为什么可能、预报什么？AFlow 的"零侵入"到底把侵入与否的分界线画在哪里？**

## 🧰 背景铺底：为什么 RL 训练系统难（先读这个再看原文）

以下均为领域通用背景知识（非本节原文内容），帮没有 LLM 训练经验的读者把地基打平：

- **三种 workload 对照**（本节一切设计的坐标系）：
  - **预训练**：数据静态、训练阶段固定（都是训练）；故障可以"重启续跑"——损失的只是上次 checkpoint 以来的进度。
  - **在线推理服务**：权重长期不变；请求从外部随机到达 → 只能"看着滞后指标被动扩缩容"（reactive autoscaling）；但单请求便宜，丢了重来即可。
  - **RL 后训练**：两头都不占——①权重**每步**变 → 上一轮的所有 KV cache 作废，在飞轨迹必须 reprefill；②一个 iteration 内 prefill/decode 负载剧烈摆动；③一条长轨迹 = 数十分钟级的计算累积，单机故障不能让轨迹作废、更不能让整个作业重启；④rollout（生成）与 trainer（学习）必须在**同一个循环里互相喂**——时间线必须精心编排。**"生成与训练耦合"这五个字就是本节所有设计的总对手。**
- **prefill / decode / KV cache 30 秒版**：prefill = 把整段提示/历史一次性读入并建立 KV cache，算力密集（大矩阵乘）；decode = 逐 token 生成，访存密集（每步都要读全部 KV cache）；KV cache 占加速器 HBM，**权重一变，旧 cache 全部作废**。P/D 分离（PD disaggregation）= 把两种负载拆到不同实例各自优化，但切分比例要随负载调整。
- **MoE / EPLB 30 秒版**：MoE 每 token 只激活部分专家 FFN，专家分布在不同节点上；流量偏斜会让个别专家过热。EPLB（expert parallelism load balancing）= 均衡专家负载的布点策略（搬移/复制热点专家）。
- **投机解码 30 秒版**：小 draft 模型先猜 k 个 token，大模型一次前向并行验证；猜对的直接收下，猜错从错处重猜。EAL（expected acceptance length，期望接受长度，含 bonus token）= 每轮验证平均收下几个 token——越大越快。
- **容错 30 秒版**：HPC 的常规手段是 checkpoint-restart（存档→崩溃→回档重跑）；对 RL 不够用（详见单元㉗）。

## 📄 校对后原文

> 校对说明：本分片含两个 MinerU 伪标题，均已按 SPEC 修复并回正文——"## Decode pools."原为前一句"…preserving high aggregate throughput on Regular **Decode pools.**"的句尾被误判为标题；"## so the draft model tracks the evolving policy."原为前一句"…synchronized to inference engines alongside updated policy weights every step **so the draft model tracks the evolving policy.**"的句尾（两句之间隔着 Figure 27，图保留原位）。另有一处断行修复：6.4.2 共享视觉编码器段落"streaming features over / RDMA"处被 MinerU 拆成两段，已合并。8 条图表引用（Figure 20–27 的 images/...）与全部 LaTeX（$\sim 7$、top- $K$ 等）原样保留；6.4.3/6.4.4 的条目列表恢复为标准 md 列表（MinerU 的 `\-` 转义已还原）；每段英文前加中文小标题。

### 6.4. Forge: Robust and High-Efficiency Post-Training Infrastructure

**【开场：为什么预训练/服务栈都撑不住 RL 后训练】**

Turning the domain-specialized RL (Section 6.2) and adaptive MOPD (Section 6.3) recipes into production runs on a 2.74T model requires overcoming system bottlenecks that standard pre-training and serving stacks are not built to handle. Specifically, scaling reinforcement learning for dozens of external agent harnesses, heavy-tailed multi-turn rollouts, and dozens of experts hinges on three system properties: **stability, efficiency, and flexibility**. First, hardware and instance faults occur routinely during extended runs at cluster scale, yet policy weights update every RL step and long-horizon trajectories are expensive to generate; fine-grained online fault tolerance is therefore essential to avoid coarse-grained job restarts that roll back progress and waste compute. Second, multi-turn interactions produce heavy-tailed trajectory lengths and sharp intra-iteration shifts in workload regimes, while rollout and training share substantial reusable computation and intermediate states; static resource partitioning and isolated execution leave severe cluster bubbles and redundant work. Third, large-scale post-training must simultaneously support online RL and MOPD across diverse external agent harnesses and sandbox environments, requiring a clean decoupling between underlying resource scheduling and upper-layer task execution. To meet these demands at scale, we substantially advance our post-training framework Forge (Chen et al., 2026) and pair it with AFlow, a zero-intrusion agent execution layer, unifying predictive cluster scheduling, bidirectional rollout–training co-optimization, and tiered online fault tolerance.

![](images/1a0c04aa29349f4e0fee8e3a0add43829756d18f345f068de7ff3d88c55cd43c.jpg)  
Figure 20 | Overall architecture of Forge. Rollout and Trainer colocate on a shared accelerator pool orchestrated by the RL Scheduler, with Encode–Prefill–Decode (EPD) disaggregation, switchable P/D instances, and a low-latency Fast MegaEngine tier on the rollout side, alongside time-multiplexed Expert Nodes for OPD. Checkpoint Service, a distributed Storage Pool, and a Standby Node Pool form a unified weight, state, and cache plane, while AFlow decouples external agent harnesses and sandboxes behind the Inference Gateway.

#### 6.4.1. RL Architecture and Scheduling

**【总架构：一个池子两种角色，控制面统一调度】**

Overall Architecture. Figure 20 illustrates the architecture of Forge. In the compute plane, Rollout and Trainer colocate on a shared accelerator pool, where the control-plane RL Scheduler dynamically switches all or a subset of nodes across roles according to the iteration phase and live workload. Within rollout, inference follows an Encode–Prefill–Decode (EPD) disaggregation: Vision Encoder nodes are shared between inference and training, Prefill and Regular Decode instances support online in-place role hot-switching, and the decode tier additionally provisions Fast MegaEngine (Section 3.3.5) instances dedicated to low-latency decoding of long-tail requests. Under on-policy distillation (OPD), a separate pool of Expert Nodes is managed by the Expert Scheduler, allowing multiple frozen expert models to swap weights on demand and time-multiplex shared hardware. Upper-layer task execution is hosted by the companion AFlow framework, which connects external agent harnesses and sandbox environments non-invasively through a unified Inference Gateway.

![](images/f02ccd50de74f711bedce226af5b415e2689c4f1f2fce222e2581395711d7178.jpg)  
Figure 21 | Execution timeline across one RL iteration. Student rollout and trainer nodes transition from an all-prefill reprefill opening to workload-aware P/D hot-switching with proactive Fast MegaEngine routing, followed by a semi-asynchronous tail overlapped with policy training and weight synchronization (WS). Under OPD (top), Expert Nodes score completed trajectories in parallel with rollout and host Fast MegaEngine instances for residual student stragglers during the training window.

**【权重与状态平面：Checkpoint Service + 两个池】**

Connecting all compute components is Checkpoint Service, a unified weight and state plane for policy synchronization, trainer-state offloading, failure recovery, and expert hot-switching. Beyond the dedicated accelerator pool of each RL job, Forge pairs a distributed Storage Pool with a Standby Node Pool: the storage pool aggregates host DRAM and SSDs across active and standby nodes to host cached vision embeddings, the global prefix KV cache, and Checkpoint Service states for cross-stage reuse, while standby nodes run as preemptible low-priority rollout nodes during normal operation and can be reclaimed on demand by higher-priority cluster workloads or to replace faulty RL nodes online.

**【一个 RL iteration 的时间线：reprefill → 稳态 → 半异步 → 广播】**

Execution Timeline of an RL Iteration. Figure 21 traces the role transitions across a single RL iteration. At the start of each iteration, freshly updated policy weights invalidate all KV caches from the preceding round, requiring every in-flight trajectory to reprefill its accumulated context under the new weights. All rollout nodes therefore begin in the Prefill role to maximize reprefill throughput. Once reprefill completes, execution enters steady-state generation, adapting the Prefill-to-Decode ratio from workload forecasts while routing predicted long-tail trajectories early to Fast MegaEngine. As soon as completed trajectories assemble a full training batch, the iteration enters a semi-asynchronous phase in which the primary node pool switches to Trainer for the policy update while the remaining nodes run Fast MegaEngine to finish residual stragglers. Upon completion of the training step, updated weights are broadcast through Checkpoint Service, and all nodes switch back to Prefill for the next iteration.

**【OPD 时间线变体】**

Under OPD (Figure 21, top), Expert Nodes score completed student trajectories in parallel with rollout so scoring latency is hidden behind generation. During the training window, all student nodes switch to Trainer while unfinished stragglers migrate to Fast MegaEngine instances on the Expert Nodes.

![](images/53105780687f72c3891980d96946a81b64161f6106cd31f7a82b741e3a2a173d.jpg)  
Figure 22 | Coordinated predictive rollout scheduling between AFlow and the Forge RL Scheduler. AFlow tracks all active sessions in a Global Session Table and forecasts tool-return waves and remaining trajectory turns/tokens via a Unified Trajectory Predictor; the RL Scheduler consumes these live states and forecasts to drive proactive P/D role switching and early top-K long-tail routing to Fast MegaEngine.

**【预测式调度的世界观：RL rollout 是封闭系统】**

Predictive Rollout Scheduling. Across and within agentic RL iterations, inference workload fluctuates sharply: at the start of each iteration, clearing stale KV caches from previous policy weights requires every active trajectory to reprefill its accumulated context; during steady-state multi-turn execution, the optimal Prefill-to-Decode (P/D) ratio shifts continuously; and toward the end of an iteration, even under Windowed FIFO control, residual long-tail stragglers leave serving concurrency sparse. Reactive autoscaling—such as lagging P/D reallocation driven by trailing traffic metrics—reflects an open-world online serving mindset where external arrival order, volume, and intervals are uncontrollable. In contrast, **RL rollout is a closed, globally controlled system**: total concurrency and session entry and exit are bounded by the framework, the active turn, tool call, and accumulated context of every session are centrally tracked, each completed tool call deterministically either enters the next inference turn or terminates the trajectory, and even simulated user turns fire instantaneously without unpredictable human delay. Upcoming inference demand can therefore be computed and forecast ahead of time to reconfigure serving capacity proactively.

**【AFlow 侧：全局会话表 + 统一轨迹预测器】**

Building on this insight, we co-design predictive rollout scheduling across AFlow and Forge (Figure 22). On the task-execution side, AFlow maintains a Global Session Table tracking the real-time state of every active session across external agent harnesses and sandboxes, paired with a model-based Unified Trajectory Predictor that forecasts remaining tool-call duration and tool-output token length—alongside remaining interaction turns and future generation tokens—from live session states. AFlow reports these standardized states and forecasts to Forge at fixed intervals (5 s in production), abstracting away upper-layer harness and sandbox details.

**【调度器侧：lookahead 成本模型 + top-K 长尾路由】**

On the control plane, Forge's global RL Scheduler formulates a lookahead cost model over online-captured prefill and decode profile tables, explicitly accounting for HBM KV capacity constraints and the cost of P/D switching itself. At each scheduling interval, it solves for the optimal P/D split over the upcoming horizon and triggers a proactive switch whenever the projected throughput gain exceeds a net-benefit threshold, while letting request queues absorb brief spikes that do not amortize switching overhead. In parallel, the scheduler ranks active sessions by predicted remaining generation length and turns, routing the top- $K$ long-tail trajectories early to low-latency Fast MegaEngine instances (Figures 20 and 21) to shave the heavy tail while preserving high aggregate throughput on Regular Decode pools.

**【5–10 秒原地热切换与收益数字】**

Realizing global throughput gains from lookahead scheduling hinges on both accurate demand prediction and minimal reconfiguration overhead. On M4, Forge achieves 5–10 s in-place P/D hot-switching: beyond the unavoidable weight communication and resharding across differing Prefill and Decode parallelism layouts, role transitions incur virtually zero extra overhead. All runtime states, execution graphs, and metadata required by both roles are pre-captured at startup within reserved virtual address ranges, with physical accelerator memory mapped on demand only for the active role, allowing interrupted in-flight requests to resume seamlessly with their emitted token prefixes intact. Compared with a fixed P/D split and reactive lagging P/D switching, predictive rollout scheduling improves effective rollout throughput (completed trajectories per unit time) by 51% and 13%, respectively.

**【快车道半异步 RL：长尾、staleness、Windowed FIFO 卡头】**

Fast-Lane Semi-Asynchronous RL with Fast MegaEngine. Multi-turn tool interactions and extended reasoning chains produce a small fraction of extreme long-tail trajectories. When unfinished trajectories span multiple policy updates across iterations, they accumulate substantial off-policy staleness that degrades training stability; meanwhile, under the Windowed FIFO controller—which bounds off-policy staleness by consuming completed groups and admitting new prompts only within a bounded sliding window past the oldest unfinished group—persistent head-of-window stragglers stall window advancement and prompt replenishment, throttling effective cluster throughput. At the same time, RL training typically operates at a fixed global batch size dictated by algorithmic constraints; as trainer node counts scale linearly, rising pipeline bubbles and communication shares yield diminishing marginal gains in training throughput, allowing a small fraction of compute to be dedicated to straggler acceleration at negligible cost to training speed.

**【解法三件套与 P90/P99 数字】**

To address both issues, Forge combines predictive long-tail routing, Fast MegaEngine, and semi-asynchronous execution, where Fast MegaEngine (Section 3.3.5) leverages persistent megakernels to deliver ultra-low per-token decoding latency at small batch concurrency. During steady-state rollout, the scheduler leverages the Unified Trajectory Predictor to route predicted top-K long-tail sequences to Fast MegaEngine early, compressing straggler duration at the source to keep the FIFO window advancing smoothly. Once completed trajectories within the window fill a training batch, Forge transitions immediately into the semi-asynchronous phase: the primary rollout pool switches to Trainer to start the policy update, while a small subset of Fast MegaEngine nodes forms a fast lane that absorbs remaining in-flight stragglers—migrating KV context states directly to avoid reprefill and recording per-segment policy versions and behavior log-probabilities for off-policy correction, thereby overlapping low-concurrency tail completion with training. Under OPD (Figure 21), because most trajectories are already scored in parallel with rollout, all student nodes enter training while residual student stragglers reuse lightly loaded Expert Nodes running Fast MegaEngine. In production training, this co-scheduled design reduces P90 and P99 off-policy staleness by 37% and 68%, respectively, without degrading overall rollout or training throughput.

**【Checkpoint Service：为什么传统存储两头不靠】**

Checkpoint Service. During RL training, scenarios such as trainer-to-rollout weight synchronization, Prefill-Decode (PD) instance hot-switching, and time-multiplexing expert weights in MOPD all demand efficient and reliable weight conversion and transfer. Conventional storage services cannot manage tiered shared filesystems, DRAM, and accelerator HBM, whereas existing tiered-storage solutions cannot handle the intricate weight format conversions required across training and rollout frameworks. To bridge this gap, we built Checkpoint Service, unifying tiered storage management with general-purpose weight transformation into a single plane so that weights flow rapidly across all RL components.

![](images/c14f75fe18675e62d1d7c1e4955800047757a8140669b79d195aba236c097020.jpg)  
Figure 23 | Per-instance scoring throughput without and with expert hot-switching. (a) Without expert switching, dedicating one instance per expert leaves instances 2–4 largely underutilized or idle under skewed domain traffic. (b) With low-overhead expert switching, a shared instance time-multiplexes multiple experts to sustain high scoring throughput.

**【40+ 专家同时批卷：时间复用】**

Consider multi-expert scoring in MOPD. A single MOPD experiment in M4 may simultaneously run over 40 vertical-domain expert models to score trajectories generated by the student model. Because request volumes are highly skewed across domains, dedicating a separate instance to each expert leaves many accelerators idle and wastes compute (Figure 23). Only by sharing the same pool of instances across multiple experts via time-multiplexing can we fully saturate per-instance compute.

**【切换延迟账：100 秒 → 10 秒内】**

However, instance sharing is viable only if switching overhead is sufficiently low; loading weights from a filesystem on every switch would incur over 100 seconds of I/O latency, wiping out the compute savings gained from multiplexing. Checkpoint Service addresses this by preloading weights from the filesystem into a distributed storage pool. Once the Expert Scheduler issues a switch command, the target instance fetches its corresponding weight shards directly from the pool at high speed over RDMA. With this design, we cut the weight-switching latency of a 3T-parameter model to under 10 seconds.

**【Expert Scheduler 何时切】**

The Expert Scheduler decides when to trigger a switch. Under normal operation, switches are triggered only when a candidate expert's queue depth substantially exceeds that of the active expert (Figure 24a). Once the next training batch is stalled solely on a small number of unscored samples, the scheduler proactively issues a switch to drain the expert backlog blocking the window head (Figure 24b).

**【Delta 热切换：只传差量】**

Moreover, we introduced Delta-Based Expert Hot-Switching. Because domain experts are fine-tuned from a shared base model, the weight differences among them are relatively small. We precompute these weight deltas, compress them, and store them in the distributed pool; during an expert switch, instances simply fetch the compressed deltas over RDMA and decompress them directly on the accelerator. In our experiments, compressed weight deltas occupy just 1%–10% of the full checkpoint size, allowing the storage pool to hold significantly more expert models ready for rapid switching.

![](images/178bde3ee6a4565262c9b0a9b468f7906e353b08f4cd213d0b4286360178293f.jpg)  
Figure 24 | Delta-based expert hot-switching for MOPD. (a) Normal mode: per-instance max-queue scheduling and parallel shard loading from Checkpoint Service. (b) Blocking mode: preemptive switching to the expert holding up the head-of-window trajectory under Windowed FIFO.

#### 6.4.2. Bidirectional Rollout–Training Co-Optimization

**【双向协同总起：rollout 的副产品喂训练，训练反哺 rollout】**

Because RL training directly consumes trajectories generated by rollout, intermediate artifacts produced during rollout—branching call trees, MoE token routing decisions, actual speculative decoding trigger positions, and visual encodings—provide rich structural signals for accelerating training; conversely, training supplies subsequent rollouts with a continuously aligned draft model and rebalanced expert placements. We co-design four bidirectional rollout–training optimizations around this closed loop.

**【Tree-MSA：轨迹是棵树，共享前缀只算一次】**

Tree-MSA: Prefix-Shared Tree Training. Agentic trajectories naturally exhibit tree structures: context compaction, history rewriting, and sub-agent calls cause multiple model invocations within a single trajectory to share long common prefixes before diverging. Expanding each call into a separate linear training sample recomputes shared prefixes across branches (Figure 25(a)), incurring substantial redundant compute at hundred-thousand-token contexts. We introduce Tree-MSA, which merges calls from the same trajectory along MSA2 KV-block boundaries (Section 2.1) into a single prefix tree on the data side, storing and computing shared prefixes once per packed sequence. On the model side, tree attention restricts each token to attend only to its branch's ancestor path, after which forward outputs are unmerged via position mappings to evaluate per-call losses, preserving exact loss and gradient equivalence with independent sequence training while eliminating prefix recomputation.

**【装箱问题：main-path-first packing】**

To bound single-step activation memory, merged inputs are packed into sequence rows of fixed capacity M. When a prefix tree exceeds M, its calls must be partitioned across multiple rows, with each row retaining the ancestor prefixes required by its assigned calls so forward and backward passes execute independently without passing state across micro-batches. Because agentic trajectories typically consist of one continuously extending main path alongside short branches left by earlier history rewrites, naive insertion-order packing fills the first row with early short branches and forces subsequent rows to replicate deep shared prefixes along the main path. Tree-MSA adopts main-path-first packing (Figure 25(b)), packing the longest main path and its deep forks into the primary row first while splitting out only shallow near-root branches; this minimizes cross-row prefix replication and leaves contiguous space in secondary rows to pack additional trajectory trees.

![](images/9539ab6e5125da269939224b19e13eed90aba345a1923c5b3413c75aac4baeb7.jpg)  
Figure 25 | Tree-MSA prefix-shared tree training and capacity-aware packing. (a) Merging multi-turn calls of a trajectory into a prefix tree eliminates redundant prefix recomputation across branches under tree attention. (b) Under a fixed sequence-row capacity M, main-path-first packing avoids the cross-row deep-prefix replication incurred by insertion-order packing and preserves contiguous free capacity for other trees.

**【Tree-MSA × MSA2：树掩码下的索引与上下文并行】**

Under M4's MSA2, the Index Branch is likewise constrained by the tree mask during historical scanning and top-k block selection so invisible blocks on sibling branches are never selected. Moreover, under a tree mask, each query's index-scan volume scales with its visible ancestor path length rather than its physical sequence position; building on our tree-aware MSA2 indexer, Tree-MSA adapts context parallelism (Section 3.2.3) to partition ranks by actual scan workload, coalesce cross-node historical KV transfers at node granularity, and overlap communication with dual-branch MSA2 computation.

**【Rollout-driven EPLB：刚生成的轨迹 = 精准的负载预告】**

Rollout-Driven Expert Load Balancing. Both MoE training and inference efficiency are sensitive to expert routing imbalance. Whereas pre-training expert parallelism load balancing (EPLB) (DeepSeek-AI, 2025a) can only extrapolate future load from historical steps, RL trains directly on trajectories just generated by rollout under bounded semi-asynchronous lag; per-token routing decisions recorded during rollout therefore accurately approximate the actual routing load of the upcoming training step while capturing load trends for the next rollout round. Forge implements rollout-driven EPLB by returning per-token expert assignments from inference engines during generation to jointly balance training and rollout (Figure 26).

![](images/b064910f24cf84e5e8c6cd4082a30cbbe4f42a6ced26849c36281738a85784c1.jpg)  
Figure 26 | Rollout-driven EPLB across training and rollout. Per-token routing statistics recorded in step n-1 rollout guide (1) mini-batch cross-node Expert Shuffle and (2) per-layer intra-node temporary-buffer Expert Duplication during step n-1 training, as well as (3) static cross-node resident expert and replica placement upon weight synchronization into step n rollout.

**【两级均衡：跨节点 Shuffle + 节内 Duplication + Rollout EPLB；15%/18%/6%】**

Constrained by both optimizer-state memory and inter-node communication bandwidth, the trainer cannot dynamically replicate experts at scale across the cluster and instead resolves load skew across inter-node and intra-node tiers. Before each training step (e.g., step n-1), Forge executes a cross-node Expert Shuffle across the expert-parallel group from aggregated mini-batch routing counts, swapping clustered hot experts on overloaded nodes with cold experts on peer nodes—migrating expert parameters and optimizer states together—and keeping that placement fixed within the step. During each single-layer MoE execution inside the step, layer-local hotspots are resolved via intra-node Expert Duplication: hot expert weights for the current layer are streamed over high-bandwidth intra-node interconnects into a per-layer temporary buffer on peer accelerators within the same node, splitting that expert's token batch across multiple accelerators and reducing gradients in backward; the buffer lives only for the current layer and is immediately reused by the next layer without adding resident parameter or optimizer memory. On the rollout side, which carries no optimizer-state overhead, weight synchronization into step n updates cross-node resident expert mappings and redundant replica slots directly from step n-1 routing statistics (Rollout EPLB), balancing accelerator loads via a static resident layout throughout the rollout step. Compared with a baseline without EPLB, this joint design improves training efficiency by ~15%, increases rollout Decode throughput by 18%, and yields a 6% rollout Prefill throughput gain in small-EP regimes.

**【DSpark 在线共训：draft 模型会掉队】**

Online DSpark Co-Training with Rollout Anchor Replay. The DSpark draft model (Cheng et al., 2026) (Section 2.4.3) is initially distilled from the starting policy. As RL continually updates the policy, distributional divergence between the draft and target models widens, causing speculative acceptance length to decay steadily. We therefore co-train DSpark online with the policy throughout RL: DSpark directly reuses backbone hidden states from the policy forward pass under a weighted auxiliary loss and is synchronized to inference engines alongside updated policy weights every step so the draft model tracks the evolving policy.

![](images/3d8dc1498b0a4a7951e0c7a87ec67c964c9a8591408d659b24c8a7fbbfc6ac64.jpg)  
Figure 27 | Expected acceptance length (EAL, including the bonus token) of DSpark over RL training steps on a coding RL task under a frozen draft model, joint training without Rollout Anchor Replay (RAR), and joint training with RAR.

**【RAR：把训练锚点对准真实拒绝点】**

The distribution of supervised positions is equally critical. During rollout, the draft model is most frequently rejected at high-entropy token positions of the target policy, which concurrently become the starting anchors for subsequent speculative drafting blocks; actual rollout drafting anchors are therefore distributed non-uniformly across sequences. Under a fixed training anchor budget, uniformly sampling anchors across the full sequence spends much of its supervision on low-entropy positions that already achieve high acceptance rates, under-allocating capacity to true rejection-induced block starts. We therefore introduce Rollout Anchor Replay (RAR), which records actual speculative anchor positions during rollout and samples training anchors directly from these true rollout anchor locations during optimization, substantially improving draft learning efficiency under the same anchor budget.

**【图 27 的数字：4.42→4.23 vs 4.4–4.6】**

Figure 27 compares expected acceptance length (EAL, counting the bonus token) across three configurations on a coding RL task. With a frozen draft model, EAL declines steadily from a mean of 4.42 over the first 10 steps to 4.23 over the final 10 steps, a drop of roughly 0.2. Joint training without RAR closely tracks the frozen baseline, demonstrating that uniform joint supervision alone fails to counter policy drift. Combining joint training with RAR keeps EAL fluctuating within a narrow 4.4–4.6 band, preserving draft acceptance throughout RL training.

**【共享视觉编码器：两次算一次（+4.6%）】**

Shared Vision Encoder. In naive multimodal RL, each image undergoes preprocessing and ViT forward computation once during rollout and again during training. When the ViT and projector are frozen during RL and image preprocessing is bitwise-aligned across inference and training, both passes produce identical embeddings, allowing training to directly reuse visual features already computed during rollout.

Building on EPD disaggregation, Forge decouples visual encoding into dedicated Vision Encoder nodes shared between rollout and training. Visual embeddings computed during rollout are written directly into the global Storage Pool and reused across both multi-turn prefill requests and trainer nodes. Upon cache misses, the trainer treats the shared Vision Encoder pool as a remote stage preceding pipeline stage 0, pipelining encoding at micro-batch granularity and streaming features over RDMA directly to trainer nodes so visual computation stays hidden behind language-model compute. Beyond eliminating redundant visual preprocessing and ViT forward passes on the trainer, this design clears raw image tensors and ViT activations from trainer accelerators and prevents heterogeneous ViT computation from disrupting language-model pipeline-parallel balance, improving average end-to-end throughput by 4.6% on multimodal RL workloads.

#### 6.4.3. Tiered Online Fault Tolerance

**【RL 容错为什么比预训练难】**

At cluster scale, hardware and process faults are routine, and RL recovery is harder than pre-training: policy weights change every step, ruling out per-step synchronous checkpointing, while long-horizon agent trajectories cannot be discarded on a single-instance crash. We therefore keep fast-recoverable copies of live states and apply the lowest-cost recovery per fault type:

- **Per-iteration async snapshots.** Each step, the trainer asynchronously persists model and optimizer states alongside weight sync and rollout, capping lost progress at one iteration. Once persisted, host-memory copies are freed and mounted into the rollout KV cache pool.
- **HBM-resident fast recovery.** After weight sync, inference engines pass accelerator weight handles by reference to a local holder daemon so live weights survive process crashes. A replacement instance reclaims them in $\sim 7$ s (falling back to Checkpoint Service's memory plane for cross-node rebuilds), while AFlow sandboxes persist and in-flight requests fail over with prefixes intact.
- **Tiered fault handling.** Hardware health telemetry distinguishes transient crashes from machine-level failures (e.g., ECC or NIC faults): transient faults restart workers in place, whereas hardware faults swap in a standby node without restarting the job.
- **Preemptible standby pool.** Forge standby nodes run as low-priority rollout workers and contribute DRAM/SSD to the global KV-cache and Checkpoint Service pool until preempted by high-priority jobs (rerouting in-flight requests without losing trajectories) or RL failover (pulling live states from Checkpoint Service to join the target group).

#### 6.4.4. AFlow: Zero-Intrusion Agent Execution Framework

**【AFlow 解决什么：黑盒 harness 零改造上车】**

Agentic RL rollouts extend far beyond standalone token generation, requiring end-to-end execution loops that tightly couple models, tools, sandboxes, and evaluation logic. Because diverse tasks rely on distinct external agent harnesses, customizing the training framework—or instrumenting harness source code—for each integration would bottleneck scalability and introduce train-deploy skew. Paired with Forge, we introduce AFlow, a zero-intrusion agent execution framework that on-boards arbitrary black-box harnesses into RL training with zero modifications to either the harness or the underlying training engine.

**【网关级解耦：在模型边界上做手脚】**

Gateway-Level Harness Decoupling. AFlow decouples agent execution from RL training via standard model-inference APIs. While AFlow orchestrates end-to-end environment interaction and evaluation, Forge interposes an OpenAI- and Anthropic-compatible Inference Gateway at the model boundary to transparently bind incoming requests to training tokens, behavior log-probabilities, and trajectory metadata. Consequently, any harness capable of routing its model endpoint to the gateway can participate directly in RL, sharing a unified task specification across training and evaluation.

**【动态注入 + 请求分类 + 梯度掩码】**

To reconcile black-box harnesses with RL training semantics non-invasively, the gateway dynamically injects sampling parameters, generation budgets, and trajectory identifiers without touching harness internals. Moreover, because a single rollout often emits heterogeneous model calls, Forge classifies incoming requests into main dialogue turns, context compactions, and auxiliary invocations to selectively mask policy gradient updates, while centrally adjudicating trajectory termination and truncation within its data plane. Onboarding a new harness thus requires no changes to Forge while preserving production-faithful prompts, tool invocations, and context management.

**【三层架构：Task Representation / Abstraction / Runtime】**

Three-Tier Architecture. AFlow is structured into three decoupled layers—Task Representation, Abstraction, and Runtime—designed to maximize benchmark compatibility, harness extensibility, and execution flexibility:

- **Task Representation.** Tasks are specified declaratively as data: each entry encapsulates the harness recipe, user query, sandbox image, reward logic, and runtime budgets (e.g., context window and output token limits). Alongside native AFlow schemas, this layer natively ingests Harbor and Uni-Agent formats, allowing existing benchmarks to be onboarded at minimal migration cost.
- **Abstraction.** AFlow factors agentic workloads into modular Agent and Service primitives. The Agent primitive wraps either white-box policies or heterogeneous external harnesses—such as Claude Code (Anthropic, 2026a), Codex (OpenAI, 2026a), OpenCode (OpenCode, 2026), and MiniMax Code—behind a uniform interface for drop-in harness swapping. Meanwhile, stateful external dependencies, ranging from CPU/accelerator sandboxes and Redis-backed key-value stores to composite reward evaluators, are encapsulated as pluggable Services.
- **Runtime.** Distributed workers concurrently orchestrate thousands of isolated, long-horizon stateful sessions, binding trajectories, execution logs, and rewards to persistent session identifiers across RL training, evaluation, and synthetic data generation. Beyond single-agent rollouts, the runtime supports flexible multi-worker topologies—such as collaborative or dual-agent workflows where distinct workers operate over shared service instances prior to reward aggregation—scaling RL to complex, realistic environments.

## 🔑 术语注释（逐词）

| 术语 | 白话解释 | 在本文中的意义 |
|---|---|---|
| Forge | MiniMax 的后训练基建框架（引文 Chen et al., 2026） | 本节主角：RL 架构调度 + 双向协同 + 容错的载体 |
| AFlow | 零侵入 agent 执行框架，Forge 的伴生组件 | 把任意黑盒 harness 接进 RL 训练的"任务执行面" |
| post-training（后训练） | 预训练之后的全部训练：SFT、RL、蒸馏等 | 第 6 章主题；本节是它的基建底座 |
| rollout | 让模型在环境里跑任务产生轨迹的过程（也是执行该过程的节点角色） | Forge 计算面两大角色之一 |
| Trainer | 做策略更新的训练节点角色 | 计算面两大角色之二；与 rollout 共池互转 |
| colocation（共池/共置） | rollout 与 trainer 共用同一加速器池，按阶段切换角色 | 消灭"静态切分"造成的集群气泡 |
| RL Scheduler | 控制面的全局调度器 | 按预报做 P/D 切换、长尾路由、角色编排 |
| Expert Scheduler | 专家节点池的调度器 | 决定何时把哪个专家的权重换上实例（图 24） |
| EPD disaggregation | Encode–Prefill–Decode 三段推理分离：视觉编码/预填充/解码各为独立实例角色 | 本文推理架构（3.3）在 RL 里的复用；P/D 可热切换 |
| Prefill / Decode | 把上下文一次性读入建 KV cache / 逐 token 生成 | 两种负载形态；最优 P/D 比例在一个 iteration 内持续漂移 |
| P/D hot-switching（P/D 热切换） | 实例在线从 Prefill 角色切换成 Decode 角色（或反向） | M4 上 5–10 秒完成；"原地"指运行时状态预捕获、几乎零额外开销 |
| Vision Encoder（视觉编码节点） | 专门跑视觉编码的实例，推理与训练共享 | EPD 的一环；6.4.2 的"共享视觉编码器"建立在其上 |
| Fast MegaEngine | 低延迟解码引擎（3.3.5），用持久 megakernel | 专啃小并发长尾请求的"快车道" |
| megakernel（持久 megakernel） | 常驻 GPU 的超大融合内核 | 让小批量并发下单 token 解码延迟超低 |
| long-tail trajectories / straggler | 重尾分布中特别长/特别慢的轨迹（掉队者） | 快车道的服务对象；P99 的主要来源 |
| Expert Nodes / OPD | 专家节点池 / on-policy distillation 的缩写 | MOPD（6.3）在系统侧的形态：冻结专家分时复用共享硬件 |
| Checkpoint Service | 统一"权重与状态平面"：分层存储管理 + 通用权重变换 | 策略同步、状态卸载、故障恢复、专家热切换都走它 |
| Storage Pool | 分布式存储池：聚合活跃+待机节点的 DRAM/SSD | 存视觉 embedding 缓存、全局前缀 KV cache、检查点状态 |
| Standby Node Pool（备用节点池） | 平时当可抢占低优先级 rollout 节点的待机池 | 忙时兜底：被高优先级作业抢占或顶替故障节点 |
| preemptible（可抢占） | 低优先级任务可被高优先级任务随时夺走资源 | 备用池的运行模式 |
| Inference Gateway（推理网关） | 兼容 OpenAI/Anthropic 协议的模型 API 边界代理 | AFlow 零侵入的关键：harness 只需把端点指向它 |
| reprefill | 权重更新后，在飞轨迹用新权重重算全部累积上下文 | "生成-训练耦合"的直接后果；iteration 开局的洪峰 |
| KV cache | 注意力的键值缓存，占 HBM | 权重一变全部作废；前缀 KV cache 可跨阶段复用 |
| policy weights / weight synchronization (WS) | 正在训练的策略权重 / 把新权重广播给推理引擎 | 每个 RL step 一次；图 21 的 WS 即此 |
| Windowed FIFO | 有界滑动窗口的先进先出控制器：只在最老未完成组之后的窗口内消费完成组、放行新题 | 窗口头上的"钉子户"轨迹会卡死整个窗口 |
| off-policy staleness（陈旧度） | 轨迹采样时的策略版本与当前训练版本的偏差累积 | 太大伤训练稳定性；快车道把它 P90/P99 降 37%/68% |
| behavior log-probabilities | 采样时刻策略对各 token 的 log 概率 | off-policy 校正（重要性加权）的原料；网关自动绑定 |
| P90 / P99 | 第 90/99 百分位数：把样本排序后取 90%/99% 位置的值 | 衡量"最慢的那批有多慢"——长尾指标 |
| RDMA | 远程直接内存访问：绕过 CPU 的网卡直传技术 | 权重分片、视觉特征的高速搬运通道 |
| HBM / DRAM / SSD | 加速器高带宽显存 / 主机内存 / 固态盘 | 三级存储介质；Checkpoint Service 统一管理 |
| resharding（重分片） | 权重在不同并行布局间重新切分 | P/D 热切换中"不可避免的开销" |
| lookahead cost model（前瞻成本模型） | 基于 prefill/decode 剖面表预测未来负载/收益的调度模型 | 显式计入 HBM 容量与切换成本；收益过阈值才真切 |
| profile tables（剖面表） | 在线采集的 prefill/decode 性能画像数据 | 成本模型的原料 |
| Global Session Table | AFlow 维护的全局会话表：每个活跃会话的实时状态 | 上层状态标准化上报（5 秒一次）给 Forge |
| Unified Trajectory Predictor | 统一轨迹预测器：预报剩余工具时长/输出 token/轮数/生成 token | "预报"的数据来源；模型驱动而非拍脑袋 |
| tool-return wave（工具返回波） | 工具调用批量返回形成的推理负载波动 | 可被预报的"波浪"之一 |
| cluster bubbles（集群气泡） | 静态资源切分造成的算力闲置碎片 | 共池 + 角色切换要消灭的东西 |
| Tree-MSA | 前缀共享树训练：把同轨迹多次调用合并成一棵前缀树训练 | 6.4.2 第一件套；与独立序列训练严格等价 |
| prefix tree / tree attention | 多次调用共享前缀组成的树 / 每 token 只看见祖先链的注意力掩码 | 共享前缀只算一次的机制 |
| MSA2 | M4 的稀疏注意力架构（2.1） | Tree-MSA 沿其 KV 块边界合并；Index Branch 须守树掩码 |
| KV-block / Index Branch | MSA2 的 KV 分块 / 历史扫描+top-k 块选择的检索分支 | 树掩码下兄弟分支的不可见块绝不被选中 |
| packing capacity M | 固定序列行容量（单步激活显存上限） | 树超 M 要跨行拆分，每行带上所需祖先前缀 |
| main-path-first packing | 最长主路+深叉先装主行、只拆近根浅枝的装箱策略 | 最小化跨行深前缀复制（图 25b） |
| context parallelism | 上下文并行（3.2.3） | Tree-MSA 按实际扫描量切分 rank、按节点粒度合并 KV 传输 |
| MoE expert routing imbalance | MoE 专家路由偏斜：热点专家过载 | EPLB 要解决的问题 |
| EPLB（expert parallelism load balancing） | 专家并行负载均衡（引 DeepSeek-AI, 2025a） | 预训练只能历史外推；RL 可以用 rollout 精确预告 |
| Expert Shuffle / Expert Duplication | 跨节点整体互换冷热专家（参数+优化器状态一起搬）/ 节内把当层热专家流进临时缓冲复制分摊 | 训练侧两级均衡；缓冲只活一层不占常驻显存 |
| small-EP regimes | 专家并行度（EP）较小的场景 | 6% prefill 收益的出现条件（⚠️ 原文未展开定义） |
| DSpark | M4 的投机解码 draft 模型（2.4.3） | 与策略在线共训，每步随策略权重同步 |
| speculative decoding（投机解码） | 小模型先猜、大模型并行验证的加速技术 | draft 越像 target 越快；RL 中 draft 会掉队 |
| EAL（expected acceptance length） | 期望接受长度（含 bonus token） | 投机解码收益的度量；图 27 的纵轴 |
| bonus token | 投机验证中被接受后额外"免费"获得的 1 个 token | EAL 计数口径的一部分 |
| RAR（Rollout Anchor Replay） | 回放真实 rollout 锚点位置做训练采样 | 同样锚点预算，监督打在"真会被拒绝"的位置 |
| high-entropy positions / anchor | 策略高熵 token 位置 / 投机起草块的起点 | draft 最常被拒处恰是新块起点——锚点分布天然不均 |
| ViT / projector | 视觉 Transformer 编码器 / 视觉-语言投影层 | RL 期间两者冻结 → rollout 的视觉特征可直接复用 |
| pipeline stage 0 / micro-batch | 流水线并行的第一级 / 流水线的微批次 | 视觉编码池被当作"stage 0 之前的远程级"流水化调用 |
| ECC / NIC | 内存纠错码故障 / 网卡故障 | 机器级故障的典型形态 → 换备用节点而非重启 worker |
| transient vs machine-level faults | 瞬时崩溃 vs 机器级故障 | 分层处置的依据：原地重启 vs 换节点不停作业 |
| harness（智能体脚手架） | 包在模型外的执行框架：工具接口、提示词、主控循环、上下文压缩 | 6.2.4 引入的概念；AFlow 负责把它们零改造接进来 |
| sandbox（沙箱） | 隔离的任务执行环境（容器/虚拟机） | 任务表示层的组成要素之一；AFlow 沙箱持久化支持故障切换 |
| zero-intrusion（零侵入） | 不改 harness 源码、不改训练引擎的接入方式 | AFlow 的定义性特征；分界线画在"模型 API 边界" |
| sampling parameters / generation budgets / trajectory identifiers | 采样参数 / 生成预算 / 轨迹标识 | 网关动态注入的三样东西（不碰 harness 内部） |
| main dialogue turns / context compactions / auxiliary invocations | 主对话轮 / 上下文压缩调用 / 辅助调用 | 请求三分类；只有主对话轮放行策略梯度 |
| gradient masking（梯度掩码） | 对非主对话轮的调用不计算策略梯度更新 | 防"压缩历史/辅助调用"污染训练信号 |
| train-deploy skew | 训练环境与线上部署环境不一致造成的偏差 | 零侵入接入保证生产级保真，避免 skew |
| Task Representation / Abstraction / Runtime | AFlow 三层：任务声明 / 原语抽象 / 分布式运行时 | 分别管"换数据、换 harness、换拓扑"三个扩展维度 |
| Harbor / Uni-Agent | 两种外部基准/任务格式 | AFlow 原生兼容，现有基准低成本迁入（⚠️ 论文未展开定义） |
| Claude Code / Codex / OpenCode / MiniMax Code | 四种外部编码 agent harness | Agent 原语可即插即换的具体名单 |
| Agent primitive / Service primitive | 包住策略或 harness 的统一接口 / 包住有状态外部依赖的可插拔服务 | 抽象层的两块积木 |
| Redis-backed key-value store | Redis 键值存储 | Service 原语的一种被封装依赖 |
| session identifier（持久会话 ID） | 贯穿训练/评测/数据生成的会话标识 | 轨迹、日志、奖励都绑在它上面 |
| synthetic data generation | 合成数据生成 | AFlow 运行时支持的三种用途之一（训练/评测/合成数据） |
| multi-worker topology | 多 worker 拓扑（协作/双 agent 等） | 复杂环境的 RL 扩展形态；奖励聚合前共享服务实例 |
| dense vs sparse supervision | 稠密（每 token）vs 稀疏（每轨迹）监督 | RL（稀疏）与蒸馏/教师打分（稠密）的系统差异背景 |

## ✍️ 逐段解读

### ① 6.4 开场 · RL 后训练撞上的三堵系统墙
> 原文关键句："scaling reinforcement learning for dozens of external agent harnesses, heavy-tailed multi-turn rollouts, and dozens of experts hinges on three system properties: stability, efficiency, and flexibility."
- **白话解释**：把 6.2/6.3 的配方放到 2.74T 模型上量产，标准预训练栈和服务栈都不够用。三堵墙：①稳定性——集群下故障是常态，权重每步都变、长轨迹又贵，粗粒度"作业重启"会回滚昂贵进度；②效率——重尾轨迹 + iteration 内负载剧变，而 rollout 和训练有大量可复用计算，静态切分资源留下一堆"集群气泡"和重复劳动；③灵活性——要同时支撑在线 RL 和 MOPD、几十种 harness 和沙箱，必须把资源调度与任务执行干净解耦。
- **为什么重要**：这一段就是"RL 训练系统为什么难"的完整答案——**生成与训练耦合**：权重每步更新使旧 KV cache 全作废（reprefill）、负载随训练节奏剧烈摆动、故障不能靠重启。Forge 的所有设计都对着这三堵墙。
- **前后关联**：收口 6.2（多 harness RL）与 6.3（MOPD）；"三性质"是全节骨架——6.4.1 效率+灵活性、6.4.3 稳定性、6.4.4 灵活性。

### ② 图 20 · 总架构导读：四个平面
> 原文关键句："Rollout and Trainer colocate on a shared accelerator pool orchestrated by the RL Scheduler… Checkpoint Service, a distributed Storage Pool, and a Standby Node Pool form a unified weight, state, and cache plane, while AFlow decouples external agent harnesses and sandboxes behind the Inference Gateway."
- **白话解释**：Forge 分四个平面看：计算面（Rollout+Trainer 共池、EPD 分离、Fast MegaEngine、Expert Nodes）、控制面（RL Scheduler / Expert Scheduler）、权重状态面（Checkpoint Service + Storage Pool + Standby Pool）、任务执行面（AFlow + Inference Gateway）。
- **为什么重要**：每个平面都是对一个"默认做法"的否定——共池否定静态切分，统一权重面否定散装搬运脚本，网关否定侵入式 harness 改造。
- **前后关联**：各平面后文展开：6.4.1（调度）、6.4.2（双向协同）、6.4.3（容错）、6.4.4（AFlow）。

### ③ 6.4.1 · 计算面：共池 + EPD 分离（解耦第一层）
> 原文关键句："Rollout and Trainer colocate on a shared accelerator pool, where the control-plane RL Scheduler dynamically switches all or a subset of nodes across roles according to the iteration phase and live workload."
- **白话解释**：Trainer 和 Rollout 不再各占一片 GPU，而是共居一池、按阶段切角色。推理按 EPD 分离：视觉编码节点推理/训练共用，Prefill 与常规 Decode 实例支持原地热切换，Decode 层另配 Fast MegaEngine 专啃长尾。MOPD 时由 Expert Scheduler 管一池 Expert Nodes，多个冻结专家按需换权重、分时复用硬件。
- **为什么重要**：Forge 怎么解耦的第一层答案：**控制面与计算面解耦**——调度器看得见全局，节点随时换角色；预填/解码负载比例在一个 iteration 内剧烈变化，静态分配必留气泡。
- **前后关联**：EPD/Fast MegaEngine 来自本文推理章节（3.3.5）；热切换实现见单元⑩；专家池的细节见单元⑭–⑰。

### ④ 6.4.1 · 权重状态面：Checkpoint Service + 两个池（解耦第二层）
> 原文关键句："Connecting all compute components is Checkpoint Service, a unified weight and state plane for policy synchronization, trainer-state offloading, failure recovery, and expert hot-switching."
- **白话解释**：Checkpoint Service 是所有组件共用的"权重与状态总线"。Storage Pool 聚合活跃+待机节点的 DRAM/SSD，存视觉 embedding 缓存、全局前缀 KV cache、检查点状态；Standby Node Pool 平时当可抢占的低优先级 rollout 节点干活，需要时被收回（顶替故障节点或让位高优先级作业）。
- **为什么重要**：第二层解耦：**权重/状态的生产者与消费者解耦**——谁需要找总线，不点对点搬运；备用池把"闲时算力"变成"忙时兜底"，一鱼两吃。
- **前后关联**：6.4.3 的四层容错全部建立在此平面上；专家热切换（单元⑭–⑰）也走它。

### ⑤ 6.4.1 · 一个 RL iteration 的时间线：reprefill 是"原罪"
> 原文关键句："At the start of each iteration, freshly updated policy weights invalidate all KV caches from the preceding round, requiring every in-flight trajectory to reprefill its accumulated context under the new weights."
- **白话解释**：每个 iteration 五拍：①开局——权重刚更新，上一轮 KV cache 全部作废，所有在飞轨迹必须用新权重 reprefill 全部累积上下文 → 全员先当 Prefill 拉满吞吐；②稳态——按负载预报调 P/D 比例、长尾提前路由给 Fast MegaEngine；③半异步——批次攒齐，主池转 Trainer 开始更新，剩余节点用 Fast MegaEngine 收尾；④新权重经 Checkpoint Service 广播；⑤全员切回 Prefill，下一轮开始。
- **为什么重要**："生成与训练耦合"最直观的体现：**每更新一次权重，全部 KV cache 作废一次**——预训练（数据静态）和纯服务（权重不变）里都不存在这个节拍。
- **前后关联**：图 21 是这五拍的可视化；reprefill 的成本也是 6.4.2 前缀/特征复用（Tree-MSA、共享视觉编码）的动机之一。

### ⑥ 6.4.1 · OPD 时间线变体：打分藏进影子里
> 原文关键句："Expert Nodes score completed student trajectories in parallel with rollout so scoring latency is hidden behind generation."
- **白话解释**：MOPD 时专家打分与 rollout 并行——学生边生成、专家边批改，打分延迟被生成时间掩盖；进入训练窗口时学生节点全部变 Trainer，没跑完的掉队者迁移到 Expert Nodes 上的 Fast MegaEngine 实例继续跑。
- **为什么重要**：6.3.1 "教师只打分不生成"在这里兑现成系统红利：打分可以完全塞进 rollout 的影子里；训练窗口内专家节点恰好闲下来，顺手接盘掉队者——一池两用。
- **前后关联**：这是 6.3.5 "专家可中途换人"的系统基础；与单元⑭–⑰ 的专家调度相连。

### ⑦ 6.4.1 · 预测式调度的哲学：封闭系统 vs 开放服务
> 原文关键句："Reactive autoscaling…reflects an open-world online serving mindset where external arrival order, volume, and intervals are uncontrollable. In contrast, RL rollout is a closed, globally controlled system."
- **白话解释**：传统服务是"开放世界"：请求从外部随机来，只能看滞后指标被动扩缩容。RL rollout 是"封闭系统"：总并发与会话进出由框架管，每个会话的当前回合/工具调用/累积上下文集中可见，每次工具调用结束后**确定性地**要么进下一轮推理要么终止轨迹，连模拟用户都是即时响应——**未来的推理需求可以提前算出来**。
- **为什么重要**：全节最"世界观"级的一条：把 serving 的"被动应激"换成 RL 特有的"主动预报"。资源调度的想象空间由此打开。
- **前后关联**：与 6.2.4 "RL 是受控闭环"一脉相承；同一哲学在 6.4.2 再赚一次（EPLB 的负载预告，单元㉒）。

### ⑧ 6.4.1 · AFlow 侧的两个预报器
> 原文关键句："AFlow maintains a Global Session Table tracking the real-time state of every active session…paired with a model-based Unified Trajectory Predictor that forecasts remaining tool-call duration and tool-output token length—alongside remaining interaction turns and future generation tokens."
- **白话解释**：AFlow 维护跨所有 harness/沙箱的全局会话表，配模型化的统一轨迹预测器，预报剩余工具调用时长、工具输出 token 数、剩余交互轮数、未来生成 token 量；每 5 秒向 Forge 上报一次标准化状态，把上层 harness/沙箱细节抽象掉。
- **为什么重要**："预报"要有原料——上层执行器把"接下来会发生什么"标准化上报，调度器才能做 lookahead；"抽象掉细节"保证预报接口对任意 harness 通用。
- **前后关联**：图 22 是两侧协作图；5 秒是生产值；这些状态同时是网关请求分类（单元㉚）的输入。

### ⑨ 6.4.1 · 调度器的成本模型与 top-K 长尾路由
> 原文关键句："it solves for the optimal P/D split over the upcoming horizon and triggers a proactive switch whenever the projected throughput gain exceeds a net-benefit threshold…routing the top-K long-tail trajectories early to low-latency Fast MegaEngine instances…while preserving high aggregate throughput on Regular Decode pools."
- **白话解释**：RL Scheduler 用在线采集的 prefill/decode 剖面表建 lookahead 成本模型，显式计入 HBM KV 容量约束和**切换本身的开销**；每个调度周期解出未来时段的最优 P/D 切分，预测收益超过净收益阈值才真切换（小毛刺让请求队列自己吸收）。同时按预测剩余生成量给会话排名，最长的 top-K 提前路由给 Fast MegaEngine 削尾，常规 Decode 池保持高聚合吞吐。
- **为什么重要**：两个务实细节：①切换有成本，收益不够不切——预报不等于瞎动；②削尾不牺牲主体——长尾走快车道，大部队留在便宜的高吞吐池。（本段句尾 "on Regular Decode pools." 即被 MinerU 误判的伪标题，已并回。）
- **前后关联**：热切换为什么敢"随叫随切"——见单元⑩；Fast MegaEngine = 3.3.5。

### ⑩ 6.4.1 · 5–10 秒原地热切换怎么做到
> 原文关键句："All runtime states, execution graphs, and metadata required by both roles are pre-captured at startup within reserved virtual address ranges, with physical accelerator memory mapped on demand only for the active role."
- **白话解释**：为什么能"预报完立刻切"而不心疼：两种角色的运行时状态、执行图、元数据在**启动时就预捕获**进保留的虚拟地址区，物理显存只给当前角色按需映射——切换只剩不可避免的权重通信与重分片，其他开销≈0；被打断的在飞请求带着已生成的 token 前缀无缝续跑。收益：预测式调度 vs 固定 P/D 切分 → 有效 rollout 吞吐 +51%；vs 滞后反应式切换 → +13%。
- **为什么重要**："预报"要配上"低摩擦执行"才闭环；51% 这个数字说明静态切分的浪费有多严重。
- **前后关联**：⚠️ 两个百分比为厂商自述（未给对照实验设置细节）；运行时状态管理依赖单元④的权重面。

### ⑪ 6.4.1 · 快车道要解的两个死结
> 原文关键句："When unfinished trajectories span multiple policy updates across iterations, they accumulate substantial off-policy staleness…persistent head-of-window stragglers stall window advancement and prompt replenishment, throttling effective cluster throughput."
- **白话解释**：少数极长轨迹带来两个死结：①跨 iteration 的未完成轨迹积累 off-policy staleness（用旧策略采的数据训新策略，偏差随版本数累积）→ 训练不稳；②Windowed FIFO 控制器（只消费完成组、只放行"最老未完成组"之后滑动窗口内的新题）里，卡在窗口头的钉子户堵住窗口推进和新题补充 → 集群被一条长尾拖死。而训练端因全局 batch 固定、扩容边际收益递减——**拿一小块算力专门加速掉队者几乎不亏**。
- **为什么重要**：把"为什么要为 1% 的轨迹建快车道"的账算清了：staleness 伤质量、FIFO 卡头伤吞吐，训练端恰好有富余。
- **前后关联**：staleness 的算法侧解药是重要性采样（6.2.2 CISPO）；快车道三件套见单元⑫。

### ⑫ 6.4.1 · 半异步执行三件套
> 原文关键句："a small subset of Fast MegaEngine nodes forms a fast lane that absorbs remaining in-flight stragglers—migrating KV context states directly to avoid reprefill and recording per-segment policy versions and behavior log-probabilities for off-policy correction."
- **白话解释**：三件套：①预报式长尾路由（源头压缩掉队时长）；②Fast MegaEngine 用持久 megakernel 在小批量并发下做到超低单 token 延迟；③半异步执行——批次一攒齐立刻开训，主池转 Trainer，快车道接盘掉队者：**KV 上下文状态直接迁移**（免 reprefill），并记录每段的策略版本与行为 log 概率供 off-policy 校正。生产效果：P90/P99 staleness 降 37%/68%，不牺牲吞吐。
- **为什么重要**："staleness 不能消除就校正"——记录逐段版本号是训练算法与系统工程的标准接口（重要性加权的原料）；P99 降 68% 说明尾巴砍得非常狠。
- **前后关联**：off-policy 校正呼应 CISPO 的重要性比值机制；OPD 变体见单元⑥；⚠️ 百分比为厂商自述生产数字。

### ⑬ 6.4.1 · Checkpoint Service 的生态位：两头不靠，自己造
> 原文关键句："Conventional storage services cannot manage tiered shared filesystems, DRAM, and accelerator HBM, whereas existing tiered-storage solutions cannot handle the intricate weight format conversions required across training and rollout frameworks."
- **白话解释**：权重搬运的特殊性：既要跨"共享文件系统/DRAM/HBM"三级介质管存储，又要在训练框架与推理框架之间做复杂的权重格式转换——传统存储服务管不了前者，现成 tiered-storage 产品管不了后者。Checkpoint Service 把"分层存储管理 + 通用权重变换"合成一张平面。
- **为什么重要**：这是只有 RL 才有的需求：预训练只需存取 checkpoint，服务只需加载一次；RL 是**每步都双向搬运 + 换格式**（trainer 格式 ↔ 推理格式）。
- **前后关联**：图 23 起进入 MOPD 专家切换场景——这张平面最大的客户。

### ⑭ 6.4.1 · 40+ 专家同时批卷：时间复用
> 原文关键句："A single MOPD experiment in M4 may simultaneously run over 40 vertical-domain expert models…dedicating a separate instance to each expert leaves many accelerators idle and wastes compute."
- **白话解释**：一个 MOPD 实验同时跑 40+ 个领域专家给学生轨迹打分；各领域请求量高度偏斜，给每个专家专配实例会让很多加速器闲置（图 23a）。只有让共享实例**分时复用**多个专家（图 23b）才能吃满算力。
- **为什么重要**："多教师"在系统侧的真金白银成本：教师们不必同时忙，但必须**能被快速叫上场**。时间复用 = 用调度换算力，全文叙事的标准打法。
- **前后关联**：流量偏斜由 6.3.2 的路由与采样权重决定；复用可行的前提是切换延迟 → 单元⑮。

### ⑮ 6.4.1 · 切换延迟账：100 秒 → 10 秒内
> 原文关键句："loading weights from a filesystem on every switch would incur over 100 seconds of I/O latency…we cut the weight-switching latency of a 3T-parameter model to under 10 seconds."
- **白话解释**：账：每次切换都从文件系统载权重要 100+ 秒 I/O——复用省下的算力全赔进去。Checkpoint Service 先把权重预载进分布式存储池；Expert Scheduler 一声令下，目标实例经 RDMA 直取权重分片：3T 参数模型的切换延迟压到 10 秒以内。
- **为什么重要**：100 秒 → 10 秒是数量级差距，直接决定"时间复用"是否成立——又一个"预报 + 快速执行"闭环的案例。
- **前后关联**：RDMA 直取依赖单元④的存储池；Delta 压缩再进一步 → 单元⑰。

### ⑯ 6.4.1 · Expert Scheduler 的切换时机
> 原文关键句："switches are triggered only when a candidate expert's queue depth substantially exceeds that of the active expert…proactively issues a switch to drain the expert backlog blocking the window head."
- **白话解释**：常态下只有当候选专家的队列深度显著超过在任专家才切（图 24a，防抖动）；一旦下一个训练批次只卡在少数没打完分的样本上，就主动切到堵住窗口头的那个专家，把积压清掉（图 24b）。
- **为什么重要**：切换本身有成本，触发条件是"积压显著"而非"稍有波动"——调度器在"切换开销"与"等待开销"之间实时算账。
- **前后关联**："window head" 呼应单元⑪的 Windowed FIFO；图 24 的两种模式与图 22 的预报调度同风格。

### ⑰ 6.4.1 · Delta 热切换：模型侧事实变成系统侧红利
> 原文关键句："Because domain experts are fine-tuned from a shared base model, the weight differences among them are relatively small…compressed weight deltas occupy just 1%–10% of the full checkpoint size."
- **白话解释**：领域专家都从共享底座微调而来 → 彼此差异小 → 预先算出权重差量（delta）、压缩、入池；切换时只取压缩 delta 经 RDMA 传输、在加速器上就地解压。压缩后 delta 只占完整 checkpoint 的 1–10%——存储池能常备更多专家随叫随到。
- **为什么重要**：模型-系统协同设计的教科书案例：**"专家同源"这个模型侧事实（6.2 所有轨道共享 SFT 冷启动）直接变成了系统侧的传输优化**。
- **前后关联**：呼应 6.2.1 的共享冷启动设计；让单元⑭的"40+ 专家随取"在存储上可行。

### ⑱ 6.4.2 · 双向协同总起：闭环里没有废料
> 原文关键句："intermediate artifacts produced during rollout—branching call trees, MoE token routing decisions, actual speculative decoding trigger positions, and visual encodings—provide rich structural signals for accelerating training; conversely, training supplies subsequent rollouts with a continuously aligned draft model and rebalanced expert placements."
- **白话解释**：RL 的闭环里，rollout 的副产品（分支调用树、MoE 路由决策、投机解码实际触发位置、视觉编码）是训练的免费加速素材；反过来，训练的产出（对齐的 draft 模型、再平衡的专家布点）又反哺下一轮 rollout。四个双向优化：Tree-MSA、Rollout-driven EPLB、DSpark 共训 + RAR、共享视觉编码器。
- **为什么重要**："共池"只是物理共处；这一节才是把闭环真正榨干——**中间产物不扔、训练产出即插即用**。
- **前后关联**：与 6.4.1 的预报调度同属"封闭系统红利"（单元⑦）；四件套各见后续单元。

### ⑲ 6.4.2 · Tree-MSA：轨迹是棵树，前缀只算一次
> 原文关键句："tree attention restricts each token to attend only to its branch's ancestor path, after which forward outputs are unmerged via position mappings to evaluate per-call losses, preserving exact loss and gradient equivalence with independent sequence training while eliminating prefix recomputation."
- **白话解释**：agent 轨迹天然是树——上下文压缩、历史改写、子 agent 调用让一条轨迹里的多次模型调用共享长公共前缀再分叉。把每次调用展开成独立线性样本，会在十万 token 量级上下文上反复重算前缀（图 25a）。Tree-MSA 数据侧沿 MSA2 的 KV 块边界把同轨迹调用合并成一棵前缀树，公共前缀只存/算一次；模型侧 tree attention 让每个 token 只看见自己分支的祖先链，前向输出再按位置映射拆开、逐调用算 loss——**与独立序列训练严格等价，前缀重算归零**。
- **为什么重要**："严格等价"是关键词：不是近似加速，是把本来就要付的算力账免掉一次。训练吞吐优化的最高境界。
- **前后关联**：MSA2 = 2.1；"树"的来源（上下文压缩/历史改写/子 agent）呼应 6.2.4 的 harness 差异维度。

### ⑳ 6.4.2 · 装箱问题：main-path-first packing
> 原文关键句："Tree-MSA adopts main-path-first packing (Figure 25(b)), packing the longest main path and its deep forks into the primary row first while splitting out only shallow near-root branches."
- **白话解释**：合并后的树要装进固定容量 M 的序列行（M 是单步激活显存的上限）；装不下要跨行拆分，每行都得带上自己那部分祖先前缀。agent 轨迹通常是"一条不断延伸的主路 + 少量早期历史改写留下的短枝"——按插入顺序装箱会让短枝占满第一行、逼后面的行重复深前缀。main-path-first：最长主路和深叉先进主行，只把近根浅枝拆出去——跨行前缀复制最小化，次行还留下整块空间装别的树。
- **为什么重要**：经典装箱问题在 LLM 轨迹上的实例：**知道数据的形状（主路+浅枝）才能装得省**。本节工程味最浓的一段。
- **前后关联**：图 25(b) 对比两种装箱；行间不传状态保证前后向可独立执行。

### ㉑ 6.4.2 · Tree-MSA × MSA2 联动：改掩码要改一串
> 原文关键句："the Index Branch is likewise constrained by the tree mask during historical scanning and top-k block selection so invisible blocks on sibling branches are never selected…Tree-MSA adapts context parallelism (Section 3.2.3) to partition ranks by actual scan workload."
- **白话解释**：MSA2 的 Index Branch（历史扫描 + top-k 块选择）也要守树掩码——兄弟分支上不可见的块绝不被选到。树掩码下每个 query 的索引扫描量随其"可见祖先路径长度"缩放（而非物理位置）→ 上下文并行按实际扫描量切分 rank、跨节点历史 KV 传输按节点粒度合并、通信与双分支 MSA2 计算重叠。
- **为什么重要**：换注意力掩码不是改一行代码——检索分支、并行策略、通信模式全要跟着树的语义联动。这是"模型改一点、系统改一串"的协同设计成本与收益的直接展示。
- **前后关联**：Index Branch = 2.1；context parallelism = 3.2.3；"按实际扫描量切分"延续了本文一贯的"按真实负载分配资源"思想。

### ㉒ 6.4.2 · Rollout-driven EPLB：RL 独有的"预告片"优势
> 原文关键句："Whereas pre-training expert parallelism load balancing (EPLB) can only extrapolate future load from historical steps…per-token routing decisions recorded during rollout therefore accurately approximate the actual routing load of the upcoming training step."
- **白话解释**：MoE 的专家负载均衡在预训练里只能拿历史步外推未来；RL 里的训练数据就是 rollout 刚生成的轨迹（半异步滞后有界）——rollout 时记录的逐 token 路由决策**几乎就是下一步训练的真实负载预告**。Forge 让推理引擎在生成时把逐 token 专家分配回传，训练与 rollout 一起均衡（图 26）。
- **为什么重要**：又一次"封闭系统红利"：数据是自己生成的 → 负载可预报。与单元⑦的预报调度同一世界观，不同应用点。
- **前后关联**：EPLB 概念引 DeepSeek-AI, 2025a；三招实现与数字见单元㉓。

### ㉓ 6.4.2 · 两级均衡的实现与数字
> 原文关键句："this joint design improves training efficiency by ~15%, increases rollout Decode throughput by 18%, and yields a 6% rollout Prefill throughput gain in small-EP regimes."
- **白话解释**：受优化器状态显存与节点间带宽约束，trainer 不能大规模动态复制专家，于是分两级：训练步前做**跨节点 Expert Shuffle**（按 mini-batch 路由统计把过热节点上的热专家与对端冷专家整体互换，参数+优化器状态一起搬，步内固定）；步内单层 MoE 执行时用**节点内 Expert Duplication**（当层热专家权重经节点内高带宽互联流进对端加速器的"当层临时缓冲"，token 批拆分并行、反向归约；缓冲只活一层即被下一层复用——不占常驻显存）。rollout 侧没有优化器状态负担，权重同步时按上一步路由统计直接更新常驻专家映射与冗余副本（**Rollout EPLB**）。效果：训练效率 +~15%、rollout Decode 吞吐 +18%、小 EP 度场景 rollout Prefill +6%。
- **为什么重要**：一路由统计喂三处（训练 Shuffle / 训练 Duplication / rollout 布点）——一次采集、三份收益；"临时缓冲"是显存受限下的巧妙折中。
- **前后关联**：⚠️ 三个百分比为厂商自述；"small-EP"（小专家并行度场景）原文未展开定义；与单元㉒ 的"预告"机制构成完整闭环。

### ㉔ 6.4.2 · DSpark 在线共训：draft 为什么会掉队
> 原文关键句："As RL continually updates the policy, distributional divergence between the draft and target models widens, causing speculative acceptance length to decay steadily."
- **白话解释**：DSpark 是投机解码的 draft 模型（2.4.3），初始从起点策略蒸馏而来；RL 不断更新策略后，主从分布偏差越拉越大，接受长度（EAL）持续衰减——加速白做。对策：DSpark 与策略**在线共训**——直接复用策略前向的骨干隐状态、加一个加权辅助损失，且每步随策略权重一起同步到推理引擎，**让 draft 一直贴着演进中的策略跑**（此句尾 "so the draft model tracks the evolving policy." 即第二个伪标题，已并回）。
- **为什么重要**：投机解码的收益完全依赖"draft 像不像 target"——RL 这种策略天天变的场景里，draft 不共训就形同虚设；"复用骨干隐状态"意味着共训的额外开销极小。
- **前后关联**："每步同步"依赖 Checkpoint Service 的每步权重广播（单元⑤）；图 27 的对照实验见单元㉕。

### ㉕ 6.4.2 · RAR：把监督打在真会被拒绝的位置
> 原文关键句："the draft model is most frequently rejected at high-entropy token positions of the target policy, which concurrently become the starting anchors for subsequent speculative drafting blocks…RAR…records actual speculative anchor positions during rollout and samples training anchors directly from these true rollout anchor locations."
- **白话解释**：draft 最常被拒的位置 = 策略的高熵 token 位置，而这些位置恰恰是后续投机起草块的起点锚——真实 rollout 的锚点在序列上分布高度不均。固定锚点预算下均匀采样，会把监督浪费在"本来就接受率高"的低熵位置。RAR：rollout 时记录真实投机锚点位置，训练时直接从这些真实锚点采样——同样的预算，监督打在刀刃上。图 27：冻结 draft 的 EAL 从 4.42 掉到 4.23（约 -0.2）；共训但无 RAR 几乎与冻结一样差（均匀共训挡不住策略漂移）；共训 + RAR 稳在 4.4–4.6。
- **为什么重要**："在哪学"和"学什么"一样重要——**训练信号的位置分布本身就是超参**；无 RAR 的对照也说明"均匀采样"的隐性浪费。
- **前后关联**：EAL 含 bonus token；⚠️ 数字来自单任务（coding RL）对照实验，厂商自述。

### ㉖ 6.4.2 · 共享视觉编码器：两次算一次
> 原文关键句："When the ViT and projector are frozen during RL and image preprocessing is bitwise-aligned across inference and training, both passes produce identical embeddings, allowing training to directly reuse visual features already computed during rollout."
- **白话解释**：朴素多模态 RL 里每张图要被预处理 + ViT 前向算两遍（rollout 一遍、训练一遍）；当 ViT 与投影层在 RL 期间冻结、预处理在两侧按位对齐时，两遍结果完全一致 → 训练直接复用 rollout 的视觉特征。实现：EPD 分离下的专用 Vision Encoder 节点，embedding 写进全局 Storage Pool，多轮 prefill 与 trainer 都取用；缓存未命中时，trainer 把视觉编码池当作"流水线 stage 0 之前的远程级"，按微批粒度流水化编码、特征经 RDMA 直流到 trainer，藏在语言模型计算背后。收益：trainer 省掉冗余计算与显存（清走原始图像张量与 ViT 激活）、异构 ViT 计算不再打乱语言模型流水线并行——多模态 RL 端到端吞吐 +4.6%。
- **为什么重要**："冻结 + 位对齐 → 算一次"是个漂亮的等价性论证；把异构计算挪出流水线是典型的系统-模型协同。
- **前后关联**：EPD/Storage Pool/RDMA 全是前文组件的复用；"冻结"假设成立与否取决于 RL 配方（6.2 未训视觉侧）；⚠️ 4.6% 为厂商自述。

### ㉗ 6.4.3 · RL 容错为什么比预训练难
> 原文关键句："policy weights change every step, ruling out per-step synchronous checkpointing, while long-horizon agent trajectories cannot be discarded on a single-instance crash."
- **白话解释**：集群规模下硬件/进程故障是常态，而 RL 的恢复比预训练难在两条：①权重每步都变 → 每步同步存档（per-step synchronous checkpointing）慢到不可行；②长时程 agent 轨迹贵到不能因单实例崩溃就扔掉。对策：给"活状态"留可快速恢复的副本，按故障类型选**代价最低的恢复方式**。
- **为什么重要**：容错的精髓不是"更频繁备份"，而是"分层备份 + 分型处置"——不同故障走不同成本的恢复路径。
- **前后关联**："生成-训练耦合"的第三个系统后果（前两个是 reprefill 洪峰与负载摆动，见单元⑤⑪）；四层设计见单元㉘。

### ㉘ 6.4.3 · 四层容错逐条
> 原文关键句："A replacement instance reclaims them in $\sim 7$ s (falling back to Checkpoint Service's memory plane for cross-node rebuilds), while AFlow sandboxes persist and in-flight requests fail over with prefixes intact."
- **白话解释**：①**每 iteration 异步快照**：trainer 在权重同步与 rollout 的同时异步落盘模型+优化器状态——最多丢一个 iteration 的进度；落盘后主机内存副本释放、挂进 rollout KV cache 池（不浪费）。②**HBM 常驻快恢复**：权重同步后推理引擎把加速器权重句柄按引用交给本地 holder 守护进程 → 进程崩了权重还活着，替换实例约 7 秒收回；跨节点重建退回 Checkpoint Service 内存平面；AFlow 沙箱持久化、在飞请求带前缀无损切换。③**分层故障处置**：健康遥测区分瞬时崩溃（原地重启 worker）与机器级故障（ECC/NIC 等 → 换备用节点、作业不重启）。④**可抢占备用池**：备用节点平时当低优先级 rollout 工人、DRAM/SSD 贡献给全局 KV/检查点池；被高优先级作业抢占时在飞请求改道不丢轨迹，被 RL 故障切换征用时从 Checkpoint Service 拉活状态入列。
- **为什么重要**：逐条对应"故障类型 × 恢复成本"矩阵：丢多少进度、恢复多久、要不要动作业，全都有明确答案；约 7 秒的进程级恢复意味着大部分故障对集群几乎无感。
- **前后关联**：①依赖单元⑤的每步权重同步节拍；②④依赖单元④的权重面与备用池；AFlow 沙箱的持久化能力见 6.4.4。

### ㉙ 6.4.4 · AFlow 是什么、解决什么
> 原文关键句："a zero-intrusion agent execution framework that on-boards arbitrary black-box harnesses into RL training with zero modifications to either the harness or the underlying training engine."
- **白话解释**：agentic RL 的 rollout 远不止"生成 token"——是模型、工具、沙箱、评测逻辑紧耦合的端到端执行循环。各任务依赖不同外部 harness；为每个集成定制训练框架或改 harness 源码，既卡死扩展性又制造 train-deploy skew（训练环境 ≠ 线上部署环境）。AFlow = 零侵入 agent 执行框架：**不改 harness、不改训练引擎**，把任意黑盒 harness 接进 RL 训练。
- **为什么重要**："零侵入"解决的是规模化与保真度的矛盾：接进来的 harness 保持线上原样（提示词、工具调用、上下文管理全部生产级保真），训练数据才真实、训出的能力才迁移得回线上。
- **前后关联**：6.2.4 的"跨 harness 混训"在此有了系统级答案；分界线画在哪——见单元㉚。

### ㉚ 6.4.4 · 网关级解耦：分界线画在模型 API 边界
> 原文关键句："Forge interposes an OpenAI- and Anthropic-compatible Inference Gateway at the model boundary to transparently bind incoming requests to training tokens, behavior log-probabilities, and trajectory metadata."
- **白话解释**：解耦点选在"模型边界"：AFlow 编排环境交互与评测，Forge 在模型 API 处架一个兼容 OpenAI/Anthropic 协议的推理网关，把进来的请求透明绑定到训练 token、行为 log 概率、轨迹元数据。任何 harness 只要把模型端点指向网关就能参加 RL，训练/评测共用统一任务规格。网关动态注入采样参数、生成预算、轨迹标识（不碰 harness 内部）；并把请求分类成主对话轮 / 上下文压缩 / 辅助调用，只对主对话轮放行策略梯度（选择性掩码），轨迹终止与截断在数据平面统一裁决。接入新 harness：Forge 零改动。
- **为什么重要**："分类掩码"是容易被忽略但极关键的细节：一次 rollout 会发出多种模型调用（压缩历史、辅助调用不该污染策略梯度）；不改 harness 又要做这种区分，只能在网关处截获——这就是"零侵入"的分界线：**harness 侧一个字不改，一切训练语义都由边界处的网关注入/裁决**。
- **前后关联**：行为 log 概率 = 单元⑫ off-policy 校正的原料；会话状态 = 单元⑧预报器的原料。

### ㉛ 6.4.4 · 三层架构：三个扩展维度都被参数化
> 原文关键句："AFlow is structured into three decoupled layers—Task Representation, Abstraction, and Runtime—designed to maximize benchmark compatibility, harness extensibility, and execution flexibility."
- **白话解释**：①**任务表示层**：任务声明式地写成数据（harness 配方、用户问题、沙箱镜像、奖励逻辑、运行时预算如上下文窗与输出上限）；原生 AFlow schema 外直接吃 Harbor 与 Uni-Agent 格式——现成基准低成本迁入。②**抽象层**：Agent 原语包住白盒策略或外部 harness（Claude Code、Codex、OpenCode、MiniMax Code）提供统一接口即插即换；Service 原语包住有状态外部依赖（CPU/加速器沙箱、Redis KV、复合奖励评测器）可插拔。③**运行时**：分布式 worker 并发编排数千个隔离的长时程有状态会话，轨迹/日志/奖励绑到持久会话 ID，横跨 RL 训练、评测、合成数据生成；支持多 worker 拓扑（协作/双 agent 等共享服务实例、聚合后再算奖励）。
- **为什么重要**：三层各管"换数据、换 harness、换拓扑"——扩展的三个维度都被参数化了。值得一读的信号：官方 harness 名单（Claude Code/Codex/OpenCode）说明训练直接在真实业界 agent 框架上进行，保真度诉求是认真的。
- **前后关联**：Harbor/Uni-Agent 为外部基准格式（⚠️ 论文未展开其定义）；运行时的会话持久化支撑单元⑧的全局会话表与 6.4.3 的故障切换。

## 📌 小结

- **本节核心贡献**：① 把"生成-训练耦合"的 RL 后训练拆成四个解耦平面——控制面（RL Scheduler 预报式调度）、计算面（共池 + EPD + 角色热切换 + 专家池）、权重状态面（Checkpoint Service / Storage Pool / Standby Pool）、任务执行面（AFlow 零侵入网关）；② 快车道半异步执行：预报式长尾路由 + Fast MegaEngine + KV 直迁移 + 逐段 off-policy 校正；③ 双向协同四件套：Tree-MSA（严格等价的前缀树训练）、Rollout-driven EPLB（一次路由统计喂三处）、DSpark 在线共训 + RAR（draft 贴着策略跑）、共享视觉编码器（冻结 + 位对齐 → 算一次）；④ 四层容错：每 iteration 异步快照 / HBM 常驻约 7 秒快恢复 / 瞬时 vs 机器级故障分型处置 / 可抢占备用池；⑤ AFlow 三层架构把"换数据、换 harness、换拓扑"全部参数化。
- **关键数字/结论**：P/D 热切换 5–10 秒（其余开销≈0）；预测式调度 vs 固定切分 / 反应式切换 → rollout 吞吐 +51% / +13%；staleness P90 −37%、P99 −68%；单实验 40+ 专家打分、3T 模型权重切换 <10 秒（文件系统路径 >100 秒）、delta 占 checkpoint 1–10%；EPLB：训练效率 +~15%、rollout Decode +18%、小 EP 度 Prefill +6%；冻结 draft 的 EAL 4.42→4.23，共训 + RAR 稳定在 4.4–4.6；共享视觉编码 +4.6%；HBM 快恢复约 7 秒；AFlow 状态上报间隔 5 秒（生产值）。⚠️ 以上均为厂商自述生产/实验数字，正文未附第三方复现或完整对照设置。
- **读者带走的一句话**：**RL 训练系统难在"生成与训练拴在同一个环上"——Forge 的答案是让权重、状态、负载、任务全部可预报、可搬运、可热替**；模型侧的每个设计（MSA2 的树结构、DSpark 的 draft、专家的同源性）都在系统侧兑现成省下的算力，这就是"算力受限下的模型-系统协同设计"最后一课。
