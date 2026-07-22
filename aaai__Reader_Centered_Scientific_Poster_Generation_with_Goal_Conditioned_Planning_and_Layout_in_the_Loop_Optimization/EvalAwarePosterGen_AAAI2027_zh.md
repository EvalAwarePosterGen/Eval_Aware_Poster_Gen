# EvalAwarePosterGen：以读者为中心的科学海报生成：目标条件规划与布局闭环优化

作者：匿名提交

说明：本文件是便于论文分析的中文翻译稿。公式、方法名、指标名、JSON 字段和表格数值尽量保留原样，参考文献列表未逐条翻译。

## 摘要

科学海报生成已经从直接的多模态生成，发展到模块化 agent 流水线：解析论文、筛选内容、安排布局，并渲染可编辑海报。然而，现有系统主要优化“什么内容能放到画布上”，而不是“读者能从最终海报中恢复出什么信息”。它们很少明确规定读者应获得哪些知识，也缺少一种统一表示来衡量单次编辑到底改善了交流效果，还是只是改变了外观。

本文提出 EvalAwarePosterGen，这是一个以读者为中心、具有评价感知能力的 paper-to-poster agent 框架。ReaderGoalPlanner 首先抽取一个分阶段的“问题-答案-证据”图，用来描述读者在 5 秒扫视、30 秒查看和深度阅读后应理解的内容。目标感知 Curator 将这些目标映射到 storyboard 的各个 section；布局生成后，ReaderSimulationState agent 显式构造从读者目标到 section、内容单元、源证据和布局压力的链条。随后，一个基于 QA、多 persona 的 Reader Critic 从领域专家、跨领域研究者、学生和会议审稿人的视角评价海报。最后，布局闭环优化器和 repair compiler 将每次修改表示为有边界的 edit，实例化为具体布局，用统一效用评分，并且只有在满足硬安全约束时才接受修改。受约束的 Stylist 模块提供排版、颜色、section 标题和 logo 决策，同时不牺牲可渲染性。

此外，本文将 PosterGen、Paper2Poster 和 P2P 的评价协议统一到一个 benchmark 中，覆盖布局健康度、视觉质量、问答、清单合规、源忠实度和成本。在当前 10 篇论文的 benchmark 上，其中 8 篇配有人类设计海报，EvalAwarePosterGen 将 PosterGen 的布局健康度从 0.833 提升到 0.886，将可读性从 0.926 提升到 0.956。一个单论文配对 pilot 还显示，在相同目标 oracle 下，引入 planner conditioning 将 storyboard 级读者目标覆盖率从 0.571 提升到 0.857。这些结果说明，以读者为中心的优化是一个有前景的方向，但仍需要更大规模的人类研究验证。

## 1. 引言

科学海报要把一整篇研究论文压缩成一个空间界面，并且读者通常在非常有限的时间和注意力下理解它。会议参会者可能先只看几秒，再花半分钟判断这项工作是否相关，之后才会阅读技术细节或实验证据。因此，海报质量不仅取决于视觉美感或内容完整性，还取决于信息是否根据这些不同阅读行为被选择、排序、溯源和布局。

近年的大型语言模型和视觉语言模型使 agent 式 paper-to-poster 系统成为可能。PosterGen、Paper2Poster 和 P2P 表明，解析、内容筛选、布局规划、视觉风格和渲染可以拆解为专门模块。尽管已有明显进展，这些系统仍主要是“生产者中心”的：它们关注如何把论文变成看起来合理的海报，却没有显式追问读者应从海报中理解什么。

这一缺口带来两个具体问题。第一，海报规划通常围绕原论文的章节结构，而不是围绕读者的信息需求。一个 storyboard 可能包含 introduction、method 和 experiments，却仍然无法让读者在真实阅读预算内恢复核心问题、机制、证据或结论。第二，海报编辑缺少共享的语义和几何表示。移动 section、裁剪 bullet、放大图像或改变标题样式，可能改善一个指标，却损害证据覆盖、视觉平衡或可读性。如果没有共同状态和接受规则，迭代优化很容易变成一串局部合理但全局不一致的修改。

本文用 EvalAwarePosterGen 解决这些问题。这是一个以读者为中心、评价感知的海报生成框架。核心设计原则是显式建模完整的交流链条：

`reader goal -> poster section -> content unit -> paper evidence -> layout allocation -> reader outcome`

这条链使 storyboard 不再只是论文大纲表示，而成为连接规划、布局、批评、修复和评价的可解释接口。

框架首先由 ReaderGoalPlanner 从论文中抽取全局“问题-答案-证据”图。目标被分配到 skim、understand 和 deep read 三个阅读阶段，并按 must、should、nice 确定优先级。目标感知 Curator 随后生成 section，并明确说明每个 section 回答哪些目标、为什么回答这些目标。在生成初始具体布局后，ReaderSimulationState agent 为每个 section 标注源证据、bullet 级可追踪性、读者问题、设计角色、重要性、内容单元，以及由实际 bounding box 计算得到的布局感知预算。

以读者为中心的生成还需要以读者为中心的反馈。本文引入多 persona Reader Critic，在三种时间尺度下模拟领域专家、跨领域研究者、学生和会议审稿人。Critic 由 PaperQuiz 风格问题约束，因此反馈反映海报能否回答论文相关问题，而不仅是看起来是否设计良好。产生的 repair 建议不会直接改动最终海报；相反，优化器动作和 critic 驱动 repair 都被编译成统一 edit 表示，经 Layout Agent 实例化，用相同指标套件评价，并通过 overflow、overlap、content fidelity 和 reader coverage 的硬约束过滤。

最后，本文构建统一评价 benchmark，结合 PosterGen、Paper2Poster 和 P2P 的互补协议。该评价套件连接确定性布局诊断、图像级 VLM 判断、基于论文的 QA、通用和论文特定 checklist、参考相似度以及计算成本。当前 benchmark 包含来自主要计算机视觉和机器学习会议的 10 篇科学论文，其中 8 篇有配对人类设计海报。本文将其视为 pilot benchmark，并明确区分 aggregate results 和单论文诊断证据。

主要贡献如下：

- 统一的海报生成 benchmark 和评价数据集：整合 PosterGen、Paper2Poster 和 P2P 的数据要求与指标，覆盖布局、可读性、美学、信息忠实度、读者理解、清单合规和成本。
- 以读者为中心的海报生成 agent：据作者所知，EvalAwarePosterGen 是第一个把分阶段读者目标置于内容规划中心，并在迭代优化中使用多 persona、QA-grounded reader simulation 的 paper-to-poster 框架。
- 可解释的状态和 edit 表示：连接读者目标、section、内容单元、证据和布局预算，并把每个优化或 repair 步骤表示为在共同 poster state、utility 和 hard-gate 接口下评价的 bounded edit。
- 布局闭环优化和安全 repair：候选 edit 先粗筛排序，再具体重新布局并评分。只有保持结构安全、内容忠实和读者覆盖的改进才会被接受，并保留完整 trace 供分析。

## 2. 相关工作

### 2.1 Agent 式科学海报生成

自动科学海报生成结合文档理解、内容摘要、视觉选择、布局生成和图形设计。PosterGen 引入模块化 agent pipeline，用于解析科学论文、筛选海报内容、规划布局并应用视觉风格。Paper2Poster 强调多模态论文理解，并通过基于论文的问答和图像级判断评价生成海报。P2P 则通过通用和论文特定 checklist、参考海报比较以及学习得到的人类评分预测来构建海报评价。

这些系统为论文解析、storyboard 构建、布局生成和评价奠定了基础。本文直接建立在这些组件之上，但改变了规划目标：不把论文大纲作为隐含目标，而是显式构造读者目标，并要求 storyboard section 说明它们回答哪些目标。本文进一步把这一语义规划层连接到具体布局预算和读者模拟。

### 2.2 作为评价者和批评者的 agent

LLM agent 不仅越来越多地被用作生成器，也被用作评价器。Reflexion、Self-Refine 等 critique-and-revision 方法通过迭代反馈改进输出；LLM-as-a-judge 方法提供可扩展评价信号。类似评价角色也出现在 deep-research agent、coding agent 和规划系统中。

然而，通用评价器不会自动反映科学海报的交流目标。本文从两个轴向专门化评价器：第一，Reader Critic 模拟多种读者 persona 和时间预算；第二，它由论文特定 QA 项和可追踪源的 storyboard 约束，从而减少无依据的审美反馈，并使 repair 建议可审计。

### 2.3 受约束布局生成和优化

图形布局生成通过几何和语义属性表示视觉元素。LayoutGAN 建模二维元素关系并强调对齐和不重叠。Attribute-conditioned Layout GAN 加入位置、面积、宽高比和阅读顺序等可控元素属性。LayoutDM 使用离散扩散进行可控布局合成；受约束 latent optimization 则把对齐、避免重叠和用户指定关系作为显式约束。

这些工作启发了本文的两个选择。第一，storyboard edit 必须在转换为真实几何布局后评价；仅靠 storyboard 级 proxy 无法发现 overflow、overlap 或 column imbalance。第二，海报优化应区分硬约束和软目标。因此，本文在比较整体效用前先拒绝结构不安全的候选。

## 3. 方法

图 1 概览 EvalAwarePosterGen：Parser 抽取结构化论文内容和视觉资产；ReaderGoalPlanner 构造分阶段读者目标；目标感知 Curator 将其映射到 storyboard；Layout Agent 生成初始具体布局；ReaderSimulationState agent 连接目标、内容单元、源证据和布局压力；Metric-Guided Layout Optimizer 通过 proxy screening 和精确布局模拟搜索 bounded edit；Multi-Persona Reader Critic 评价多类读者和 PaperQuiz 项；布局安全 Repair compiler 只应用可行建议；受约束 Stylist 和 Renderer 生成最终可编辑海报。每个被接受的修改都会记录在统一 edit trace 中。

### 3.1 问题定义

给定科学论文 `P`、会议和机构资产 `A`、海报画布规格 `C`，系统生成可编辑海报 `Y` 和优化 trace `T`。目标是在保持科学忠实度和视觉质量的同时，让读者能恢复核心问题、方法、证据和 takeaway。

生成步骤 `t` 的 poster state 表示为：

`X_t = (G, S_t, L_t, R_t, V_t, H_t)`

其中 `G` 是全局读者目标图，`S_t` 是 storyboard，`L_t` 是具体 layout JSON，`R_t` 包含 reader-state 标注和 critic 报告，`V_t` 是风格与视觉规格，`H_t` 是 edit history。

每次修改表示为 bounded edit：

`a_t = (op, target, parameters, preconditions)`

其中 `op` 可以是 move、swap、trim、scale、compress、emphasize、add-takeaway 或 reduce-visual。应用 edit 得到候选状态 `X'_t = F(X_t, a_t)`。关键是，`F` 包含真实 Layout Agent 调用，而不只是符号化 storyboard 修改。

候选只有在通过硬约束 `H` 且提升共同效用 `U` 时才被接受。这个 state-edit-evaluation 接口被确定性优化和 critic-driven repair 共享，为每个修改效果提供统一表示。

### 3.2 Pipeline 概览

完整概念 pipeline 为：

`P -> Parser -> Goal Planner -> Curator -> Layout -> Reader State -> Optimizer -> Reader Critic/Repair -> Stylist -> Renderer`

实现中会足够早地计算颜色和风格规格，以供下游布局、字体和渲染模块使用；图 1 则在概念上把这些操作归为视觉实现。所有中间产物都序列化为 JSON，包括 reader goals、storyboard annotations、metric reports、optimizer traces、critic reports、style specifications 和 final layout files。

### 3.3 读者目标规划

**全局“问题-答案-证据”图。** 传统 Curator 通常接收论文并生成海报大纲。相反，ReaderGoalPlanner 首先提问：“读者看完这张海报后应该理解什么？”它输出一组 reader goals：

`g_j = (r_j, q_j, a_j, p_j, E_j, V_j)`

其中 `r_j` 属于 `skim_5s`、`understand_30s`、`deep`；`q_j` 是读者问题；`a_j` 是期望答案；`p_j` 属于 `must`、`should`、`nice`；`E_j` 是源证据；`V_j` 列出所需视觉元素。

因此，planner 生成的是分阶段 Q-A-E 图，而不是扁平主题列表。当前实现会用确定性检查验证 schema、阶段覆盖、证据链接、视觉引用和海报适配性。无效 ID 会在目标下传前被移除。

**目标感知 storyboard 规划。** Curator 同时接收解析后的论文和 `G`。每个 storyboard section 包含 `answers_reader_goals`、`goal_coverage_role`、`reader_goal_rationale` 和 `why_this_section_matters`。Prompt 明确禁止仅因主题相关就绑定 goal。低价值背景 section 可以不回答任何 reader goal。这一设计减少过度标注，并让 storyboard 的交流功能显式化。

设 `C_ij` 表示 section `s_i` 是否实质回答 goal `g_j`。加权 storyboard goal coverage 定义为所有 goal 的最高覆盖情况按优先级加权后的比例。Must-goal coverage 会单独报告，避免系统通过替换掉必要 goal 来提高可选 goal 的覆盖。

**公平的 planner-conditioning 消融。** 为隔离 planner 对内容选择的影响，本文比较两个配对条件。在 with planner conditioning 中，Curator 能看到 `G`；在 without planner conditioning 中，Curator 看不到 `G`，但相同的 `G` 会作为评价 oracle 保留。因此，覆盖率分母、源论文、模型和目标集完全相同，而且 no-planner 条件不会调用额外 planner。

### 3.4 布局感知 reader simulation state

初始 Layout Agent 把 raw storyboard 转换成带 bounding box 和 column analysis 的具体 layout JSON。ReaderSimulationState agent 在此之后运行，因此它能标注真实空间压力，而不是仅凭内容推断重要性。

对 section `s_i`，reader simulation state 为：

`Z_i = (C_i, E_i, B_i, Q_i, D_i, W_i, Lambda_i, U_i, kappa_i)`

其中：`C_i` 是 section 明确回答的 reader goals；`E_i` 是来自论文文本、图、表或 caption 的 section 级源证据；`B_i` 把单个 bullet 链接到证据并记录直接或继承 grounding；`Q_i` 是该 section 设计用来回答的 reader question；`D_i` 属于 problem、method、result、impact、context；`W_i` 是重要性分数和离散重要性等级；`Lambda_i` 是布局感知预算；`U_i` 是 bullet 或 visual 级内容单元集合；`kappa_i` 是标注置信度。

布局预算包括观测 bounding box、poster-area ratio、text word count、estimated text capacity、visual count、visual-area ratio、layout pressure、overflow risk、target column 和 movement permissions。加入 `U_i` 后，系统形成从 goal 到 section、content unit、evidence 和 layout pressure 的 trace，支持 bullet 级 debugging，并允许 repair 操作瞄准具体交流失败。

**确定性验证和 self-critique。** 确定性 validator 会移除无效 goal、evidence 和 visual ID；强制恰好一个 top-importance section；防止无证据 section 声称覆盖 must goal；并从低重要性 section 中裁剪无意义 goal link。当 goal conditioning 被禁用时，validator 不会恢复 goal link，以保持消融公平性。

该模块还会在不额外调用 LLM 的情况下报告 schema validity、evidence grounding、reader-goal alignment、layout feasibility、overall self-critique score，以及 missing goals 或 malformed annotations 列表。这些诊断用于 case analysis，而不是优化目标。

### 3.5 布局闭环 metric-guided optimizer

Metric-Guided Layout Optimizer 在带标注 storyboard 上执行 bounded local search。它的目的不是不惜代价最大化 proxy score，而是在不降低科学忠实度、读者覆盖、overflow 安全和 overlap 安全的前提下改进具体渲染布局。

**精确 current-state baseline。** 优化开始时，当前 storyboard 会通过 Layout Agent 的 final-layout mode。所得布局和 column analysis 作为所有候选比较的 reference state，避免用符号候选和过时或不等价几何进行比较。

**候选动作。** 每轮从八类动作生成候选：`trim_dense_text`、`balance_columns`、`promote_reader_path`、`visual_coverage`、`move_section`、`swap_sections`、`scale_visuals`、`compress_low_priority_text`。高重要性或关键视觉 section 遵循 `Lambda_i` 中的 role targets 和 movement permissions。

**Proxy screening。** 因为每个精确候选都要调用 Layout Agent，系统先用轻量 proxy 对候选排序。Proxy 会惩罚 column-load gap 和 target-utilization error。只有配置预算内的 top proxy candidates 进入精确模拟。Proxy 影响计算成本，不影响最终接受规则。

**精确布局模拟和统一效用。** 对每个保留候选，优化器复制完整状态，应用 storyboard edit，调用 Layout Agent，并评价生成的具体布局。内部主效用是：

`U = 0.25 F_content + 0.25 F_reader + 0.20 F_layout + 0.15 F_read + 0.15 F_aesthetic`

其中 content fidelity 结合 section evidence coverage 和 bullet traceability；reader coverage 结合 role coverage、高重要性 reader questions 和 key-visual visibility；layout health 惩罚 overflow、overlap、column balance 和 target utilization error；readability 奖励短 bullet、合法排版层级和适中 section density；aesthetic proxy 结合 text/visual/whitespace proportions、visual balance、figure-text proximity、typography 和 contrast。

**Hard gates 和接受规则。** 在按 utility 排序前，如果候选增加 overflow 或 overlap，超过允许的 content-fidelity drop `epsilon_c`，或超过允许的 reader-coverage drop `epsilon_r`，就会被拒绝。在可行候选中，只考虑得分最高者；如果精确 utility 至少提升 `delta = 5e-4`，则接受。优化器为每轮记录 generated candidates、deduplicated candidates、exact evaluations、top candidates、selected edit、score delta 和 acceptance reason。

### 3.6 多 persona、QA-grounded Reader Critic

Reader Critic 评价当前海报能否在真实时间预算下服务不同读者。默认四种 persona：

- domain expert，权重 0.3，关注 novelty、rigor 和与 prior work 的比较；
- cross-field researcher，权重 0.3，关注在无专业术语下理解问题和 takeaway；
- student，权重 0.2，关注定义和逐步理解方法；
- conference reviewer，权重 0.2，关注一眼看出贡献、证据和局限。

每个 persona 评价三轮阅读：5-second skim、30-second understanding 和 deep read。对 persona `m` 与 pass `k`，critic 输出分数 `r_m,k`、优点、失败点和可执行 repair 建议。建议按 action 和 section ID 去重，保留最高优先级理由。

**PaperQuiz grounding。** QA 项可以从 benchmark 加载，或由结构化论文 section 通过共享 prompt 生成一次。每项包含 ID、type、question、answer 和 supporting evidence。每个 persona 预测海报是否能回答该问题、最早在哪一 pass 可回答，以及置信度。当 QA 可用时，聚合 coverage 替代纯确定性 PaperQuiz-readiness proxy。若 persona 调用失败，系统回退到 single-reader prompt 或 deterministic report。

### 3.7 布局安全 repair

Reader Critic 输出语义建议，例如 `compress_section`、`move_section`、`emphasize_section`、`add_takeaway` 和 `reduce_visual`。这些建议不会直接应用。Repair compiler 将每条建议转换为 edit 表示，应用到复制的 storyboard，调用 Layout Agent，并在与优化器相同的 hard gates 下评价结果。

这一分离让 critic 负责识别读者需要什么，让 repair compiler 判断相应几何变化是否可行。如果所有 repair 候选失败，系统保留 repair 前状态。如果最终布局违反 overflow 或 overlap gate，系统回滚到最后一个 safe state。

### 3.8 受约束 Stylist 与渲染

Stylist 负责高层视觉决策，同时复用确定性布局、排版和渲染工具。它输出经验证的 style specification：

`V = (F, S_f, T_v, E_s, C_s, L_s)`

其中 `F` 是字体，`S_f` 是字号，`T_v` 是 section-title variant，`E_s` 是强调策略，`C_s` 是配色方案，`L_s` 是 logo layout。

所有值都通过统一的 `resolve_typography` 接口。字体必须属于 whitelist，字号会 clamp 到配置边界，标题样式必须从 `rectangle_left`、`underline`、`full_bar`、`boxed` 中选择。因此，无效 LLM 提议不会破坏 renderer。

Color Agent 抽取会议和机构 logo 颜色，并选择 conference、affiliation 或 fused theme。在 fused 设置下，主主题色是加权 RGB 组合，默认 conference weight 为 0.6。Logo 位置和缩放可配置，同一 style specification 会被 Layout Agent、Font Agent、section-title designer 和 renderer 消费。输出包括可编辑 PPTX 和渲染 PNG。

## 4. 统一 Benchmark 与评价

### 4.1 数据集

统一评价数据集中，每个 benchmark sample 可以包含源论文 PDF、会议 logo、机构 logo、抽取出的图表和结构化章节、PaperQuiz 风格问答、通用和论文特定 P2P checklist，以及可用时的人类设计海报。

当前 pilot release 包含 10 篇来自主要计算机视觉和机器学习会议的论文，包括 CVPR 和 ICML 相关材料。8 个样本有人类设计海报。这一规模足以用于系统 debugging 和初步比较，但不足以支撑强统计结论。Benchmark 扩展仍在进行中。

### 4.2 Baselines 与设置

比较系统包括 GPT-4.1 Direct、Paper2Poster、PosterGen、EvalAwarePosterGen 和 Human。GPT-4.1 Direct 是没有 agentic optimization loop 的直接生成 baseline，其完整 metric run 在当前 draft 中仍 pending。PosterGen 提供主要 parser、curator、layout 和 rendering backbone。EvalAwarePosterGen 加入 reader-goal planning、reader-state annotation、layout-in-the-loop optimization、多 persona QA critique、安全 repair 和受约束 styling。Human 是可用时配对的人类设计海报参考。

当前实验默认使用 GPT-4.1 作为文本和视觉模型。所有生成海报在输出格式允许时都用相同 offline prompts 和 aggregation scripts 评价。

### 4.3 评价指标

Benchmark 整合三类已有系统和本文 reader-centered diagnostics 的互补指标：

- 确定性布局和内部效用：Layout Health、overflow/overlap counts、column utilization、column balance gap、target utilization error、readability/aesthetic proxies、evidence coverage、bullet traceability、role coverage、key-visual visibility 和内部 Overall Score。
- 图像级 VLM 评价：遵循 PosterGen，VLM judge 在 `[0,1]` 上评分 visual hierarchy、readability、layout balance、figure-text alignment 和 aesthetic coherence。
- 基于论文的理解：遵循 Paper2Poster，VLM 只使用渲染海报回答论文特定问题，报告 average detail accuracy 和 average understanding accuracy。
- Checklist 和 pairwise 评价：遵循 P2P，报告 common 和 paper-specific checklist scores，并可计算 ROUGE、BERTScore、pairwise preference 和 checklist-feature-based human-score prediction。
- 成本：从 pipeline logs 聚合 runtime、input/output tokens 和 API call counts。

## 5. 实验

### 5.1 主结果

当前 10 篇 pilot benchmark 上的主要结果如下，所有报告指标越高越好。“--”表示不可用或 pending。

| Method | L. Health | L. Balance | Overall | Read. | Detail QA | Understand QA | Common | Specific |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GPT-4.1 Direct | -- | -- | -- | -- | -- | -- | -- | -- |
| Paper2Poster | -- | 0.615 | -- | 0.580 | 0.778 | 0.994 | 0.571 | 0.611 |
| PosterGen | 0.833 | 0.847 | 0.491 | 0.926 | 0.720 | 0.998 | 0.723 | 0.669 |
| EvalAwarePosterGen | 0.886 | 0.829 | 0.884 | 0.956 | 0.684 | 0.990 | 0.726 | 0.697 |
| Human | -- | 0.836 | -- | 0.779 | 0.843 | 0.986 | 1.000 | 0.943 |

相对 PosterGen，EvalAwarePosterGen 将 Layout Health 从 0.833 提高到 0.886，将内部 Overall Score 从 0.491 提高到 0.884。Readability 也从 0.926 提高到 0.956。这些提升表明，reader-aware state、optimization 和 repair loop 能在原 backbone 之上改善结构健康度和视觉可访问性。

结果也揭示了非平凡 trade-off。PosterGen 的 generated-poster Layout Balance 和 Understanding QA 最好，Paper2Poster 的 Detail QA 更高。EvalAwarePosterGen 则在 generated-poster 的 Common 和 Specific checklist scores 以及 readability 上最强。这与系统为了交流而压缩和排序信息、而不是保留最大量精确文本的倾向一致。人类海报在 checklist compliance 和 detail QA 上仍明显更强，说明当前系统还远未替代专家设计。

人类海报得到较低 VLM readability score 不应被解释为机器生成海报对人类更可读。人类海报在纵横比、排版和图像分辨率上差异更大，自动 judge 可能偏好机器生成输出的视觉规则性。这也推动了后文提出的人类读者研究。

### 5.2 组件消融

本文在保持其余 pipeline 固定的情况下移除 Reader Critic、Optimizer 和 Repair 模块。Full system 获得最高 Layout Health 和 Overall Score。移除 Repair 造成最大结构退化，使 Layout Health 从 0.886 降到 0.792。移除 Optimizer 降到 0.830，移除 Reader Critic 降到 0.863。

| Method | L. Health | L. Balance | Overall | Read. | Detail QA | Understand QA | Common | Specific |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Full EvalAwarePosterGen | 0.886 | 0.829 | 0.884 | 0.956 | 0.684 | 0.990 | 0.726 | 0.697 |
| w/o Reader Critic | 0.863 | 0.843 | 0.882 | 0.951 | 0.724 | 0.986 | 0.757 | 0.697 |
| w/o Optimizer | 0.830 | 0.810 | 0.881 | 0.955 | 0.724 | 0.982 | 0.737 | 0.700 |
| w/o Repair | 0.792 | 0.776 | 0.867 | 0.956 | 0.700 | 0.984 | 0.734 | 0.674 |

QA 和 checklist 的非单调结果很有信息量。移除 Reader Critic 或 Optimizer 有时会略微提高 Detail QA、Common 或 Specific 分数。Reader-centered compression 和 reallocation 可能移除了有助于精确 QA 的细粒度事实，同时改善结构健康度和主要内部目标。这说明不能把单一指标当成完整海报质量度量，也提示未来需要多目标调参和直接的人类理解评价。

### 5.3 Planner-conditioning pilot

本文在一篇论文上做配对 pilot，以测试 ReaderGoalPlanner 是否改变 Curator 行为，而不只是添加评价信号。两个条件都用相同的七目标 oracle 评价；no-planner 条件下 Curator 看不到这些目标。

| Condition | All Goals | Must Goals |
|---|---:|---:|
| Without planner conditioning | 0.5714 | 1.0000 |
| With planner conditioning | 0.8571 | 1.0000 |

两个条件都覆盖了三个 skim-level must goals，说明常规 Curator 往往能识别 headline problem 和 contribution。提升来自涉及机制、比较和实验证据的中间与深度阅读目标。定性上，未条件化 Curator 更遵循论文 section 结构，并更常省略 evidence link；条件化 Curator 则按读者问题选择内容。

由于这只是单论文 pilot，应视为 case evidence，而非统计结论。计划中的 benchmark 实验会把配对协议运行在所有论文上，并报告均值、标准差和 paired differences。

### 5.4 Optimizer diagnostic rerun

本文还比较了 optimizer 实现变化前后的一个完整 pipeline run。新 run 使用 proxy screening、精确 Layout Agent simulation、hard gates 和扩展候选集。

| Metric | Before | After | Change |
|---|---:|---:|---:|
| Overall Score | 0.8329 | 0.8559 | +0.0230 |
| Content Fidelity | 1.0000 | 1.0000 | 0.0000 |
| PaperQuiz Coverage | 0.7250 | 0.8625 | +0.1375 |
| Layout Health | 0.8347 | 0.7778 | -0.0569 |
| Readability | 0.9564 | 0.9564 | 0.0000 |
| Overflow Count ↓ | 0 | 0 | 0 |
| Overlap Count ↓ | 0 | 0 | 0 |
| Column Balance Gap ↓ | 0.1876 | 0.2070 | +0.0194 |
| Target Util. Error ↓ | 0.2377 | 0.3762 | +0.1385 |

Overall Score 增加 0.0230，主要来自 PaperQuiz coverage 增加 0.1375；content fidelity、readability、overflow 和 overlap 不变。然而，Layout Health 和 utilization metrics 变差。由于完整 pipeline 会重新生成 storyboard 内容并调用多个随机 LLM/VLM 模块，这一比较不能把整体收益干净地归因于 optimizer。它反而说明为什么需要报告子指标和做受控消融。

After run 用时 140.40 秒，执行 9 次 API 调用，消耗 61,849 input tokens 和 3,908 output tokens。候选级 optimizer trace 提供更直接的机制审计，将在扩展 benchmark 上进一步分析。

### 5.5 定性 case study

图 2 是定性比较。在该例中，EvalAwarePosterGen 生成的问题-方法-结果路径比 baselines 更简洁，并避免了 PosterGen 输出中的 overflow。人类海报仍然更具选择性，也更有视觉特色。最终论文中，case-study visualization 应配两个诊断视图：一个 goal-section coverage matrix，展示每个 section 回答哪些 reader goals；另一个 optimizer trace，展示 proposed edit、exact metric delta、hard-gate decision 和 resulting layout。这些视图直接暴露潜在 agent 决策是否对应可观察的交流改进。

## 6. 讨论与局限

**Benchmark 规模。** 当前数据集只有 10 篇论文和 8 张配对人类海报。Aggregate results 可指导开发，但不能证明跨领域、海报尺寸或视觉惯例的广泛泛化。Planner conditioning 目前也只在一个配对样本上隔离分析。

**模拟读者不等于真实读者。** Reader Critic 通过 LLM persona 和 QA 操作化读者需求，但不建模眼动、领域经验、疲劳或 poster session 中的社交互动。核心下一步是受控人类读者研究，测量参与者在 5 秒后能识别什么，30 秒后能解释什么，深度阅读后能回答什么。

**Judge 依赖与相关错误。** 生成和评价目前高度依赖 GPT-4.1。即便使用分离 prompt，模型特定偏好也可能偏向某些排版、密度或写作风格。未来评价应包含多个 judge family、校准的人类评分和 inter-rater agreement。

**多目标 trade-off。** Full system 改善 Layout Health 和 Overall Score，但一些消融会改善 exact-detail QA 或 checklist metrics。这表明压缩、交流和事实保留之间存在真实 trade-off。当前固定 utility weights 最终应替换为 Pareto analysis 或用户可配置目标。

**优化粒度。** Optimizer 主要在 section 和 content-unit 层面操作，还没有对 line break、局部对齐、visual cropping 或 typographic kerning 做细粒度连续优化。更强表达力的动作可能改善美学，但需要更强约束和更高效模拟。

**端到端归因。** 完整 API rerun 会改变多个随机中间产物。因此，before/after pipeline comparisons 不能解释为 isolated optimizer gains。本文报告受控模块消融并保留候选级 traces，但仍需要使用缓存上游产物的大规模配对实验。

## 7. 结论

本文提出 EvalAwarePosterGen，一个以读者为中心、评价感知的科学海报生成框架。该框架从分阶段读者目标而不是论文大纲开始，构造源证据支撑且布局感知的 reader state，用 PaperQuiz grounding 模拟多 persona 读者，并通过共享 state-edit-evaluation 接口优化海报。布局闭环 optimizer 和 repair compiler 将每个候选 edit 实例化为具体 layout，并拒绝违反结构、忠实度或读者覆盖约束的修改。受约束 Stylist 提供多样但可安全渲染的视觉设计。

本文还将 PosterGen、Paper2Poster 和 P2P 的评价协议统一到 pilot benchmark 中，测量布局健康度、可读性、美学、理解、checklist compliance、参考相似度和成本。当前结果显示，相比 PosterGen，系统改善了布局健康度和可读性，同时也暴露出交流压缩与精确细节保留之间的 trade-off。扩展 benchmark 并用真实读者验证框架，是最重要的下一步。

## 附录 A. 完整指标清单

主文只报告紧凑子集，以下指标保留用于诊断和可复现性：

- `layout_health`：`1 - P_overflow - 0.35 P_balance - 0.35 P_target`，输入为 Layout JSON 和 column analysis。
- `overflow_count`：超出海报宽高边界的元素数量。
- `overlap_count`：非容器元素间 bounding-box overlap 数量。
- `column_utilization.*`：每个 poster column 的利用率。
- `column_balance_gap`：最大 column utilization 减最小 column utilization。
- `target_utilization_error`：与目标利用率 0.9 的平均绝对距离。
- `readability_proxy`：bullet 长度、section density 和 typography hierarchy。
- `aesthetic_proxy`：area ratio、figure-text distance、balance、typography 和 contrast。
- `text_area_ratio`、`visual_area_ratio`、`whitespace_ratio`：文本、视觉/logo 和留白面积比例。
- `visual_balance`：包含有意义 visual 的 column 比例。
- `visual_text_proximity`：同一 section 中 visual 与 text 的距离评分。
- `typography_hierarchy`：title、section-title 和 body size 的有效性与比例。
- `contrast_score`：基于 luminance 的颜色对比度。
- `source_fidelity_proxy`：含 source evidence 的 section 比例。
- `bullet_traceability`：链接到 bullet 或 section 级证据的 bullet 比例。
- `paperquiz_coverage_proxy`：role coverage、reader questions 和 key-visual visibility。
- `role_coverage`：problem、method、result、impact roles 覆盖。
- `key_visual_visible`：关键 visual 是否仍可见。
- `overall_score`：content、reader、layout、readability 和 aesthetic utility 的加权和。
- `visual_hierarchy_norm`、`readability_norm`、`layout_balance_norm`、`figure_text_alignment_norm`、`aesthetic_coherence_norm`：PosterGen VLM critic 对渲染 PNG 的图像级评分。
- `avg_detail_accuracy`、`avg_understanding_accuracy`：Paper2Poster QA 指标。
- `judge.overall/aesthetic/information`：Paper2Poster 多方面 VLM poster judgment。
- `CLIP_similarity`：与参考海报或图像的 AltCLIP cosine similarity。
- `textual_ppl`、`mixtual_ppl`、`visual_ppl`、`poster_image_ppl`：文本、多模态、单图和整图 perplexity。
- `visual_relevance`：抽取 visual 与 section text 的平均 CLIP similarity。
- `word_count`、`token_count`、`figure_count`：OCR 文本词数、token 数和海报图数量。
- `p2p.common_score`、`p2p.specific_score`：P2P checklist 分数。
- `p2p.text.rouge-*`、`p2p.text.bert_*`：相对 reference-poster text 的 ROUGE 和 BERTScore。
- `p2p.pairwise_judge`：生成海报与参考海报的 VLM A/B preference。
- `p2p.human_score`：由 checklist features 通过 XGBoost 预测的人类评分。
- `pairwise_winrate`：两个方法在配对论文中某指标更高的比例。
- `runtime/tokens/api_calls`：日志中的运行时间和 API 成本。

## 附录 B. Reader Goal 与 Reader State Schema

### Reader Goal Schema

```json
{
  "goal_id": "g1",
  "stage": "skim_5s | understand_30s | deep_read",
  "question": "读者应该能够提出什么问题？",
  "expected_answer": "基于论文的答案。",
  "priority": "must | should | nice",
  "source_evidence": ["section or evidence IDs"],
  "required_visuals": ["figure or table IDs"]
}
```

### Goal-Aware Storyboard Section

```json
{
  "section_id": "method",
  "title": "Method",
  "answers_reader_goals": ["g2", "g4"],
  "goal_coverage_role": "primary | supporting",
  "reader_goal_rationale": "为什么该 section 回答这些 goals。",
  "why_this_section_matters": "面向读者的理由。",
  "bullets": ["..."],
  "visuals": ["..."]
}
```

### Reader Simulation State Fields

- `answers_reader_goals`：经验证的 goal ID 列表，表示 section 明确回答的目标；用于 goal coverage 和 ablation。
- `source_evidence`：文本检索与图/表 caption 链接；用于 source fidelity 和 safe repair。
- `bullet_evidence`：bullet-to-evidence matching，带 inherited fallback；用于 bullet traceability。
- `reader_question`：由 goal 或 role 条件化的读者问题；用于 critic 和 QA readiness。
- `design_role`：problem、method、result、impact 或 context；用于 reading path 和 role coverage。
- `importance_score`：由 goal priority、role、visual status 和 curator priority 计算；用于 search 和 compression constraints。
- `importance_level`：离散重要性等级，validator 强制恰好一个 top-level section；用于 visual hierarchy。
- `layout_budget`：actual bbox、capacity、pressure、visual allocation 和 movement rules；用于 layout-in-the-loop search。
- `content_units`：带 evidence 和 goal links 的 bullet/visual 级单元；用于 fine-grained repair。
- `annotation_confidence`：evidence、goal 和 layout annotation 的置信度；用于 diagnostics。

## 附录 C. Reader Critic 与 Stylist 配置

默认 reader persona 配置：

```yaml
eval_aware:
  reader_critic:
    use_llm: true
    use_personas: true
    personas:
      - id: domain_expert
        weight: 0.3
        needs: verify novelty, method rigor, and comparison to SOTA
      - id: cross_field_researcher
        weight: 0.3
        needs: grasp the problem and takeaway without domain jargon
      - id: student
        weight: 0.2
        needs: follow the method step by step and learn definitions
      - id: conference_reviewer
        weight: 0.2
        needs: assess contribution, evidence, and limitations at a glance
    use_qa_grounding: true
```

默认 Stylist 配置：

```yaml
typography:
  size_bounds:
    title: [60, 160]
    authors: [40, 120]
    section_title: [40, 100]
    body_text: [36, 60]
  section_title_variants:
    [rectangle_left, underline, full_bar, boxed]
colors:
  theme_source: fused
  fusion_conference_weight: 0.6
rendering:
  logo_layout: {side: top_right, size_scale: 1.0}
stylist:
  enabled: true
  allowed_fonts:
    [Helvetica Neue, Arial, Georgia, Times New Roman,
     Verdana, Calibri, Garamond]
  default_section_title_variant: rectangle_left
```

消融 flags：

- `eval_aware_single_reader`：禁用 multi-persona aggregation。
- `eval_aware_no_qa`：禁用 QA grounding。
- `eval_aware_no_stylist`：禁用 LLM Stylist，使用确定性默认值。
- `--disable_goal_conditioning`：对 Curator 隐藏 reader goals，同时保留相同 oracle 用于评价。

## 附录 D. Optimizer Trace Format

每个 optimizer round 序列化如下信息：

```json
{
  "round": 1,
  "current_score": 0.8421,
  "generated_candidates": 42,
  "deduped_candidates": 31,
  "exact_evaluated": 8,
  "top_candidates": [
    {
      "action": "move_section",
      "target": "results_2",
      "score": 0.8460,
      "score_delta": 0.0039,
      "accepted_by_hard_gates": true
    }
  ],
  "selected": "move_section:results_2:right",
  "accept_reason": "exact score improves and all hard gates pass",
  "score_delta": 0.0039
}
```

主要保存文件为 `content/metric_scores.json`、`content/metric_optimizer_trace.json` 和 `content/optimized_story_board.json`。

## 附录 E. 额外定性结果

附录图展示由 EvalAwarePosterGen 生成的额外海报。当前源码图注仍提示需要用最终三联 qualitative figure 替换打包占位图。
