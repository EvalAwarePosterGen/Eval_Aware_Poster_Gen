**official.image_only**

| 指标 | Ours | Original PosterGen | Paper2Poster | Human GT  | 意义 |
|---|---:|---:|---:|---:|---|
| qa_answerability | 0.9590 | 0.9129 | 0.8929 | 1.0000 | 只看海报图，能否回答共享 QA 问题。 |
| checklist_fulfillment | **0.9840** | 0.9274 | 0.9072 | 0.9486 | 只看海报图，是否覆盖共享 checklist 要点。 |
| skim_5s_score | 0.9500 | — | — | — | 视觉进入任务：5 秒内能否找到阅读入口和重点层级。 |
| understand_30s_score | 0.9500 | — | — | — | 内容理解任务：30 秒内能否理解问题、方法、结果、贡献。 |
| deep_read_score | 0.8900 | — | — | — | 深读验证任务：能否看到证据、细节、scope/limitation。 |
| scan_understanding | **0.9500** | 0.9022 | 0.7903 | 0.9500 | 兼容旧字段，表示快速扫视后的整体理解程度。 |
| visual_text_grounding | 0.9240 | 0.9289 | 0.8487 | 0.9714 | 只凭最终图片判断图和文字是否看起来相关。 |
| readability | **0.9640** | 0.9500 | 0.8463 | 0.9614 | 字体、密度、对比度是否支持阅读。 |
| layout_balance | **0.9580** | 0.9463 | 0.8517 | 0.9543 | 三栏空间、拥挤度、留白是否平衡。 |
| visual_hierarchy | 0.9380 | 0.9433 | 0.8537 | 0.9686 | 标题、重点、图文之间的视觉优先级是否清楚。 |
| aesthetic_coherence | **0.9540** | 0.9326 | 0.8180 | 0.9514 | 配色、风格、字体和整体观感是否统一。 |
| hard_gate_cap | **1.0000** | 0.9926 | 0.9267 | 1.0000 | 硬性质量上限；若有严重溢出/不可读，会限制最终 reader-facing 分数。 |
| reader_facing_score | 0.9578 | 0.8229 | 0.8394 | 0.9703 | official image-only 读者面向总分；受 hard gate 限制。 |

**legacy.original_metrics**
| 指标 | Ours | Original PosterGen | Paper2Poster | Human GT | 意义 |
|---|---:|---:|---:|---:|---|
| readability_gpt4.1 | **0.9900** | 0.9259 | 0.7740 | 0.7786 | GPT-4.1 对最终海报可读性的 VLM 判断。 |
| layout_balance_gpt4.1 | 0.7980 | 0.8904 | 0.7360 | 0.8357 | GPT-4.1 对版面平衡的 VLM 判断。 |
| layout_health | **0.9332** | 0.1990 | — | — | 基于 layout JSON 的确定性布局健康度，包括溢出、重叠、列利用率。 |
| qa.avg_detail_accuracy | **0.9434** | 0.8668 | 0.8478 | 0.8429 | PaperQuiz-style 细节问题回答准确率。 |
| qa.avg_understanding_accuracy | **0.9860** | 0.9330 | 0.9241 | 0.9857 | PaperQuiz-style 理解问题回答准确率。 |
| p2p.common_score | 0.9200 | 0.9230 | 0.8943 | 1.0000 | Paper2Poster/Postergen-style common checklist 覆盖度。 |
| p2p.specific_score | **0.9660** | 0.9448 | 0.9290 | 0.9429 | Paper-specific checklist 覆盖度。 |
| section_visual_grounding | **0.7461** | 0.5443 | — | — | 基于生成 trace 判断每个 section 的配图是否真正支持文本。 |
| section_visual_grounding.evaluated_visual_count | 4.0000 | 4.8519 | — | — | 平均每篇被评估的 section-level visual 数量。 |
| section_visual_grounding.wrong_visual_count | **0.4000** | 1.9630 | — | — | 平均每篇明显错图数量；错图惩罚大于缺图。 |
| section_visual_grounding.missing_required_visual_count | 0.0000 | — | — | — | 平均每篇缺少必要图/table 的次数。 |
| section_visual_grounding.no_visual_section_count | 2.6000 | — | — | — | 平均每篇无图 section 数量；默认不扣分。 |
| subscores.content_fidelity | **1.0000** | 0.0000 | — | — | 生成内容是否有来源支撑、是否忠实于论文。 |
| subscores.paperquiz_coverage | **0.8400** | 0.3106 | — | — | 内部聚合中的 PaperQuiz 覆盖子项。 |
| subscores.layout_health | **0.9332** | 0.1990 | — | — | 内部聚合中的 layout health 子项。 |
| subscores.readability | **0.9968** | 0.9529 | — | — | 内部聚合中的可读性子项。 |
| subscores.aesthetic_proxy | **0.7241** | 0.7118 | — | — | 内部聚合中的审美 proxy，偏 layout/视觉启发式。 |

**diagnostic.ours_only**
| 指标 | Mean | 意义 |
|---|---:|---|
| reader_goal_fulfillment | 0.7893 | 我们规划出的 reader goals 在最终 storyboard/poster 中的满足程度。 |
| must_goal_coverage | 1.0000 | must-level reader goals 是否全部覆盖。 |
| evidence_traceability | 1.0000 | section 内容是否能追溯到证据、self-critique 和 source fidelity。 |
| optimizer_delta | 0.0085 | optimizer 相比初始布局/计划带来的内部 metric 提升。 |
| accepted_optimizer_actions | 0.2000 | 平均每篇被接受的 optimizer 编辑动作数。 |
| repair_success | 1.0000 | repair 后是否没有让布局变坏，且成功处理问题。 |
| overflow_rescue_success | 1.0000 | hard overflow rescue 后是否没有硬溢出。 |
ss | 1.0000 | hard overflow rescue 后是否没有硬溢出。 |