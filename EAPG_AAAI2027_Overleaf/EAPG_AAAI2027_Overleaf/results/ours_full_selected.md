**official.image_only**

| 指标 | Ours | Original PosterGen | Paper2Poster | Human GT  | 意义 |
|---|---:|---:|---:|---:|---|
| qa_answerability | 0.9590 | 0.9129 | 0.8929 | 1.0000 | 只看海报图，能否回答共享 QA 问题。 |
| checklist_fulfillment | **0.9840** | 0.9274 | 0.9072 | 0.9486 | 只看海报图，是否覆盖共享 checklist 要点。 |
| scan_understanding | **0.9500** | 0.9022 | 0.7903 | 0.9500 | 兼容旧字段，表示快速扫视后的整体理解程度。 |
| visual_text_grounding | 0.9240 | 0.9289 | 0.8487 | 0.9714 | 只凭最终图片判断图和文字是否看起来相关。 |
| readability | **0.9640** | 0.9500 | 0.8463 | 0.9614 | 字体、密度、对比度是否支持阅读。 |
| layout_balance | **0.9580** | 0.9463 | 0.8517 | 0.9543 | 三栏空间、拥挤度、留白是否平衡。 |
| visual_hierarchy | 0.9380 | 0.9433 | 0.8537 | 0.9686 | 标题、重点、图文之间的视觉优先级是否清楚。 |
| aesthetic_coherence | **0.9540** | 0.9326 | 0.8180 | 0.9514 | 配色、风格、字体和整体观感是否统一。 |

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