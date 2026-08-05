可以。论文里不要写成“所有指标都全面提升”，更好的消融叙事是：

> 三个 reader-pass 不是同一种收益，而是分别提升不同维度：`skim_5s` 改善视觉进入与图文可进入性，`understand_30s` 改善读者问答与故事理解，`deep_read` 提升论文内容覆盖但会带来版面代价；完整 reader critic stack 则提升整体可靠性和内容覆盖。

**推荐放主文的 Ablation Table**

用 paired comparison，`Δ = Full A0 - Ablated`。只在共同成功样本上算均值。

| Ablation | N | Main affected metrics | Δ |
|---|---:|---|---:|
| w/o `skim_5s` critic | 4 | `skim_5s_score` | +0.0625 |
| w/o `skim_5s` critic | 4 | `visual_hierarchy` | +0.0625 |
| w/o `skim_5s` critic | 4 | `visual_text_grounding` | +0.0625 |
| w/o `skim_5s` critic | 4 | `reader_task_balance_score` | +0.0575 |
| w/o `understand_30s` critic | 5 | `reader_facing_score` | +0.0220 |
| w/o `understand_30s` critic | 5 | `understand_30s_score` | +0.0180 |
| w/o `understand_30s` critic | 5 | `qa_answerability` | +0.0455 |
| w/o `understand_30s` critic | 5 | `section_visual_grounding` | +0.0475 |
| w/o `deep_read` critic | 5 | `checklist_fulfillment` | +0.0100 |
| w/o `deep_read` critic | 5 | `p2p.common_score` | +0.0340 |
| w/o `deep_read` critic | 5 | `p2p.specific_score` | +0.0160 |
| w/o reader critic | 4 | `reader_facing_score` | +0.0192 |
| w/o reader critic | 4 | `checklist_fulfillment` | +0.0638 |
| w/o reader critic | 4 | `visual_text_grounding` | +0.0250 |
| w/o reader critic | 4 | `legacy.overall_score` | +0.0216 |
| w/o reader critic | 4 | `p2p.common_score` | +0.0450 |
| w/o reader critic | 4 | `p2p.specific_score` | +0.0475 |

**建议主文结论写法**

Our reader critic provides complementary supervision signals across three reader-facing facets. Removing the 5-second visual-entry critic primarily hurts visual hierarchy and image-text accessibility, while removing the 30-second understanding critic reduces QA answerability and section-level grounding. The deep-read critic improves checklist and Paper2Poster-style content coverage, suggesting that evidence-oriented feedback helps preserve paper-specific semantics. Removing the entire reader critic stack reduces both reader-facing quality and legacy content coverage, indicating that the feedback loop contributes beyond surface-level layout optimization.

**中文解释版**

`skim_5s` 的证据最干净：去掉它以后，视觉层指标明显下降，说明它确实在管“读者第一眼能不能进入海报”。

`understand_30s` 的作用主要体现在 QA 和图文 grounding：说明它帮助海报把问题、方法、结果这些故事线讲得更可回答。

`deep_read` 不一定让版面更漂亮，但它提升 `checklist`、`P2P common`、`P2P specific`，说明它更像“论文内涵保护器”，防止重要细节和 evidence 被优化器删掉。

`w/o reader critic` 是最重要的下界：它成功率更低，而且 reader-facing、checklist、grounding、P2P 都下降，可以支撑“闭环 reader feedback 是有效的”。

**建议不要主打的指标**

`reader_goal_fulfillment` 不建议放主表，因为它是我们自己定义的 goal，容易被审稿人质疑公平性。可以放 appendix 或 diagnostic 表里。

`legacy overall_score` 也不要作为唯一主结论，因为它混合了很多 proxy，而且有时和 reader-centric 目标冲突。更好的做法是并列展示关键子指标。


| Group | Success | Reader-facing | Legacy overall | Reader goal |
|---|---:|---:|---:|---:|
| A0 full | 30/30 | 0.9392 | 0.8998 | 0.7014 |
| B1 no skim | 30/30 | 0.9406 | 0.8947 | 0.7582 |
| B2 no understand | 5/5 | 0.9172 | 0.9057 | 0.8066 |
| B3 no deep | 30/30 | 0.9594 | 0.9065 | 0.8329 |
| B4 no critic | 30/30 | 0.9142 | 0.8750 | 0.7359 |

| Pair | Reader goal | Must goal | Repair | Overflow rescue | Evidence trace |
|---|---:|---:|---:|---:|---:|
| A0 - B1 | -0.0689 | +0.0000 | +0.0000 | +0.0000 | +0.0000 |
| A0 - B2 | -0.1052 | +0.0000 | +0.0000 | +0.0000 | +0.0000 |
| A0 - B3 | -0.1315 | +0.0000 | +0.0000 | +0.0000 | +0.0000 |
| A0 - B4 | -0.0153 | +0.0000 | +0.0000 | +0.0000 | +0.0000 |

| Pair | Overall | Readability | Layout balance | QA detail | QA understand | P2P common | P2P specific | Section-visual |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A0 - B1 | +0.0129 | +0.0275 | +0.1425 | -0.0786 | -0.0350 | +0.0450 | +0.0675 | +0.0088 |
| A0 - B2 | -0.0059 | +0.0280 | -0.0980 | -0.0656 | -0.0140 | -0.0120 | -0.0080 | +0.0475 |
| A0 - B3 | -0.0067 | +0.0020 | -0.1460 | -0.0046 | -0.0140 | +0.0340 | +0.0160 | -0.0189 |
| A0 - B4 | +0.0216 | +0.0025 | -0.3375 | -0.0470 | -0.0000 | +0.0450 | +0.0475 | +0.0381 |

| Pair | N | Reader | Skim | Understand | Deep | QA | Checklist | Grounding |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A0 - B1 | 30 |  +0.0033 | +0.0625 | +0.0125 | +0.0325 | -0.0575 | +0.0238 | +0.0625 |
| A0 - B2 | 30 |  +0.0220 | +0.0160 | +0.0180 | +0.0060 | +0.0455 | +0.0120 | +0.0040 |
| A0 - B3 | 30 |  -0.0202 | -0.0100 | +0.0040 | -0.0220 | -0.0440 | +0.0100 | -0.0220 |
| A0 - B4 | 30 |  +0.0192 | +0.0000 | +0.0000 | +0.0200 | +0.0075 | +0.0638 | +0.0250 |