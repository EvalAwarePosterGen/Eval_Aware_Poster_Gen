# 外部 Adapter 说明

## 原则

外部仓库只用于可选 baseline 或 related-work 复现实验。核心包不得在顶层依赖外部仓库；adapter 必须先做 preflight，缺少外部代码或资源时只让对应外部命令失败。

## Paper2Poster

入口：

```bash
eapg external generate --config configs/external/paper2poster.yaml
```

adapter 会检查：

- `external/Paper2Poster/PosterAgent/new_pipeline.py`
- `external/Paper2Poster/PosterAgent/tree_split_layout.py`
- `external/Paper2Poster/assets/poster_data/Train/**/*.txt`
- `external/Paper2Poster/assets/h1_example/*.jpg`
- `external/Paper2Poster/assets/overflow_example_v2/*.jpg`

这些是运行该外部 baseline 的轻量必需资源。完整 PDF 资产和生成结果不应进入普通 Git。

## P2P

核心评测已经内置 checklist-style judge，不强制调用 `external/P2P`。如果后续需要官方 P2P 脚本，应新增 adapter，而不是让核心 evaluator 直接 import P2P。

## PaperX 与其他相关项目

仅作为 related-work 代码保留。除非新增明确 adapter，否则不参与核心生成或评测流程。
