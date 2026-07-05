# 数据契约

## Dataset

```text
data/datasets/<dataset_id>/
  manifest.json
  001/
    paper.pdf
    meta.json
    logo.png
    aff.png
```

`manifest.json` 中的 `papers[].paper_id` 必须使用 `001/002/...` 这类稳定编号。标题、作者、会议年份、旧来源标识等信息写入 `meta.json` 或 manifest 字段，不作为目录名。

默认示例数据集是：

```text
data/datasets/eapg_local_10/
```

## Generated Posters

```text
data/generated_posters/<run_id>/<method>/<paper_id>/
  poster.png
  poster.pptx
  method_meta.json
  content/
```

有 `content/story_board.json`、`content/*layout*.json` 等文件时可跑 internal metrics；只有 `poster.png` 时仍可跑 VLM、QA、checklist 等图像/文本评测。

## Eval Assets

```text
data/eval_assets/<asset_id>/<paper_id>/
  paper.pdf
  meta.json
  qa.json
  checklist.yaml
  reference_poster.png
```

`reference_poster.png` 可选。没有 GT 时，GT-dependent 指标应记录为 unavailable，不补零。

## Evaluation

评测命令只接收两个核心输入：

```bash
--posters_dir data/generated_posters/<run>/<method>
--eval_assets_dir data/eval_assets/<asset_id>
```

评测按 `paper_id` 取交集。缺失样本记录为 missing。

## paper_ids 语义

- CLI 传入 `--paper_ids 001,003` 时，只处理这些样本。
- config 中设置 `paper_ids` 时，只处理这些样本。
- 两者都为空、缺省或 `null` 时，处理 manifest 中全部样本。
