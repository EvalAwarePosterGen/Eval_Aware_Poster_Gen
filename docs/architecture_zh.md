# EvalAwarePosterGen 架构说明

## 目标

仓库主线是独立的 `eval_aware_poster_gen` 包，而不是某个上游项目的子目录。核心能力拆成三个互不绑定的命令：

- `eapg generate`：只负责从编号式 paper dataset 生成 poster artifacts。
- `eapg make-eval-data`：只负责制造或整理 QA、checklist、reference poster 等评测资产。
- `eapg evaluate`：只负责把一个 posters directory 和一个 eval assets directory 对齐打分。

三个命令只通过文件契约连接，不共享一体化 run 状态。

## 外部项目边界

`external/` 下项目不得被核心模块顶层 import。核心模块只能通过 lazy import、subprocess 或 adapter preflight 调用外部项目。

删除 `external/` 后，下列能力必须仍可用：

```bash
python -c "import eval_aware_poster_gen"
eapg generate --config configs/generation/default.yaml --dry_run
eapg make-eval-data --config configs/eval_data/default.yaml --dry_run
eapg evaluate --config configs/evaluation/default.yaml --dry_run
```

## 公开入口

公开入口只维护 `eapg` 子命令。不要新增一体化 all-in-one pipeline；生成、评测资产制造和评测必须继续解耦。
