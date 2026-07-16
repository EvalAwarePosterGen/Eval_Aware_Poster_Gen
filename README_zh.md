# EvalAwarePosterGen

EvalAwarePosterGen 是一个独立的科学海报生成与评测工具库。仓库暴露三个彼此解耦的工作流：

1. **海报生成**：使用 EvalAwarePosterGen 生成管线生成海报。
2. **评测资产制造**：生成 QA、checklist，并可补充 reference poster。
3. **海报评测**：将任意方法的海报目录与固定评测资产目录对齐评测。

`external/` 下的外部仓库只作为可选 adapter 或 related-work 代码。删除 `external/` 后，核心包导入、海报生成、评测资产制造和内置评测都应继续可用。

## 仓库结构

```text
eval_aware_poster_gen/        核心 Python package
  generation/                 海报生成管线
  eval_data/                  QA/checklist/reference 资产制造
  evaluation/                 internal/VLM/QA/checklist/聚合/import
  adapters/                   可选外部 adapter，lazy import
  cli/                        eapg 命令行入口
  prompts/                    EvalAware 自有 prompt

external/                     可选外部仓库和 baseline
configs/                      三类工作流默认 YAML 配置
data/
  datasets/<dataset_id>/001/  编号式输入论文
  eval_assets/<asset_id>/001/ 可复用 QA/checklist/reference 资产
  generated_posters/<run>/<method>/001/
  eval_results/<eval_id>/
docs/                         维护者文档
```

## 安装

推荐 Python 3.11。

```bash
conda create -n poster python=3.11
conda activate poster
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
pip install -e .
```

系统依赖：

- LibreOffice：必需，用于 PPTX 渲染 PNG。
- Tesseract：可选，仅部分 OCR/count 工作流需要。
- Poppler：可选，用于部分 PDF/图片转换工具，某些外部 adapter 会用到。
- OpenAI-compatible API：必需，用于生成、VLM judge、QA 和 checklist 生成/评测。

安装示例：

```bash
# Ubuntu / Debian / WSL
sudo apt-get update
sudo apt-get install -y libreoffice tesseract-ocr poppler-utils

# macOS + Homebrew
brew install --cask libreoffice
brew install tesseract poppler
```

Windows 可以使用以下任一方式：

```powershell
# Winget
winget install --id TheDocumentFoundation.LibreOffice -e
winget install --id UB-Mannheim.TesseractOCR -e

# 如果已安装 Chocolatey，也可使用
choco install libreoffice-fresh tesseract poppler -y
```

安装后确认命令可用：

```bash
libreoffice --version  # 或 soffice --version
tesseract --version
pdftoppm -h            # Poppler 可选检查
```

## API Key

支持项目根目录 `.env` 和 shell 环境变量。推荐方式：

```bash
cp .env.example .env
```

然后编辑：

```env
OPENAI_API_KEY=your_api_key
OPENAI_BASE_URL=
```

`eapg` 会加载根目录 `.env` 和 `eval_aware_poster_gen/.env`。通过 `eapg` 启动的子进程会继承已加载的环境变量。

## 数据组织

输入 dataset 使用连续编号：

```text
data/datasets/eapg_local_10/
  manifest.json
  001/
    paper.pdf
    meta.json
    logo.png        # optional
    aff.png         # optional
```

生成输出：

```text
data/generated_posters/<run_id>/<method>/001/
  poster.png
  poster.pptx
  method_meta.json
  content/*.json
```

评测资产：

```text
data/eval_assets/<asset_id>/001/
  paper.pdf
  meta.json
  qa.json
  checklist.yaml
  reference_poster.png   # optional
```

评测只需要两个独立输入：

```bash
--posters_dir data/generated_posters/<run>/<method>
--eval_assets_dir data/eval_assets/<asset_id>
```

评测按 `001`、`002` 等 `paper_id` 对齐。缺失样本记录为 missing，不补零。

## 1. 海报生成

先编辑 `configs/generation/default.yaml`，再运行：

```bash
eapg generate --config configs/generation/default.yaml --skip_existing
```

预演命令：

```bash
eapg generate --config configs/generation/default.yaml --dry_run
```

内置方法：

- `eval_aware`
- `eval_aware_no_optimizer`
- `eval_aware_no_repair`
- `eval_aware_no_llm_critic`

默认生成配置使用 `configs/styles/eapg_modern.yaml`，这是 EAPG 的视觉身份
profile：它会改变字体、section title 样式和轻量视觉 framing，但不改变
EvalAware 的 reader/optimizer/repair 逻辑。如果需要复现接近原始 PosterGen 的
classic 风格做样式消融，可在 generation config 中设为：

```yaml
poster_config: configs/styles/classic.yaml
```

如果 `paper_ids` 省略或为 `null`，默认处理 manifest 中全部论文。若只想处理子集，可传 `--paper_ids 001,003`。

## 2. 评测资产制造

编辑 `configs/eval_data/default.yaml` 后运行：

```bash
eapg make-eval-data --config configs/eval_data/default.yaml
```

该步骤可调用模型生成 PaperQuiz-style QA 和 P2P-style checklist。模型生成的 checklist 是 diagnostic，除非替换为官方 GT，否则不要在论文中称作官方 P2P ground truth。

## 3. 单方法评测

编辑 `configs/evaluation/default.yaml`，或在命令行覆盖路径：

```bash
eapg evaluate \
  --config configs/evaluation/default.yaml \
  --posters_dir data/generated_posters/smoke/eval_aware \
  --eval_assets_dir data/eval_assets/eapg_local_10_v1 \
  --output_dir data/eval_results/smoke_eval_aware \
  --skip_existing
```

内置指标包括：

- deterministic internal layout/content/readability proxy；
- offline VLM visual judge；
- PaperQuiz-style QA judge；
- checklist common/specific score。

默认不跑 CLIP 和本地 LLM PPL，因为它们需要额外本地模型资产，且不属于当前推荐的最终指标集。

## 导入外部方法结果

如果外部方法已经生成了 `poster.png`，可以导入统一结构：

```bash
eapg import-posters --config configs/evaluation/import_posters.yaml
```

之后用同一个 `eval_assets_dir` 跑 `eapg evaluate`。

## 可选 Paper2Poster Baseline

Paper2Poster adapter 是可选项：

```bash
eapg external generate --config configs/external/paper2poster.yaml --skip_existing
```

adapter 会先检查自身所需的轻量 runtime assets。若 `external/Paper2Poster` 缺失，只影响这个外部命令，不影响核心三功能。

## 报告整理

将 `latex_tables.json` 转为“指标 -> 各方法得分”的 JSON：

```bash
eapg report data/eval_results/smoke_eval_aware/latex_tables.json data/eval_results/smoke_eval_aware/report.json
```

## 维护者文档

- `docs/architecture_zh.md`
- `docs/data_contracts_zh.md`
- `docs/external_adapters_zh.md`
