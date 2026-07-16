#!/usr/bin/env bash
# ============================================================================
# Optimizer Weight-Tuning Experiment Runner
# ============================================================================
# Runs rounds 1-3 sequentially on paper 001. Each round uses a different
# score-weight configuration. Results land in data/generated_posters/round*/.
#
# Prerequisites:
#   - API endpoint must be reachable (check .env OPENAI_BASE_URL)
#   - conda env 'poster' or equivalent must be active
#
# Usage:
#   bash scripts/run_optimizer_experiments.sh [round]
#
#   Without argument: runs all rounds (1-3).
#   With argument:    runs that specific round only (1, 2, or 3).
# ============================================================================

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
POSTER_CONFIG="$REPO_ROOT/eval_aware_poster_gen/configs/poster_config.yaml"

run_round1() {
  echo "=== Round 1: Baseline (original weights) ==="
  # Restore baseline weights in poster_config.yaml
  python -c "
import yaml
with open('$POSTER_CONFIG') as f:
    cfg = yaml.safe_load(f)
cfg['eval_aware']['score_weights'] = {
    'content_fidelity': 0.25,
    'paperquiz_coverage': 0.25,
    'layout_health': 0.20,
    'readability': 0.15,
    'aesthetic_proxy': 0.15,
}
with open('$POSTER_CONFIG', 'w') as f:
    yaml.dump(cfg, f, default_flow_style=False, sort_keys=False)
print('Weights: baseline (0.25/0.25/0.20/0.15/0.15)')
"
  python -m eval_aware_poster_gen.cli.main generate \
    --config configs/generation/round1_baseline.yaml \
    --skip_existing
}

run_round2() {
  echo "=== Round 2: Lowered readability, increased layout_health ==="
  python -c "
import yaml
with open('$POSTER_CONFIG') as f:
    cfg = yaml.safe_load(f)
cfg['eval_aware']['score_weights'] = {
    'content_fidelity': 0.27,
    'paperquiz_coverage': 0.23,
    'layout_health': 0.32,
    'readability': 0.05,
    'aesthetic_proxy': 0.13,
}
with open('$POSTER_CONFIG', 'w') as f:
    yaml.dump(cfg, f, default_flow_style=False, sort_keys=False)
print('Weights: (0.27/0.23/0.32/0.05/0.13)')
"
  python -m eval_aware_poster_gen.cli.main generate \
    --config configs/generation/round2_low_readability.yaml \
    --skip_existing
}

run_round3() {
  echo "=== Round 3: Round 2 weights + tighter anti-collapse gates ==="
  python -c "
import yaml
with open('$POSTER_CONFIG') as f:
    cfg = yaml.safe_load(f)
cfg['eval_aware']['score_weights'] = {
    'content_fidelity': 0.27,
    'paperquiz_coverage': 0.23,
    'layout_health': 0.32,
    'readability': 0.05,
    'aesthetic_proxy': 0.13,
}
# Tighten anti-collapse gates for Round 3
cfg['eval_aware']['optimizer']['min_word_retention'] = 0.90
cfg['eval_aware']['optimizer']['min_bullet_retention'] = 0.80
with open('$POSTER_CONFIG', 'w') as f:
    yaml.dump(cfg, f, default_flow_style=False, sort_keys=False)
print('Round 3: weights (0.27/0.23/0.32/0.05/0.13) + tighter anti-collapse')
"
  python -m eval_aware_poster_gen.cli.main generate \
    --config configs/generation/round1_baseline.yaml \
    --skip_existing
}

cd "$REPO_ROOT"

case "${1:-all}" in
  1) run_round1 ;;
  2) run_round2 ;;
  3) run_round3 ;;
  all)
    run_round1
    run_round2
    run_round3
    ;;
  *)
    echo "Usage: $0 [1|2|3|all]"
    exit 1
    ;;
esac

echo ""
echo "=== Experiments complete ==="
echo "Outputs:"
echo "  Round 1: data/generated_posters/round1_baseline/eval_aware/001/"
echo "  Round 2: data/generated_posters/round2_low_readability/eval_aware/001/"
echo "  Round 3: data/generated_posters/round1_baseline/eval_aware/001/ (re-run)"
echo ""
echo "To compare: check 001.png, content/metric_scores.json,"
echo "and content/metric_optimizer_trace.json in each directory."
