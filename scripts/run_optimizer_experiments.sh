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
run_round1() {
  echo "=== Round 1: Baseline (original weights) ==="
  python -m eval_aware_poster_gen.cli.main generate \
    --config configs/generation/round1_baseline.yaml
}

run_round2() {
  echo "=== Round 2: Lowered readability, increased layout_health ==="
  python -m eval_aware_poster_gen.cli.main generate \
    --config configs/generation/round2_low_readability.yaml
}

run_round3() {
  echo "=== Round 3: Fill-balanced targets + stricter anti-collapse ==="
  python -m eval_aware_poster_gen.cli.main generate \
    --config configs/generation/round3_fill_balanced.yaml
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
echo "  Round 1: data/generated_posters/optimizer_tuning_round1_baseline/eval_aware/001/"
echo "  Round 2: data/generated_posters/optimizer_tuning_round2_low_readability/eval_aware/001/"
echo "  Round 3: data/generated_posters/optimizer_tuning_round3_fill_balanced/eval_aware/001/"
echo ""
echo "To compare: check 001.png, content/metric_scores.json,"
echo "and content/metric_optimizer_trace.json in each directory."
