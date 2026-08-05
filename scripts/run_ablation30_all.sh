#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Run all five ablation30 generation configs with configurable group-level parallelism.

Usage:
  scripts/run_ablation30_all.sh [options]

Options:
  --group-workers N       Number of ablation groups to run concurrently. Default: 2
  --paper-ids CSV         Optional comma-separated paper ids, e.g. 0001,0002
  --no-skip-existing      Regenerate existing posters too. Default: skip existing posters
  --dry-run               Print per-paper pipeline commands without generating posters
  --python PATH           Python executable. Default: python from PATH
  -h, --help              Show this help

Examples:
  scripts/run_ablation30_all.sh --group-workers 2
  scripts/run_ablation30_all.sh --group-workers 5 --paper-ids 0001,0002
  scripts/run_ablation30_all.sh --group-workers 5 --no-skip-existing
EOF
}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${ROOT_DIR}"

GROUP_WORKERS="${GROUP_WORKERS:-2}"
PAPER_IDS=""
SKIP_EXISTING=1
DRY_RUN=0
PYTHON_BIN="${PYTHON_BIN:-python}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --group-workers)
      GROUP_WORKERS="$2"
      shift 2
      ;;
    --paper-ids)
      PAPER_IDS="$2"
      shift 2
      ;;
    --no-skip-existing)
      SKIP_EXISTING=0
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --python)
      PYTHON_BIN="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if ! [[ "${GROUP_WORKERS}" =~ ^[0-9]+$ ]] || [[ "${GROUP_WORKERS}" -lt 1 ]]; then
  echo "--group-workers must be a positive integer" >&2
  exit 2
fi

if ! PYTHON_BIN_RESOLVED="$(command -v "${PYTHON_BIN}")"; then
  echo "Python executable not found: ${PYTHON_BIN}" >&2
  exit 2
fi
PYTHON_BIN="${PYTHON_BIN_RESOLVED}"

CONFIG_SPECS=(
  "A1_no_reader_goal_planner:configs/generation/ablation30_no_reader_goal_planner.yaml"
  "A2_no_reader_state:configs/generation/ablation30_no_reader_state.yaml"
  "A3_no_optimizer:configs/generation/ablation30_no_optimizer.yaml"
  "A4_no_reader_critic:configs/generation/ablation30_no_reader_critic.yaml"
  "A5_no_repair_stack:configs/generation/ablation30_no_repair_stack.yaml"
)

LOG_DIR="data/run_logs/ablation30_all"
mkdir -p "${LOG_DIR}"
STATUS_DIR="$(mktemp -d /tmp/eapg-ablation30-status.XXXXXX)"

cleanup() {
  local rc=$?
  if [[ "${rc}" -ne 0 ]]; then
    jobs -pr | xargs -r kill 2>/dev/null || true
  fi
  rm -rf "${STATUS_DIR}"
}
trap cleanup EXIT INT TERM

run_group() {
  local name="$1"
  local config="$2"
  local log_path="${LOG_DIR}/${name}.generate.log"
  local command=(
    "${PYTHON_BIN}" -u -m eval_aware_poster_gen.cli.main generate
    --config "${config}"
  )

  if [[ -n "${PAPER_IDS}" ]]; then
    command+=(--paper_ids "${PAPER_IDS}")
  fi
  if [[ "${SKIP_EXISTING}" -eq 1 ]]; then
    command+=(--skip_existing)
  fi
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    command+=(--dry_run)
  fi

  echo "[start] ${name}"
  echo "[config] ${config}"
  echo "[log] ${log_path}"

  set +e
  env -u all_proxy -u ALL_PROXY -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    PYTHONPATH="${ROOT_DIR}" PYTHONUNBUFFERED=1 \
    "${command[@]}" 2>&1 | sed -u "s/^/[${name}] /" | tee "${log_path}"
  local rc=${PIPESTATUS[0]}
  set -e

  if [[ "${rc}" -eq 0 ]]; then
    echo "[done] ${name}"
  else
    echo "[failed] ${name} rc=${rc}" >&2
  fi
  return "${rc}"
}

echo "[setup] root=${ROOT_DIR}"
echo "[setup] group_workers=${GROUP_WORKERS}"
echo "[setup] python=${PYTHON_BIN}"
echo "[setup] skip_existing=${SKIP_EXISTING}"
echo "[setup] dry_run=${DRY_RUN}"
if [[ -n "${PAPER_IDS}" ]]; then
  echo "[setup] paper_ids=${PAPER_IDS}"
fi
echo "[setup] logs=${LOG_DIR}"

for spec in "${CONFIG_SPECS[@]}"; do
  name="${spec%%:*}"
  config="${spec#*:}"
  (
    run_group "${name}" "${config}"
    rc=$?
    echo "${rc}" > "${STATUS_DIR}/${name}.status"
    exit "${rc}"
  ) &

  while [[ "$(jobs -pr | wc -l)" -ge "${GROUP_WORKERS}" ]]; do
    wait -n || true
  done
done

while [[ "$(jobs -pr | wc -l)" -gt 0 ]]; do
  wait -n || true
done

failures=0
echo
echo "[summary]"
for spec in "${CONFIG_SPECS[@]}"; do
  name="${spec%%:*}"
  status_file="${STATUS_DIR}/${name}.status"
  rc="missing"
  if [[ -f "${status_file}" ]]; then
    rc="$(cat "${status_file}")"
  fi
  if [[ "${rc}" == "0" ]]; then
    echo "  ${name}: ok"
  else
    echo "  ${name}: failed rc=${rc}"
    failures=$((failures + 1))
  fi
done

if [[ "${failures}" -gt 0 ]]; then
  echo "[done-with-failures] ${failures} group(s) failed; inspect ${LOG_DIR}" >&2
  exit 1
fi

echo "[done] all ablation groups finished"
