#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Complete the current 30-paper Full Ours run and its matched ablations.

Usage:
  scripts/run_parallel_reader_tasks_30.sh [options]

Options:
  --mode MODE           all, full, or ablations. Default: all
  --suite SUITE         all, core, or facets. Default: all
  --group-workers N     Concurrent ablation groups. Default: 1
  --gpus CSV            Assign groups round-robin to physical GPUs, e.g. 0,1,2,3
  --paper-ids CSV       Limit both stages to selected paper ids
  --keep-proxy          Preserve proxy variables (default; retained for compatibility)
  --unset-proxy         Explicitly remove proxy variables for child processes
  --no-skip-existing    Regenerate posters that already exist
  --dry-run             Print the generated per-paper commands only
  --python PATH         Python executable
  -h, --help            Show this help

The full run always precedes ablations in --mode all because A2-A5 and B1-B3
reuse Full Ours reader goals as a frozen oracle. The no-Reader-Critic result is
shared by the core and reader-facet ablation tables and is generated once.
EOF
}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${ROOT_DIR}"

MODE="all"
SUITE="all"
GROUP_WORKERS="${GROUP_WORKERS:-1}"
GPU_CSV=""
PAPER_IDS=""
SKIP_EXISTING=1
DRY_RUN=0
KEEP_PROXY=1
PYTHON_BIN="${PYTHON_BIN:-python}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode) MODE="$2"; shift 2 ;;
    --suite) SUITE="$2"; shift 2 ;;
    --group-workers) GROUP_WORKERS="$2"; shift 2 ;;
    --gpus) GPU_CSV="$2"; shift 2 ;;
    --paper-ids) PAPER_IDS="$2"; shift 2 ;;
    --keep-proxy) KEEP_PROXY=1; shift ;;
    --unset-proxy) KEEP_PROXY=0; shift ;;
    --no-skip-existing) SKIP_EXISTING=0; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    --python) PYTHON_BIN="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ "${MODE}" != "all" && "${MODE}" != "full" && "${MODE}" != "ablations" ]]; then
  echo "--mode must be all, full, or ablations" >&2
  exit 2
fi
if [[ "${SUITE}" != "all" && "${SUITE}" != "core" && "${SUITE}" != "facets" ]]; then
  echo "--suite must be all, core, or facets" >&2
  exit 2
fi
if ! [[ "${GROUP_WORKERS}" =~ ^[0-9]+$ ]] || [[ "${GROUP_WORKERS}" -lt 1 ]]; then
  echo "--group-workers must be a positive integer" >&2
  exit 2
fi
if ! PYTHON_BIN_RESOLVED="$(command -v "${PYTHON_BIN}")"; then
  echo "Python executable not found: ${PYTHON_BIN}" >&2
  exit 2
fi
PYTHON_BIN="${PYTHON_BIN_RESOLVED}"

FULL_CONFIG="configs/generation/uploaded30_parallel_reader_tasks.yaml"
CORE_SPECS=(
  "A1_no_goal_planner:configs/generation/ablation30_parallel_no_reader_goal_planner.yaml"
  "A2_no_reader_state:configs/generation/ablation30_parallel_no_reader_state.yaml"
  "A3_no_optimizer:configs/generation/ablation30_parallel_no_optimizer.yaml"
  "A4_no_reader_critic:configs/generation/ablation30_parallel_no_reader_critic.yaml"
  "A5_no_repair_stack:configs/generation/ablation30_parallel_no_repair_stack.yaml"
)
FACET_SPECS=(
  "B1_no_skim_5s:configs/generation/ablation30_parallel_no_skim_5s.yaml"
  "B2_no_understand_30s:configs/generation/ablation30_parallel_no_understand_30s.yaml"
  "B3_no_deep_read:configs/generation/ablation30_parallel_no_deep_read.yaml"
  "A4_no_reader_critic:configs/generation/ablation30_parallel_no_reader_critic.yaml"
)

SPECS=()
declare -A SEEN_CONFIGS=()
add_specs() {
  local spec config
  for spec in "$@"; do
    config="${spec#*:}"
    if [[ -z "${SEEN_CONFIGS[${config}]:-}" ]]; then
      SPECS+=("${spec}")
      SEEN_CONFIGS["${config}"]=1
    fi
  done
}
if [[ "${SUITE}" == "all" || "${SUITE}" == "core" ]]; then
  add_specs "${CORE_SPECS[@]}"
fi
if [[ "${SUITE}" == "all" || "${SUITE}" == "facets" ]]; then
  add_specs "${FACET_SPECS[@]}"
fi

GPUS=()
if [[ -n "${GPU_CSV}" ]]; then
  IFS=',' read -r -a GPUS <<< "${GPU_CSV}"
fi

LOG_DIR="data/run_logs/parallel_reader_tasks_30"
mkdir -p "${LOG_DIR}"
STATUS_DIR="$(mktemp -d /tmp/eapg-parallel30-status.XXXXXX)"
cleanup() {
  local rc=$?
  if [[ "${rc}" -ne 0 ]]; then
    jobs -pr | xargs -r kill 2>/dev/null || true
  fi
  rm -rf "${STATUS_DIR}"
}
trap cleanup EXIT INT TERM

run_config() {
  local name="$1"
  local config="$2"
  local gpu="${3:-}"
  local log_path="${LOG_DIR}/${name}.generate.log"
  local proxy_args=(-u all_proxy -u ALL_PROXY -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY)
  if [[ "${KEEP_PROXY}" -eq 1 ]]; then
    proxy_args=()
  fi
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
  if [[ -n "${gpu}" ]]; then
    echo "[gpu] ${gpu}"
  fi

  set +e
  if [[ -n "${gpu}" ]]; then
    env "${proxy_args[@]}" \
      CUDA_VISIBLE_DEVICES="${gpu}" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
      PYTHONPATH="${ROOT_DIR}" PYTHONUNBUFFERED=1 \
      "${command[@]}" 2>&1 | sed -u "s/^/[${name}] /" | tee "${log_path}"
  else
    env "${proxy_args[@]}" \
      HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
      PYTHONPATH="${ROOT_DIR}" PYTHONUNBUFFERED=1 \
      "${command[@]}" 2>&1 | sed -u "s/^/[${name}] /" | tee "${log_path}"
  fi
  local rc=${PIPESTATUS[0]}
  set -e
  if [[ "${rc}" -eq 0 ]]; then
    echo "[done] ${name}"
  else
    echo "[done-with-generation-failures] ${name} rc=${rc}" >&2
  fi
  return "${rc}"
}

validate_frozen_goals() {
  "${PYTHON_BIN}" - "${PAPER_IDS}" <<'PY'
import json
import sys
from pathlib import Path

selected = [value for value in sys.argv[1].split(",") if value]
manifest = json.loads(Path("data/uploaded_dataset/manifest.json").read_text(encoding="utf-8"))
paper_ids = selected or [str(item["paper_id"]) for item in manifest.get("papers", [])]
root = Path("data/generated_posters/uploaded30_parallel_reader_tasks/eval_aware")
missing = [pid for pid in paper_ids if not (root / pid / "content" / "reader_goals.json").exists()]
if missing:
    print(",".join(missing))
    raise SystemExit(1)
PY
}

echo "[setup] root=${ROOT_DIR}"
echo "[setup] mode=${MODE} suite=${SUITE} group_workers=${GROUP_WORKERS}"
echo "[setup] skip_existing=${SKIP_EXISTING} dry_run=${DRY_RUN}"
echo "[setup] keep_proxy=${KEEP_PROXY}"
[[ -z "${PAPER_IDS}" ]] || echo "[setup] paper_ids=${PAPER_IDS}"
[[ -z "${GPU_CSV}" ]] || echo "[setup] gpus=${GPU_CSV}"

full_rc=0
if [[ "${MODE}" == "all" || "${MODE}" == "full" ]]; then
  full_gpu=""
  [[ "${#GPUS[@]}" -eq 0 ]] || full_gpu="${GPUS[0]}"
  run_config "A0_full" "${FULL_CONFIG}" "${full_gpu}" || full_rc=$?
fi

if [[ "${MODE}" == "full" ]]; then
  exit "${full_rc}"
fi

if [[ "${DRY_RUN}" -eq 0 ]]; then
  if ! missing_goals="$(validate_frozen_goals)"; then
    echo "[error] missing Full Ours frozen reader goals: ${missing_goals}" >&2
    echo "Complete A0 first, then rerun with --mode ablations." >&2
    exit 3
  fi
fi

for index in "${!SPECS[@]}"; do
  spec="${SPECS[${index}]}"
  name="${spec%%:*}"
  config="${spec#*:}"
  gpu=""
  if [[ "${#GPUS[@]}" -gt 0 ]]; then
    gpu="${GPUS[$((index % ${#GPUS[@]}))]}"
  fi
  (
    set +e
    run_config "${name}" "${config}" "${gpu}"
    rc=$?
    echo "${rc}" > "${STATUS_DIR}/${name}.status"
    exit 0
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
if [[ "${MODE}" == "all" ]]; then
  echo "  A0_full: rc=${full_rc}"
  [[ "${full_rc}" -eq 0 ]] || failures=$((failures + 1))
fi
for spec in "${SPECS[@]}"; do
  name="${spec%%:*}"
  status_file="${STATUS_DIR}/${name}.status"
  rc="missing"
  [[ ! -f "${status_file}" ]] || rc="$(cat "${status_file}")"
  echo "  ${name}: rc=${rc}"
  [[ "${rc}" == "0" ]] || failures=$((failures + 1))
done

if [[ "${failures}" -gt 0 ]]; then
  echo "[done-with-failures] inspect ${LOG_DIR}; rerun with the same command to retry only missing posters" >&2
  exit 1
fi
echo "[done] requested 30-paper generation suites finished"
