#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PACKAGE_NAME="GRASP-G_AAAI27_Anonymous_Code"
DIST_DIR="${ROOT_DIR}/dist"
STAGING_DIR="${DIST_DIR}/${PACKAGE_NAME}"
ZIP_PATH="${DIST_DIR}/${PACKAGE_NAME}.zip"
ZIP_SHA_PATH="${ZIP_PATH}.sha256"

for tool in rsync zip unzip sha256sum grep find; do
  if ! command -v "${tool}" >/dev/null 2>&1; then
    echo "[error] required command not found: ${tool}" >&2
    exit 2
  fi
done

echo "[build] root=${ROOT_DIR}"
echo "[build] staging=${STAGING_DIR}"
echo "[build] zip=${ZIP_PATH}"

rm -rf "${STAGING_DIR}"
rm -f "${ZIP_PATH}" "${ZIP_SHA_PATH}"
mkdir -p "${STAGING_DIR}"

COMMON_EXCLUDES=(
  --exclude='.git/'
  --exclude='.env'
  --exclude='.env.*'
  --exclude='__pycache__/'
  --exclude='*.pyc'
  --exclude='*.pyo'
  --exclude='*.pyd'
  --exclude='.pytest_cache/'
  --exclude='.mypy_cache/'
  --exclude='.ruff_cache/'
  --exclude='.cache/'
  --exclude='.DS_Store'
  --exclude='Thumbs.db'
  --exclude='*.log'
  --exclude='*.tmp'
  --exclude='*.zip'
  --exclude='*.pdf'
  --exclude='*.pptx'
)

copy_tree() {
  local source="$1"
  local destination="$2"
  shift 2
  mkdir -p "${destination}"
  rsync -a --prune-empty-dirs "${COMMON_EXCLUDES[@]}" "$@" \
    "${source}/" "${destination}/"
}

install -m 0644 "${ROOT_DIR}/AAAI_ARTIFACT_README.md" "${STAGING_DIR}/README.md"
install -m 0644 "${ROOT_DIR}/README.md" "${STAGING_DIR}/PROJECT_README.md"
install -m 0644 "${ROOT_DIR}/README_zh.md" "${STAGING_DIR}/README_zh.md"
install -m 0644 "${ROOT_DIR}/THIRD_PARTY_NOTICES.md" "${STAGING_DIR}/THIRD_PARTY_NOTICES.md"
install -m 0644 "${ROOT_DIR}/.env.example" "${STAGING_DIR}/.env.example"
install -m 0644 "${ROOT_DIR}/pyproject.toml" "${STAGING_DIR}/pyproject.toml"
install -m 0644 "${ROOT_DIR}/requirements.txt" "${STAGING_DIR}/requirements.txt"

copy_tree "${ROOT_DIR}/eval_aware_poster_gen" "${STAGING_DIR}/eval_aware_poster_gen"
copy_tree "${ROOT_DIR}/configs" "${STAGING_DIR}/configs"
copy_tree "${ROOT_DIR}/tests" "${STAGING_DIR}/tests"
copy_tree "${ROOT_DIR}/docs" "${STAGING_DIR}/docs"
copy_tree "${ROOT_DIR}/scripts" "${STAGING_DIR}/scripts"

mkdir -p "${STAGING_DIR}/external"
copy_tree "${ROOT_DIR}/external/PosterGen" "${STAGING_DIR}/external/PosterGen" \
  --exclude='output/' --exclude='eval_runs/' --exclude='raw_outputs/' \
  --exclude='eval_workspaces/' --exclude='hf/' --exclude='marker/'
copy_tree "${ROOT_DIR}/external/Paper2Poster" "${STAGING_DIR}/external/Paper2Poster" \
  --exclude='Paper2Poster-data/' --exclude='eval_results/' \
  --exclude='eval_poster_markdown/' --exclude='tmp/' --exclude='contents/' \
  --exclude='tree_splits/' --exclude='eval_time_detail_parallel/' \
  --exclude='*_generated_posters/' --exclude='*_images_and_tables/' \
  --exclude='demo/' --exclude='logo_store/'
copy_tree "${ROOT_DIR}/external/P2P" "${STAGING_DIR}/external/P2P" \
  --exclude='eval/temp-v2/' --exclude='eval/results/' \
  --exclude='eval_outputs/' --exclude='outputs/'

find "${STAGING_DIR}" -type d -exec chmod 0755 {} +
find "${STAGING_DIR}" -type f -exec chmod 0644 {} +
find "${STAGING_DIR}/scripts" -type f -name '*.sh' -exec chmod 0755 {} +

echo "[check] forbidden files and directories"
forbidden_paths="$(find "${STAGING_DIR}" \
  \( -name '.git' -o -name '.env' -o -name '__pycache__' \
     -o -name '.pytest_cache' -o -name '*.pyc' -o -name '*.pyo' \
     -o -name '*.pdf' -o -name '*.pptx' -o -name '*.zip' \) \
  -print)"
if [[ -n "${forbidden_paths}" ]]; then
  echo "[error] forbidden paths found:" >&2
  echo "${forbidden_paths}" >&2
  exit 3
fi

echo "[check] secrets and private machine paths"
if grep -RIlE --binary-files=without-match \
  '(-----BEGIN ([A-Z ]+ )?PRIVATE KEY-----|sk-[A-Za-z0-9_-]{20,}|OPENAI_API_KEY[[:space:]]*=[[:space:]]*sk-)' \
  "${STAGING_DIR}" | grep -q .; then
  echo "[error] possible API credential or private key found" >&2
  grep -RInE --binary-files=without-match \
    '(-----BEGIN ([A-Z ]+ )?PRIVATE KEY-----|sk-[A-Za-z0-9_-]{20,}|OPENAI_API_KEY[[:space:]]*=[[:space:]]*sk-)' \
    "${STAGING_DIR}" >&2 || true
  exit 4
fi

own_files=()
while IFS= read -r -d '' path; do
  own_files+=("${path}")
done < <(find "${STAGING_DIR}" -path "${STAGING_DIR}/external" -prune -o -type f -print0)
private_user="l""jz"
private_windows_user="32""389"
private_pattern="(/mnt/a/${private_user}|/home/${private_user}|C:\\\\Users\\\\${private_windows_user}|${private_user}@)"
if [[ "${#own_files[@]}" -gt 0 ]] && grep -InE --binary-files=without-match \
  "${private_pattern}" "${own_files[@]}" | grep -q .; then
  echo "[error] submitter-specific path or identifier found" >&2
  grep -InE --binary-files=without-match \
    "${private_pattern}" "${own_files[@]}" >&2 || true
  exit 5
fi

touch "${STAGING_DIR}/ARTIFACT_CONTENTS.txt" "${STAGING_DIR}/SHA256SUMS"
(
  cd "${STAGING_DIR}"
  find . -type f -printf '%P\n' | LC_ALL=C sort > "${DIST_DIR}/.${PACKAGE_NAME}.contents.tmp"
  mv "${DIST_DIR}/.${PACKAGE_NAME}.contents.tmp" ARTIFACT_CONTENTS.txt
  find . -type f ! -name SHA256SUMS -print0 | LC_ALL=C sort -z | \
    xargs -0 sha256sum > SHA256SUMS
)

(
  cd "${DIST_DIR}"
  zip -q -X -r "${PACKAGE_NAME}.zip" "${PACKAGE_NAME}"
  sha256sum "${PACKAGE_NAME}.zip" > "${PACKAGE_NAME}.zip.sha256"
)
chmod 0644 "${ZIP_PATH}" "${ZIP_SHA_PATH}"

unzip -tq "${ZIP_PATH}" >/dev/null
top_levels="$(unzip -Z1 "${ZIP_PATH}" | awk -F/ 'NF {print $1}' | LC_ALL=C sort -u)"
if [[ "${top_levels}" != "${PACKAGE_NAME}" ]]; then
  echo "[error] archive must contain exactly one top-level directory" >&2
  echo "${top_levels}" >&2
  exit 6
fi

zip_bytes="$(stat -c '%s' "${ZIP_PATH}")"
zip_mib="$(( (zip_bytes + 1048575) / 1048576 ))"
if [[ "${zip_bytes}" -gt 52428800 ]]; then
  echo "[error] archive exceeds the conservative 50 MiB limit: ${zip_mib} MiB" >&2
  exit 7
fi

file_count="$(unzip -Z1 "${ZIP_PATH}" | awk '!/\/$/' | wc -l)"
echo "[done] files=${file_count}"
echo "[done] size=${zip_mib} MiB (${zip_bytes} bytes)"
echo "[done] sha256=$(cut -d' ' -f1 "${ZIP_SHA_PATH}")"
echo "[done] archive=${ZIP_PATH}"
echo "[done] checksum=${ZIP_SHA_PATH}"
