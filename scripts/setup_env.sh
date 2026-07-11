#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# setup_env.sh — prepare & verify the environment for EvalAwarePosterGen.
#
# Handles the three things a run needs beyond the code:
#   1. Python deps (requirements.txt + editable install)
#   2. System deps (LibreOffice for PNG render; poppler/tesseract optional)
#   3. Fonts — the pipeline/stylist use Helvetica Neue, Arial, Georgia,
#      Times New Roman, Verdana, Calibri, Garamond. On Linux/servers these are
#      usually MISSING, so LibreOffice silently substitutes and text-height
#      measurement degrades. This installs free/metric-compatible equivalents
#      and reports what actually resolves.
#
# Usage:
#   scripts/setup_env.sh                 # install everything, then verify
#   scripts/setup_env.sh --check         # verify only (no install)
#   scripts/setup_env.sh --with-mscorefonts   # also install real Arial/Georgia/... (EULA prompt on Debian)
#   scripts/setup_env.sh --warm-marker   # pre-download the marker PDF models
#   scripts/setup_env.sh -h
#
# Run it from inside the Python env you intend to use (conda activate poster / venv).
# ---------------------------------------------------------------------------
set -euo pipefail

MODE="install"
WITH_MSCOREFONTS=0
WARM_MARKER=0

while [ $# -gt 0 ]; do
  case "$1" in
    --check) MODE="check" ;;
    --with-mscorefonts) WITH_MSCOREFONTS=1 ;;
    --warm-marker) WARM_MARKER=1 ;;
    -h|--help) grep '^#' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
  shift
done

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

# ---- pretty logging ----
if [ -t 1 ]; then B=$'\033[1m'; G=$'\033[32m'; Y=$'\033[33m'; R=$'\033[31m'; N=$'\033[0m'; else B=; G=; Y=; R=; N=; fi
info(){ echo "${B}==>${N} $*"; }
ok(){   echo "  ${G}OK${N}   $*"; }
warn(){ echo "  ${Y}WARN${N} $*"; }
err(){  echo "  ${R}FAIL${N} $*"; }

OS="$(uname -s)"
PY="${PYTHON:-python3}"

# ---- OS / package-manager detection ----
PKG=""
if [ "$OS" = "Darwin" ]; then
  PKG="brew"
elif [ "$OS" = "Linux" ]; then
  command -v apt-get >/dev/null 2>&1 && PKG="apt"
fi

SUDO=""
if [ "$(id -u)" != "0" ] && command -v sudo >/dev/null 2>&1; then SUDO="sudo"; fi

# The font families the pipeline defaults + stylist allowed_fonts may request.
REQUESTED_FONTS=("Helvetica Neue" "Arial" "Georgia" "Times New Roman" "Verdana" "Calibri" "Garamond")

# =====================================================================
# INSTALL STEPS
# =====================================================================
install_system_deps(){
  info "System dependencies (LibreOffice required; poppler/tesseract optional)"
  case "$PKG" in
    brew)
      command -v soffice >/dev/null 2>&1 || brew install --cask libreoffice || warn "libreoffice cask install failed"
      brew list poppler   >/dev/null 2>&1 || brew install poppler   || true
      brew list tesseract >/dev/null 2>&1 || brew install tesseract || true
      ;;
    apt)
      $SUDO apt-get update -y
      $SUDO apt-get install -y libreoffice poppler-utils tesseract-ocr fontconfig || warn "apt system deps partial"
      ;;
    *) warn "unknown package manager; install LibreOffice manually (see README)";;
  esac
}

install_fonts(){
  info "Fonts (so LibreOffice renders the requested families, not substitutes)"
  case "$PKG" in
    brew)
      # macOS ships Helvetica Neue / Arial / Georgia / Times New Roman / Verdana.
      # Calibri & Garamond are usually missing -> install free equivalents.
      brew list --cask font-eb-garamond >/dev/null 2>&1 || brew install --cask font-eb-garamond 2>/dev/null || warn "font-eb-garamond not installed (needs 'brew tap homebrew/cask-fonts')"
      ok "macOS system fonts cover most families; EB Garamond added as Garamond stand-in"
      ;;
    apt)
      # Free + metric-compatible families:
      #  fonts-liberation / fonts-croscore  -> Arial(Arimo), Times(Tinos), Courier(Cousine)
      #  fonts-texgyre                      -> TeX Gyre Heros ~ Helvetica
      #  fonts-ebgaramond                   -> Garamond
      #  fonts-dejavu                       -> universal fallback
      $SUDO apt-get install -y \
        fonts-liberation fonts-liberation2 fonts-croscore fonts-texgyre \
        fonts-ebgaramond fonts-dejavu fonts-dejavu-extra || warn "some free font packages failed"
      if [ "$WITH_MSCOREFONTS" = "1" ]; then
        info "Installing real Microsoft fonts (Arial/Georgia/Verdana/Times) — accepts EULA"
        echo "ttf-mscorefonts-installer msttcorefonts/accepted-mscorefonts-eula select true" | $SUDO debconf-set-selections || true
        $SUDO apt-get install -y ttf-mscorefonts-installer || warn "mscorefonts install failed"
      else
        warn "Georgia/Verdana/Calibri not installed. Re-run with --with-mscorefonts for real Arial/Georgia/Verdana/Times,"
        warn "or narrow stylist.allowed_fonts in configs/poster_config.yaml to installed families."
      fi
      command -v fc-cache >/dev/null 2>&1 && $SUDO fc-cache -f >/dev/null 2>&1 || true
      warn "Helvetica Neue is proprietary (Apple); TeX Gyre Heros / Arimo will be used as a stand-in."
      ;;
    *) warn "install fonts manually; on Linux at least: fonts-liberation fonts-croscore";;
  esac
}

install_python_deps(){
  info "Python dependencies into current env ($($PY -c 'import sys;print(sys.prefix)'))"
  $PY -m pip install --upgrade pip setuptools wheel >/dev/null
  [ -f requirements.txt ] && $PY -m pip install -r requirements.txt
  $PY -m pip install -e .
  ok "pip install complete"
}

warm_marker(){
  [ "$WARM_MARKER" = "1" ] || return 0
  info "Pre-downloading marker PDF models (first-run download can be large)"
  $PY - <<'PY' || warn "marker warmup skipped/failed (models download on first real run)"
try:
    from marker.models import create_model_dict
    create_model_dict()
    print("  marker models ready")
except Exception as e:
    from marker.converters.pdf import PdfConverter  # noqa: F401  (triggers import-time fetch on some versions)
    print("  marker importable; models will fetch on first convert:", e)
PY
}

check_env_file(){
  info ".env / API key"
  if [ -f .env ]; then ok ".env present at repo root"; else
    warn "no .env — create one with OPENAI_API_KEY=... (default models are gpt-4.1 / OpenAI)"
    [ -f .env.example ] && warn "template: cp .env.example .env"
  fi
}

# =====================================================================
# VERIFY
# =====================================================================
verify(){
  info "Verifying"

  # LibreOffice
  if command -v soffice >/dev/null 2>&1 || command -v libreoffice >/dev/null 2>&1; then
    ok "LibreOffice found ($({ soffice --version 2>/dev/null || libreoffice --version 2>/dev/null; } | head -1))"
  else
    err "LibreOffice not found — PPTX->PNG render will fail"
  fi

  # Python deps
  $PY - <<'PY'
import importlib
req = ["yaml","dotenv","jinja2","openai","langgraph","langchain","PIL","pptx","fitz"]
opt = ["marker","tesserocr"]
miss=[]
for m in req:
    try: importlib.import_module(m); print(f"  OK   py:{m}")
    except Exception as e: miss.append(m); print(f"  FAIL py:{m} ({e.__class__.__name__})")
for m in opt:
    try: importlib.import_module(m); print(f"  OK   py:{m} (optional)")
    except Exception: print(f"  WARN py:{m} missing (optional)")
try:
    import eval_aware_poster_gen; print("  OK   package eval_aware_poster_gen importable")
except Exception as e:
    print(f"  FAIL package import: {e}")
if miss: print(f"  -> missing required: {', '.join(miss)}")
PY
  # (report-only; never abort the rest of verify)
  true

  # Fonts: (a) which requested families fontconfig actually has (render fidelity),
  #        (b) what get_font_file_path resolves (measurement).
  info "Font resolution"
  if [ "$OS" = "Darwin" ]; then
    # macOS ships Helvetica Neue/Arial/Georgia/Times New Roman/Verdana; fc-list is
    # unreliable here, so trust the path-based resolver below and just flag extras.
    ok "macOS: core families ship with the OS (Calibri/Garamond may need install)"
  elif command -v fc-list >/dev/null 2>&1; then
    FC_ALL="$(fc-list)"
    for f in "${REQUESTED_FONTS[@]}"; do
      if echo "$FC_ALL" | grep -iq "$f"; then ok "installed (fc): $f"; else warn "NOT installed (fc), will substitute: $f"; fi
    done
  else
    warn "fc-list not available; install fontconfig to audit render fonts"
  fi
  $PY - <<'PY'
try:
    from eval_aware_poster_gen.generation.core.layout.text_height_measurement import get_font_file_path
    for f in ["Helvetica Neue","Arial","Georgia","Times New Roman","Verdana","Calibri","Garamond"]:
        p = get_font_file_path(f)
        tag = "OK  " if p else "WARN"
        print(f"  {tag} measure-font {f!r} -> {p}")
    # smoke: measure a line so we know fit_text works end to end
    from eval_aware_poster_gen.generation.core.layout.text_height_measurement import measure_text_height
    h = measure_text_height("Deep encoders are brittle under shift.", width_inches=10, font_size=44)
    print(f"  OK   measure_text_height smoke -> optimal_height={h['optimal_height']:.2f} in")
except Exception as e:
    print(f"  WARN font/measure check skipped: {e}")
PY

  info "Tip: for deterministic cross-machine measurement, pin explicit files under"
  info "     typography.font_files in configs/poster_config.yaml (e.g. Helvetica Neue -> a .ttf path)."
}

# =====================================================================
# MAIN
# =====================================================================
info "EvalAwarePosterGen env setup  (repo: $REPO_ROOT, os: $OS, pkg: ${PKG:-none}, mode: $MODE)"
if [ "$MODE" = "install" ]; then
  install_system_deps
  install_fonts
  install_python_deps
  check_env_file
  warm_marker
fi
verify
info "Done."
