#!/usr/bin/env bash
# Set up or migrate a StepCOVNet workspace on native Linux/WSL2 ext4 for fast I/O.
set -euo pipefail

_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=scripts/wsl_common.sh
source "${_script_dir}/wsl_common.sh"

SRC_DIR="$REPO_ROOT"
DEST_DIR="${HOME}/StepCOVNet"
NO_ENV=0
REPOINT_ONLY=0
NO_FETCH=0

usage() {
  cat <<'EOF'
Usage: bash scripts/wsl_setup_ext4_workspace.sh [options]

Options:
  --src <dir>       Source StepCOVNet checkout (default: current repo root)
  --dest <dir>      Target ext4 workspace directory (default: ~/StepCOVNet)
  --repoint-only    Skip full wsl_ensure_env.sh if $STEPCOVNET_WSL_PYTHON exists;
                    only run editable pip install against <dest>
  --no-env          Skip Python venv/editable-install setup
  --no-fetch        Skip git fetch origin after cloning
  -h, --help        Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --src)
      SRC_DIR="$2"
      shift 2
      ;;
    --dest)
      DEST_DIR="$2"
      shift 2
      ;;
    --repoint-only)
      REPOINT_ONLY=1
      shift
      ;;
    --no-env)
      NO_ENV=1
      shift
      ;;
    --no-fetch)
      NO_FETCH=1
      shift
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

_resolve_abs() {
  local target="$1"
  if command -v realpath >/dev/null 2>&1; then
    realpath -m "$target"
  elif [[ -d "$target" ]]; then
    (cd "$target" && pwd -P)
  else
    local parent
    parent="$(dirname "$target")"
    mkdir -p "$parent"
    printf '%s/%s\n' "$(cd "$parent" && pwd -P)" "$(basename "$target")"
  fi
}

SRC_ABS="$(_resolve_abs "$SRC_DIR")"
DEST_ABS="$(_resolve_abs "$DEST_DIR")"

if [[ "$SRC_ABS" != "$DEST_ABS" ]]; then
  mkdir -p "$(dirname "$DEST_ABS")"
  if [[ ! -e "$DEST_ABS/.git" ]]; then
    ORIGIN_URL="$(git -C "$SRC_ABS" remote get-url origin 2>/dev/null || true)"
    CURRENT_BRANCH="$(git -C "$SRC_ABS" symbolic-ref --short HEAD 2>/dev/null || echo master)"
    git clone --no-hardlinks "$SRC_ABS" "$DEST_ABS"
    if [[ -n "$ORIGIN_URL" ]]; then
      git -C "$DEST_ABS" remote set-url origin "$ORIGIN_URL"
    fi
    if [[ "$NO_FETCH" -eq 0 && -n "$ORIGIN_URL" ]]; then
      git -C "$DEST_ABS" fetch origin
      if git -C "$DEST_ABS" show-ref --verify --quiet "refs/remotes/origin/${CURRENT_BRANCH}"; then
        git -C "$DEST_ABS" branch --set-upstream-to="origin/${CURRENT_BRANCH}" "$CURRENT_BRANCH"
      fi
    fi
  fi

  _asset_dirs=(
    data
    models
    models_wsl
    experiments
    output
    callbacks
    trained_models
    training_data
  )
  for d in "${_asset_dirs[@]}"; do
    if [[ ( -e "$SRC_ABS/$d" || -L "$SRC_ABS/$d" ) && ! -e "$DEST_ABS/$d" && ! -L "$DEST_ABS/$d" ]]; then
      ln -s "$SRC_ABS/$d" "$DEST_ABS/$d"
    fi
  done

  _exclude_file="$DEST_ABS/.git/info/exclude"
  mkdir -p "$(dirname "$_exclude_file")"
  touch "$_exclude_file"
  if ! grep -q "# BEGIN stepcovnet-ext4-symlinks" "$_exclude_file"; then
    cat >>"$_exclude_file" <<'EOF'

# BEGIN stepcovnet-ext4-symlinks
/data
/models
/models_wsl
/experiments
/output
/callbacks
/trained_models
/training_data
# END stepcovnet-ext4-symlinks
EOF
  fi
fi

git -C "$DEST_ABS" config core.hookspath scripts/git_hooks
if [[ "$SRC_ABS" != "$DEST_ABS" && -e "$SRC_ABS/.git" ]]; then
  git -C "$SRC_ABS" config core.hookspath scripts/git_hooks
  git -C "$DEST_ABS" config stepcovnet.mirrorRepo "$SRC_ABS"
  git -C "$SRC_ABS" config stepcovnet.mirrorRepo "$DEST_ABS"
fi

if [[ "$NO_ENV" -eq 0 ]]; then
  if [[ "$REPOINT_ONLY" -eq 1 && -x "$STEPCOVNET_WSL_PYTHON" ]]; then
    if ! "$STEPCOVNET_WSL_PYTHON" -m pip install --no-deps --no-build-isolation -e "$DEST_ABS" -q; then
      echo "[note] Existing WSL venv Python differs from pyproject requires-python; repointing editable install with --ignore-requires-python." >&2
      "$STEPCOVNET_WSL_PYTHON" -m pip install --no-deps --no-build-isolation --ignore-requires-python -e "$DEST_ABS" -q
    fi
  else
    REPO_ROOT="$DEST_ABS" bash "$DEST_ABS/scripts/wsl_ensure_env.sh"
  fi
fi

_fs_type="$(stat -f -c '%T' "$DEST_ABS" 2>/dev/null || echo unknown)"
_win_unc="\\\\wsl.localhost\\${WSL_DISTRO_NAME:-Ubuntu}${DEST_ABS//\//\\}"
echo "Workspace: $DEST_ABS (fs: $_fs_type)"
if [[ "$NO_ENV" -eq 0 && -x "$STEPCOVNET_WSL_PYTHON" ]]; then
  "$STEPCOVNET_WSL_PYTHON" -c "import stepcovnet; print('stepcovnet:', stepcovnet.__file__)"
fi
echo "Windows UNC: $_win_unc"
