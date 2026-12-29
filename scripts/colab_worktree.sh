#!/usr/bin/env bash
# Manage isolated git worktrees for parallel code-changing experiment chains.
#
# Usage:
#   bash scripts/colab_worktree.sh create <name> [base_ref]
#   bash scripts/colab_worktree.sh list
#   bash scripts/colab_worktree.sh remove <name> [--delete-branch]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
PARENT_DIR="$(cd "$REPO_ROOT/.." && pwd)"
REPO_NAME="$(basename "$REPO_ROOT")"
COLAB_STATE_DIR="${COLAB_STATE_DIR:-$HOME/.cache/stepcovnet/colab_sessions}"
COLAB_STATE_DIR_NORM="$COLAB_STATE_DIR"
case "$COLAB_STATE_DIR_NORM" in
  "~") COLAB_STATE_DIR_NORM="$HOME" ;;
  "~/"*) COLAB_STATE_DIR_NORM="$HOME/${COLAB_STATE_DIR_NORM#'~/'}" ;;
esac
while [[ "$COLAB_STATE_DIR_NORM" != "/" && "$COLAB_STATE_DIR_NORM" == */ ]]; do
  COLAB_STATE_DIR_NORM="${COLAB_STATE_DIR_NORM%/}"
done

find_colab() {
  if command -v colab >/dev/null 2>&1; then
    command -v colab
  elif [[ -x "$HOME/.local/bin/colab" ]]; then
    echo "$HOME/.local/bin/colab"
  else
    echo ""
  fi
}

usage() {
  cat <<'EOF'
Usage: bash scripts/colab_worktree.sh <command> [args]

Commands:
  create <name> [base_ref]
      Create an isolated worktree at ../<repo>-exp-<name> on branch exp/<name>
      (defaults to HEAD). Ensures colab_*.sh helpers are present even if not yet
      committed on base_ref.

  list
      Show active git worktrees and active Colab GPU sessions.

  remove <name> [--delete-branch]
      Stop any Colab session named exp-<name>, remove ../<repo>-exp-<name>,
      and optionally delete branch exp/<name>.

  sync-data [worktree_dir]
      Symlink every entry in <repo>/data/* into the target worktree (or all
      non-main git worktrees) when missing, without overwriting existing files.
EOF
}

cmd_sync_data() {
  local target="${1:-}"
  local -a worktrees=()
  if [[ -n "$target" ]]; then
    if [[ ! -d "$target" ]]; then
      echo "ERROR: worktree directory not found: $target" >&2
      exit 1
    fi
    worktrees+=("$target")
  else
    while IFS= read -r line; do
      if [[ "$line" == worktree\ * ]]; then
        local wt_path="${line#worktree }"
        if [[ "$wt_path" != "$REPO_ROOT" && -d "$wt_path" ]]; then
          worktrees+=("$wt_path")
        fi
      fi
    done < <(git -C "$REPO_ROOT" worktree list --porcelain)
  fi

  if [[ ! -d "$REPO_ROOT/data" ]]; then
    return 0
  fi

  local synced=0
  local wt
  for wt in "${worktrees[@]}"; do
    mkdir -p "$wt/data"
    local entry
    for entry in "$REPO_ROOT/data"/*; do
      [[ -e "$entry" || -L "$entry" ]] || continue
      local base
      base="$(basename "$entry")"
      if [[ ! -e "$wt/data/$base" && ! -L "$wt/data/$base" ]]; then
        ln -s "$entry" "$wt/data/$base"
        synced=$((synced + 1))
      fi
    done
  done
  echo "Synced ${synced} missing data symlink(s) across ${#worktrees[@]} worktree(s)."
}

cmd_create() {
  local name="${1:-}"
  local base_ref="${2:-HEAD}"
  if [[ -z "$name" ]]; then
    echo "ERROR: provide an experiment chain name (e.g. flux, loss, arch)." >&2
    exit 1
  fi
  if [[ ! "$name" =~ ^[a-zA-Z0-9._-]+$ ]]; then
    echo "ERROR: name must match ^[a-zA-Z0-9._-]+$ (got: $name)" >&2
    exit 1
  fi

  local wt_dir="${PARENT_DIR}/${REPO_NAME}-exp-${name}"
  local branch="exp/${name}"

  if [[ -e "$wt_dir" ]]; then
    echo "ERROR: path already exists: $wt_dir" >&2
    exit 1
  fi

  if git -C "$REPO_ROOT" show-ref --verify --quiet "refs/heads/${branch}"; then
    echo "Checking out existing branch '${branch}' into ${wt_dir} ..."
    git -C "$REPO_ROOT" worktree add "$wt_dir" "$branch"
  else
    echo "Creating branch '${branch}' from '${base_ref}' into ${wt_dir} ..."
    git -C "$REPO_ROOT" worktree add -b "$branch" "$wt_dir" "$base_ref"
  fi

  # Ensure Colab helpers exist in the new worktree even before they are committed to base_ref
  for helper in colab_sync.sh colab_run_remote.sh colab_worktree.sh; do
    if [[ ! -f "$wt_dir/scripts/$helper" && -f "$REPO_ROOT/scripts/$helper" ]]; then
      cp "$REPO_ROOT/scripts/$helper" "$wt_dir/scripts/$helper"
      chmod +x "$wt_dir/scripts/$helper"
    fi
  done

  cmd_sync_data "$wt_dir"

  local safe_id="${name//[^a-zA-Z0-9]/_}"
  cat <<EOF

Worktree ready:
  Path:         ${wt_dir}
  Branch:       ${branch}
  Colab flags:  --session exp-${name} --state-config ${COLAB_STATE_DIR_NORM}/exp-${name}.json --run-name exp_${safe_id}_v1

Tip: omit --state-config to use the persistent default (${COLAB_STATE_DIR_NORM}/exp-${name}.json); pass --keep on v1 and --reuse-session on v2+ to keep the 6 GiB dataset warm on that Colab GPU.
EOF
}

cmd_list() {
  echo "=== Git Worktrees ==="
  git -C "$REPO_ROOT" worktree list
  local colab_bin
  colab_bin="$(find_colab)"
  if [[ -n "$colab_bin" ]]; then
    echo ""
    echo "=== Active Colab Sessions ==="
    "$colab_bin" sessions || true
  fi
}

cmd_remove() {
  local name="${1:-}"
  shift || true
  if [[ -z "$name" ]]; then
    echo "ERROR: provide the experiment chain name to remove." >&2
    exit 1
  fi
  if [[ ! "$name" =~ ^[a-zA-Z0-9._-]+$ || "$name" == "." || "$name" == ".." ]]; then
    echo "ERROR: name must match ^[a-zA-Z0-9._-]+$ (got: $name)" >&2
    exit 1
  fi
  local delete_branch="0"
  for arg in "$@"; do
    if [[ "$arg" == "--delete-branch" ]]; then
      delete_branch="1"
    else
      echo "ERROR: unknown flag '$arg'" >&2
      exit 1
    fi
  done

  local wt_dir="${PARENT_DIR}/${REPO_NAME}-exp-${name}"
  local branch="exp/${name}"
  local safe_id="${name//[^a-zA-Z0-9]/_}"
  local state_cfg="${COLAB_STATE_DIR_NORM}/exp-${name}.json"
  local legacy_state_cfg="/tmp/colab_exp_${safe_id}.json"

  local colab_bin
  colab_bin="$(find_colab)"
  if [[ -n "$colab_bin" ]]; then
    local stopped_any="0"
    local cfg
    for cfg in "$state_cfg" "$legacy_state_cfg"; do
      if [[ -f "$cfg" ]]; then
        "$colab_bin" --config "$cfg" stop -s "exp-${name}" >/dev/null 2>&1 || true
        rm -f "$cfg"
        stopped_any="1"
      fi
    done
    if [[ "$stopped_any" == "0" ]]; then
      "$colab_bin" stop -s "exp-${name}" >/dev/null 2>&1 || true
    fi
  fi

  if [[ -d "$wt_dir" ]]; then
    git -C "$REPO_ROOT" worktree remove "$wt_dir"
    echo "Removed worktree: ${wt_dir}"
  else
    echo "Worktree directory not found (skipping): ${wt_dir}"
  fi

  if [[ "$delete_branch" == "1" ]]; then
    git -C "$REPO_ROOT" branch -D "$branch"
    echo "Deleted branch: ${branch}"
  fi
}

main() {
  local cmd="${1:-help}"
  shift || true
  case "$cmd" in
    create) cmd_create "$@" ;;
    list) cmd_list "$@" ;;
    remove) cmd_remove "$@" ;;
    sync-data) cmd_sync_data "$@" ;;
    help|-h|--help) usage ;;
    *)
      echo "Unknown command: $cmd" >&2
      usage
      exit 1
      ;;
  esac
}

main "$@"
