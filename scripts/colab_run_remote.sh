#!/usr/bin/env bash
# End-to-end automated Google Colab GPU/TPU runner using google-colab-cli + private Drive datasets.
#
# Usage:
#   bash scripts/colab_run_remote.sh \
#     --session exp1 \
#     [--gpu L4 | --tpu V5E1] \
#     --run-name my_exp \
#     --script scripts/train_itgpt_placement.py \
#     --config configs/stage1/itgpt_mert_placement_fraxtil_orig_cosine64_l2_6_10_16_ema.json \
#     --datasets literature_fraxtil_orig,literature_fraxtil_orig__mert_l2_6_10_16 \
#     [--extra-args "--epochs=2 --steps_per_epoch=10"] \
#     [--eval-cmd "python scripts/eval_itgpt_placement.py --config={CONFIG} --model_dir={RUN_DIR}"] \
#     [--archive-models best|all|none] \
#     [--sync-checkpoints-every N] [--resume-from-drive] \
#     [--provision-timeout SEC] [--decimate-ssl N] [--standard-mem] [--fallback-standard-mem] [--no-compile] [--live-tb] [--reuse-session] [--keep] [--idle-timeout MIN] [--download-all]
#
# Notes:
#   - Code (~1 MB) is uploaded directly from the local working tree via `colab upload` (zero GitHub).
#   - Datasets are streamed directly from private Google Drive inside Google's network using a
#     short-lived access token held only in memory during transfer (client_secret & refresh_token
#     NEVER leave this machine).
#   - Training runs detached inside the Colab VM and is polled with automatic WebSocket retries,
#     so transient network/WebSocket drops never abort training.
#   - During training, resume/best checkpoints + train.log sync periodically Colab -> Drive
#     (--sync-checkpoints-every N, default 1; 0 disables; COLAB_SYNC_CHECKPOINTS_INTERVAL_S=600)
#     and --resume-from-drive (or --resume in --extra-args) hydrates existing Drive checkpoints
#     before launch on a fresh VM.
#   - Best checkpoints + logs are archived automatically to MyDrive/StepCOVNet/runs/<run-name>/
#     before the VM stops (--archive-models=best by default; pull locally anytime with
#     `bash scripts/colab_sync.sh pull-runs <run-name>`).
#   - Lightweight logs/eval JSONs download locally to experiments/colab/<run-name>/ (gitignored).
#   - Unless --keep or --idle-timeout > 0 is passed, the remote Colab VM is stopped automatically when finished.

set -euo pipefail

main() {

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

find_bin() {
  local name="$1"
  if command -v "$name" >/dev/null 2>&1; then
    command -v "$name"
  elif [[ -x "$HOME/.local/bin/$name" ]]; then
    echo "$HOME/.local/bin/$name"
  else
    echo "ERROR: $name not found in PATH or ~/.local/bin/$name" >&2
    exit 1
  fi
}

REMOTE="${COLAB_RCLONE_REMOTE:-gdrive}"
DRIVE_ROOT="${COLAB_DRIVE_ROOT:-StepCOVNet}"
LOCAL_RUNS_DIR="${COLAB_LOCAL_RUNS_DIR:-$REPO_ROOT/experiments/colab}"
SCRIPT_START_TS="$(date +%s)"

SESSION=""
GPU="L4"
TPU=""
RUN_NAME=""
TRAIN_SCRIPT="scripts/train_itgpt_placement.py"
CONFIG_PATH=""
DATASETS=""
EXTRA_ARGS=""
EVAL_CMD=""
REUSE_SESSION="0"
ALLOW_NO_DATASETS="0"
KEEP_SESSION="0"
IDLE_TIMEOUT_MIN="${COLAB_IDLE_TIMEOUT_MIN:-0}"
DOWNLOAD_ALL="0"
ARCHIVE_MODELS="best"
SYNC_CHECKPOINTS_EVERY="${COLAB_SYNC_CHECKPOINTS_EVERY:-1}"
SYNC_CHECKPOINTS_INTERVAL_S="${COLAB_SYNC_CHECKPOINTS_INTERVAL_S:-600}"
RESUME_FROM_DRIVE="${COLAB_RESUME_FROM_DRIVE:-0}"
HIGH_MEM="${COLAB_HIGH_MEM:-1}"
HIGH_MEM_EXPLICIT="0"
FALLBACK_STANDARD_MEM="${COLAB_FALLBACK_STANDARD_MEM:-0}"
LIVE_TB="${COLAB_LIVE_TB:-0}"
NO_COMPILE="${COLAB_NO_COMPILE:-0}"
COLAB_STATE_DIR="${COLAB_STATE_DIR:-$HOME/.cache/stepcovnet/colab_sessions}"
COLAB_STATE_CONFIG=""
COLAB_STATE_CONFIG_EXPLICIT="0"
POLL_INTERVAL="20"
ATTACH_ONLY="0"
MAX_POLL_SECONDS="0"
PROVISION_TIMEOUT="${COLAB_PROVISION_TIMEOUT:-240}"
DECIMATE_SSL="${COLAB_DECIMATE_SSL:-1}"
COLAB_LOG_FILE="${COLAB_LOG_FILE:-$HOME/.config/colab-cli/colab.log}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --session|-s) SESSION="$2"; shift 2 ;;
    --gpu) GPU="$2"; TPU=""; shift 2 ;;
    --tpu) TPU="$2"; shift 2 ;;
    --high-mem) HIGH_MEM="1"; HIGH_MEM_EXPLICIT="1"; shift ;;
    --standard-mem) HIGH_MEM="0"; shift ;;
    --fallback-standard-mem) FALLBACK_STANDARD_MEM="1"; shift ;;
    --no-compile) NO_COMPILE="1"; shift ;;
    --live-tb) LIVE_TB="1"; shift ;;
    --run-name) RUN_NAME="$2"; shift 2 ;;
    --script) TRAIN_SCRIPT="$2"; shift 2 ;;
    --config) CONFIG_PATH="$2"; shift 2 ;;
    --datasets) DATASETS="$2"; shift 2 ;;
    --extra-args) EXTRA_ARGS="$2"; shift 2 ;;
    --eval-cmd) EVAL_CMD="$2"; shift 2 ;;
    --archive-models) ARCHIVE_MODELS="$2"; shift 2 ;;
    --sync-checkpoints-every) SYNC_CHECKPOINTS_EVERY="$2"; shift 2 ;;
    --resume-from-drive) RESUME_FROM_DRIVE="1"; shift ;;
    --provision-timeout) PROVISION_TIMEOUT="$2"; shift 2 ;;
    --decimate-ssl) DECIMATE_SSL="$2"; shift 2 ;;
    --reuse-session) REUSE_SESSION="1"; shift ;;
    --allow-no-datasets) ALLOW_NO_DATASETS="1"; shift ;;
    --allow-config-drift) ALLOW_CONFIG_DRIFT="$2"; shift 2 ;;
    --keep) KEEP_SESSION="1"; shift ;;
    --idle-timeout) IDLE_TIMEOUT_MIN="$2"; shift 2 ;;
    --download-all) DOWNLOAD_ALL="1"; shift ;;
    --state-config) COLAB_STATE_CONFIG="$2"; COLAB_STATE_CONFIG_EXPLICIT="1"; shift 2 ;;
    --poll-interval) POLL_INTERVAL="$2"; shift 2 ;;
    --attach) ATTACH_ONLY="1"; shift ;;
    --max-poll-seconds) MAX_POLL_SECONDS="$2"; shift 2 ;;
    -h|--help)
      sed -n '2,33p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown flag: $1" >&2
      exit 1
      ;;
  esac
done

# A100 standard-mem already has ample host RAM; never auto-request --high-mem on A100.
if [[ -z "$TPU" && "${GPU^^}" == "A100" && "$HIGH_MEM_EXPLICIT" == "0" ]]; then
  HIGH_MEM="0"
fi
if [[ -n "$TPU" && "${TPU^^}" != "V5E1" ]]; then
  echo "ERROR: Unsupported TPU tier '${TPU}'. Policy allows '--tpu V5E1' only (V6E1 is disabled)." >&2
  exit 2
fi

if ! [[ "$IDLE_TIMEOUT_MIN" =~ ^[0-9]+$ ]]; then
  echo "ERROR: --idle-timeout must be a non-negative integer in minutes (got: $IDLE_TIMEOUT_MIN)" >&2
  exit 1
fi
if ! [[ "$SYNC_CHECKPOINTS_EVERY" =~ ^[0-9]+$ ]]; then
  echo "ERROR: --sync-checkpoints-every must be a non-negative integer (got: $SYNC_CHECKPOINTS_EVERY)" >&2
  exit 1
fi
SYNC_CHECKPOINTS_EVERY="$(( 10#$SYNC_CHECKPOINTS_EVERY ))"
if ! [[ "$SYNC_CHECKPOINTS_INTERVAL_S" =~ ^[0-9]+$ ]]; then
  echo "ERROR: COLAB_SYNC_CHECKPOINTS_INTERVAL_S must be a non-negative integer in seconds (got: $SYNC_CHECKPOINTS_INTERVAL_S)" >&2
  exit 1
fi
SYNC_CHECKPOINTS_INTERVAL_S="$(( 10#$SYNC_CHECKPOINTS_INTERVAL_S ))"
if [[ ! "$DECIMATE_SSL" =~ ^[1-9][0-9]*$ ]]; then
  echo "ERROR: --decimate-ssl / COLAB_DECIMATE_SSL must be a positive integer (got '$DECIMATE_SSL')." >&2
  exit 2
fi
if (( IDLE_TIMEOUT_MIN > 0 )); then
  KEEP_SESSION="1"
fi

if [[ -z "$SESSION" || -z "$RUN_NAME" ]]; then
  echo "ERROR: --session and --run-name are required." >&2
  exit 1
fi
if [[ "$ATTACH_ONLY" == "0" && -z "$CONFIG_PATH" ]]; then
  echo "ERROR: --config is required unless --attach is passed." >&2
  exit 1
fi

case "$ARCHIVE_MODELS" in
  best|all|none) ;;
  *)
    echo "ERROR: --archive-models must be one of: best, all, none (got: $ARCHIVE_MODELS)" >&2
    exit 1
    ;;
esac

if [[ "$ATTACH_ONLY" == "0" && ! -f "$REPO_ROOT/$CONFIG_PATH" ]]; then
  echo "ERROR: config not found: $REPO_ROOT/$CONFIG_PATH" >&2
  exit 1
fi

# 0-CU local sidecar preflight BEFORE trap/LSJSON/reaper so exit 2 never stops a live session.
if [[ "$ATTACH_ONLY" == "0" && "$ALLOW_NO_DATASETS" == "0" && "$REUSE_SESSION" == "0" && -n "$DATASETS" ]]; then
  python3 - "$REPO_ROOT/$CONFIG_PATH" "$DATASETS" <<'PYEOF'
import json, os, sys
try:
    cfg = json.load(open(sys.argv[1], encoding="utf-8"))
except Exception:
    sys.exit(0)
wanted = [x.strip() for x in sys.argv[2].split(",") if x.strip()]
if not wanted or any("selection_aux_cache" in name for name in wanted):
    sys.exit(0)
if not all("__" in name for name in wanted):
    sys.exit(0)
def has_flag(obj, key):
    if isinstance(obj, dict):
        return bool(obj.get(key)) or any(has_flag(v, key) for v in obj.values())
    if isinstance(obj, list):
        return any(has_flag(v, key) for v in obj)
    return False
for flag, suffix, env_opt in (
    ("use_drum_local_sim_input", "__stems48_44k", "STEPCOVNET_ALLOW_MISSING_DRUM_STEMS"),
    ("use_chroma_contour_sim_input", "__chroma", "STEPCOVNET_ALLOW_MISSING_CHROMA"),
):
    if has_flag(cfg, flag) and os.environ.get(env_opt, "").strip() != "1":
        if not any(name.endswith(suffix) for name in wanted):
            print(
                f"ERROR: '{sys.argv[1]}' sets {flag}=true, but --datasets is missing "
                f"'*{suffix}' archive(s) (got: {wanted}). Pass '*{suffix}' archives or "
                f"set {env_opt}=1 only to explicitly override.",
                file=sys.stderr,
            )
            raise SystemExit(2)
PYEOF
fi

if [[ "$DECIMATE_SSL" -gt 1 && "$ATTACH_ONLY" == "0" ]]; then
  dec_script_base="$(basename "$TRAIN_SCRIPT")"
  if [[ "$dec_script_base" != "train_itgpt_placement.py" && "$dec_script_base" != "eval_itgpt_placement.py" ]]; then
    echo "ERROR: --decimate-ssl > 1 is only supported for Stage-1 placement scripts (got '$TRAIN_SCRIPT')." >&2
    exit 2
  fi
  if [[ -n "$EVAL_CMD" && "$EVAL_CMD" != *eval_itgpt_placement.py* ]]; then
    echo "ERROR: --decimate-ssl > 1 only supports Stage-1 eval_itgpt_placement.py in --eval-cmd (got '$EVAL_CMD')." >&2
    exit 2
  fi
  datasets_lower="$(printf '%s' "$DATASETS" | tr '[:upper:]' '[:lower:]')"
  if [[ ",${datasets_lower}," == *__mert* ]]; then
    echo "ERROR: --decimate-ssl > 1 cannot be combined with non-decimated __mert archives (mixed-rate Tri-SSL corruption)." >&2
    exit 2
  fi
  if [[ -n "$DATASETS" ]]; then
    IFS=',' read -r -a _dec_ds_arr <<< "$DATASETS"
    for _dec_ds in "${_dec_ds_arr[@]}"; do
      _dec_ds="${_dec_ds#"${_dec_ds%%[![:space:]]*}"}"
      _dec_ds="${_dec_ds%"${_dec_ds##*[![:space:]]}"}"
      [[ -z "$_dec_ds" ]] && continue
      _dec_ds_l="$(printf '%s' "$_dec_ds" | tr '[:upper:]' '[:lower:]')"
      if [[ "$_dec_ds_l" != *__* ]]; then
        echo "ERROR: --decimate-ssl > 1 requires split '<root>__<feature>' archives (monolithic '$_dec_ds' may contain undecimated SSL files)." >&2
        exit 2
      fi
      if [[ ( "$_dec_ds_l" == *__muq* && "$_dec_ds" != *__muq ) || ( "$_dec_ds_l" == *__omar_rq* && "$_dec_ds" != *__omar_rq ) ]]; then
        echo "ERROR: --decimate-ssl > 1 only decimates canonical '*__muq' and '*__omar_rq' archives (got '$_dec_ds')." >&2
        exit 2
      fi
    done
  fi
  if [[ -z "$CONFIG_PATH" || ! -f "$REPO_ROOT/$CONFIG_PATH" ]]; then
    echo "ERROR: --decimate-ssl > 1 requires an existing repo-relative --config file (got '$CONFIG_PATH')." >&2
    exit 2
  fi
  python3 - "$REPO_ROOT/$CONFIG_PATH" <<'PYEOF' || exit 2
import json, sys

ALLOWED = {".omar_rq.npy", ".muq.npy"}
try:
    cfg = json.loads(open(sys.argv[1], encoding="utf-8").read())
except Exception as exc:
    print(f"ERROR: --decimate-ssl > 1 failed to parse config '{sys.argv[1]}': {exc}", file=sys.stderr)
    raise SystemExit(2) from exc
if not isinstance(cfg, dict) or not isinstance(cfg.get("dataset"), dict):
    print(f"ERROR: --decimate-ssl > 1 requires a dict 'dataset' section in '{sys.argv[1]}'.", file=sys.stderr)
    raise SystemExit(2)
ds = cfg["dataset"]
prim = str(ds.get("mert_cache_suffix") or "").strip().lower()
if not prim:
    print(
        f"ERROR: --decimate-ssl > 1 requires explicit dataset.mert_cache_suffix in {sorted(ALLOWED)} "
        f"(omitted defaults to .mert.npy in '{sys.argv[1]}').",
        file=sys.stderr,
    )
    raise SystemExit(2)
for key in ("mert_cache_suffix", "secondary_mert_cache_suffix", "tertiary_mert_cache_suffix"):
    raw = ds.get(key)
    val = str(raw).strip().lower() if raw is not None else ""
    if not val:
        continue
    if "mert" in val:
        print(
            f"ERROR: --decimate-ssl > 1 cannot be used with configs referencing .mert* caches "
            f"({key}={val!r} in '{sys.argv[1]}').",
            file=sys.stderr,
        )
        raise SystemExit(2)
    if val not in ALLOWED:
        print(
            f"ERROR: --decimate-ssl > 1 only supports {sorted(ALLOWED)} SSL suffixes "
            f"(got {key}={val!r} in '{sys.argv[1]}').",
            file=sys.stderr,
        )
        raise SystemExit(2)
PYEOF
fi

if [[ "$ATTACH_ONLY" == "0" && -z "$TPU" && "$NO_COMPILE" == "0" ]]; then
  train_script_base="$(basename "$TRAIN_SCRIPT")"
  if [[ "$train_script_base" == "train_itgpt_placement.py" || "$train_script_base" == "train_selection.py" || "$train_script_base" == "train_kind_planner.py" ]]; then
    if [[ ! " $EXTRA_ARGS " =~ [[:space:]]--compile([[:space:]]|$) ]]; then
      EXTRA_ARGS="${EXTRA_ARGS:+${EXTRA_ARGS} }--compile"
      echo "[colab-remote] Auto-enabling --compile on Colab GPU (pass --no-compile to opt out)."
    fi
  fi
fi

if [[ -z "${DISPLAY:-}" && -z "${DBUS_SESSION_BUS_ADDRESS:-}" ]]; then
  export PYTHON_KEYRING_BACKEND="${PYTHON_KEYRING_BACKEND:-keyrings.alt.file.PlaintextKeyring}"
fi

COLAB="$(find_bin colab)"
RCLONE="$(find_bin rclone)"

resolve_default_state_config() {
  local sess="$1"
  local dir="$2"
  local dir_norm="$dir"
  case "$dir_norm" in
    "~") dir_norm="$HOME" ;;
    "~/"*) dir_norm="$HOME/${dir_norm#'~/'}" ;;
  esac
  while [[ "$dir_norm" != "/" && "$dir_norm" == */ ]]; do
    dir_norm="${dir_norm%/}"
  done
  local stem
  if [[ "$sess" =~ ^[A-Za-z0-9_-][A-Za-z0-9._-]*$ ]]; then
    stem="$sess"
  else
    local slug hash
    slug="$(printf '%s' "$sess" | tr -c 'A-Za-z0-9._-' '_')"
    while [[ "$slug" == .* || "$slug" == _* ]]; do
      slug="${slug#.}"
      slug="${slug#_}"
    done
    while [[ "$slug" == *_ ]]; do
      slug="${slug%_}"
    done
    if [[ -z "$slug" ]]; then
      slug="session"
    fi
    hash="$(printf '%s' "$sess" | cksum | awk '{print $1}')"
    stem="${slug}_${hash}"
  fi
  printf '%s/%s.json' "$dir_norm" "$stem"
}

COLAB_STATE_DIR_NORM="$COLAB_STATE_DIR"
case "$COLAB_STATE_DIR_NORM" in
  "~") COLAB_STATE_DIR_NORM="$HOME" ;;
  "~/"*) COLAB_STATE_DIR_NORM="$HOME/${COLAB_STATE_DIR_NORM#'~/'}" ;;
esac
while [[ "$COLAB_STATE_DIR_NORM" != "/" && "$COLAB_STATE_DIR_NORM" == */ ]]; do
  COLAB_STATE_DIR_NORM="${COLAB_STATE_DIR_NORM%/}"
done
if [[ "$COLAB_STATE_CONFIG_EXPLICIT" == "1" && -z "$COLAB_STATE_CONFIG" ]]; then
  COLAB_STATE_CONFIG_EXPLICIT="0"
fi
if [[ "$COLAB_STATE_CONFIG_EXPLICIT" == "0" ]]; then
  mkdir -p "$COLAB_STATE_DIR_NORM"
  COLAB_STATE_CONFIG="$(resolve_default_state_config "$SESSION" "$COLAB_STATE_DIR_NORM")"
  echo "[colab-remote] Using persistent session state config: ${COLAB_STATE_CONFIG}"
elif [[ "$(dirname -- "$COLAB_STATE_CONFIG")" == "$COLAB_STATE_DIR_NORM" ]]; then
  mkdir -p "$COLAB_STATE_DIR_NORM"
fi

COLAB_GLOBAL=(--auth "${COLAB_AUTH:-oauth2}" --config "$COLAB_STATE_CONFIG")

SESSION_SLUG="$(printf '%s' "$SESSION" | tr -c 'A-Za-z0-9_-' '_')"
STATE_HASH="$(printf '%s|%s' "${COLAB_STATE_CONFIG:-default}" "$SESSION" | cksum | awk '{print $1}')"
REAPER_KEY="${SESSION_SLUG}_${STATE_HASH}"
if [[ "$COLAB_STATE_CONFIG_EXPLICIT" == "1" ]]; then
  REAPER_DIR="$(dirname -- "$COLAB_STATE_CONFIG")/reapers"
else
  REAPER_DIR="${COLAB_STATE_DIR_NORM}/reapers"
fi
REAPER_PID_FILE="${REAPER_DIR}/colab_idle_reaper_${REAPER_KEY}.pid"
REAPER_TOKEN_FILE="${REAPER_DIR}/colab_idle_reaper_${REAPER_KEY}.token"
REAPER_LOG_FILE="${REAPER_DIR}/colab_idle_reaper_${REAPER_KEY}.log"

cancel_idle_reaper() {
  rm -f "$REAPER_TOKEN_FILE"
  if [[ -f "$REAPER_PID_FILE" ]]; then
    local old_pid
    old_pid="$(cat "$REAPER_PID_FILE" 2>/dev/null || true)"
    if [[ "$old_pid" =~ ^[0-9]+$ ]]; then
      kill "$old_pid" >/dev/null 2>&1 || true
    fi
    rm -f "$REAPER_PID_FILE"
  fi
}

cancel_idle_reaper

# Retry wrapper around `colab exec` with hard timeout + fail-fast on dead WebSocket.
# colab-cli leaves a non-daemon WebSocket thread alive after printing
# "RuntimeError: Connection was lost.", which otherwise hangs until hard_timeout.
colab_exec_retry() {
  local max_attempts="$1"
  local hard_timeout="$2"
  shift 2
  local attempt=1
  while true; do
    local rc=0
    local suppress_err="0"
    if [[ "$attempt" -lt "$max_attempts" ]]; then
      suppress_err="1"
    fi
    python3 - "$hard_timeout" "$suppress_err" "$COLAB" "${COLAB_GLOBAL[@]}" exec -s "$SESSION" "$@" <<'PYEOF' || rc=$?
import os, select, subprocess, sys, time

hard_timeout = float(sys.argv[1])
suppress_transient = sys.argv[2] == "1"
cmd = sys.argv[3:]
proc = subprocess.Popen(
    cmd,
    stdout=subprocess.PIPE,
    stderr=subprocess.PIPE,
    bufsize=0,
)
assert proc.stdout is not None and proc.stderr is not None
out_fd = proc.stdout.fileno()
err_fd = proc.stderr.fileno()
open_fds = {out_fd, err_fd}
deadline = time.monotonic() + hard_timeout
out_tail = b""
out_tb_buf: list[bytes] = []
in_rich_tb = False
err_chunks: list[bytes] = []
lost = False
while open_fds:
    left = deadline - time.monotonic()
    if left <= 0:
        proc.kill()
        proc.wait()
        if out_tb_buf:
            sys.stdout.buffer.write(b"".join(out_tb_buf))
            sys.stdout.buffer.flush()
        if err_chunks:
            sys.stderr.buffer.write(b"".join(err_chunks))
            sys.stderr.buffer.flush()
        sys.exit(124)
    r, _, _ = select.select(list(open_fds), [], [], min(left, 1.0))
    if not r:
        if proc.poll() is not None:
            break
        continue
    for fd in r:
        chunk = os.read(fd, 4096)
        if not chunk:
            open_fds.discard(fd)
            continue
        if fd == out_fd:
            out_tail = (out_tail + chunk)[-4096:]
            if b"Connection was lost." in out_tail:
                lost = True
            if suppress_transient and (
                in_rich_tb
                or b"Traceback (most recent call last)" in chunk
                or b"\xe2\x95\xad\xe2\x94\x80" in chunk
            ):
                in_rich_tb = True
                out_tb_buf.append(chunk)
            else:
                sys.stdout.buffer.write(chunk)
                sys.stdout.buffer.flush()
        else:
            err_chunks.append(chunk)
            if b"Connection was lost." in b"".join(err_chunks)[-4096:]:
                lost = True
    if lost:
        proc.kill()
        proc.wait()
        if not suppress_transient:
            if out_tb_buf:
                sys.stdout.buffer.write(b"".join(out_tb_buf))
                sys.stdout.buffer.flush()
            if err_chunks:
                sys.stderr.buffer.write(b"".join(err_chunks))
                sys.stderr.buffer.flush()
        sys.exit(125)
rc = proc.wait()
if out_tb_buf and not (lost and suppress_transient):
    sys.stdout.buffer.write(b"".join(out_tb_buf))
    sys.stdout.buffer.flush()
if err_chunks and not (lost and suppress_transient):
    sys.stderr.buffer.write(b"".join(err_chunks))
    sys.stderr.buffer.flush()
sys.exit(125 if lost else rc)
PYEOF
    if [[ "$rc" -eq 0 ]]; then
      return 0
    fi
    if [[ "$rc" -eq 2 ]]; then
      echo "[colab-remote] ERROR: non-retryable preflight failure (rc=2)." >&2
      return 2
    fi
    if [[ "$rc" -eq 41 || "$rc" -eq 42 ]]; then
      return "$rc"
    fi
    if [[ "$attempt" -ge "$max_attempts" ]]; then
      echo "[colab-remote] ERROR: colab exec failed after ${max_attempts} attempts (rc=${rc})." >&2
      return "$rc"
    fi
    local retry_sleep="${COLAB_RETRY_SLEEP_SEC:-5}"
    if [[ "$rc" -eq 125 ]]; then
      echo "[colab-remote] WebSocket disconnected (attempt ${attempt}/${max_attempts}); reconnecting in ${retry_sleep}s..."
    else
      echo "[colab-remote] Transient colab exec error (rc=${rc}); retrying (${attempt}/${max_attempts}) in ${retry_sleep}s..."
    fi
    sleep "$retry_sleep"
    attempt=$((attempt + 1))
  done
}

TMPD="$(mktemp -d)"
STOPPED="0"
REMOTE_RUNNING="0"
ARCHIVE_DONE="0"
TRAIN_RC=""
LOG_OFFSET="0"
OFFSET_FILE=""
cleanup() {
  rm -rf "$TMPD"
  if [[ "$TRAIN_RC" == "0" && "$ARCHIVE_MODELS" != "none" && "$ARCHIVE_DONE" == "0" ]]; then
    echo "[colab-remote] WARNING: Preserving session '$SESSION' because post-training archiving did not complete; recover /content/runs/${RUN_NAME} before stopping." >&2
    return 0
  fi
  if [[ "$KEEP_SESSION" == "0" && "$STOPPED" == "0" ]]; then
    cancel_idle_reaper
    echo "[colab-remote] Stopping session '$SESSION'..."
    timeout 30 "$COLAB" "${COLAB_GLOBAL[@]}" stop -s "$SESSION" >/dev/null 2>&1 || true
    STOPPED="1"
  fi
}
on_signal() {
  if [[ "$REMOTE_RUNNING" == "1" ]]; then
    if [[ -n "$OFFSET_FILE" ]]; then
      mkdir -p "$(dirname "$OFFSET_FILE")" 2>/dev/null || true
      echo "$LOG_OFFSET" > "$OFFSET_FILE" 2>/dev/null || true
    fi
    STOPPED="1"
    if [[ -n "$COLAB_STATE_CONFIG" ]]; then
      local escaped_cfg
      escaped_cfg="$(printf '%q' "$COLAB_STATE_CONFIG")"
      echo "[colab-remote] Detached on signal; remote training continues on '${SESSION}'. Re-attach with --attach --state-config ${escaped_cfg}." >&2
    else
      echo "[colab-remote] Detached on signal; remote training continues on '${SESSION}'. Re-attach with --attach." >&2
    fi
    exit 143
  fi
  exit 143
}
trap cleanup EXIT
trap on_signal TERM INT

# Shared OAuth access token reader (used by dataset streaming, resume hydration, and Drive sync).
read_rclone_access_token() {
  local min_ttl_sec="${1:-${COLAB_MIN_TOKEN_TTL_SEC:-1800}}"
  local force_refresh="${2:-0}"
  python3 - "$REMOTE" "$RCLONE" "$TMPD" "$min_ttl_sec" "$force_refresh" <<'PYEOF'
import configparser, datetime, json, os, pathlib, re, subprocess, sys
remote, rclone_bin, tmpd, min_ttl_sec, force_refresh = (
    sys.argv[1],
    sys.argv[2],
    sys.argv[3],
    int(sys.argv[4]),
    sys.argv[5] == "1",
)
conf = pathlib.Path.home() / ".config" / "rclone" / "rclone.conf"
c = configparser.ConfigParser()
c.read(conf)
tok = json.loads(c[remote]["token"])
access_token = str(tok.get("access_token", ""))
expiry_raw = str(tok.get("expiry", "")).strip()
needs_refresh = force_refresh
if not needs_refresh and expiry_raw:
    try:
        # Go's RFC3339Nano emits 7-9 fractional digits (e.g. .14685147-06:00),
        # which raises ValueError in Python's datetime.fromisoformat.
        norm_exp = re.sub(r"(\.\d{6})\d+", r"\1", expiry_raw.replace("Z", "+00:00"))
        exp_dt = datetime.datetime.fromisoformat(norm_exp)
        if exp_dt.tzinfo is None:
            exp_dt = exp_dt.replace(tzinfo=datetime.timezone.utc)
        remaining = (exp_dt - datetime.datetime.now(datetime.timezone.utc)).total_seconds()
        if remaining < min_ttl_sec:
            needs_refresh = True
    except ValueError:
        needs_refresh = True
if needs_refresh:
    tmp_conf = pathlib.Path(tmpd) / "rclone_refresh.conf"
    tok_expired = dict(tok)
    tok_expired["expiry"] = "2000-01-01T00:00:00Z"
    c[remote]["token"] = json.dumps(tok_expired)
    with tmp_conf.open("w", encoding="utf-8") as handle:
        c.write(handle)
    os.chmod(tmp_conf, 0o600)
    try:
        res = subprocess.run(
            [rclone_bin, "--config", str(tmp_conf), "lsd", f"{remote}:"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=30,
            check=False,
        )
        if res.returncode == 0:
            c2 = configparser.ConfigParser()
            c2.read(tmp_conf)
            refreshed = str(json.loads(c2[remote]["token"]).get("access_token", ""))
            if refreshed:
                access_token = refreshed
    except (OSError, subprocess.TimeoutExpired):
        pass
print(access_token, end="")
PYEOF
}

if [[ "$ATTACH_ONLY" == "0" ]]; then
if [[ -n "$CONFIG_PATH" && -f "$REPO_ROOT/$CONFIG_PATH" && -f "$REPO_ROOT/scripts/audit_config_vs_champion.py" ]]; then
  _audit_args=("$REPO_ROOT/scripts/audit_config_vs_champion.py" "$REPO_ROOT/$CONFIG_PATH")
  if [[ -n "${ALLOW_CONFIG_DRIFT:-}" ]]; then
    _audit_args+=(--allow-config-drift "$ALLOW_CONFIG_DRIFT")
  fi
  python3 "${_audit_args[@]}"
fi
# Prefetch Drive archive metadata + refresh OAuth token concurrently with VM provisioning & code upload.
LSJSON_PID=""
LSJSON_OUT="$TMPD/rclone_lsjson.json"
LSJSON_ERR="$TMPD/rclone_lsjson.err"
if [[ -n "$DATASETS" ]]; then
  (
    timeout 30 "$RCLONE" lsjson "${REMOTE}:${DRIVE_ROOT}/data_archives" >"$LSJSON_OUT" 2>"$LSJSON_ERR"
  ) &
  LSJSON_PID=$!
fi

# 1. Provision (or auto-reuse) Colab GPU session
SESSION_REUSED="$REUSE_SESSION"
if [[ "$REUSE_SESSION" == "1" ]]; then
  echo "[colab-remote] Reusing existing session '$SESSION'..."
else
  STATUS_OUT="$(timeout 30 "$COLAB" "${COLAB_GLOBAL[@]}" status -s "$SESSION" 2>&1 || true)"
  if [[ -n "$STATUS_OUT" && "$STATUS_OUT" != *"not found"* && "$STATUS_OUT" != *"No active sessions"* && "$STATUS_OUT" == *"$SESSION"* ]]; then
    echo "[colab-remote] Found active session '$SESSION'; auto-reusing it (will still stop on exit unless --keep is passed)..."
    SESSION_REUSED="1"
  else
    if [[ "$ATTACH_ONLY" == "0" && "$ALLOW_NO_DATASETS" == "0" && -z "$DATASETS" ]]; then
      missing_data_hint="$(python3 - "$REPO_ROOT/$CONFIG_PATH" <<'PYEOF'
import json, sys
try:
    cfg = json.load(open(sys.argv[1], encoding="utf-8"))
except Exception:
    sys.exit(0)
refs = []
def walk(obj):
    if isinstance(obj, dict):
        for v in obj.values():
            walk(v)
    elif isinstance(obj, list):
        for v in obj:
            walk(v)
    elif isinstance(obj, str) and (obj.startswith("data/") or "/data/" in obj):
        refs.append(obj)
walk(cfg)
if refs:
    print(", ".join(dict.fromkeys(refs[:4])))
PYEOF
      )"
      if [[ -n "$missing_data_hint" ]]; then
        echo "ERROR: --datasets is required on a fresh Colab session because '$CONFIG_PATH' references local data paths (${missing_data_hint}). Pass --datasets <archive1,archive2,...>, --reuse-session, or --allow-no-datasets." >&2
        exit 2
      fi
    fi
    local prov_out="$TMPD/provision_stdout.log"
    local prov_err="$TMPD/provision_stderr.log"
    local log_start_line=0
    local prov_rc=0
    local target_label="GPU=$GPU"
    if [[ -n "$TPU" ]]; then
      target_label="TPU=$TPU"
    fi

    run_provision_attempt() {
      local use_high_mem="$1"
      local -a new_args=(new -s "$SESSION")
      if [[ -n "$TPU" ]]; then
        new_args+=(--tpu "$TPU")
        echo "[colab-remote] Provisioning session '$SESSION' (TPU=$TPU)..."
      else
        new_args+=(--gpu "$GPU")
        local mem_label="standard-mem"
        if [[ "$use_high_mem" == "1" ]]; then
          new_args+=(--high-mem)
          mem_label="high-mem"
        fi
        echo "[colab-remote] Provisioning session '$SESSION' (GPU=$GPU, mem=${mem_label})..."
      fi
      log_start_line=0
      if [[ -f "$COLAB_LOG_FILE" ]]; then
        log_start_line="$(wc -l < "$COLAB_LOG_FILE" 2>/dev/null || echo 0)"
      fi
      : > "$prov_out"
      : > "$prov_err"
      prov_rc=0
      timeout "$PROVISION_TIMEOUT" "$COLAB" "${COLAB_GLOBAL[@]}" "${new_args[@]}" >"$prov_out" 2>"$prov_err" || prov_rc=$?
      cat "$prov_out"
      cat "$prov_err" >&2
    }

    run_provision_attempt "$HIGH_MEM"
    if [[ -z "$TPU" && "$prov_rc" -ne 0 && "$HIGH_MEM" == "1" && "$FALLBACK_STANDARD_MEM" == "1" ]]; then
      local has_503="0"
      if [[ -f "$COLAB_LOG_FILE" ]] && tail -n +"$((log_start_line + 1))" "$COLAB_LOG_FILE" | grep -E "503 Service Unavailable|Response: 503|HTTP(/[0-9.]+)?[^0-9]*503" >/dev/null; then
        has_503="1"
      elif grep -Eq "503 Service Unavailable|Response: 503|HTTP(/[0-9.]+)?[^0-9]*503" "$prov_out" "$prov_err" 2>/dev/null; then
        has_503="1"
      fi
      if [[ "$has_503" == "1" ]]; then
        echo "[colab-remote] WARNING: Provisioning session '$SESSION' (GPU=$GPU) with --high-mem hit HTTP 503; retrying with --standard-mem..." >&2
        HIGH_MEM="0"
        run_provision_attempt "0"
      fi
    fi

    if [[ "$prov_rc" -ne 0 ]]; then
      if [[ "$prov_rc" -eq 124 ]]; then
        echo "[colab-remote] ERROR: Provisioning session '$SESSION' (${target_label}) timed out after ${PROVISION_TIMEOUT}s." >&2
      else
        echo "[colab-remote] ERROR: Provisioning session '$SESSION' (${target_label}) failed (exit ${prov_rc})." >&2
      fi
      if [[ -f "$COLAB_LOG_FILE" ]]; then
        local diag
        diag="$(tail -n +"$((log_start_line + 1))" "$COLAB_LOG_FILE" \
          | grep -E "WARNING|ERROR|Response: [45][0-9][0-9]|503 Service Unavailable|Assignment request failed|timed out|Exception" \
          | sed -E 's/token=[^&" ]+/token=REDACTED/g; s/Bearer [^" ]+/Bearer REDACTED/g' \
          | tail -n 10 || true)"
        if [[ -n "$diag" ]]; then
          echo "[colab-remote] Recent colab-cli log diagnostics ($COLAB_LOG_FILE):" >&2
          printf '%s\n' "$diag" >&2
        fi
      fi
      if [[ -z "$TPU" ]]; then
        local has_412="0"
        if grep -Eqi "412 Precondition Failed|Response: 412|HTTP(/[0-9.]+)?[^0-9]*412|too many active sessions" "$prov_out" "$prov_err" 2>/dev/null; then
          has_412="1"
        elif [[ -f "$COLAB_LOG_FILE" ]] && tail -n +"$((log_start_line + 1))" "$COLAB_LOG_FILE" | grep -Ei "412 Precondition Failed|Response: 412|HTTP(/[0-9.]+)?[^0-9]*412|too many active sessions" >/dev/null; then
          has_412="1"
        fi
        if [[ "$has_412" == "1" ]]; then
          echo "[colab-remote] HINT: GPU provisioning hit HTTP 412 (variant=GPU typically shares one concurrent GPU slot across L4/T4/A100 on standard accounts)." >&2
          echo "[colab-remote] HINT: Check '~/.local/bin/colab --auth=oauth2 sessions' / 'usage' for orphaned endpoints; TPU V5E1 uses the separate variant=TPU pool and stacks concurrently with 1 active GPU (--tpu V5E1 --extra-args \"--device tpu\" --state-config ${COLAB_STATE_DIR_NORM}/<name>.json)." >&2
        fi
      fi
      exit "$prov_rc"
    fi
  fi
fi

# 2. Bundle & upload local code directly (~1 MB, zero GitHub)
CODE_TAR="$TMPD/code.tar.gz"
echo "[colab-remote] Packaging & uploading local code..."
tar -czf "$CODE_TAR" -C "$REPO_ROOT" \
  --exclude='__pycache__' \
  --exclude='*.pyc' \
  --exclude='*.pyo' \
  --exclude='.DS_Store' \
  --exclude='*.egg-info' \
  pyproject.toml src scripts configs tools

timeout 60 "$COLAB" "${COLAB_GLOBAL[@]}" upload -s "$SESSION" "$CODE_TAR" /content/code.tar.gz

# 3. Resolve dataset archive IDs (overlapping with VM setup above) & bootstrap + launch in 1 exec
ACCESS_TOKEN=""
ARCHIVE_SPECS="[]"
RESUME_SPECS="[]"
BOOTSTRAP_HARD_TIMEOUT="780"
if [[ -n "$DATASETS" ]]; then
  local lsjson_rc=0
  wait "$LSJSON_PID" || lsjson_rc=$?
  if [[ "$lsjson_rc" -ne 0 ]]; then
    cat "$LSJSON_ERR" >&2
    if grep -qiE "invalid_grant|couldn't fetch token" "$LSJSON_ERR"; then
      echo "[colab-remote] HINT: Google Drive OAuth token expired/revoked (invalid_grant)." >&2
      echo "[colab-remote] Refresh it with: bash scripts/colab_sync.sh reconnect" >&2
    fi
    exit "$lsjson_rc"
  fi
  ACCESS_TOKEN="$(read_rclone_access_token)"

  ARCHIVE_SPECS="$(python3 - "$DATASETS" "$LSJSON_OUT" <<'PYEOF'
import json, pathlib, sys
raw_wanted = [x.strip() for x in sys.argv[1].split(",") if x.strip()]
items = {it["Name"]: it for it in json.loads(pathlib.Path(sys.argv[2]).read_text(encoding="utf-8"))}
for name in raw_wanted:
    fname = f"{name}.tar"
    if fname not in items:
        raise SystemExit(f"ERROR: archive '{fname}' not found in Drive data_archives/. Available: {sorted(items)}")
deduped = list(dict.fromkeys(raw_wanted))
bases_with_meta = {
    name
    for name in deduped
    if not name.endswith("__meta") and f"{name}__meta.tar" in items
}
wanted: list[str] = []
seen: set[str] = set()
for name in deduped:
    if name.endswith("__meta") and name[:-6] in bases_with_meta and name[:-6] not in seen:
        print(
            f"[colab-remote] Reordering '{name}' after '{name[:-6]}' so canonical metadata is never overwritten",
            file=sys.stderr,
        )
        continue
    if name not in seen:
        seen.add(name)
        wanted.append(name)
    if name in bases_with_meta:
        meta_name = f"{name}__meta"
        if meta_name not in deduped:
            print(
                f"[colab-remote] Auto-appending '{meta_name}' after '{name}' so canonical metadata is never overwritten",
                file=sys.stderr,
            )
        if meta_name not in seen:
            seen.add(meta_name)
            wanted.append(meta_name)
out = []
for name in wanted:
    it = items[f"{name}.tar"]
    out.append({
        "name": name,
        "id": it["ID"],
        "size": int(it.get("Size") or -1),
        "mtime": str(it.get("ModTime") or ""),
    })
print(json.dumps(out))
PYEOF
)"
  BOOTSTRAP_HARD_TIMEOUT="$(python3 - "$ARCHIVE_SPECS" <<'PYEOF'
import json, sys
specs = json.loads(sys.argv[1])
total_bytes = sum(max(0, int(it.get("size") or 0)) for it in specs)
est = int(total_bytes / (15 * 1024 * 1024)) + 600
print(max(780, min(7200, est)))
PYEOF
)"
fi

# Discover existing Drive checkpoints when --resume-from-drive or --resume is requested.
SHOULD_CHECK_DRIVE_RESUME="$RESUME_FROM_DRIVE"
if [[ "$SHOULD_CHECK_DRIVE_RESUME" == "0" && " $EXTRA_ARGS " =~ [[:space:]]--resume([[:space:]]|$) ]]; then
  SHOULD_CHECK_DRIVE_RESUME="1"
fi
if [[ "$SHOULD_CHECK_DRIVE_RESUME" == "1" ]]; then
  RESUME_LSJSON_OUT="$TMPD/rclone_resume_lsjson.json"
  RESUME_LSJSON_ERR="$TMPD/rclone_resume_lsjson.err"
  if timeout 30 "$RCLONE" lsjson --files-only -R "${REMOTE}:${DRIVE_ROOT}/runs/${RUN_NAME}" >"$RESUME_LSJSON_OUT" 2>"$RESUME_LSJSON_ERR"; then
    RESUME_SPECS="$(python3 - "$RESUME_LSJSON_OUT" <<'PYEOF'
import json, pathlib, sys
raw = pathlib.Path(sys.argv[1]).read_text(encoding="utf-8").strip()
items = json.loads(raw) if raw else []
exact = {"resume_state.pt", "backup_state.pt", "backup/resume.pt", "train.log"}
model_exts = {".pt", ".pth", ".ckpt", ".safetensors"}
selected = []
for it in items:
    rel = str(it.get("Path") or it.get("Name") or "").replace("\\", "/")
    if not rel or rel.startswith("/") or ".." in rel.split("/"):
        continue
    name_l = pathlib.PurePosixPath(rel).name.lower()
    if ".tmp" in name_l or name_l.endswith(".part"):
        continue
    ext = pathlib.PurePosixPath(rel).suffix.lower()
    if rel in exact or ("/" not in rel and ext in model_exts and name_l.startswith("best")):
        selected.append({
            "rel_path": rel,
            "id": str(it["ID"]),
            "size": int(it.get("Size") or -1),
            "mtime": str(it.get("ModTime") or ""),
        })
print(json.dumps(selected))
PYEOF
)"
    if [[ "$RESUME_SPECS" != "[]" ]]; then
      echo "[colab-remote] Found Drive checkpoint(s) for runs/${RUN_NAME}/; will hydrate before launch."
      if [[ -z "$ACCESS_TOKEN" ]]; then
        ACCESS_TOKEN="$(read_rclone_access_token)"
      fi
    else
      echo "[colab-remote] No existing Drive resume checkpoints found for runs/${RUN_NAME}/; starting fresh."
    fi
  else
    if grep -Eqi "directory not found|not found|doesn't exist|object not found" "$RESUME_LSJSON_ERR" 2>/dev/null; then
      echo "[colab-remote] No existing Drive folder runs/${RUN_NAME}/ found for resume hydration; starting fresh."
    else
      err_summary="$(tr '\n' ' ' < "$RESUME_LSJSON_ERR" 2>/dev/null | head -c 240)"
      echo "[colab-remote] WARNING: Drive resume lookup failed for runs/${RUN_NAME}/ (${err_summary:-unknown error}); starting fresh." >&2
    fi
  fi
fi

# 4. Extract code, install editable package if needed, stream missing datasets, and launch detached training in a single round-trip
cat > "$TMPD/bootstrap_and_start.py" <<'PYEOF'
import concurrent.futures
import datetime
import hashlib
import importlib.util
import io
import json
import os
import pathlib
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request


def _ancestor_pids(proc_root: pathlib.Path, self_pid: int) -> set[int]:
    ancestors = {self_pid, 1}
    cur = self_pid
    for _ in range(64):
        stat_path = proc_root / str(cur) / "stat"
        try:
            text = stat_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            break
        rpar = text.rfind(")")
        if rpar < 0:
            break
        fields = text[rpar + 1 :].split()
        if len(fields) < 2:
            break
        try:
            ppid = int(fields[1])
        except ValueError:
            break
        if ppid <= 1 or ppid in ancestors:
            break
        ancestors.add(ppid)
        cur = ppid
    return ancestors


def _match_stale_target(args: list[str]) -> tuple[int, str] | None:
    if not args:
        return None
    for arg in args:
        if re.search(r"^/content/runs/.+/_runner\.py$", arg):
            return 0, "_runner.py"
    for arg in args:
        if re.search(r"(?:^|/)scripts/train_[^/]+\.py$", arg):
            return 1, pathlib.Path(arg).name
    for arg in args:
        if "torch/_inductor/compile_worker" in arg or "torch._inductor.compile_worker" in arg:
            return 2, "compile_worker"
    return None


def _cleanup_stale_processes(
    proc_root: pathlib.Path | str = "/proc",
    self_pid: int | None = None,
    kill_fn=None,
    wait_timeout_s: float = 2.0,
) -> list[tuple[int, str]]:
    root = pathlib.Path(proc_root)
    if not root.is_dir():
        return []
    me = os.getpid() if self_pid is None else int(self_pid)
    killer = os.kill if kill_fn is None else kill_fn
    ancestors = _ancestor_pids(root, me)
    targets: list[tuple[int, int, str]] = []
    for entry in root.iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        if pid in ancestors:
            continue
        try:
            raw = (entry / "cmdline").read_bytes()
        except OSError:
            continue
        if not raw:
            continue
        args = [a.decode("utf-8", errors="replace") for a in raw.split(b"\x00") if a]
        matched = _match_stale_target(args)
        if matched is not None:
            prio, label = matched
            targets.append((prio, pid, label))
    targets.sort()
    killed: list[tuple[int, str]] = []
    for _prio, pid, label in targets:
        try:
            killer(pid, signal.SIGKILL)
            killed.append((pid, label))
            print(f"[remote] Killed stale process pid={pid} ({label})", flush=True)
        except ProcessLookupError:
            pass
        except OSError as exc:
            print(f"[remote] WARNING: failed to SIGKILL stale pid={pid} ({label}): {exc}", flush=True)
    if killed and wait_timeout_s > 0 and killer is os.kill:
        deadline = time.monotonic() + wait_timeout_s
        remaining = {pid for pid, _ in killed}
        while remaining and time.monotonic() < deadline:
            still = set()
            for pid in remaining:
                stat_p = root / str(pid) / "stat"
                try:
                    txt = stat_p.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                rpar = txt.rfind(")")
                fields = txt[rpar + 1 :].split() if rpar >= 0 else []
                if fields and fields[0] == "Z":
                    continue
                still.add(pid)
            if not still:
                break
            remaining = still
            time.sleep(0.05)
    return killed


def _release_kernel_cuda_memory() -> None:
    """Drop leftover CUDA tensors/modules in the interactive Colab kernel before reuse."""
    import gc as _gc

    try:
        import torch as _torch
    except Exception:
        return
    if not _torch.cuda.is_available():
        return
    gdict = globals()
    dropped = 0
    for key in list(gdict.keys()):
        if key.startswith("_") or key in ("os", "sys", "pathlib", "shutil", "subprocess", "hashlib", "importlib", "time", "signal", "json"):
            continue
        val = gdict.get(key)
        if isinstance(val, (_torch.Tensor, _torch.nn.Module)):
            del gdict[key]
            dropped += 1
    _gc.collect()
    _torch.cuda.empty_cache()
    if dropped > 0:
        print(f"[remote] Released {dropped} stale kernel CUDA object(s) before launch", flush=True)


if os.environ.get("STEPCOVNET_REUSE_SESSION", "0") == "1":
    _cleanup_stale_processes()
    _release_kernel_cuda_memory()

work = pathlib.Path("/content/StepCOVNet")
work.mkdir(parents=True, exist_ok=True)
for sub in ("src", "scripts", "configs", "tools"):
    p = work / sub
    if p.exists():
        shutil.rmtree(p)
subprocess.run(["tar", "-xzf", "/content/code.tar.gz", "-C", str(work)], check=True)

pyproject_path = work / "pyproject.toml"
sha_marker = work / ".installed_pyproject.sha256"
cur_sha = hashlib.sha256(pyproject_path.read_bytes()).hexdigest() if pyproject_path.is_file() else ""
need_install = True
if cur_sha and sha_marker.is_file() and sha_marker.read_text().strip() == cur_sha:
    spec = importlib.util.find_spec("stepcovnet")
    if spec is not None and spec.origin is not None:
        try:
            if pathlib.Path(spec.origin).resolve().is_relative_to((work / "src").resolve()):
                need_install = False
        except OSError:
            pass
if need_install:
    res = subprocess.run(
        ["pip", "install", "-q", "--no-build-isolation", "-e", str(work), "--no-deps"],
        check=False,
    )
    if res.returncode != 0:
        subprocess.run(["pip", "install", "-q", "-e", str(work), "--no-deps"], check=True)
    if cur_sha:
        sha_marker.write_text(cur_sha + "\n")
else:
    print("[remote] Editable package unchanged; skipping pip install.", flush=True)

accel = ""
try:
    accel = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
        text=True,
    ).strip()
    if importlib.util.find_spec("fla") is None or importlib.util.find_spec("einops") is None:
        try:
            import torch as _torch_fla_chk

            if _torch_fla_chk.cuda.is_available():
                _props = _torch_fla_chk.cuda.get_device_properties(0)
                # >= 64 KiB opt-in unlocks fla-core==0.6.1 for Dh <= 32 fp16 on SM 7.5 T4;
                # deltanet.py keeps Dh > 32 and bf16 gated at >= 80 KiB.
                if int(getattr(_props, "shared_memory_per_block_optin", 0)) >= 64 * 1024:
                    _fla_pkgs = []
                    if importlib.util.find_spec("fla") is None:
                        _fla_pkgs.append("fla-core==0.6.1")
                    if importlib.util.find_spec("einops") is None:
                        _fla_pkgs.append("einops")
                    subprocess.run(
                        ["pip", "install", "-q", "--no-deps", *_fla_pkgs],
                        check=False,
                    )
        except Exception:
            pass
except (FileNotFoundError, subprocess.CalledProcessError):
    tpu_type = os.environ.get("TPU_ACCELERATOR_TYPE", "").strip()
    pjrt = os.environ.get("PJRT_DEVICE", "").strip()
    if tpu_type or pjrt == "TPU":
        accel = f"TPU ({tpu_type or pjrt})"
    else:
        accel = "CPU (no GPU/TPU detected)"
print(f"[remote] Code ready in {work} | Accelerator: {accel}", flush=True)

token = os.environ.pop("GDRIVE_ACCESS_TOKEN", "")
decimate_ssl = max(1, int(os.environ.get("STEPCOVNET_DECIMATE_SSL", "1")))
specs = json.loads(os.environ.get("STEPCOVNET_ARCHIVE_SPECS", "[]"))
if specs:
    data_dir = work / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    range_threshold = 64 * 1024 * 1024
    range_chunk = 32 * 1024 * 1024
    max_workers = max(1, int(os.environ.get("COLAB_RANGE_WORKERS", "8")))
    max_inflight = max(max_workers, int(os.environ.get("COLAB_RANGE_INFLIGHT", "12")))

    def _maybe_log_stream_progress(
        name: str,
        total: int,
        size: int,
        t_start: float,
        last_log: float,
        interval_s: float = 30.0,
    ) -> float:
        now = time.monotonic()
        if now - last_log < interval_s:
            return last_log
        mb = total / (1024 * 1024)
        rate = mb / max(now - t_start, 0.1)
        if size > 0:
            size_mb = size / (1024 * 1024)
            pct = min(100.0, 100.0 * total / size)
            print(
                f"[remote]   ... {name}: {mb:.0f}/{size_mb:.0f} MiB ({pct:.0f}%, {rate:.1f} MiB/s)",
                flush=True,
            )
        else:
            print(f"[remote]   ... {name}: {mb:.0f} MiB ({rate:.1f} MiB/s)", flush=True)
        return now

    def _download_range(url: str, start: int, end: int) -> tuple[int, bytes]:
        expected = end - start + 1
        last_err: Exception | None = None
        for attempt in range(4):
            try:
                req = urllib.request.Request(
                    url,
                    headers={
                        "Authorization": f"Bearer {token}",
                        "Range": f"bytes={start}-{end}",
                    },
                )
                with urllib.request.urlopen(req, timeout=60) as resp:
                    if getattr(resp, "status", 206) != 206:
                        raise RuntimeError(
                            f"Expected HTTP 206 for Range request, got {getattr(resp, 'status', None)}"
                        )
                    data = resp.read()
                if len(data) != expected:
                    raise RuntimeError(
                        f"Short Range read for {start}-{end}: got {len(data)} of {expected} bytes"
                    )
                return start, data
            except urllib.error.HTTPError as exc:
                if 400 <= exc.code < 500 and exc.code != 429:
                    raise
                last_err = exc
            except Exception as exc:
                last_err = exc
            if attempt < 3:
                wait_s = 2 * (attempt + 1)
                print(
                    f"[remote]   ... range {start}-{end} retry {attempt + 1}/3 after {type(last_err).__name__}: {last_err}",
                    flush=True,
                )
                time.sleep(wait_s)
        raise RuntimeError(
            f"Range {start}-{end} failed after 4 attempts: {last_err}"
        ) from last_err

    def _stream_single_to_tar(
        url: str, tar_proc: subprocess.Popen[bytes], name: str = "", size: int = -1
    ) -> int:
        assert tar_proc.stdin is not None
        req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
        total = 0
        t_start = time.monotonic()
        last_log = t_start
        with urllib.request.urlopen(req, timeout=120) as resp:
            while True:
                chunk = resp.read(4 * 1024 * 1024)
                if not chunk:
                    break
                tar_proc.stdin.write(chunk)
                total += len(chunk)
                last_log = _maybe_log_stream_progress(name, total, size, t_start, last_log)
        if size >= 0 and total != size:
            raise RuntimeError(
                f"Short stream read for {name or url}: got {total} of {size} bytes"
            )
        return total

    def _stream_range_to_tar(
        url: str,
        size: int,
        tar_proc: subprocess.Popen[bytes],
        name: str = "",
        workers: int | None = None,
    ) -> int:
        assert tar_proc.stdin is not None
        eff_workers = max(1, int(workers or max_workers))
        eff_inflight = max(eff_workers, min(max_inflight, eff_workers + 2))
        ranges = [(off, min(off + range_chunk - 1, size - 1)) for off in range(0, size, range_chunk)]
        total = 0
        t_start = time.monotonic()
        last_log = t_start
        next_submit = 0
        next_write = 0
        in_flight: dict[int, concurrent.futures.Future[tuple[int, bytes]]] = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=eff_workers) as pool:
            while next_submit < len(ranges) and len(in_flight) < eff_inflight:
                s, e = ranges[next_submit]
                in_flight[next_submit] = pool.submit(_download_range, url, s, e)
                next_submit += 1
            while next_write < len(ranges):
                fut = in_flight.pop(next_write)
                _, data = fut.result()
                while next_submit < len(ranges) and len(in_flight) < eff_inflight:
                    s, e = ranges[next_submit]
                    in_flight[next_submit] = pool.submit(_download_range, url, s, e)
                    next_submit += 1
                tar_proc.stdin.write(data)
                total += len(data)
                last_log = _maybe_log_stream_progress(name, total, size, t_start, last_log)
                next_write += 1
        return total

    def _fetch_small_bytes(item: dict[str, object]) -> bytes:
        fid = str(item["id"])
        name = str(item.get("name", fid))
        expected = int(item.get("size", -1))
        url = f"https://www.googleapis.com/drive/v3/files/{fid}?alt=media"
        last_err: Exception | None = None
        for attempt in range(4):
            try:
                req = urllib.request.Request(
                    url, headers={"Authorization": f"Bearer {token}"}
                )
                with urllib.request.urlopen(req, timeout=60) as resp:
                    data = resp.read()
                if expected >= 0 and len(data) != expected:
                    raise RuntimeError(
                        f"Short read for {name}: got {len(data)} of {expected} bytes"
                    )
                return data
            except urllib.error.HTTPError as exc:
                if 400 <= exc.code < 500 and exc.code != 429:
                    raise
                last_err = exc
            except Exception as exc:
                last_err = exc
            if attempt < 3:
                wait_s = 2 * (attempt + 1)
                print(
                    f"[remote]   ... fetch {name} retry {attempt + 1}/3 after {type(last_err).__name__}: {last_err}",
                    flush=True,
                )
                time.sleep(wait_s)
        raise RuntimeError(
            f"Fetch {name} ({fid}) failed after 4 attempts: {last_err}"
        ) from last_err

    _decimate_tar_script = (
        "import io, os, pathlib, sys, tarfile, numpy as np\n"
        "root = pathlib.Path(sys.argv[1]).resolve()\n"
        "stride = int(sys.argv[2])\n"
        "pid = os.getpid()\n"
        "with tarfile.open(fileobj=sys.stdin.buffer, mode='r|*') as tf:\n"
        "    for m in tf:\n"
        "        dest = (root / m.name).resolve()\n"
        "        if root != dest and root not in dest.parents:\n"
        "            raise RuntimeError(f'Unsafe tar member path: {m.name!r}')\n"
        "        if m.isdir():\n"
        "            dest.mkdir(parents=True, exist_ok=True)\n"
        "            continue\n"
        "        if not m.isfile() or dest == root:\n"
        "            continue\n"
        "        dest.parent.mkdir(parents=True, exist_ok=True)\n"
        "        fh = tf.extractfile(m)\n"
        "        if fh is None:\n"
        "            continue\n"
        "        raw = fh.read()\n"
        "        tmp_dest = dest.with_name(f'.{dest.name}.{pid}.tmp')\n"
        "        try:\n"
        "            if m.name.endswith(('.muq.npy', '.omar_rq.npy')):\n"
        "                arr = np.load(io.BytesIO(raw), allow_pickle=False)\n"
        "                del raw\n"
        "                if arr.ndim >= 2 and arr.shape[0] > 1:\n"
        "                    out_arr = np.ascontiguousarray(arr[::stride])\n"
        "                    del arr\n"
        "                else:\n"
        "                    out_arr = arr\n"
        "                with tmp_dest.open('wb') as out_fh:\n"
        "                    np.save(out_fh, out_arr)\n"
        "                del out_arr\n"
        "            else:\n"
        "                tmp_dest.write_bytes(raw)\n"
        "                del raw\n"
        "            os.replace(tmp_dest, dest)\n"
        "        except Exception:\n"
        "            tmp_dest.unlink(missing_ok=True)\n"
        "            raise\n"
    )

    def _should_decimate(name: str) -> bool:
        return decimate_ssl > 1 and (
            name.endswith("__muq") or name.endswith("__omar_rq")
        )

    def _open_tar_extractor(name: str) -> subprocess.Popen[bytes]:
        if _should_decimate(name):
            return subprocess.Popen(
                [sys.executable, "-c", _decimate_tar_script, str(data_dir), str(decimate_ssl)],
                stdin=subprocess.PIPE,
            )
        return subprocess.Popen(["tar", "-xf", "-", "-C", str(data_dir)], stdin=subprocess.PIPE)

    def _archive_sig(item: dict[str, object], dec_stride: int = 1) -> str:
        fid = str(item.get("id", ""))
        size = int(item.get("size", -1))
        mtime = str(item.get("mtime", ""))
        base_sig = f"{fid}:{size}:{mtime}" if mtime else f"{fid}:{size}"
        nm = str(item.get("name", ""))
        is_dec = dec_stride > 1 and (nm.endswith("__muq") or nm.endswith("__omar_rq"))
        return f"{base_sig}:dec{dec_stride}" if is_dec else base_sig

    def _plan_pending_archives(
        items: list[dict[str, object]],
        target_dir: pathlib.Path,
        dec_stride: int = 1,
    ) -> list[dict[str, object]]:
        stale_or_missing: set[str] = set()
        for it in items:
            nm = str(it["name"])
            mrk = target_dir / f".unpacked_{nm}"
            if not (mrk.is_file() and mrk.read_text(encoding="utf-8").strip() == _archive_sig(it, dec_stride)):
                stale_or_missing.add(nm)
        planned: list[dict[str, object]] = []
        for it in items:
            nm = str(it["name"])
            mrk = target_dir / f".unpacked_{nm}"
            base = nm[:-6] if nm.endswith("__meta") else ""
            force_meta = bool(base and base in stale_or_missing)
            if not force_meta and nm not in stale_or_missing:
                print(f"[remote] Archive '{nm}' already unpacked on local SSD.", flush=True)
            else:
                if force_meta and nm not in stale_or_missing:
                    print(
                        f"[remote] Base archive '{base}' is (re-)unpacking; forcing re-unpack of '{nm}'...",
                        flush=True,
                    )
                elif mrk.is_file():
                    print(
                        f"[remote] Archive '{nm}' updated on Drive; re-unpacking...",
                        flush=True,
                    )
                planned.append(it)
        planned_names = {str(it["name"]) for it in planned}
        meta_by_base = {
            str(it["name"])[:-6]: it
            for it in planned
            if str(it["name"]).endswith("__meta") and str(it["name"])[:-6] in planned_names
        }
        ordered: list[dict[str, object]] = []
        for it in planned:
            nm = str(it["name"])
            if nm.endswith("__meta") and nm[:-6] in planned_names:
                continue
            ordered.append(it)
            if nm in meta_by_base:
                ordered.append(meta_by_base[nm])
        return ordered

    pending = _plan_pending_archives(specs, data_dir, decimate_ssl)

    small_items = [it for it in pending if 0 <= int(it.get("size", -1)) < range_threshold]
    small_futs: dict[str, concurrent.futures.Future[bytes]] = {}
    small_pool = (
        concurrent.futures.ThreadPoolExecutor(max_workers=min(4, len(small_items)))
        if len(small_items) > 1
        else None
    )
    if small_pool is not None:
        for it in small_items:
            small_futs[str(it["name"])] = small_pool.submit(_fetch_small_bytes, it)

    archive_workers = max(1, int(os.environ.get("COLAB_ARCHIVE_WORKERS", "3")))

    def _cleanup_proc(proc: subprocess.Popen[bytes]) -> None:
        if proc.poll() is None:
            proc.kill()
        if proc.stdin is not None and not proc.stdin.closed:
            try:
                proc.stdin.close()
            except OSError:
                pass
        proc.wait()

    def _unpack_one(item: dict[str, object], range_w: int) -> None:
        name = str(item["name"])
        fid = str(item["id"])
        size = int(item.get("size", -1))
        marker = data_dir / f".unpacked_{name}"
        inprog = data_dir / f".unpacked_{name}.inprogress"
        t0 = time.time()
        url = f"https://www.googleapis.com/drive/v3/files/{fid}?alt=media"
        dec_note = f" (decimate_ssl={decimate_ssl}x)" if _should_decimate(name) else ""
        print(f"[remote] Streaming {name}.tar from Google Drive -> {data_dir}{dec_note} ...", flush=True)
        # Invalidate any stale marker before writing files so an interrupted
        # stride-change unpack can never leave mixed-rate data under an old marker.
        marker.unlink(missing_ok=True)
        inprog.write_text(_archive_sig(item, decimate_ssl) + "\n", encoding="utf-8")
        if name in small_futs:
            raw = small_futs[name].result()
            total = len(raw)
            proc = _open_tar_extractor(name)
            try:
                assert proc.stdin is not None
                proc.communicate(input=raw)
                rc = proc.returncode
            except Exception:
                _cleanup_proc(proc)
                raise
        elif size >= range_threshold:
            proc = _open_tar_extractor(name)
            try:
                assert proc.stdin is not None
                try:
                    total = _stream_range_to_tar(url, size, proc, name=name, workers=range_w)
                except Exception as exc:  # noqa: BLE001
                    if isinstance(exc, BrokenPipeError) or proc.poll() is not None:
                        raise RuntimeError(
                            f"tar extractor exited prematurely for {name} (rc={proc.poll()}): {exc}"
                        ) from exc
                    print(f"[remote] Parallel Range fetch fallback for {name}: {exc}", flush=True)
                    _cleanup_proc(proc)
                    proc = _open_tar_extractor(name)
                    assert proc.stdin is not None
                    total = _stream_single_to_tar(url, proc, name=name, size=size)
                proc.stdin.close()
                rc = proc.wait()
            except Exception:
                _cleanup_proc(proc)
                raise
        else:
            proc = _open_tar_extractor(name)
            try:
                assert proc.stdin is not None
                total = _stream_single_to_tar(url, proc, name=name, size=size)
                proc.stdin.close()
                rc = proc.wait()
            except Exception:
                _cleanup_proc(proc)
                raise
        if rc != 0:
            raise RuntimeError(f"tar extraction failed for {name} (exit {rc})")
        marker.write_text(_archive_sig(item, decimate_ssl) + "\n", encoding="utf-8")
        inprog.unlink(missing_ok=True)
        dt = time.time() - t0
        mb = total / (1024 * 1024)
        print(f"[remote] Unpacked {name} ({mb:.1f} MiB in {dt:.1f}s = {mb / max(dt, 0.1):.1f} MiB/s)", flush=True)

    try:
        # Stream disjoint non-meta archives in parallel (bypasses Drive's ~130-170 MiB/s
        # per-file-ID cap), then unpack __meta overlays afterward so metadata always wins.
        wave_non_meta = [it for it in pending if not str(it["name"]).endswith("__meta")]
        wave_meta = [it for it in pending if str(it["name"]).endswith("__meta")]
        for wave in (wave_non_meta, wave_meta):
            if not wave:
                continue
            par = min(archive_workers, len(wave))
            if par <= 1:
                for item in wave:
                    _unpack_one(item, max_workers)
            else:
                per_arch_w = max(3, max_workers // par)
                with concurrent.futures.ThreadPoolExecutor(max_workers=par) as arch_pool:
                    futs = [arch_pool.submit(_unpack_one, item, per_arch_w) for item in wave]
                    for fut in futs:
                        fut.result()
    finally:
        if small_pool is not None:
            small_pool.shutdown(wait=False)

run_name = os.environ["STEPCOVNET_RUN_NAME"]
train_script = os.environ["STEPCOVNET_TRAIN_SCRIPT"]
config_path = os.environ["STEPCOVNET_CONFIG_PATH"]
extra_args = os.environ.get("STEPCOVNET_EXTRA_ARGS", "")
eval_cmd = os.environ.get("STEPCOVNET_EVAL_CMD", "")
pack_all = os.environ.get("STEPCOVNET_DOWNLOAD_ALL", "0") == "1"
resume_from_drive = os.environ.get("STEPCOVNET_RESUME_FROM_DRIVE", "0") == "1"
resume_specs = json.loads(os.environ.get("STEPCOVNET_RESUME_SPECS", "[]"))

run_dir = pathlib.Path("/content/runs") / run_name
run_dir.mkdir(parents=True, exist_ok=True)
gpu = accel or "CPU"
pid_file = run_dir / "train.pid"
done_file = run_dir / "train.done"
if pid_file.exists() and not done_file.exists():
    try:
        existing_pid = int(pid_file.read_text().strip())
        os.kill(existing_pid, 0)
        cmdline = pathlib.Path(f"/proc/{existing_pid}/cmdline").read_bytes()
        if b"_runner.py" in cmdline or run_name.encode("utf-8") in cmdline:
            print(
                f"[remote] Detached training already running (pid={existing_pid}); "
                f"skipping duplicate launch | GPU: {gpu}",
                flush=True,
            )
            sys.exit(0)
    except Exception:
        pass


def _parse_rfc3339_epoch(raw: str) -> float | None:
    text = str(raw or "").strip()
    if not text:
        return None
    try:
        norm = re.sub(r"(\.\d{6})\d+", r"\1", text.replace("Z", "+00:00"))
        dt = datetime.datetime.fromisoformat(norm)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=datetime.timezone.utc)
        return dt.timestamp()
    except ValueError:
        return None


def _hydrate_resume_from_drive(
    items: list[dict[str, object]],
    target_dir: pathlib.Path,
    bearer_token: str,
) -> list[str]:
    if not items:
        return []
    if not bearer_token:
        raise RuntimeError("GDRIVE_ACCESS_TOKEN missing for Drive resume hydration")
    root = target_dir.resolve()
    hydrated: list[str] = []
    for it in items:
        rel_raw = str(it.get("rel_path", "")).replace("\\", "/")
        if not rel_raw:
            continue
        if rel_raw.startswith("/") or ".." in rel_raw.split("/"):
            raise RuntimeError(f"Unsafe Drive resume path: {rel_raw!r}")
        dst = (root / rel_raw).resolve()
        if dst == root or root not in dst.parents:
            raise RuntimeError(f"Unsafe Drive resume path: {rel_raw!r}")
        expected_size = int(it.get("size", -1))
        drive_mtime = _parse_rfc3339_epoch(str(it.get("mtime", "")))
        if dst.is_file():
            dst_stat = dst.stat()
            if drive_mtime is not None and dst_stat.st_mtime >= drive_mtime:
                print(
                    f"[remote] Skipping Drive resume overwrite (local file is newer or equal mtime): {rel_raw}",
                    flush=True,
                )
                hydrated.append(rel_raw)
                continue
            if drive_mtime is None and expected_size >= 0 and dst_stat.st_size == expected_size:
                print(f"[remote] Resume file already present locally: {rel_raw} ({expected_size} bytes)", flush=True)
                hydrated.append(rel_raw)
                continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        fid = str(it["id"])
        url = f"https://www.googleapis.com/drive/v3/files/{fid}?alt=media"
        tmp_dst = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
        last_err: Exception | None = None
        for attempt in range(4):
            try:
                req = urllib.request.Request(
                    url, headers={"Authorization": f"Bearer {bearer_token}"}
                )
                total = 0
                with urllib.request.urlopen(req, timeout=180) as resp, tmp_dst.open("wb") as out_fh:
                    while True:
                        chunk = resp.read(4 * 1024 * 1024)
                        if not chunk:
                            break
                        out_fh.write(chunk)
                        total += len(chunk)
                    out_fh.flush()
                if expected_size >= 0 and total != expected_size:
                    raise RuntimeError(
                        f"Short Drive resume download for {rel_raw}: got {total} of {expected_size} bytes"
                    )
                os.replace(tmp_dst, dst)
                hydrated.append(rel_raw)
                print(
                    f"[remote] Hydrated from Drive: {rel_raw} ({total / (1024 * 1024):.1f} MiB)",
                    flush=True,
                )
                last_err = None
                break
            except urllib.error.HTTPError as exc:
                tmp_dst.unlink(missing_ok=True)
                if exc.code == 401:
                    print(
                        f"[remote] ERROR: Drive OAuth token expired/unauthorized (HTTP 401) downloading {rel_raw}",
                        file=sys.stderr,
                        flush=True,
                    )
                    raise SystemExit(41) from exc
                if 400 <= exc.code < 500 and exc.code != 429:
                    raise
                last_err = exc
            except Exception as exc:
                tmp_dst.unlink(missing_ok=True)
                last_err = exc
            if attempt < 3:
                time.sleep(2 * (attempt + 1))
        if last_err is not None:
            raise RuntimeError(
                f"Failed hydrating {rel_raw} from Drive after 4 attempts: {last_err}"
            ) from last_err
    return hydrated


hydrated_files = _hydrate_resume_from_drive(resume_specs, run_dir, token)
_RESUME_CKPT_NAMES = {"resume_state.pt", "backup/resume.pt", "backup_state.pt"}
resumed_from_drive = any(rel in _RESUME_CKPT_NAMES for rel in hydrated_files)
if hydrated_files:
    print(
        f"[remote] Hydrated {len(hydrated_files)} file(s) from Drive into {run_dir}: "
        + ", ".join(hydrated_files),
        flush=True,
    )

shutil.copy2(work / config_path, run_dir / "config.json")

cmd = [
    sys.executable,
    train_script,
    f"--config={config_path}",
    f"--model_output_dir={run_dir}",
]
if extra_args.strip():
    cmd.extend(shlex.split(extra_args))
if (
    resume_from_drive
    and (run_dir / "backup" / "resume.pt").is_file()
    and pathlib.Path(train_script).name == "train_itgpt_placement.py"
    and "--resume" not in cmd
):
    cmd.append("--resume")
    print("[remote] Auto-appended --resume for hydrated Stage-1 backup/resume.pt", flush=True)

# Guard --reuse-session against interrupted unpacks or silent SSL stride mismatch.
_check_data_dir = work / "data"
if _check_data_dir.is_dir():
    import re as _re_dec
    _inprog_markers = sorted(_check_data_dir.glob(".unpacked_*.inprogress"))
    if _inprog_markers:
        _names = [p.name[len(".unpacked_") : -len(".inprogress")] for p in _inprog_markers]
        print(
            f"[remote] ERROR: Found incomplete archive unpack marker(s) {_names} on disk; "
            f"re-pass --datasets to cleanly re-unpack before reusing this session.",
            file=sys.stderr,
            flush=True,
        )
        raise SystemExit(2)
    for _mrk in sorted(_check_data_dir.glob(".unpacked_*")):
        _nm = _mrk.name[len(".unpacked_"):]
        if _nm.endswith(".inprogress"):
            continue
        _nm_l = _nm.lower()
        if decimate_ssl > 1:
            if "__" not in _nm_l:
                print(
                    f"[remote] ERROR: On-disk monolithic archive '{_nm}' cannot be reused with "
                    f"--decimate-ssl {decimate_ssl} (may contain undecimated 100 Hz SSL files). "
                    f"Use a fresh --session with split '<root>__<feature>' archives.",
                    file=sys.stderr,
                    flush=True,
                )
                raise SystemExit(2)
            if (
                "__mert" in _nm_l
                or ("__muq" in _nm_l and not _nm.endswith("__muq"))
                or ("__omar_rq" in _nm_l and not _nm.endswith("__omar_rq"))
            ):
                print(
                    f"[remote] ERROR: On-disk archive '{_nm}' is incompatible with "
                    f"--decimate-ssl {decimate_ssl} (mixed-rate SSL risk). Use a fresh --session.",
                    file=sys.stderr,
                    flush=True,
                )
                raise SystemExit(2)
        if not (_nm.endswith("__muq") or _nm.endswith("__omar_rq")):
            continue
        _txt = _mrk.read_text(encoding="utf-8").strip()
        _m = _re_dec.search(r":dec([1-9][0-9]*)$", _txt)
        _disk_stride = int(_m.group(1)) if _m else 1
        if _disk_stride != decimate_ssl:
            print(
                f"[remote] ERROR: On-disk archive '{_nm}' was unpacked with decimate_ssl={_disk_stride}, "
                f"but this launch requested --decimate-ssl {decimate_ssl}. Pass matching --decimate-ssl "
                f"{_disk_stride} (Stage-1 only), re-pass --datasets to re-unpack, or use a fresh --session.",
                file=sys.stderr,
                flush=True,
            )
            raise SystemExit(2)

# Remote 0-step sidecar preflight (covers --reuse-session too): fail loud before run_meta.json/training.
cfg_file = work / config_path
if cfg_file.is_file():
    try:
        _rcfg = json.loads(cfg_file.read_text(encoding="utf-8"))
    except Exception:
        _rcfg = {}
    def _cfg_has_flag(_obj, _key):
        if isinstance(_obj, dict):
            return bool(_obj.get(_key)) or any(_cfg_has_flag(v, _key) for v in _obj.values())
        if isinstance(_obj, list):
            return any(_cfg_has_flag(v, _key) for v in _obj)
        return False
    _data_dir = work / "data"
    _cache_v1 = _data_dir / "selection_aux_cache" / "v1"
    for _flag, _exts, _ckey, _env_opt in (
        ("use_drum_local_sim_input", (".stems48_44k.npy",), "drum_local_sim", "STEPCOVNET_ALLOW_MISSING_DRUM_STEMS"),
        ("use_chroma_contour_sim_input", (".chroma.npy", ".ogg", ".wav", ".mp3", ".flac"), "chroma_contour_sim", "STEPCOVNET_ALLOW_MISSING_CHROMA"),
    ):
        if _cfg_has_flag(_rcfg, _flag) and os.environ.get(_env_opt, "").strip() != "1":
            _found = False
            if _data_dir.is_dir():
                for _root, _dirs, _files in os.walk(_data_dir):
                    if any(_f.lower().endswith(_exts) for _f in _files):
                        _found = True
                        break
            if not _found and _cache_v1.is_dir():
                import numpy as _np
                for _npz_p in _cache_v1.glob("*.core.npz"):
                    try:
                        with _np.load(_npz_p, allow_pickle=False) as _z:
                            if _ckey in _z.files and _np.any(_z[_ckey]):
                                _found = True
                                break
                    except Exception:
                        continue
            if not _found:
                print(
                    f"[remote] ERROR: '{config_path}' sets {_flag}=true, but no "
                    f"matching {_exts} files or non-zero '{_ckey}' cache exist under "
                    f"{_data_dir}. Unpack the matching sidecar archives before launching "
                    f"(or set {_env_opt}=1 to override).",
                    file=sys.stderr,
                    flush=True,
                )
                raise SystemExit(2)

meta = {
    "run_name": run_name,
    "command": " ".join(shlex.quote(c) for c in cmd),
    "gpu": gpu,
    "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "status": "running",
}
(run_dir / "run_meta.json").write_text(json.dumps(meta, indent=2))

# Write a detached wrapper script that runs training, optional eval, packs results, and writes train.done
wrapper = run_dir / "_runner.py"
wrapper.write_text(f"""
import datetime, json, math, os, pathlib, shlex, subprocess, sys

os.chdir({str(work)!r})
run_dir = pathlib.Path({str(run_dir)!r})
cmd = {cmd!r}
eval_cmd = {eval_cmd!r}
config_path = {config_path!r}
run_name = {run_name!r}
pack_all = {pack_all!r}

env = os.environ.copy()
env["STEPCOVNET_FORCE_GPU"] = "1"
env["STEPCOVNET_NO_WSL"] = "1"
env["PYTHONUNBUFFERED"] = "1"
if {decimate_ssl!r} > 1:
    env["STEPCOVNET_SSL_STRIDE"] = str({decimate_ssl!r})
else:
    env.pop("STEPCOVNET_SSL_STRIDE", None)
aux_cache_dir = pathlib.Path({str(work)!r}) / "data" / "selection_aux_cache" / "v1"
if aux_cache_dir.is_dir():
    env.setdefault("STEPCOVNET_AUX_CACHE_DIR", str(aux_cache_dir))
_aux_max_raw = env.get("STEPCOVNET_AUX_CACHE_MAX_GIB", "").strip()
try:
    _aux_max_val = float(_aux_max_raw)
except ValueError:
    _aux_max_val = float("nan")
if not (math.isfinite(_aux_max_val) and _aux_max_val > 0.0):
    env["STEPCOVNET_AUX_CACHE_MAX_GIB"] = "64"
for _cache_env_key, _cache_default_gib in (
    ("STEPCOVNET_BEAT_MERT_CACHE_MAX_GIB", "36"),
    ("STEPCOVNET_VAL_BEAT_MERT_CACHE_MAX_GIB", "24"),
):
    _cache_raw = env.get(_cache_env_key, "").strip()
    try:
        _cache_val = float(_cache_raw)
    except ValueError:
        _cache_val = float("nan")
    if not (math.isfinite(_cache_val) and _cache_val > 0.0):
        env[_cache_env_key] = _cache_default_gib
if os.environ.get("TPU_ACCELERATOR_TYPE", "").strip() or os.environ.get("PJRT_DEVICE", "").strip() == "TPU":
    os.makedirs("/content/xla_cache", exist_ok=True)
    env.setdefault("XLA_PERSISTENT_CACHE_PATH", "/content/xla_cache")
    # Preserve page-cache headroom for the 13.3 GiB mmap'd pooled.npy on <=48 GiB TPU V5E1 hosts.
    env.setdefault("STEPCOVNET_MOTIF_V3_CACHE_MB", "256")
    env.setdefault("STEPCOVNET_AUX_CACHE_MB", "256")
    if os.environ.get("STEPCOVNET_TPU_DEFER_AND_FUSE", "").strip() == "1":
        env.setdefault("TORCH_TPU_DEFER_AND_FUSE", "1")
else:
    os.makedirs("/content/torchinductor_cache", exist_ok=True)
    env.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")
    env.setdefault("TORCHINDUCTOR_AUTOGRAD_CACHE", "1")
    env.setdefault("TORCHINDUCTOR_CACHE_DIR", "/content/torchinductor_cache")
    if not env.get("PYTORCH_CUDA_ALLOC_CONF", "").strip():
        env.pop("PYTORCH_CUDA_ALLOC_CONF", None)
    if not env.get("PYTORCH_ALLOC_CONF", "").strip():
        env.pop("PYTORCH_ALLOC_CONF", None)
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    env.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

log_path = run_dir / "train.log"
log_mode = "a" if ({resumed_from_drive!r} and log_path.is_file() and log_path.stat().st_size > 0) else "w"
rc = 1
try:
    with log_path.open(log_mode, encoding="utf-8") as lf:
        if log_mode == "a":
            lf.write("\\n[remote] === Resumed run from Drive checkpoint ===\\n")
        lf.write("[remote] Running: " + " ".join(shlex.quote(c) for c in cmd) + "\\n")
        lf.flush()
        p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
        rc = p.wait()
        lf.write(f"\\n[remote] Training exit code: {{rc}}\\n")
        lf.flush()

    if rc == 0 and eval_cmd.strip():
        expanded = eval_cmd.format(RUN_DIR=str(run_dir), CONFIG=config_path)
        with (run_dir / "eval.log").open("w", encoding="utf-8") as ef:
            ef.write("[remote] Running eval: " + expanded + "\\n")
            ef.flush()
            ep = subprocess.Popen(["bash", "-lc", expanded], stdout=ef, stderr=subprocess.STDOUT, env=env)
            erc = ep.wait()
            ef.write(f"\\n[remote] Eval exit code: {{erc}}\\n")
finally:
    meta = json.loads((run_dir / "run_meta.json").read_text())
    meta["finished_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    meta["exit_code"] = rc
    meta["status"] = "done" if rc == 0 else "failed"
    (run_dir / "run_meta.json").write_text(json.dumps(meta, indent=2))

    out_tar = f"/content/{{run_name}}_results.tar.gz"
    if pack_all:
        subprocess.run(["tar", "-czf", out_tar, "-C", "/content/runs", run_name], check=False)
    else:
        max_small_npz = 25 * 1024 * 1024
        files = [
            str(p.relative_to("/content/runs"))
            for p in run_dir.rglob("*")
            if p.is_file()
            and (
                p.suffix.lower() in {{".log", ".txt", ".json", ".csv", ".md"}}
                or (p.suffix.lower() == ".npz" and p.stat().st_size <= max_small_npz)
            )
        ]
        if files:
            subprocess.run(["tar", "-czf", out_tar, "-C", "/content/runs", *files], check=False)
    (run_dir / "train.done").write_text(str(rc))
""")

done_file = run_dir / "train.done"
if done_file.exists():
    done_file.unlink()

proc = subprocess.Popen(
    [sys.executable, str(wrapper)],
    stdin=subprocess.DEVNULL,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
    start_new_session=True,
)
(run_dir / "train.pid").write_text(str(proc.pid))
print(f"[remote] Detached training launched (pid={proc.pid}) | GPU: {gpu}", flush=True)
PYEOF

echo "[colab-remote] Bootstrapping code, datasets & detached training on '$SESSION' (timeout=${BOOTSTRAP_HARD_TIMEOUT}s)..."
if [[ -n "$DATASETS" || "$RESUME_SPECS" != "[]" ]]; then
  boot_rc=0
  for boot_attempt in 1 2 3; do
    if (( boot_attempt > 1 )); then
      echo "[colab-remote] Retrying bootstrap (${boot_attempt}/3) with refreshed Drive OAuth token..." >&2
      timeout 30 "$RCLONE" lsd "${REMOTE}:" >/dev/null 2>&1 || true
      ACCESS_TOKEN="$(read_rclone_access_token 0 1)"
    fi
    boot_rc=0
    exec_timeout="$(( BOOTSTRAP_HARD_TIMEOUT > 60 ? BOOTSTRAP_HARD_TIMEOUT - 30 : BOOTSTRAP_HARD_TIMEOUT ))"
    colab_exec_retry 1 "$BOOTSTRAP_HARD_TIMEOUT" --timeout "$exec_timeout" \
      --env "GDRIVE_ACCESS_TOKEN=${ACCESS_TOKEN}" \
      --env "STEPCOVNET_ARCHIVE_SPECS=${ARCHIVE_SPECS}" \
      --env "STEPCOVNET_RESUME_SPECS=${RESUME_SPECS}" \
      --env "STEPCOVNET_RESUME_FROM_DRIVE=${RESUME_FROM_DRIVE}" \
      --env "STEPCOVNET_RUN_NAME=${RUN_NAME}" \
      --env "STEPCOVNET_TRAIN_SCRIPT=${TRAIN_SCRIPT}" \
      --env "STEPCOVNET_CONFIG_PATH=${CONFIG_PATH}" \
      --env "STEPCOVNET_EXTRA_ARGS=${EXTRA_ARGS}" \
      --env "STEPCOVNET_EVAL_CMD=${EVAL_CMD}" \
      --env "STEPCOVNET_DOWNLOAD_ALL=${DOWNLOAD_ALL}" \
      --env "STEPCOVNET_REUSE_SESSION=${SESSION_REUSED}" \
      --env "STEPCOVNET_ALLOW_MISSING_DRUM_STEMS=${STEPCOVNET_ALLOW_MISSING_DRUM_STEMS:-}" \
      --env "STEPCOVNET_ALLOW_MISSING_CHROMA=${STEPCOVNET_ALLOW_MISSING_CHROMA:-}" \
      --env "STEPCOVNET_AUX_CACHE_MAX_GIB=${STEPCOVNET_AUX_CACHE_MAX_GIB:-64}" \
      --env "STEPCOVNET_BEAT_MERT_CACHE_MAX_GIB=${STEPCOVNET_BEAT_MERT_CACHE_MAX_GIB:-36}" \
      --env "STEPCOVNET_VAL_BEAT_MERT_CACHE_MAX_GIB=${STEPCOVNET_VAL_BEAT_MERT_CACHE_MAX_GIB:-24}" \
      --env "STEPCOVNET_POOLED_MMAP=${STEPCOVNET_POOLED_MMAP:-}" \
      --env "STEPCOVNET_POOLED_RAM_HEADROOM_GIB=${STEPCOVNET_POOLED_RAM_HEADROOM_GIB:-}" \
      --env "STEPCOVNET_DECIMATE_SSL=${DECIMATE_SSL}" \
      -f "$TMPD/bootstrap_and_start.py" || boot_rc=$?
    if [[ "$boot_rc" -eq 0 ]]; then
      break
    fi
    if [[ "$boot_rc" -eq 2 ]]; then
      echo "[colab-remote] ERROR: non-retryable remote preflight failure (rc=2)." >&2
      break
    fi
    if (( boot_attempt < 3 )); then
      sleep "${COLAB_RETRY_SLEEP_SEC:-5}"
    fi
  done
  if [[ "$boot_rc" -ne 0 ]]; then
    echo "[colab-remote] ERROR: bootstrap failed after 3 attempts (rc=${boot_rc})." >&2
    exit "$boot_rc"
  fi
else
  colab_exec_retry 3 240 --timeout 180 \
    --env "STEPCOVNET_ARCHIVE_SPECS=${ARCHIVE_SPECS}" \
    --env "STEPCOVNET_RESUME_SPECS=${RESUME_SPECS}" \
    --env "STEPCOVNET_RESUME_FROM_DRIVE=${RESUME_FROM_DRIVE}" \
    --env "STEPCOVNET_RUN_NAME=${RUN_NAME}" \
    --env "STEPCOVNET_TRAIN_SCRIPT=${TRAIN_SCRIPT}" \
    --env "STEPCOVNET_CONFIG_PATH=${CONFIG_PATH}" \
    --env "STEPCOVNET_EXTRA_ARGS=${EXTRA_ARGS}" \
    --env "STEPCOVNET_EVAL_CMD=${EVAL_CMD}" \
    --env "STEPCOVNET_DOWNLOAD_ALL=${DOWNLOAD_ALL}" \
    --env "STEPCOVNET_REUSE_SESSION=${SESSION_REUSED}" \
    --env "STEPCOVNET_ALLOW_MISSING_DRUM_STEMS=${STEPCOVNET_ALLOW_MISSING_DRUM_STEMS:-}" \
    --env "STEPCOVNET_ALLOW_MISSING_CHROMA=${STEPCOVNET_ALLOW_MISSING_CHROMA:-}" \
    --env "STEPCOVNET_AUX_CACHE_MAX_GIB=${STEPCOVNET_AUX_CACHE_MAX_GIB:-64}" \
    --env "STEPCOVNET_BEAT_MERT_CACHE_MAX_GIB=${STEPCOVNET_BEAT_MERT_CACHE_MAX_GIB:-36}" \
    --env "STEPCOVNET_VAL_BEAT_MERT_CACHE_MAX_GIB=${STEPCOVNET_VAL_BEAT_MERT_CACHE_MAX_GIB:-24}" \
    --env "STEPCOVNET_POOLED_MMAP=${STEPCOVNET_POOLED_MMAP:-}" \
    --env "STEPCOVNET_POOLED_RAM_HEADROOM_GIB=${STEPCOVNET_POOLED_RAM_HEADROOM_GIB:-}" \
    --env "STEPCOVNET_DECIMATE_SSL=${DECIMATE_SSL}" \
    -f "$TMPD/bootstrap_and_start.py"
fi
REMOTE_RUNNING="1"
else
  if [[ "$COLAB_STATE_CONFIG_EXPLICIT" == "0" ]]; then
    ATTACH_STATUS="$(timeout --kill-after=5 15 "$COLAB" "${COLAB_GLOBAL[@]}" status -s "$SESSION" 2>&1 || true)"
    if [[ "$ATTACH_STATUS" == *"not found"* || "$ATTACH_STATUS" == *"No active sessions"* ]]; then
      STOPPED="1"
      echo "[colab-remote] ERROR: Session '${SESSION}' not found in default colab state config '${COLAB_STATE_CONFIG}' (did you omit '--state-config <path>'?)." >&2
      exit 2
    fi
  fi
  echo "[colab-remote] Attaching to running job '${RUN_NAME}' on session '${SESSION}'..."
  REMOTE_RUNNING="1"
fi

# Shared resumable Drive upload helper (reused by mid-run checkpoint sync and final Step 6 archive).
cat > "$TMPD/upload_drive.py" <<'PYEOF'
import concurrent.futures, json, os, pathlib, sys, time, urllib.error, urllib.parse, urllib.request

token = os.environ.pop("GDRIVE_ACCESS_TOKEN")
folder_id = os.environ["STEPCOVNET_DRIVE_FOLDER_ID"]
run_name = os.environ["STEPCOVNET_RUN_NAME"]
mode = os.environ["STEPCOVNET_ARCHIVE_MODE"]
only_files_raw = os.environ.get("STEPCOVNET_ONLY_FILES", "").strip()
only_files = set(json.loads(only_files_raw)) if only_files_raw else None

run_dir = pathlib.Path("/content/runs") / run_name
LOG_EXTS = {".log", ".txt", ".json", ".csv", ".md"}
MODEL_EXTS = {".pt", ".pth", ".ckpt", ".safetensors", ".npz"}
MAX_SMALL_NPZ_BYTES = 25 * 1024 * 1024
CHECKPOINT_SYNC_NAMES = {
    "resume_state.pt",
    "backup_state.pt",
    "backup/resume.pt",
    "best_ema.pt",
    "best.pt",
    "best_slot_f1.pt",
    "train.log",
    "eval.log",
    "run_meta.json",
    "config.json",
}


def should_upload(p: pathlib.Path, rel: str | None = None) -> bool:
    if not p.is_file():
        return False
    if rel is None:
        rel = p.name
    name_l = p.name.lower()
    if ".tmp" in name_l or name_l.endswith(".part"):
        return False
    active_only = globals().get("only_files")
    if active_only is not None and rel not in active_only:
        return False
    if mode == "all":
        return True
    if mode == "checkpoints":
        if rel in CHECKPOINT_SYNC_NAMES:
            return True
        if "/" not in rel and p.suffix.lower() in MODEL_EXTS and name_l.startswith("best"):
            return True
        if "/" not in rel and name_l.startswith("eval_val_") and p.suffix.lower() == ".json":
            return True
        return False
    ext = p.suffix.lower()
    if ext in LOG_EXTS:
        return True
    if ext == ".npz" and p.stat().st_size <= MAX_SMALL_NPZ_BYTES:
        return True
    if "/" not in rel and ext in MODEL_EXTS and name_l.startswith("best"):
        return True
    return False


candidates: list[tuple[pathlib.Path, str]] = []
if run_dir.is_dir():
    for p in sorted(run_dir.iterdir()):
        rel = p.name
        if should_upload(p, rel):
            candidates.append((p, rel))
    backup_dir = run_dir / "backup"
    if backup_dir.is_dir():
        for p in sorted(backup_dir.iterdir()):
            rel = f"backup/{p.name}"
            if should_upload(p, rel):
                candidates.append((p, rel))

if not candidates:
    print(f"[remote] No matching files to archive in {run_dir}", flush=True)
    raise SystemExit(0)


def _check_401(exc: urllib.error.HTTPError, context: str = "") -> None:
    if exc.code == 401:
        suffix = f" {context}" if context else ""
        print(
            f"[remote] ERROR: Drive OAuth token expired/unauthorized (HTTP 401){suffix}",
            file=sys.stderr,
            flush=True,
        )
        raise SystemExit(41) from exc


def _list_folder(parent_id: str) -> tuple[dict[str, str], dict[str, str]]:
    q = urllib.parse.quote(f"'{parent_id}' in parents and trashed=false")
    list_req = urllib.request.Request(
        f"https://www.googleapis.com/drive/v3/files?q={q}&fields=files(id,name,mimeType)&pageSize=1000",
        headers={"Authorization": f"Bearer {token}"},
    )
    try:
        with urllib.request.urlopen(list_req, timeout=60) as resp:
            items = json.loads(resp.read().decode()).get("files", [])
    except urllib.error.HTTPError as exc:
        _check_401(exc, "listing folder")
        raise
    files_map: dict[str, str] = {}
    dirs_map: dict[str, str] = {}
    for it in items:
        if it.get("mimeType") == "application/vnd.google-apps.folder":
            dirs_map[it["name"]] = it["id"]
        else:
            files_map[it["name"]] = it["id"]
    return files_map, dirs_map


def _ensure_subfolder(parent_id: str, name: str, dirs_map: dict[str, str]) -> str:
    if name in dirs_map:
        return dirs_map[name]
    body = json.dumps(
        {
            "name": name,
            "mimeType": "application/vnd.google-apps.folder",
            "parents": [parent_id],
        }
    ).encode()
    req = urllib.request.Request(
        "https://www.googleapis.com/drive/v3/files?fields=id",
        data=body,
        method="POST",
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json; charset=UTF-8",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            fid = str(json.loads(resp.read().decode())["id"])
    except urllib.error.HTTPError as exc:
        _check_401(exc, f"creating folder {name}")
        raise
    dirs_map[name] = fid
    return fid


root_files, root_dirs = _list_folder(folder_id)
sub_cache: dict[str, tuple[str, dict[str, str]]] = {}
if any("/" in rel for _, rel in candidates):
    for _, rel in candidates:
        if "/" in rel:
            sub = rel.split("/", 1)[0]
            if sub not in sub_cache:
                sub_id = _ensure_subfolder(folder_id, sub, root_dirs)
                s_files, _ = _list_folder(sub_id)
                sub_cache[sub] = (sub_id, s_files)

CHUNK = 32 * 1024 * 1024


def _abort_resumable_session(session_uri: str) -> None:
    try:
        del_req = urllib.request.Request(session_uri, method="DELETE")
        with urllib.request.urlopen(del_req, timeout=15):
            pass
    except Exception:
        pass


def _upload_one(item: tuple[pathlib.Path, str]) -> bool:
    path, rel = item
    is_model = path.suffix.lower() in MODEL_EXTS
    if "/" in rel:
        sub, fname = rel.split("/", 1)
        parent_id, existing_map = sub_cache[sub]
    else:
        fname = rel
        parent_id, existing_map = folder_id, root_files
    t0 = time.time()
    with path.open("rb") as f:
        st_before = os.fstat(f.fileno())
        size = st_before.st_size
        fid = existing_map.get(fname)
        if fid:
            init_url = f"https://www.googleapis.com/upload/drive/v3/files/{fid}?uploadType=resumable"
            init_method = "PATCH"
            meta_body = json.dumps({"name": fname}).encode()
        else:
            init_url = "https://www.googleapis.com/upload/drive/v3/files?uploadType=resumable"
            init_method = "POST"
            meta_body = json.dumps({"name": fname, "parents": [parent_id]}).encode()

        init_req = urllib.request.Request(
            init_url,
            data=meta_body,
            method=init_method,
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json; charset=UTF-8",
                "X-Upload-Content-Length": str(size),
            },
        )
        try:
            with urllib.request.urlopen(init_req, timeout=60) as resp:
                session_uri = resp.headers["Location"]
        except urllib.error.HTTPError as exc:
            _check_401(exc, f"initializing upload for {rel}")
            raise

        if size == 0:
            if is_model:
                st_after = os.fstat(f.fileno())
                if (st_after.st_mtime_ns, st_after.st_size) != (st_before.st_mtime_ns, st_before.st_size):
                    _abort_resumable_session(session_uri)
                    if mode == "checkpoints":
                        print(
                            f"[remote] WARNING: {rel} mutated mid-read; skipping upload to avoid torn Drive backup",
                            file=sys.stderr,
                            flush=True,
                        )
                        return False
                    raise RuntimeError(f"{rel} mutated mid-read during final archive upload")
            put_req = urllib.request.Request(session_uri, data=b"", method="PUT", headers={"Content-Length": "0"})
            try:
                with urllib.request.urlopen(put_req, timeout=60):
                    pass
            except urllib.error.HTTPError as exc:
                _check_401(exc, f"uploading {rel}")
                raise
        else:
            offset = 0
            while offset < size:
                chunk = f.read(min(CHUNK, size - offset))
                if not chunk:
                    _abort_resumable_session(session_uri)
                    if mode == "checkpoints":
                        print(
                            f"[remote] WARNING: {rel} shrank mid-read ({offset}/{size} bytes); skipping upload to avoid torn Drive backup",
                            file=sys.stderr,
                            flush=True,
                        )
                        return False
                    raise RuntimeError(f"Short read while uploading {rel}: {offset}/{size} bytes")
                end = offset + len(chunk) - 1
                if is_model and end + 1 >= size:
                    st_after = os.fstat(f.fileno())
                    if (st_after.st_mtime_ns, st_after.st_size) != (st_before.st_mtime_ns, st_before.st_size):
                        _abort_resumable_session(session_uri)
                        if mode == "checkpoints":
                            print(
                                f"[remote] WARNING: {rel} mutated mid-read; skipping upload to avoid torn Drive backup",
                                file=sys.stderr,
                                flush=True,
                            )
                            return False
                        raise RuntimeError(f"{rel} mutated mid-read during final archive upload")
                put_req = urllib.request.Request(
                    session_uri,
                    data=chunk,
                    method="PUT",
                    headers={
                        "Content-Length": str(len(chunk)),
                        "Content-Range": f"bytes {offset}-{end}/{size}",
                    },
                )
                try:
                    with urllib.request.urlopen(put_req, timeout=120):
                        pass
                except urllib.error.HTTPError as exc:
                    if exc.code == 401:
                        print(
                            f"[remote] ERROR: Drive OAuth token expired/unauthorized (HTTP 401) uploading {rel}",
                            file=sys.stderr,
                            flush=True,
                        )
                        raise SystemExit(41) from exc
                    if exc.code != 308:
                        raise
                offset += len(chunk)

    dt = time.time() - t0
    mb = size / (1024 * 1024)
    print(f"[remote] Archived to Drive: {rel} ({mb:.1f} MiB in {dt:.1f}s)", flush=True)
    return True


skipped_mutated = False
with concurrent.futures.ThreadPoolExecutor(max_workers=min(3, len(candidates))) as pool:
    for fut in [pool.submit(_upload_one, item) for item in candidates]:
        if not fut.result():
            skipped_mutated = True
if skipped_mutated:
    raise SystemExit(42)
PYEOF

DRIVE_RUN_FOLDER_ID=""
ensure_drive_run_folder_id() {
  if [[ -n "$DRIVE_RUN_FOLDER_ID" ]]; then
    return 0
  fi
  if ! timeout 30 "$RCLONE" mkdir "${REMOTE}:${DRIVE_ROOT}/runs/${RUN_NAME}"; then
    return 1
  fi
  local RUNS_JSON_FILE="$TMPD/runs_lsjson.json"
  if ! timeout 30 "$RCLONE" lsjson --dirs-only "${REMOTE}:${DRIVE_ROOT}/runs" > "$RUNS_JSON_FILE"; then
    return 1
  fi
  DRIVE_RUN_FOLDER_ID="$(python3 - "$RUN_NAME" "$RUNS_JSON_FILE" <<'PYEOF'
import json, pathlib, sys
target = sys.argv[1]
data = json.loads(pathlib.Path(sys.argv[2]).read_text(encoding="utf-8"))
for it in data:
    if it.get("Name") == target:
        print(it["ID"], end="")
        raise SystemExit(0)
raise SystemExit(f"ERROR: Drive folder runs/{target} not found after mkdir")
PYEOF
)"
}

sync_run_to_drive() {
  local mode="$1"
  local only_files_json="${2:-}"
  local non_fatal="${3:-0}"
  if ! ensure_drive_run_folder_id; then
    if [[ "$non_fatal" == "1" ]]; then
      echo "[colab-remote] WARNING: Drive folder lookup failed during mid-run sync (non-fatal; training continues)." >&2
      return 1
    fi
    return 1
  fi
  local upload_token=""
  upload_token="$(read_rclone_access_token 1800)" || true
  if [[ -z "$upload_token" ]]; then
    echo "[colab-remote] WARNING: Empty Drive access token; refreshing..." >&2
    timeout 30 "$RCLONE" lsd "${REMOTE}:" >/dev/null 2>&1 || true
    upload_token="$(read_rclone_access_token 0 1)" || true
  fi
  local attempt rc
  for attempt in 1 2; do
    local -a env_args=(
      --env "GDRIVE_ACCESS_TOKEN=${upload_token}"
      --env "STEPCOVNET_DRIVE_FOLDER_ID=${DRIVE_RUN_FOLDER_ID}"
      --env "STEPCOVNET_RUN_NAME=${RUN_NAME}"
      --env "STEPCOVNET_ARCHIVE_MODE=${mode}"
    )
    if [[ -n "$only_files_json" ]]; then
      env_args+=(--env "STEPCOVNET_ONLY_FILES=${only_files_json}")
    fi
    local max_tries=3
    if [[ "$non_fatal" == "1" ]]; then
      max_tries=1
    fi
    rc=0
    colab_exec_retry "$max_tries" 660 --timeout 600 "${env_args[@]}" -f "$TMPD/upload_drive.py" || rc=$?
    if [[ "$rc" -eq 0 ]]; then
      return 0
    fi
    if [[ "$rc" -eq 41 && "$attempt" -eq 1 ]]; then
      echo "[colab-remote] Drive OAuth token returned 401; refreshing token and retrying upload..." >&2
      timeout 30 "$RCLONE" lsd "${REMOTE}:" >/dev/null 2>&1 || true
      upload_token="$(read_rclone_access_token 0 1)" || true
      continue
    fi
    if [[ "$rc" -eq 42 && "$non_fatal" == "1" ]]; then
      echo "[colab-remote] WARNING: Mid-run sync skipped mutated checkpoint file(s); will retry next interval." >&2
      return "$rc"
    fi
    if [[ "$non_fatal" == "1" ]]; then
      echo "[colab-remote] WARNING: Mid-run Drive checkpoint sync failed (rc=${rc}, non-fatal; training continues)." >&2
      return "$rc"
    fi
    return "$rc"
  done
  return 1
}

# Poll remote detached process, streaming concise epoch/eval lines (filtering \r progress-bar spam).
# TensorBoard tfevents sync to experiments/colab/<RUN_NAME>/tb/ (+ MyDrive live_tb/) only with --live-tb; final tfevents are always pulled once at completion.
cat > "$TMPD/poll_train.py" <<'PYEOF'
import glob, importlib.util, json, os, pathlib, re, tarfile

run_dir = pathlib.Path("/content/runs") / os.environ["STEPCOVNET_RUN_NAME"]
offset = int(os.environ.get("STEPCOVNET_LOG_OFFSET", "0"))
sync_tb = os.environ.get("STEPCOVNET_SYNC_TB", "0") == "1"
log_path = run_dir / "train.log"
done_path = run_dir / "train.done"
pid_path = run_dir / "train.pid"

PROGRESS_RE = re.compile(r"^\s*\d+/\d+\s+[━─=.\-|>]+")

new_offset = offset
out_lines = []
if log_path.is_file():
    size = log_path.stat().st_size
    if size > offset:
        with log_path.open("rb") as f:
            f.seek(offset)
            data = f.read(min(size - offset, 512 * 1024))
        new_offset = offset + len(data)
        text = data.decode("utf-8", errors="replace")
        for raw_line in text.splitlines():
            # Collapse carriage-return overwrites to final segment; drop mid-epoch step bars
            seg = raw_line.split("\r")[-1].strip()
            if not seg:
                continue
            if PROGRESS_RE.match(seg) and "val_loss" not in seg and "ms/step" in seg and "- val_" not in seg:
                continue
            out_lines.append(seg)

state = "running"
rc = None
if done_path.is_file():
    state = "done"
    rc = int(done_path.read_text().strip() or "1")
elif pid_path.is_file():
    pid = int(pid_path.read_text().strip() or "0")
    if pid > 0 and not pathlib.Path(f"/proc/{pid}").exists():
        state = "crashed"
        rc = 1

tb_count = 0
if sync_tb or state == "done":
    tb_files = sorted(glob.glob("/content/StepCOVNet/callbacks/**/*tfevents*", recursive=True))
    if tb_files:
        with tarfile.open("/content/_tb_sync.tar.gz", "w:gz") as tf:
            for f in tb_files:
                parts = f.split("/logs/")[-1].split("/", 1)
                arc = parts[1] if len(parts) > 1 else os.path.basename(f)
                tf.add(f, arcname=arc)
        tb_count = len(tb_files)

ckpt_snap = {}
if run_dir.is_dir():
    tracked_rels = [
        "resume_state.pt",
        "backup/resume.pt",
        "backup_state.pt",
        "best_ema.pt",
        "best.pt",
        "best_slot_f1.pt",
        "train.log",
        "config.json",
        "run_meta.json",
    ]
    for rel in tracked_rels:
        p = run_dir / rel
        if p.is_file():
            st = p.stat()
            ckpt_snap[rel] = [int(st.st_mtime_ns), int(st.st_size)]
    for p in run_dir.iterdir():
        if not p.is_file():
            continue
        nl = p.name.lower()
        if ".tmp" in nl or nl.endswith(".part"):
            continue
        if (nl.startswith("best") and p.suffix.lower() in {".pt", ".pth", ".ckpt", ".safetensors"}) or (
            nl.startswith("eval_val_") and p.suffix.lower() == ".json"
        ):
            st = p.stat()
            ckpt_snap[p.name] = [int(st.st_mtime_ns), int(st.st_size)]

print("__POLL_HEADER__" + json.dumps({"state": state, "rc": rc, "offset": new_offset, "tb": tb_count, "ckpts": ckpt_snap}))
ep2_marker = run_dir / ".ep2_perf_audited"
if state == "running" and log_path.is_file() and not ep2_marker.is_file():
    try:
        full_log = log_path.read_text(encoding="utf-8", errors="replace")
        if len(re.findall(r"^\[ep\s+\d+/", full_log, re.MULTILINE)) >= 2:
            audit_script = pathlib.Path("/content/StepCOVNet/scripts/audit_train_log_perf.py")
            if audit_script.is_file():
                spec = importlib.util.spec_from_file_location("_audit_perf", str(audit_script))
                if spec is not None and spec.loader is not None:
                    mod = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(mod)
                    rep = mod.audit_train_log_perf(log_path)
                    out_lines.append("[colab-remote] Ep-2 live audit: " + mod.format_perf_audit_line(rep))
            ep2_marker.write_text("1", encoding="utf-8")
    except Exception:
        pass
if out_lines:
    print("\n".join(out_lines), flush=True)
PYEOF

TB_LOCAL_DIR="${LOCAL_RUNS_DIR}/${RUN_NAME}/tb"
OFFSET_FILE="${LOCAL_RUNS_DIR}/${RUN_NAME}/.poll_offset"
mkdir -p "$TB_LOCAL_DIR"
LOG_OFFSET="0"
if [[ "$ATTACH_ONLY" == "1" && -f "$OFFSET_FILE" ]]; then
  LOG_OFFSET="$(cat "$OFFSET_FILE" 2>/dev/null || echo 0)"
fi
TRAIN_RC="1"
CONSEC_ERR="0"
POLL_TICK="0"
TB_DRIVE_ANNOUNCED="0"
LAST_SYNCED_CKPT_SNAP="{}"
LAST_SEEN_PT_SNAP="{}"
PT_ADVANCE_COUNT="0"
LAST_SYNC_ATTEMPT_TS="0"
SYNC_MIN_GAP_S="$SYNC_CHECKPOINTS_INTERVAL_S"
if (( 10#$SYNC_MIN_GAP_S > 60 )); then
  SYNC_MIN_GAP_S="60"
fi
while true; do
  if [[ "$MAX_POLL_SECONDS" -gt 0 ]]; then
    NOW_TS="$(date +%s)"
    if (( NOW_TS - SCRIPT_START_TS >= MAX_POLL_SECONDS )); then
      echo "$LOG_OFFSET" > "$OFFSET_FILE"
      STOPPED="1"
      if [[ -n "$COLAB_STATE_CONFIG" ]]; then
        ESCAPED_CFG="$(printf '%q' "$COLAB_STATE_CONFIG")"
        echo "[colab-remote] Wall window (${MAX_POLL_SECONDS}s) elapsed; training still running on '${SESSION}'. Re-attach with --attach --state-config ${ESCAPED_CFG}."
      else
        echo "[colab-remote] Wall window (${MAX_POLL_SECONDS}s) elapsed; training still running on '${SESSION}'. Re-attach with --attach."
      fi
      exit 75
    fi
  fi
  sleep "$POLL_INTERVAL"
  POLL_TICK=$((POLL_TICK + 1))
  DO_TB="0"
  if [[ "$LIVE_TB" == "1" ]] && (( POLL_TICK == 1 || POLL_TICK % 3 == 0 )); then
    DO_TB="1"
  fi
  POLL_OUT=""
  if POLL_OUT="$(timeout --kill-after=5 45 "$COLAB" "${COLAB_GLOBAL[@]}" exec -s "$SESSION" --timeout 30 \
    --env "STEPCOVNET_RUN_NAME=${RUN_NAME}" \
    --env "STEPCOVNET_LOG_OFFSET=${LOG_OFFSET}" \
    --env "STEPCOVNET_SYNC_TB=${DO_TB}" \
    -f "$TMPD/poll_train.py" 2>/dev/null)"; then
    CONSEC_ERR="0"
    HEADER_LINE="$(printf '%s\n' "$POLL_OUT" | grep '^__POLL_HEADER__' | tail -n 1 || true)"
    if [[ -n "$HEADER_LINE" ]]; then
      BODY="$(printf '%s\n' "$POLL_OUT" | grep -v '^__POLL_HEADER__' || true)"
      if [[ -n "$BODY" ]]; then
        printf '%s\n' "$BODY"
      fi
      PARSED="$(python3 - "$HEADER_LINE" <<'PYEOF'
import json, sys
obj = json.loads(sys.argv[1].removeprefix("__POLL_HEADER__"))
print(obj["state"], obj["offset"], "-" if obj["rc"] is None else obj["rc"], obj.get("tb", 0))
PYEOF
)"
      read -r P_STATE LOG_OFFSET P_RC P_TB <<< "$PARSED"
      echo "$LOG_OFFSET" > "$OFFSET_FILE"
      if [[ "${P_TB:-0}" -gt 0 ]]; then
        if timeout --kill-after=5 30 "$COLAB" "${COLAB_GLOBAL[@]}" download -s "$SESSION" /content/_tb_sync.tar.gz "$TMPD/_tb_sync.tar.gz" >/dev/null 2>&1; then
          python3 - "$TMPD/_tb_sync.tar.gz" "$TB_LOCAL_DIR" <<'PYEOF' 2>/dev/null || true
import pathlib, tarfile, sys
tar_path, dst_root = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
with tarfile.open(tar_path, "r:gz") as tf:
    for m in tf.getmembers():
        if not m.isfile():
            continue
        dst = dst_root / m.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        fobj = tf.extractfile(m)
        if fobj is None:
            continue
        data = fobj.read()
        # Append in-place (preserving inode) so live TensorBoard readers see updates!
        cur = dst.stat().st_size if dst.is_file() else 0
        if len(data) > cur:
            with dst.open("ab") as out:
                out.write(data[cur:])
        elif len(data) < cur:
            with dst.open("r+b") as out:
                out.write(data)
                out.truncate(len(data))
PYEOF
          rm -f "$TMPD/_tb_sync.tar.gz"
          if [[ "$LIVE_TB" == "1" ]]; then
            if timeout 25 "$RCLONE" copy "$TB_LOCAL_DIR" "${REMOTE}:${DRIVE_ROOT}/live_tb/${RUN_NAME}" >/dev/null 2>&1; then
              if [[ "$TB_DRIVE_ANNOUNCED" == "0" ]]; then
                echo "[colab-remote] Live TensorBoard syncing -> MyDrive/${DRIVE_ROOT}/live_tb/${RUN_NAME}/"
                TB_DRIVE_ANNOUNCED="1"
              fi
            fi
          fi
        fi
      fi
      if [[ "$P_STATE" == "done" ]]; then
        REMOTE_RUNNING="0"
        TRAIN_RC="${P_RC:-0}"
        rm -f "$OFFSET_FILE"
        echo "[colab-remote] Remote training completed with exit code ${TRAIN_RC}."
        break
      elif [[ "$P_STATE" == "crashed" ]]; then
        REMOTE_RUNNING="0"
        TRAIN_RC="1"
        echo "[colab-remote] ERROR: Remote runner process exited unexpectedly without train.done." >&2
        break
      fi
      if [[ "$SYNC_CHECKPOINTS_EVERY" -gt 0 && "$ARCHIVE_MODELS" != "none" ]]; then
        NOW_SYNC_TS="$(date +%s)"
        SYNC_FIELDS="$(python3 - "$HEADER_LINE" "$LAST_SYNCED_CKPT_SNAP" "$LAST_SEEN_PT_SNAP" "$PT_ADVANCE_COUNT" "$LAST_SYNC_ATTEMPT_TS" "$NOW_SYNC_TS" "$SYNC_CHECKPOINTS_EVERY" "$SYNC_CHECKPOINTS_INTERVAL_S" "$SYNC_MIN_GAP_S" <<'PYEOF'
import json, sys
hdr = json.loads(sys.argv[1].removeprefix("__POLL_HEADER__"))
cur = hdr.get("ckpts") or {}
synced = json.loads(sys.argv[2])
seen_pt = json.loads(sys.argv[3])
adv = int(sys.argv[4])
last_ts = int(sys.argv[5])
now_ts = int(sys.argv[6])
every = int(sys.argv[7])
interval_s = int(sys.argv[8])
min_gap_s = int(sys.argv[9])
pt_exts = (".pt", ".pth", ".ckpt", ".safetensors")
cur_pt = {k: v for k, v in cur.items() if k.lower().endswith(pt_exts)}
if cur_pt != seen_pt:
    if any(cur_pt.get(k) != seen_pt.get(k) for k in cur_pt):
        adv += 1
    seen_pt = cur_pt
changed = sorted(k for k, v in cur.items() if synced.get(k) != v)
has_pt_change = any(k.lower().endswith(pt_exts) for k in changed)
elapsed = now_ts - last_ts
do_sync = bool(changed) and (
    elapsed >= interval_s
    or (has_pt_change and adv >= every and elapsed >= min_gap_s)
)
print("1" if do_sync else "0")
print(json.dumps(seen_pt, separators=(",", ":")))
print(adv)
print(json.dumps(changed, separators=(",", ":")))
print(json.dumps(cur, separators=(",", ":")))
PYEOF
)"
        {
          read -r DO_CKPT_SYNC
          read -r LAST_SEEN_PT_SNAP
          read -r PT_ADVANCE_COUNT
          read -r CHANGED_JSON
          read -r CUR_CKPT_SNAP
        } <<< "$SYNC_FIELDS"
        if [[ "$DO_CKPT_SYNC" == "1" ]]; then
          LAST_SYNC_ATTEMPT_TS="$NOW_SYNC_TS"
          echo "[colab-remote] Mid-run Drive checkpoint sync: ${CHANGED_JSON}"
          if sync_run_to_drive "checkpoints" "$CHANGED_JSON" "1"; then
            LAST_SYNCED_CKPT_SNAP="$CUR_CKPT_SNAP"
            PT_ADVANCE_COUNT="0"
          fi
        fi
      fi
    fi
  else
    CONSEC_ERR=$((CONSEC_ERR + 1))
    echo "[colab-remote] Poll hiccup (${CONSEC_ERR}/15); remote training continues — retrying..." >&2
    if [[ "$CONSEC_ERR" -ge 15 ]]; then
      echo "[colab-remote] ERROR: Lost contact with Colab session '${SESSION}' after 15 retries." >&2
      exit 1
    fi
  fi
done

# 6. Archive best checkpoints + logs directly from Colab -> Google Drive (inside Google's network)
if [[ "$ARCHIVE_MODELS" != "none" ]]; then
  echo "[colab-remote] Archiving outputs (mode=${ARCHIVE_MODELS}) -> ${REMOTE}:${DRIVE_ROOT}/runs/${RUN_NAME}/ ..."
  sync_run_to_drive "$ARCHIVE_MODELS" "" "0"
  ARCHIVE_DONE="1"
else
  ARCHIVE_DONE="1"
fi

# 7. Download lightweight results locally into experiments/colab/<RUN_NAME>/
mkdir -p "$LOCAL_RUNS_DIR"
LOCAL_TAR="$TMPD/${RUN_NAME}_results.tar.gz"
echo "[colab-remote] Downloading results -> ${LOCAL_RUNS_DIR}/${RUN_NAME}/ ..."
timeout 120 "$COLAB" "${COLAB_GLOBAL[@]}" download -s "$SESSION" "/content/${RUN_NAME}_results.tar.gz" "$LOCAL_TAR"
tar -xzf "$LOCAL_TAR" -C "$LOCAL_RUNS_DIR"
echo "[colab-remote] Saved locally: ${LOCAL_RUNS_DIR}/${RUN_NAME}/"
ls -la "${LOCAL_RUNS_DIR}/${RUN_NAME}/"
if [[ -f "${LOCAL_RUNS_DIR}/${RUN_NAME}/train.log" && -f "${REPO_ROOT}/scripts/audit_train_log_perf.py" ]]; then
  python3 "${REPO_ROOT}/scripts/audit_train_log_perf.py" "${LOCAL_RUNS_DIR}/${RUN_NAME}/train.log" || true
fi

# 8. Stop VM unless --keep (or arm --idle-timeout auto-stop reaper)
if [[ "$KEEP_SESSION" == "0" ]]; then
  cancel_idle_reaper
  echo "[colab-remote] Stopping session '$SESSION'..."
  timeout 30 "$COLAB" "${COLAB_GLOBAL[@]}" stop -s "$SESSION" || true
  STOPPED="1"
elif (( IDLE_TIMEOUT_MIN > 0 )); then
  cancel_idle_reaper
  mkdir -p "$REAPER_DIR"
  REAPER_TOKEN="$(date +%s)_$$_${RANDOM}"
  printf '%s' "$REAPER_TOKEN" > "$REAPER_TOKEN_FILE"
  REAPER_PID="$(python3 - "$IDLE_TIMEOUT_MIN" "$REAPER_TOKEN" "$REAPER_TOKEN_FILE" "$REAPER_PID_FILE" "$REAPER_LOG_FILE" "$COLAB" "${COLAB_GLOBAL[@]}" stop -s "$SESSION" <<'PYEOF'
import os, pathlib, subprocess, sys

idle_min = int(sys.argv[1])
token = sys.argv[2]
token_file = sys.argv[3]
pid_file = sys.argv[4]
log_file = sys.argv[5]
stop_cmd = sys.argv[6:]

helper = """
import pathlib, subprocess, sys, time
idle_min = int(sys.argv[1])
token = sys.argv[2]
token_file = pathlib.Path(sys.argv[3])
pid_file = pathlib.Path(sys.argv[4])
stop_cmd = sys.argv[5:]
time.sleep(idle_min * 60)
try:
    if not token_file.is_file() or token_file.read_text(encoding="utf-8") != token:
        raise SystemExit(0)
    subprocess.run(["timeout", "30", *stop_cmd], check=False)
finally:
    try:
        if token_file.is_file() and token_file.read_text(encoding="utf-8") == token:
            token_file.unlink(missing_ok=True)
            pid_file.unlink(missing_ok=True)
    except OSError:
        pass
"""

with open(log_file, "ab") as lf:
    proc = subprocess.Popen(
        [sys.executable, "-c", helper, str(idle_min), token, token_file, pid_file, *stop_cmd],
        stdin=subprocess.DEVNULL,
        stdout=lf,
        stderr=subprocess.STDOUT,
        start_new_session=True,
        close_fds=True,
    )
pathlib.Path(pid_file).write_text(str(proc.pid), encoding="utf-8")
print(proc.pid)
PYEOF
)"
  echo "[colab-remote] Keeping session '$SESSION' warm; idle auto-stop armed for ${IDLE_TIMEOUT_MIN}m (pid=${REAPER_PID}, auto-cancels if reused)."
fi

exit "$TRAIN_RC"
}

main "$@"
