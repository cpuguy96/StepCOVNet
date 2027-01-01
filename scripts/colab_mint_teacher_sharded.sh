#!/usr/bin/env bash
# Shard multi-teacher Stage-2 KD minting across Colab GPU/TPU tiers
# (e.g. --lanes L4,V5E1 or --lanes V5E1; V5E1 is for non-RNN models only)
# and merge full-distribution shards locally.
set -euo pipefail

main() {

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

find_bin() {
  local name="$1"
  local alt="$HOME/.local/bin/$name"
  if command -v "$name" >/dev/null 2>&1; then
    command -v "$name"
  elif [[ -x "$alt" ]]; then
    echo "$alt"
  else
    echo "ERROR: '$name' not found in PATH or $alt" >&2
    exit 1
  fi
}

PYTHON_BIN="python3"
if [[ -x "/home/cpuguy/stepcovnet-venv-wsl/bin/python" ]]; then
  PYTHON_BIN="/home/cpuguy/stepcovnet-venv-wsl/bin/python"
elif [[ -n "${VIRTUAL_ENV:-}" && -x "$VIRTUAL_ENV/bin/python" ]]; then
  PYTHON_BIN="$VIRTUAL_ENV/bin/python"
fi

if [[ -z "${DISPLAY:-}" && -z "${DBUS_SESSION_BUS_ADDRESS:-}" ]]; then
  export PYTHON_KEYRING_BACKEND="${PYTHON_KEYRING_BACKEND:-keyrings.alt.file.PlaintextKeyring}"
fi

MANIFEST=""
LANES="L4,T4"
OUTPUT=""
OUTPUT_JSON=""
BATCH_SIZE="32"
DDCL_BATCH_SIZE="1024"
DDCL_TARGET_STEPS="0"
TOP_K="64"
SESSION_PREFIX="kdshard"
LOG_DIR=""
SHARD_DIR=""
RESUME_SHARDS="0"
KEEP_SHARDS="0"
KEEP_SESSIONS="0"
REUSE_SESSIONS="0"
REMOTE="${COLAB_RCLONE_REMOTE:-gdrive}"
DRIVE_ROOT="${COLAB_DRIVE_ROOT:-StepCOVNet}"
COLAB_STATE_DIR="${COLAB_STATE_DIR:-$HOME/.cache/stepcovnet/colab_sessions}"
COLAB_STATE_DIR_NORM="$COLAB_STATE_DIR"
case "$COLAB_STATE_DIR_NORM" in
  "~") COLAB_STATE_DIR_NORM="$HOME" ;;
  "~/"*) COLAB_STATE_DIR_NORM="$HOME/${COLAB_STATE_DIR_NORM#'~/'}" ;;
esac
while [[ "$COLAB_STATE_DIR_NORM" != "/" && "$COLAB_STATE_DIR_NORM" == */ ]]; do
  COLAB_STATE_DIR_NORM="${COLAB_STATE_DIR_NORM%/}"
done

usage() {
  cat <<'EOF'
Usage:
  bash scripts/colab_mint_teacher_sharded.sh \
    --manifest <manifest.json> \
    --output <output.npz> \
    [--output-json <summary.json>] \
    [--lanes L4,T4|V5E1] \
    [--batch-size 32] [--ddcl-batch-size 1024] [--ddcl-target-steps 0] \
    [--top-k 64] [--session-prefix kdshard] [--log-dir <dir>] \
    [--shard-dir <dir>] [--resume] [--keep-shards] \
    [--keep] [--reuse-session]

Manifest JSON schema:
  {
    "dataset_config": "configs/stage2/...json",
    "archives": ["final_data__meta.tar", ...],
    "checkpoints": [
      {"rel_path": "run_dir/best.pt", "weight": 0.1858, "cost": 1.0, "audio_radius": 7}
    ]
  }
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --manifest) MANIFEST="$2"; shift 2 ;;
    --lanes) LANES="$2"; shift 2 ;;
    --output) OUTPUT="$2"; shift 2 ;;
    --output-json) OUTPUT_JSON="$2"; shift 2 ;;
    --batch-size) BATCH_SIZE="$2"; shift 2 ;;
    --ddcl-batch-size) DDCL_BATCH_SIZE="$2"; shift 2 ;;
    --ddcl-target-steps) DDCL_TARGET_STEPS="$2"; shift 2 ;;
    --top-k) TOP_K="$2"; shift 2 ;;
    --session-prefix) SESSION_PREFIX="$2"; shift 2 ;;
    --log-dir) LOG_DIR="$2"; shift 2 ;;
    --shard-dir) SHARD_DIR="$2"; shift 2 ;;
    --resume) RESUME_SHARDS="1"; shift ;;
    --keep-shards) KEEP_SHARDS="1"; shift ;;
    --keep) KEEP_SESSIONS="1"; shift ;;
    --reuse-session) REUSE_SESSIONS="1"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "ERROR: unknown option '$1'" >&2; usage; exit 1 ;;
  esac
done

if [[ -z "$MANIFEST" || -z "$OUTPUT" ]]; then
  echo "ERROR: --manifest and --output are required." >&2
  usage
  exit 1
fi
if [[ ! -f "$MANIFEST" ]]; then
  echo "ERROR: manifest not found: $MANIFEST" >&2
  exit 1
fi
if [[ ! "$SESSION_PREFIX" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then
  echo "ERROR: --session-prefix must match ^[A-Za-z0-9][A-Za-z0-9._-]*$ (got '$SESSION_PREFIX')." >&2
  exit 1
fi
for _num_name in BATCH_SIZE DDCL_BATCH_SIZE DDCL_TARGET_STEPS TOP_K; do
  _num_val="${!_num_name}"
  if [[ ! "$_num_val" =~ ^(0|[1-9][0-9]*)$ ]]; then
    echo "ERROR: ${_num_name} must be a non-negative base-10 integer (got '${_num_val}')." >&2
    exit 1
  fi
done
COLAB="$(find_bin colab)"
RCLONE="$(find_bin rclone)"
if [[ -n "$LOG_DIR" ]]; then
  mkdir -p "$LOG_DIR"
fi
if [[ -z "$SHARD_DIR" ]]; then
  SHARD_DIR="${OUTPUT%.npz}_shards"
fi
"$PYTHON_BIN" - "$SHARD_DIR" "$OUTPUT" "$OUTPUT_JSON" "$HOME" "$REPO_ROOT" <<'PYEOF'
import os, pathlib, sys

shard_raw, out_raw, out_json_raw, home_raw, repo_raw = sys.argv[1:6]
if not shard_raw or shard_raw in {".", "..", "/"}:
    raise SystemExit(f"ERROR: unsafe --shard-dir '{shard_raw}'.")
shard_p = pathlib.Path(os.path.realpath(shard_raw))
if shard_p == pathlib.Path(shard_p.anchor):
    raise SystemExit(f"ERROR: --shard-dir cannot be filesystem root '{shard_raw}'.")
for label, forbidden in (
    ("HOME", pathlib.Path(os.path.realpath(home_raw))),
    ("REPO_ROOT", pathlib.Path(os.path.realpath(repo_raw))),
):
    if shard_p == forbidden:
        raise SystemExit(f"ERROR: --shard-dir cannot be {label} ('{shard_p}').")
for target_raw, label in ((out_raw, "--output"), (out_json_raw, "--output-json")):
    if not target_raw:
        continue
    target_p = pathlib.Path(os.path.realpath(target_raw))
    if shard_p == target_p or shard_p in target_p.parents:
        raise SystemExit(
            f"ERROR: --shard-dir ('{shard_p}') cannot equal or be an ancestor of {label} ('{target_p}')."
        )
PYEOF
mkdir -p "$SHARD_DIR"

T_ALL_START="$(date +%s)"
PIDS=()
TMPD="$(mktemp -d)"
SPAWNED_SESSIONS_FILE="$TMPD/spawned_sessions.txt"
: > "$SPAWNED_SESSIONS_FILE"
cleanup_root() {
  local pid cfg sess
  for pid in "${PIDS[@]:-}"; do
    if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
      kill "$pid" 2>/dev/null || true
    fi
  done
  for pid in "${PIDS[@]:-}"; do
    if [[ -n "$pid" ]]; then
      wait "$pid" 2>/dev/null || true
    fi
  done
  if [[ "$KEEP_SESSIONS" != "1" && -f "$SPAWNED_SESSIONS_FILE" ]]; then
    while IFS= read -r sess; do
      [[ -n "$sess" ]] || continue
      for cfg in "${COLAB_STATE_DIR_NORM}/${sess}.json" "/tmp/colab_${sess}.json"; do
        [[ -f "$cfg" ]] || continue
        "$COLAB" --auth oauth2 --config "$cfg" stop -s "$sess" >/dev/null 2>&1 || true
        rm -f "$cfg"
      done
    done < "$SPAWNED_SESSIONS_FILE"
  fi
  rm -rf "$TMPD"
}
trap cleanup_root EXIT INT TERM

refresh_access_token() {
  local min_ttl_sec="${COLAB_MIN_TOKEN_TTL_SEC:-1800}"
  "$RCLONE" lsd "${REMOTE}:${DRIVE_ROOT}" >/dev/null
  "$PYTHON_BIN" - "$REMOTE" "$RCLONE" "$TMPD" "$min_ttl_sec" <<'PYEOF'
import configparser, datetime, json, os, pathlib, re, subprocess, sys
remote, rclone_bin, tmpd, min_ttl_sec = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
conf = pathlib.Path.home() / ".config" / "rclone" / "rclone.conf"
if not conf.is_file():
    dump = subprocess.check_output([rclone_bin, "config", "dump"], text=True)
    print(json.loads(json.loads(dump)[remote]["token"])["access_token"], end="")
    sys.exit(0)
c = configparser.ConfigParser()
c.read(conf)
tok = json.loads(c[remote]["token"])
access_token = str(tok.get("access_token", ""))
expiry_raw = str(tok.get("expiry", "")).strip()
needs_refresh = False
if expiry_raw:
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
            check=False,
        )
        if res.returncode == 0:
            c2 = configparser.ConfigParser()
            c2.read(tmp_conf)
            refreshed = str(json.loads(c2[remote]["token"]).get("access_token", ""))
            if refreshed:
                access_token = refreshed
    except OSError:
        pass
print(access_token, end="")
PYEOF
}

ACCESS_TOKEN="$(refresh_access_token)"

DATA_JSON="$TMPD/data_archives.json"
RUNS_JSON="$TMPD/runs_pt.json"
"$RCLONE" lsjson "${REMOTE}:${DRIVE_ROOT}/data_archives" > "$DATA_JSON"
"$RCLONE" lsjson --files-only -R --include="*.pt" "${REMOTE}:${DRIVE_ROOT}/runs" > "$RUNS_JSON"

CODE_TAR="$TMPD/code.tar.gz"
tar -czf "$CODE_TAR" -C "$REPO_ROOT" \
  --exclude='__pycache__' \
  --exclude='*.pyc' \
  --exclude='*.pyo' \
  --exclude='.DS_Store' \
  --exclude='*.egg-info' \
  pyproject.toml src scripts configs

PLAN_JSON="$TMPD/shard_plan.json"
"$PYTHON_BIN" - "$MANIFEST" "$LANES" "$DATA_JSON" "$RUNS_JSON" "$PLAN_JSON" <<'PYEOF'
import json, sys

manifest = json.load(open(sys.argv[1], encoding="utf-8"))
lanes = [x.strip().upper() for x in sys.argv[2].split(",") if x.strip()]
valid_lanes = {"L4", "T4", "A100", "V5E1"}
if not lanes:
    raise SystemExit("ERROR: --lanes must specify at least one valid accelerator lane.")
for lane in lanes:
    if lane not in valid_lanes:
        raise SystemExit(f"Unsupported lane {lane!r}; expected one of {sorted(valid_lanes)}")
if len(lanes) != len(set(lanes)):
    raise SystemExit(f"Duplicate lane in {lanes} (note: Colab typically allows 1 active variant=GPU session across L4/T4/A100 and 1 concurrent variant=TPU V5E1)")

speed_weight = {"A100": 2.0, "V5E1": 1.8, "L4": 1.0, "T4": 0.55}
data_items = {x["Name"]: x for x in json.load(open(sys.argv[3], encoding="utf-8"))}
runs_items = {x["Path"]: x for x in json.load(open(sys.argv[4], encoding="utf-8"))}

archives = [
    {
        "name": a,
        "id": data_items[a]["ID"],
        "size": int(data_items[a]["Size"]),
        "mtime": str(data_items[a].get("ModTime", "")),
    }
    for a in manifest["archives"]
]

shards = [{"lane": lane, "load": 0.0, "checkpoints": []} for lane in lanes]
ckpts = list(manifest["checkpoints"])
# Sort same-radius groups together, largest estimated cost first for balanced greedy assignment.
ckpts.sort(key=lambda c: (-int(c.get("audio_radius", -1)), -float(c.get("cost", 1.0))))
def _is_rnn_ckpt(item):
    if item.get("tpu_ok") is False:
        return True
    rel_l = str(item.get("rel_path", "")).lower()
    return any(tok in rel_l for tok in ("ddcl", "ddc_lstm", "ddc-lstm", "lstm", "bigru", "bi_gru", "gru", "rnn"))

gpu_lane_indices = [i for i, s in enumerate(shards) if s["lane"] != "V5E1"]
for item in ckpts:
    rel = item["rel_path"]
    if rel not in runs_items:
        raise SystemExit(f"Checkpoint not found on Drive runs/: {rel}")
    cost = float(item.get("cost", 1.0))
    if _is_rnn_ckpt(item):
        if not gpu_lane_indices:
            raise SystemExit(
                f"Checkpoint '{rel}' is an RNN/DDCL model and cannot be routed to TPU V5E1; include a GPU lane (L4/T4/A100)."
            )
        candidate_indices = gpu_lane_indices
    else:
        candidate_indices = list(range(len(shards)))
    best_i = min(
        candidate_indices,
        key=lambda i: (shards[i]["load"] + cost) / speed_weight[shards[i]["lane"]],
    )
    shards[best_i]["load"] += cost
    shards[best_i]["checkpoints"].append(
        {
            "rel_path": rel,
            "weight": float(item["weight"]),
            "id": runs_items[rel]["ID"],
            "size": int(runs_items[rel]["Size"]),
        }
    )

non_empty = [s for s in shards if s["checkpoints"]]
plan = {
    "dataset_config": manifest["dataset_config"],
    "archives": archives,
    "shards": non_empty,
}
with open(sys.argv[5], "w", encoding="utf-8") as handle:
    json.dump(plan, handle, indent=2)
print(
    "[sharded-kd] Plan:",
    ", ".join(f"{s['lane']}:{len(s['checkpoints'])}ckpts(load={s['load']:.2f})" for s in non_empty),
    flush=True,
)
PYEOF

run_lane_shard() {
  local shard_idx="$1"
  local lane="$2"
  local shard_hash="$3"
  local shard_npz="${SHARD_DIR}/shard_${shard_idx}.npz"
  local shard_json="${SHARD_DIR}/shard_${shard_idx}.json"
  local shard_meta="${SHARD_DIR}/shard_${shard_idx}.meta.json"
  local session="${SESSION_PREFIX}-${lane,,}"
  mkdir -p "$COLAB_STATE_DIR_NORM"
  local state_cfg="${COLAB_STATE_DIR_NORM}/${session}.json"
  local colab_cmd=("$COLAB" --auth oauth2 --config "$state_cfg")
  local lane_manifest="$TMPD/manifest_${shard_idx}.json"

  local tmp_npz="${shard_npz}.tmp.${BASHPID:-$$}"
  local tmp_json="${shard_json}.tmp.${BASHPID:-$$}"
  local tmp_meta="${shard_meta}.tmp.${BASHPID:-$$}"
  local lane_ok=0

  cleanup_lane() {
    local rc=$?
    trap - EXIT INT TERM
    if [[ "$rc" -eq 0 && "$lane_ok" != "1" ]]; then
      rc=1
    fi
    rm -f "$tmp_npz" "$tmp_json" "$tmp_meta"
    if [[ "$KEEP_SESSIONS" != "1" ]]; then
      "${colab_cmd[@]}" stop -s "$session" >/dev/null 2>&1 || true
      rm -f "$state_cfg"
    else
      echo "[sharded-kd][$lane] Keeping warm session '$session' (--keep; reuse with --reuse-session or stop with: $COLAB --auth oauth2 --config $state_cfg stop -s $session)"
    fi
    exit "$rc"
  }
  trap cleanup_lane EXIT INT TERM

  "$PYTHON_BIN" - "$PLAN_JSON" "$shard_idx" "$lane_manifest" <<'PYEOF'
import json, sys
plan = json.load(open(sys.argv[1], encoding="utf-8"))
shard = plan["shards"][int(sys.argv[2])]
out = {
    "dataset_config": plan["dataset_config"],
    "archives": plan["archives"],
    "checkpoints": shard["checkpoints"],
}
with open(sys.argv[3], "w", encoding="utf-8") as handle:
    json.dump(out, handle, indent=2)
PYEOF

  local t_lane_start t_setup_end t_compute_end t_dl_end
  t_lane_start="$(date +%s)"
  local lane_log=""
  if [[ -n "$LOG_DIR" ]]; then
    lane_log="$LOG_DIR/shard_${shard_idx}_${lane,,}.log"
    : > "$lane_log"
  fi

  local new_args=()
  local lane_device="cuda"
  local lane_lazy_cache="64"
  local lane_ddcl_bs="$DDCL_BATCH_SIZE"
  if [[ "$lane" == "V5E1" ]]; then
    new_args=(new -s "$session" --tpu V5E1)
    lane_device="tpu"
    if (( 10#$lane_ddcl_bs > 128 )); then
      lane_ddcl_bs="128"
    fi
  else
    new_args=(new -s "$session" --gpu "$lane")
    if [[ "$lane" == "T4" ]]; then
      new_args+=(--high-mem)
    fi
  fi
  if [[ "$REUSE_SESSIONS" == "1" ]]; then
    echo "[sharded-kd][$lane] Reusing existing warm session '$session' (--reuse-session)..."
  else
    echo "[sharded-kd][$lane] Provisioning '$session'..."
    local prov_ok=0
    local attempt
    for attempt in 1 2; do
      if timeout 240 "${colab_cmd[@]}" "${new_args[@]}"; then
        prov_ok=1
        break
      fi
      if [[ "$attempt" -lt 2 ]]; then
        local retry_sleep_s="${COLAB_MINT_RETRY_SLEEP_S-20}"
        if [[ ! "$retry_sleep_s" =~ ^[0-9]+$ ]]; then
          echo "[sharded-kd][$lane] WARN: invalid COLAB_MINT_RETRY_SLEEP_S='${retry_sleep_s}', defaulting to 20s" >&2
          retry_sleep_s=20
        fi
        echo "[sharded-kd][$lane] Provisioning attempt $attempt/2 failed; retrying in ${retry_sleep_s}s..." >&2
        if [[ ! "$retry_sleep_s" =~ ^0+$ ]]; then
          sleep "$retry_sleep_s"
        fi
      fi
    done
    if [[ "$prov_ok" -ne 1 ]]; then
      exit 1
    fi
  fi
  timeout 120 "${colab_cmd[@]}" upload -s "$session" "$CODE_TAR" /content/code.tar.gz
  timeout 60 "${colab_cmd[@]}" upload -s "$session" "$lane_manifest" /content/manifest.json

  local setup_py="$TMPD/setup_${shard_idx}.py"
  cat > "$setup_py" <<'PYEOF'
import concurrent.futures, json, math, os, pathlib, shlex, shutil, subprocess, time, urllib.request

work = pathlib.Path("/content/StepCOVNet")
work.mkdir(parents=True, exist_ok=True)
for sub in ("src", "scripts", "configs"):
    p = work / sub
    if p.exists():
        shutil.rmtree(p)
subprocess.run(["tar", "-xzf", "/content/code.tar.gz", "-C", str(work)], check=True)
subprocess.run(["pip", "install", "-q", "-e", str(work), "--no-deps"], check=True)

token = os.environ.get("GDRIVE_ACCESS_TOKEN", "")
assert token, "GDRIVE_ACCESS_TOKEN missing"
manifest = json.load(open("/content/manifest.json", encoding="utf-8"))
data_dir = work / "data"
data_dir.mkdir(parents=True, exist_ok=True)
runs_dir = pathlib.Path("/content/runs")
runs_dir.mkdir(parents=True, exist_ok=True)

range_threshold = 64 * 1024 * 1024
range_chunk = 32 * 1024 * 1024
max_workers = max(1, int(os.environ.get("COLAB_RANGE_WORKERS", "8")))
max_inflight = max(max_workers, int(os.environ.get("COLAB_RANGE_INFLIGHT", "12")))

def _maybe_log(name, total, size, t_start, last_log, interval_s=30.0):
    now = time.monotonic()
    if now - last_log < interval_s:
        return last_log
    mb = total / (1024 * 1024)
    rate = mb / max(now - t_start, 0.1)
    if size > 0:
        pct = min(100.0, 100.0 * total / size)
        print(f"[remote]   ... {name}: {mb:.0f}/{size/(1024*1024):.0f} MiB ({pct:.0f}%, {rate:.1f} MiB/s)", flush=True)
    else:
        print(f"[remote]   ... {name}: {mb:.0f} MiB ({rate:.1f} MiB/s)", flush=True)
    return now

def _download_range(url, start, end):
    last_err = None
    for attempt in range(4):
        try:
            req = urllib.request.Request(
                url,
                headers={"Authorization": f"Bearer {token}", "Range": f"bytes={start}-{end}"},
            )
            with urllib.request.urlopen(req, timeout=120) as resp:
                if getattr(resp, "status", 206) != 206:
                    raise RuntimeError(f"Expected 206, got {getattr(resp, 'status', None)}")
                return start, resp.read()
        except Exception as exc:
            last_err = exc
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Range {start}-{end} failed: {last_err}")

def _stream_single(url, tar_proc, name, size):
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
    total = 0
    t0 = time.monotonic()
    last_log = t0
    with urllib.request.urlopen(req, timeout=180) as resp:
        while True:
            chunk = resp.read(4 * 1024 * 1024)
            if not chunk:
                break
            tar_proc.stdin.write(chunk)
            total += len(chunk)
            last_log = _maybe_log(name, total, size, t0, last_log)
    return total

def _stream_range(url, size, tar_proc, name, workers=None):
    eff_w = max(1, int(workers or max_workers))
    eff_in = max(eff_w, min(max_inflight, eff_w + 2))
    ranges = [(off, min(off + range_chunk - 1, size - 1)) for off in range(0, size, range_chunk)]
    total = 0
    t0 = time.monotonic()
    last_log = t0
    next_submit = 0
    next_write = 0
    in_flight = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=eff_w) as pool:
        while next_submit < len(ranges) and len(in_flight) < eff_in:
            s, e = ranges[next_submit]
            in_flight[next_submit] = pool.submit(_download_range, url, s, e)
            next_submit += 1
        while next_write < len(ranges):
            _, data = in_flight.pop(next_write).result()
            while next_submit < len(ranges) and len(in_flight) < eff_in:
                s, e = ranges[next_submit]
                in_flight[next_submit] = pool.submit(_download_range, url, s, e)
                next_submit += 1
            tar_proc.stdin.write(data)
            total += len(data)
            last_log = _maybe_log(name, total, size, t0, last_log)
            next_write += 1
    return total

archive_workers = max(1, int(os.environ.get("COLAB_ARCHIVE_WORKERS", "3")))

def _archive_sig(item):
    fid = str(item.get("id", ""))
    size = int(item.get("size", -1))
    mtime = str(item.get("mtime", ""))
    return f"{fid}:{size}:{mtime}" if mtime else f"{fid}:{size}"

def _unpack_one(item, range_w):
    name = str(item["name"])
    stem = name[:-4] if name.endswith(".tar") else name
    size = int(item.get("size", -1))
    sig = _archive_sig(item)
    mrk = data_dir / f".unpacked_{stem}"
    if mrk.is_file() and mrk.read_text(encoding="utf-8").strip() in {sig, str(size)}:
        print(f"[remote] Archive {stem} already unpacked on SSD.", flush=True)
        return
    url = f"https://www.googleapis.com/drive/v3/files/{item['id']}?alt=media"
    t0 = time.monotonic()
    print(f"[remote] Streaming {name} ({size/(1024*1024):.1f} MiB)...", flush=True)
    proc = subprocess.Popen(["tar", "-xf", "-", "-C", str(data_dir)], stdin=subprocess.PIPE)
    assert proc.stdin is not None
    if size >= range_threshold:
        try:
            total = _stream_range(url, size, proc, name, workers=range_w)
        except Exception as exc:
            print(f"[remote] Range stream failed for {name} ({exc}); falling back to single stream...", flush=True)
            proc.stdin.close()
            proc.wait()
            proc = subprocess.Popen(["tar", "-xf", "-", "-C", str(data_dir)], stdin=subprocess.PIPE)
            assert proc.stdin is not None
            total = _stream_single(url, proc, name, size)
    else:
        total = _stream_single(url, proc, name, size)
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Failed archive {name}: tar={rc}")
    mrk.write_text(sig + "\n", encoding="utf-8")
    dt = time.monotonic() - t0
    mb = total / (1024 * 1024)
    print(f"[remote] Unpacked {name} ({mb:.1f} MiB in {dt:.1f}s = {mb/max(dt,0.1):.1f} MiB/s)", flush=True)

arch_list = list(manifest["archives"])
wave_non_meta = [it for it in arch_list if not str(it["name"]).replace(".tar", "").endswith("__meta")]
wave_meta = [it for it in arch_list if str(it["name"]).replace(".tar", "").endswith("__meta")]
for wave in (wave_non_meta, wave_meta):
    if not wave:
        continue
    par = min(archive_workers, len(wave))
    if par <= 1:
        for item in wave:
            _unpack_one(item, max_workers)
    else:
        per_w = max(3, max_workers // par)
        with concurrent.futures.ThreadPoolExecutor(max_workers=par) as arch_pool:
            for fut in [arch_pool.submit(_unpack_one, item, per_w) for item in wave]:
                fut.result()

def fetch_ckpt(item):
    dst = runs_dir / item["rel_path"]
    dst.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://www.googleapis.com/drive/v3/files/{item['id']}?alt=media"
    subprocess.run(
        ["curl", "-fsSL", "--retry", "5", "--retry-delay", "3", "-H", f"Authorization: Bearer {token}", "-o", str(dst), url],
        check=True,
    )

with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
    list(ex.map(fetch_ckpt, manifest["checkpoints"]))

ckpts = [f"/content/runs/{c['rel_path']}" for c in manifest["checkpoints"]]
weights = [str(c["weight"]) for c in manifest["checkpoints"]]
cmd = [
    "python3", "-u", "scripts/cache_selection_teacher_logits.py",
    "--checkpoints", *ckpts,
    "--weights", *weights,
    "--blend_mode", "probs",
    "--k4_tta",
    "--split", "train",
    "--top_k", "__SHARD_TOP_K__",
    "--temperature", "1.0",
    "--device", "__LANE_DEVICE__",
    "--batch_size", "__BATCH_SIZE__",
    "--ddcl_batch_size", "__DDCL_BATCH_SIZE__",
    "--ddcl_target_steps", "__DDCL_TARGET_STEPS__",
    "--lazy_audio_cache_size", "__LANE_LAZY_CACHE__",
    "--dataset_config", manifest["dataset_config"],
    "--output", "/content/shard.npz",
    "--output_json", "/content/shard.json",
]
worker_env = os.environ.copy()
worker_env.pop("GDRIVE_ACCESS_TOKEN", None)
worker_env["PYTHONUNBUFFERED"] = "1"
worker_env["STEPCOVNET_NO_WSL"] = "1"
aux_cache_dir = work / "data" / "selection_aux_cache" / "v1"
if aux_cache_dir.is_dir() and not worker_env.get("STEPCOVNET_AUX_CACHE_DIR", "").strip():
    worker_env["STEPCOVNET_AUX_CACHE_DIR"] = str(aux_cache_dir)
_aux_max_raw = worker_env.get("STEPCOVNET_AUX_CACHE_MAX_GIB", "").strip()
try:
    _aux_max_val = float(_aux_max_raw)
except ValueError:
    _aux_max_val = float("nan")
if not (math.isfinite(_aux_max_val) and _aux_max_val > 0.0):
    worker_env["STEPCOVNET_AUX_CACHE_MAX_GIB"] = "64"
for _opt_k in ("STEPCOVNET_AUX_CACHE_DIR", "STEPCOVNET_POOLED_MMAP", "STEPCOVNET_POOLED_RAM_HEADROOM_GIB", "XLA_PERSISTENT_CACHE_PATH"):
    if not worker_env.get(_opt_k, "").strip():
        worker_env.pop(_opt_k, None)
if "__LANE_DEVICE__" == "tpu":
    xla_cache_dir = worker_env.setdefault("XLA_PERSISTENT_CACHE_PATH", "/content/xla_cache")
    os.makedirs(xla_cache_dir, exist_ok=True)
    worker_env.setdefault("STEPCOVNET_MOTIF_V3_CACHE_MB", "256")
    worker_env.setdefault("STEPCOVNET_AUX_CACHE_MB", "256")
wrap = "set -o pipefail; " + " ".join(shlex.quote(x) for x in cmd) + " > /content/shard.log 2>&1; echo $? > /content/shard.rc"
for p in ("/content/shard.log", "/content/shard.rc", "/content/shard.pid"):
    pathlib.Path(p).unlink(missing_ok=True)
proc = subprocess.Popen(["bash", "-c", wrap], cwd=str(work), env=worker_env, start_new_session=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
pathlib.Path("/content/shard.pid").write_text(str(proc.pid), encoding="utf-8")
print(f"[remote] Shard worker started PID={proc.pid}", flush=True)
PYEOF
  sed -i \
    -e "s/__BATCH_SIZE__/${BATCH_SIZE}/g" \
    -e "s/__DDCL_BATCH_SIZE__/${lane_ddcl_bs}/g" \
    -e "s/__DDCL_TARGET_STEPS__/${DDCL_TARGET_STEPS}/g" \
    -e "s/__SHARD_TOP_K__/${SHARD_TOP_K}/g" \
    -e "s/__LANE_DEVICE__/${lane_device}/g" \
    -e "s/__LANE_LAZY_CACHE__/${lane_lazy_cache}/g" \
    "$setup_py"

  local setup_ok=0
  local setup_try
  local lane_token="$ACCESS_TOKEN"
  for setup_try in 1 2 3; do
    if [[ "$setup_try" -gt 1 ]]; then
      lane_token="$(refresh_access_token)"
    fi
    local setup_rc=0
    local suppress_err="0"
    if [[ "$setup_try" -lt 3 ]]; then
      suppress_err="1"
    fi
    "$PYTHON_BIN" - 1800 "$suppress_err" "${colab_cmd[@]}" exec -s "$session" --timeout 900 \
      --env "GDRIVE_ACCESS_TOKEN=${lane_token}" \
      --env "STEPCOVNET_POOLED_MMAP=${STEPCOVNET_POOLED_MMAP:-}" \
      --env "STEPCOVNET_POOLED_RAM_HEADROOM_GIB=${STEPCOVNET_POOLED_RAM_HEADROOM_GIB:-}" \
      --env "STEPCOVNET_AUX_CACHE_DIR=${STEPCOVNET_AUX_CACHE_DIR:-}" \
      --env "STEPCOVNET_AUX_CACHE_MAX_GIB=${STEPCOVNET_AUX_CACHE_MAX_GIB:-}" \
      --env "XLA_PERSISTENT_CACHE_PATH=${XLA_PERSISTENT_CACHE_PATH:-}" \
      -f "$setup_py" <<'PYEOF' || setup_rc=$?
import os, select, subprocess, sys, time

hard_timeout = float(sys.argv[1])
suppress_transient = sys.argv[2] == "1"
cmd = sys.argv[3:]
proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
assert proc.stdout is not None and proc.stderr is not None
out_fd, err_fd = proc.stdout.fileno(), proc.stderr.fileno()
open_fds = {out_fd, err_fd}
deadline = time.monotonic() + hard_timeout
out_tail = b""
err_chunks = []
lost = False
while open_fds:
    left = deadline - time.monotonic()
    if left <= 0:
        proc.kill()
        proc.wait()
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
            sys.stdout.buffer.write(chunk)
            sys.stdout.buffer.flush()
            out_tail = (out_tail + chunk)[-2048:]
            if b"Connection was lost." in out_tail:
                lost = True
        else:
            err_chunks.append(chunk)
            if b"Connection was lost." in b"".join(err_chunks)[-4096:]:
                lost = True
    if lost:
        proc.kill()
        proc.wait()
        if not suppress_transient and err_chunks:
            sys.stderr.buffer.write(b"".join(err_chunks))
            sys.stderr.buffer.flush()
        sys.exit(125)
rc = proc.wait()
if err_chunks and not (lost and suppress_transient):
    sys.stderr.buffer.write(b"".join(err_chunks))
    sys.stderr.buffer.flush()
sys.exit(125 if lost else rc)
PYEOF
    if [[ "$setup_rc" -eq 0 ]]; then
      setup_ok=1
      break
    fi
    if [[ "$setup_try" -lt 3 ]]; then
      if [[ "$setup_rc" -eq 125 ]]; then
        echo "[sharded-kd][$lane] WebSocket disconnected during setup (${setup_try}/3); reconnecting in 12s..."
      else
        echo "[sharded-kd][$lane] Setup attempt ${setup_try}/3 exited ${setup_rc}; refreshing token and retrying in 12s..."
      fi
      sleep 12
    fi
  done
  if [[ "$setup_ok" -ne 1 ]]; then
    echo "[sharded-kd][$lane] ERROR: setup exec failed after 3 attempts." >&2
    exit 1
  fi
  t_setup_end="$(date +%s)"
  echo "[sharded-kd][$lane] Provision+setup done in $((t_setup_end - t_lane_start))s"

  local poll_py="$TMPD/poll_${shard_idx}.py"
  cat > "$poll_py" <<'PYEOF'
import os, pathlib
rc_p = pathlib.Path("/content/shard.rc")
pid_p = pathlib.Path("/content/shard.pid")
log_p = pathlib.Path("/content/shard.log")
off_p = pathlib.Path("/content/shard.off")
off = int(off_p.read_text()) if off_p.exists() else 0
if log_p.exists():
    data = log_p.read_bytes()
    if len(data) > off:
        print(data[off:].decode("utf-8", errors="replace"), end="", flush=True)
        off_p.write_text(str(len(data)))
if rc_p.exists():
    print(f"\n__STATUS__:DONE rc={int(rc_p.read_text().strip())}", flush=True)
else:
    pid = int(pid_p.read_text().strip()) if pid_p.exists() else -1
    alive = False
    if pid > 0:
        try:
            os.kill(pid, 0)
            alive = True
        except OSError:
            alive = False
    print("\n__STATUS__:RUNNING" if alive else "\n__STATUS__:DEAD_NO_RC", flush=True)
PYEOF

  local consec_poll_err=0
  local poll_err="$TMPD/poll_err_${shard_idx}.log"
  while true; do
    sleep 25
    local out=""
    local poll_rc=0
    out="$(timeout --kill-after=5 45 "${colab_cmd[@]}" exec -s "$session" --timeout 30 -f "$poll_py" 2>"$poll_err")" || poll_rc=$?
    if [[ "$poll_rc" -ne 0 && -z "$out" ]]; then
      consec_poll_err=$((consec_poll_err + 1))
      if [[ "$consec_poll_err" -eq 3 ]]; then
        echo "[sharded-kd][$lane] Poll WebSocket hiccup (${consec_poll_err} consecutive); still reconnecting..."
      elif [[ "$consec_poll_err" -ge 8 ]]; then
        echo "[sharded-kd][$lane] ERROR: ${consec_poll_err} consecutive poll failures:" >&2
        cat "$poll_err" >&2 || true
        exit 1
      fi
      continue
    fi
    consec_poll_err=0
    local filtered
    filtered="$(printf '%s\n' "$out" | grep -v '^__STATUS__:' || true)"
    if [[ -n "$filtered" ]]; then
      while IFS= read -r line; do
        echo "[sharded-kd][$lane] $line"
        if [[ -n "$lane_log" ]]; then
          printf '%s\n' "$line" >> "$lane_log"
        fi
      done <<< "$filtered"
    fi
    if printf '%s\n' "$out" | grep -q '^__STATUS__:DONE rc=0$'; then
      break
    elif printf '%s\n' "$out" | grep -qE '^__STATUS__:(DONE rc=|DEAD_NO_RC)'; then
      echo "[sharded-kd][$lane] ERROR: shard failed." >&2
      exit 1
    fi
  done
  t_compute_end="$(date +%s)"

  rm -f "$tmp_npz" "$tmp_json" "$tmp_meta"
  if ! timeout 900 "${colab_cmd[@]}" download -s "$session" /content/shard.npz "$tmp_npz"; then
    rm -f "$tmp_npz" "$tmp_json" "$tmp_meta"
    return 1
  fi
  if ! timeout 60 "${colab_cmd[@]}" download -s "$session" /content/shard.json "$tmp_json"; then
    rm -f "$tmp_npz" "$tmp_json" "$tmp_meta"
    return 1
  fi
  if ! validate_shard_files "$tmp_npz" "$tmp_json" "" "$shard_hash" "0" "$tmp_meta"; then
    echo "[sharded-kd][$lane] ERROR: downloaded shard_${shard_idx} failed integrity validation; removing temp files." >&2
    rm -f "$tmp_npz" "$tmp_json" "$tmp_meta"
    return 1
  fi
  mv -f "$tmp_npz" "$shard_npz"
  mv -f "$tmp_json" "$shard_json"
  mv -f "$tmp_meta" "$shard_meta"
  lane_ok=1
  t_dl_end="$(date +%s)"
  echo "[sharded-kd][$lane] Timing: setup=$((t_setup_end - t_lane_start))s, compute=$((t_compute_end - t_setup_end))s, download=$((t_dl_end - t_compute_end))s, total=$((t_dl_end - t_lane_start))s"
  echo "[sharded-kd][$lane] Downloaded & verified ${shard_npz}"
}

validate_shard_files() {
  local npz_path="$1"
  local json_path="$2"
  local meta_path="$3"
  local expected_hash="$4"
  local require_meta="$5"
  local write_meta_path="${6:-}"
  "$PYTHON_BIN" - "$npz_path" "$json_path" "$meta_path" "$expected_hash" "$require_meta" "$write_meta_path" <<'PYEOF'
import hashlib, json, pathlib, sys, zipfile
import numpy as np

npz_p = pathlib.Path(sys.argv[1])
json_p = pathlib.Path(sys.argv[2])
meta_p = pathlib.Path(sys.argv[3]) if sys.argv[3] else None
expected_hash = sys.argv[4]
require_meta = sys.argv[5] == "1"
write_meta_p = pathlib.Path(sys.argv[6]) if sys.argv[6] else None

if not npz_p.is_file() or npz_p.stat().st_size == 0:
    print(f"missing or empty npz: {npz_p}", file=sys.stderr)
    raise SystemExit(1)
if not json_p.is_file() or json_p.stat().st_size == 0:
    print(f"missing or empty json: {json_p}", file=sys.stderr)
    raise SystemExit(1)
if require_meta:
    if meta_p is None or not meta_p.is_file():
        print(f"missing shard meta sidecar: {meta_p}", file=sys.stderr)
        raise SystemExit(1)
    try:
        side = json.loads(meta_p.read_text(encoding="utf-8"))
        if not isinstance(side, dict):
            raise ValueError("shard meta JSON is not an object")
    except Exception as exc:
        print(f"invalid shard meta json: {exc}", file=sys.stderr)
        raise SystemExit(1)
    if str(side.get("shard_hash", "")) != expected_hash:
        print(
            f"shard_hash mismatch (cached={side.get('shard_hash', '')[:12]}, expected={expected_hash[:12]})",
            file=sys.stderr,
        )
        raise SystemExit(1)
else:
    side = None

try:
    summary = json.loads(json_p.read_text(encoding="utf-8"))
    if not isinstance(summary, dict):
        raise ValueError("summary JSON is not an object")
except Exception as exc:
    print(f"invalid shard summary json: {exc}", file=sys.stderr)
    raise SystemExit(1)

try:
    with zipfile.ZipFile(npz_p, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            print(f"corrupt zip member in {npz_p}: {bad}", file=sys.stderr)
            raise SystemExit(1)
    with np.load(npz_p, allow_pickle=False) as z:
        files = set(z.files)
        if "__meta__" not in files:
            print(f"missing __meta__ key in {npz_p}", file=sys.stderr)
            raise SystemExit(1)
        meta = json.loads(str(z["__meta__"].item()))
        if not isinstance(meta, dict) or meta.get("format") != "stepcovnet_teacher_kd_v1":
            print(f"unexpected teacher bundle format in {npz_p}", file=sys.stderr)
            raise SystemExit(1)
        keys = meta.get("keys")
        if not isinstance(keys, list) or not keys:
            print(f"missing or empty keys list in {npz_p}", file=sys.stderr)
            raise SystemExit(1)
        n_charts = len(keys)
        top_k = int(meta.get("top_k", 0))
        n_classes = int(meta.get("n_classes", 256))
        need_idx = 0 < top_k < n_classes
        for i in range(n_charts):
            if f"prob_{i}" not in files:
                print(f"missing prob_{i} in {npz_p}", file=sys.stderr)
                raise SystemExit(1)
            if need_idx and f"idx_{i}" not in files:
                print(f"missing idx_{i} in {npz_p}", file=sys.stderr)
                raise SystemExit(1)
        if "n_charts" in summary and int(summary["n_charts"]) != n_charts:
            print(
                f"summary n_charts mismatch ({summary['n_charts']} != {n_charts})",
                file=sys.stderr,
            )
            raise SystemExit(1)
        if side is not None and "n_charts" in side and int(side["n_charts"]) != n_charts:
            print(
                f"meta n_charts mismatch ({side['n_charts']} != {n_charts})",
                file=sys.stderr,
            )
            raise SystemExit(1)
        keys_sha = hashlib.sha256(
            json.dumps(keys, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        if side is not None and side.get("keys_sha256") != keys_sha:
            print("meta keys_sha256 missing or mismatch", file=sys.stderr)
            raise SystemExit(1)
except Exception as exc:
    print(f"failed reading shard npz {npz_p}: {exc}", file=sys.stderr)
    raise SystemExit(1)

if write_meta_p is not None:
    payload = {
        "shard_hash": expected_hash,
        "n_charts": n_charts,
        "keys_sha256": keys_sha,
        "top_k": top_k,
    }
    write_meta_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
print(f"{n_charts}")
PYEOF
}

N_SHARDS="$("$PYTHON_BIN" - "$PLAN_JSON" <<'PYEOF'
import json, sys
print(len(json.load(open(sys.argv[1]))["shards"]))
PYEOF
)"
SHARD_TOP_K="256"
if [[ "$N_SHARDS" -eq 1 ]]; then
  SHARD_TOP_K="$TOP_K"
fi

# Compute deterministic per-shard hashes (excluding runtime-only batch sizes) and persist plan.json.
SHARD_HASHES_STR="$("$PYTHON_BIN" - "$PLAN_JSON" "$SHARD_TOP_K" "$SHARD_DIR/plan.json" "$REPO_ROOT" <<'PYEOF'
import hashlib, json, os, pathlib, sys
plan = json.load(open(sys.argv[1], encoding="utf-8"))
shard_top_k = int(sys.argv[2])
out_path = pathlib.Path(sys.argv[3])
repo_root = pathlib.Path(sys.argv[4])
ds_cfg_raw = str(plan["dataset_config"])
ds_cfg_sha256 = ""
ds_cfg_path = pathlib.Path(ds_cfg_raw)
candidates = (
    (ds_cfg_path,)
    if ds_cfg_path.is_absolute()
    else (repo_root / ds_cfg_path, ds_cfg_path)
)
for cand in candidates:
    if cand.is_file():
        ds_cfg_sha256 = hashlib.sha256(cand.read_bytes()).hexdigest()
        break
hashes = []
for idx, shard in enumerate(plan["shards"]):
    canonical = {
        "dataset_config": ds_cfg_raw,
        "dataset_config_sha256": ds_cfg_sha256,
        "archives": [
            {
                "name": str(a["name"]),
                "id": str(a["id"]),
                "size": int(a["size"]),
                "mtime": str(a.get("mtime", "")),
            }
            for a in plan["archives"]
        ],
        "shard_idx": idx,
        "lane": str(shard["lane"]),
        "shard_top_k": shard_top_k,
        "checkpoints": [
            {
                "rel_path": str(c["rel_path"]),
                "weight": float(c["weight"]),
                "id": str(c["id"]),
                "size": int(c["size"]),
            }
            for c in shard["checkpoints"]
        ],
    }
    digest = hashlib.sha256(
        json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    hashes.append(digest)
plan_persisted = dict(plan)
plan_persisted["dataset_config_sha256"] = ds_cfg_sha256
plan_persisted["shard_top_k"] = shard_top_k
plan_persisted["shard_hashes"] = hashes
tmp = out_path.with_name(f".{out_path.name}.{os.getpid()}.tmp")
tmp.write_text(json.dumps(plan_persisted, indent=2) + "\n", encoding="utf-8")
os.replace(tmp, out_path)
print(" ".join(hashes))
PYEOF
)"
read -r -a SHARD_HASHES <<< "$SHARD_HASHES_STR"

PIDS=()
LAUNCHED_INDICES=()
SKIPPED_COUNT=0
for ((i=0; i<N_SHARDS; i++)); do
  LANE_I="$("$PYTHON_BIN" - "$PLAN_JSON" "$i" <<'PYEOF'
import json, sys
print(json.load(open(sys.argv[1]))["shards"][int(sys.argv[2])]["lane"])
PYEOF
)"
  SHARD_HASH_I="${SHARD_HASHES[$i]}"
  SHARD_NPZ_I="${SHARD_DIR}/shard_${i}.npz"
  SHARD_JSON_I="${SHARD_DIR}/shard_${i}.json"
  SHARD_META_I="${SHARD_DIR}/shard_${i}.meta.json"
  if [[ "$RESUME_SHARDS" == "1" ]]; then
    VALID_N=""
    if VALID_N="$(validate_shard_files "$SHARD_NPZ_I" "$SHARD_JSON_I" "$SHARD_META_I" "$SHARD_HASH_I" "1" 2>"$TMPD/val_${i}.err")"; then
      echo "[sharded-kd][$LANE_I] Reusing validated ${SHARD_NPZ_I} (${VALID_N} charts, hash=${SHARD_HASH_I:0:12}) — skipping VM launch."
      SKIPPED_COUNT=$((SKIPPED_COUNT + 1))
      continue
    elif [[ -f "$SHARD_NPZ_I" || -f "$SHARD_JSON_I" || -f "$SHARD_META_I" ]]; then
      echo "[sharded-kd][$LANE_I] Cached shard_${i} invalid ($(tr '\n' ' ' < "$TMPD/val_${i}.err")); re-running shard." >&2
    fi
  elif [[ -f "$SHARD_NPZ_I" || -f "$SHARD_JSON_I" || -f "$SHARD_META_I" ]]; then
    echo "[sharded-kd][$LANE_I] Existing shard_${i} found in ${SHARD_DIR}; re-minting (pass --resume to reuse validated shards)."
  fi
  printf '%s\n' "${SESSION_PREFIX}-${LANE_I,,}" >> "$SPAWNED_SESSIONS_FILE"
  run_lane_shard "$i" "$LANE_I" "$SHARD_HASH_I" &
  PIDS+=("$!")
  LAUNCHED_INDICES+=("$i")
done

if [[ "$SKIPPED_COUNT" -gt 0 ]]; then
  echo "[sharded-kd] Reused ${SKIPPED_COUNT}/${N_SHARDS} completed shard(s) from ${SHARD_DIR}"
fi

FAIL_COUNT=0
for pid in "${PIDS[@]}"; do
  if ! wait "$pid"; then
    FAIL_COUNT=$((FAIL_COUNT + 1))
  fi
done
if [[ "$FAIL_COUNT" -gt 0 ]]; then
  PRESERVED=0
  for ((i=0; i<N_SHARDS; i++)); do
    if validate_shard_files "${SHARD_DIR}/shard_${i}.npz" "${SHARD_DIR}/shard_${i}.json" "${SHARD_DIR}/shard_${i}.meta.json" "${SHARD_HASHES[$i]}" "1" >/dev/null 2>&1; then
      PRESERVED=$((PRESERVED + 1))
    fi
  done
  RESUME_CMD="bash scripts/colab_mint_teacher_sharded.sh --manifest $(printf '%q' "$MANIFEST") --output $(printf '%q' "$OUTPUT") --lanes $(printf '%q' "$LANES") --shard-dir $(printf '%q' "$SHARD_DIR") --resume"
  if [[ -n "$OUTPUT_JSON" ]]; then
    RESUME_CMD+=" --output-json $(printf '%q' "$OUTPUT_JSON")"
  fi
  if [[ "$BATCH_SIZE" != "32" ]]; then
    RESUME_CMD+=" --batch-size $(printf '%q' "$BATCH_SIZE")"
  fi
  if [[ "$DDCL_BATCH_SIZE" != "1024" ]]; then
    RESUME_CMD+=" --ddcl-batch-size $(printf '%q' "$DDCL_BATCH_SIZE")"
  fi
  if [[ "$DDCL_TARGET_STEPS" != "0" ]]; then
    RESUME_CMD+=" --ddcl-target-steps $(printf '%q' "$DDCL_TARGET_STEPS")"
  fi
  if [[ "$TOP_K" != "64" ]]; then
    RESUME_CMD+=" --top-k $(printf '%q' "$TOP_K")"
  fi
  if [[ "$SESSION_PREFIX" != "kdshard" ]]; then
    RESUME_CMD+=" --session-prefix $(printf '%q' "$SESSION_PREFIX")"
  fi
  if [[ -n "$LOG_DIR" ]]; then
    RESUME_CMD+=" --log-dir $(printf '%q' "$LOG_DIR")"
  fi
  if [[ "$KEEP_SHARDS" == "1" ]]; then
    RESUME_CMD+=" --keep-shards"
  fi
  if [[ "$KEEP_SESSIONS" == "1" ]]; then
    RESUME_CMD+=" --keep"
  fi
  if [[ "$REUSE_SESSIONS" == "1" ]]; then
    RESUME_CMD+=" --reuse-session"
  fi
  echo "[sharded-kd] ERROR: ${FAIL_COUNT}/${N_SHARDS} shard(s) failed; aborting before copy/merge." >&2
  echo "[sharded-kd] Preserved ${PRESERVED}/${N_SHARDS} completed shard(s) in: ${SHARD_DIR}" >&2
  echo "[sharded-kd] Resume with: ${RESUME_CMD}" >&2
  exit 1
fi

mkdir -p "$(dirname "$OUTPUT")"
if [[ -n "$OUTPUT_JSON" ]]; then
  mkdir -p "$(dirname "$OUTPUT_JSON")"
fi

if [[ "$N_SHARDS" -eq 1 ]]; then
  cp "${SHARD_DIR}/shard_0.npz" "${OUTPUT}.tmp.$$" || { rm -f "${OUTPUT}.tmp.$$"; exit 1; }
  mv -f "${OUTPUT}.tmp.$$" "$OUTPUT" || { rm -f "${OUTPUT}.tmp.$$"; exit 1; }
  if [[ -n "$OUTPUT_JSON" ]]; then
    cp "${SHARD_DIR}/shard_0.json" "${OUTPUT_JSON}.tmp.$$" || { rm -f "${OUTPUT_JSON}.tmp.$$"; exit 1; }
    mv -f "${OUTPUT_JSON}.tmp.$$" "$OUTPUT_JSON" || { rm -f "${OUTPUT_JSON}.tmp.$$"; exit 1; }
  fi
  T_ALL_END="$(date +%s)"
  echo "[sharded-kd] Single-shard direct copy -> $OUTPUT (total elapsed=$((T_ALL_END - T_ALL_START))s)"
else
  DS_CFG="$("$PYTHON_BIN" - "$PLAN_JSON" <<'PYEOF'
import json, sys
print(json.load(open(sys.argv[1]))["dataset_config"])
PYEOF
)"
  SHARD_NPZS=()
  SHARD_JSONS=()
  for ((i=0; i<N_SHARDS; i++)); do
    SHARD_NPZS+=("${SHARD_DIR}/shard_${i}.npz")
    SHARD_JSONS+=("${SHARD_DIR}/shard_${i}.json")
  done
  read -r -a SHARD_WTS <<< "$("$PYTHON_BIN" - "$PLAN_JSON" <<'PYEOF'
import json, sys
plan = json.load(open(sys.argv[1]))
print(" ".join(str(sum(float(c["weight"]) for c in s["checkpoints"])) for s in plan["shards"]))
PYEOF
)"

  MERGE_ARGS=(
    --merge_shards "${SHARD_NPZS[@]}"
    --shard_weights "${SHARD_WTS[@]}"
    --shard_summaries "${SHARD_JSONS[@]}"
    --dataset_config "$DS_CFG"
    --top_k "$TOP_K"
    --output "$OUTPUT"
  )
  if [[ -n "$OUTPUT_JSON" ]]; then
    MERGE_ARGS+=(--output_json "$OUTPUT_JSON")
  fi

  T_MERGE_START="$(date +%s)"
  "$PYTHON_BIN" -u "$REPO_ROOT/scripts/cache_selection_teacher_logits.py" "${MERGE_ARGS[@]}"
  T_MERGE_END="$(date +%s)"
  echo "[sharded-kd] Merge done in $((T_MERGE_END - T_MERGE_START))s; total end-to-end elapsed=$((T_MERGE_END - T_ALL_START))s"
fi
if [[ "$KEEP_SHARDS" == "1" ]]; then
  echo "[sharded-kd] Keeping shards in ${SHARD_DIR} (--keep-shards)."
else
  (
    shopt -s nullglob
    owned=(
      "${SHARD_DIR}"/shard_*.npz
      "${SHARD_DIR}"/shard_*.json
      "${SHARD_DIR}"/shard_*.meta.json
      "${SHARD_DIR}"/shard_*.tmp.*
      "${SHARD_DIR}"/plan.json
      "${SHARD_DIR}"/.plan.json.*.tmp
    )
    if (( ${#owned[@]} > 0 )); then
      rm -f "${owned[@]}"
    fi
  )
  rmdir "$SHARD_DIR" 2>/dev/null || true
  echo "[sharded-kd] Cleaned up owned shard artifacts in: ${SHARD_DIR}"
fi
"$COLAB" --auth oauth2 sessions || true

}

main "$@"
