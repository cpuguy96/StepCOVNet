#!/usr/bin/env bash
# Shard multi-teacher Stage-2 KD minting across distinct Colab GPU tiers
# (e.g. --lanes L4,T4 or L4,T4,A100) and merge full-distribution shards locally.
set -euo pipefail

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

COLAB="$(find_bin colab)"
RCLONE="$(find_bin rclone)"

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
REMOTE="${COLAB_RCLONE_REMOTE:-gdrive}"
DRIVE_ROOT="${COLAB_DRIVE_ROOT:-StepCOVNet}"

usage() {
  cat <<'EOF'
Usage:
  bash scripts/colab_mint_teacher_sharded.sh \
    --manifest <manifest.json> \
    --output <output.npz> \
    [--output-json <summary.json>] \
    [--lanes L4,T4] \
    [--batch-size 32] [--ddcl-batch-size 1024] [--ddcl-target-steps 0] \
    [--top-k 64] [--session-prefix kdshard] [--log-dir <dir>]

Manifest JSON schema:
  {
    "dataset_config": "configs/selection/...json",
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
if [[ -n "$LOG_DIR" ]]; then
  mkdir -p "$LOG_DIR"
fi

T_ALL_START="$(date +%s)"
PIDS=()
TMPD="$(mktemp -d)"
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
  for cfg in /tmp/colab_${SESSION_PREFIX}-*.json; do
    [[ -f "$cfg" ]] || continue
    sess="${cfg##*/colab_}"
    sess="${sess%.json}"
    "$COLAB" --auth oauth2 --config "$cfg" stop -s "$sess" >/dev/null 2>&1 || true
    rm -f "$cfg"
  done
  rm -rf "$TMPD"
}
trap cleanup_root EXIT INT TERM

"$RCLONE" lsd "${REMOTE}:${DRIVE_ROOT}" >/dev/null
ACCESS_TOKEN="$("$RCLONE" config dump | "$PYTHON_BIN" -c "import json,sys; d=json.load(sys.stdin)['${REMOTE}']; print(json.loads(d['token'])['access_token'])")"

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
valid_lanes = {"L4", "T4", "A100"}
for lane in lanes:
    if lane not in valid_lanes:
        raise SystemExit(f"Unsupported lane {lane!r}; expected one of {sorted(valid_lanes)}")
if len(lanes) != len(set(lanes)):
    raise SystemExit(f"Colab allows 1 session per accelerator type; duplicate lane in {lanes}")

speed_weight = {"A100": 2.0, "L4": 1.0, "T4": 0.55}
data_items = {x["Name"]: x for x in json.load(open(sys.argv[3], encoding="utf-8"))}
runs_items = {x["Path"]: x for x in json.load(open(sys.argv[4], encoding="utf-8"))}

archives = [
    {"name": a, "id": data_items[a]["ID"], "size": int(data_items[a]["Size"])}
    for a in manifest["archives"]
]

shards = [{"lane": lane, "load": 0.0, "checkpoints": []} for lane in lanes]
ckpts = list(manifest["checkpoints"])
# Sort same-radius groups together, largest estimated cost first for balanced greedy assignment.
ckpts.sort(key=lambda c: (-int(c.get("audio_radius", -1)), -float(c.get("cost", 1.0))))
for item in ckpts:
    rel = item["rel_path"]
    if rel not in runs_items:
        raise SystemExit(f"Checkpoint not found on Drive runs/: {rel}")
    cost = float(item.get("cost", 1.0))
    best_i = min(
        range(len(shards)),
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
  local session="${SESSION_PREFIX}-${lane,,}"
  local state_cfg="/tmp/colab_${session}.json"
  local colab_cmd=("$COLAB" --auth oauth2 --config "$state_cfg")
  local lane_manifest="$TMPD/manifest_${shard_idx}.json"

  cleanup_lane() {
    "${colab_cmd[@]}" stop -s "$session" >/dev/null 2>&1 || true
    rm -f "$state_cfg"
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

  local new_args=(new -s "$session" --gpu "$lane")
  if [[ "$lane" == "T4" ]]; then
    new_args+=(--high-mem)
  fi
  echo "[sharded-kd][$lane] Provisioning '$session'..."
  local prov_ok=0
  local attempt
  for attempt in 1 2; do
    if timeout 240 "${colab_cmd[@]}" "${new_args[@]}"; then
      prov_ok=1
      break
    fi
    if [[ "$attempt" -lt 2 ]]; then
      echo "[sharded-kd][$lane] Provisioning attempt $attempt/2 failed; retrying in 20s..." >&2
      sleep 20
    fi
  done
  if [[ "$prov_ok" -ne 1 ]]; then
    return 1
  fi
  timeout 120 "${colab_cmd[@]}" upload -s "$session" "$CODE_TAR" /content/code.tar.gz
  timeout 60 "${colab_cmd[@]}" upload -s "$session" "$lane_manifest" /content/manifest.json

  local setup_py="$TMPD/setup_${shard_idx}.py"
  cat > "$setup_py" <<'PYEOF'
import concurrent.futures, json, os, pathlib, shlex, shutil, subprocess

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

for item in manifest["archives"]:
    url = f"https://www.googleapis.com/drive/v3/files/{item['id']}?alt=media"
    p1 = subprocess.Popen(
        ["curl", "-fsSL", "--retry", "5", "--retry-delay", "3", "-H", f"Authorization: Bearer {token}", url],
        stdout=subprocess.PIPE,
    )
    p2 = subprocess.Popen(["tar", "-xf", "-", "-C", str(data_dir)], stdin=p1.stdout)
    assert p1.stdout is not None
    p1.stdout.close()
    rc2 = p2.wait()
    rc1 = p1.wait()
    if rc1 != 0 or rc2 != 0:
        raise RuntimeError(f"Failed archive {item['name']}: curl={rc1}, tar={rc2}")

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
    "--device", "cuda",
    "--batch_size", "__BATCH_SIZE__",
    "--ddcl_batch_size", "__DDCL_BATCH_SIZE__",
    "--ddcl_target_steps", "__DDCL_TARGET_STEPS__",
    "--dataset_config", manifest["dataset_config"],
    "--output", "/content/shard.npz",
    "--output_json", "/content/shard.json",
]
wrap = "set -o pipefail; " + " ".join(shlex.quote(x) for x in cmd) + " > /content/shard.log 2>&1; echo $? > /content/shard.rc"
for p in ("/content/shard.log", "/content/shard.rc", "/content/shard.pid"):
    pathlib.Path(p).unlink(missing_ok=True)
proc = subprocess.Popen(["bash", "-c", wrap], cwd=str(work), start_new_session=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
pathlib.Path("/content/shard.pid").write_text(str(proc.pid), encoding="utf-8")
print(f"[remote] Shard worker started PID={proc.pid}", flush=True)
PYEOF
  sed -i \
    -e "s/__BATCH_SIZE__/${BATCH_SIZE}/g" \
    -e "s/__DDCL_BATCH_SIZE__/${DDCL_BATCH_SIZE}/g" \
    -e "s/__DDCL_TARGET_STEPS__/${DDCL_TARGET_STEPS}/g" \
    -e "s/__SHARD_TOP_K__/${SHARD_TOP_K}/g" \
    "$setup_py"

  timeout 900 "${colab_cmd[@]}" exec -s "$session" --timeout 600 \
    --env "GDRIVE_ACCESS_TOKEN=${ACCESS_TOKEN}" -f "$setup_py"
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

  while true; do
    sleep 25
    local out
    out="$(timeout 120 "${colab_cmd[@]}" exec -s "$session" --timeout 90 -f "$poll_py" || true)"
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
      return 1
    fi
  done
  t_compute_end="$(date +%s)"

  timeout 360 "${colab_cmd[@]}" download -s "$session" /content/shard.npz "$TMPD/shard_${shard_idx}.npz"
  timeout 60 "${colab_cmd[@]}" download -s "$session" /content/shard.json "$TMPD/shard_${shard_idx}.json"
  t_dl_end="$(date +%s)"
  echo "[sharded-kd][$lane] Timing: setup=$((t_setup_end - t_lane_start))s, compute=$((t_compute_end - t_setup_end))s, download=$((t_dl_end - t_compute_end))s, total=$((t_dl_end - t_lane_start))s"
  echo "[sharded-kd][$lane] Downloaded shard_${shard_idx}.npz"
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

PIDS=()
for ((i=0; i<N_SHARDS; i++)); do
  LANE_I="$("$PYTHON_BIN" - "$PLAN_JSON" "$i" <<'PYEOF'
import json, sys
print(json.load(open(sys.argv[1]))["shards"][int(sys.argv[2])]["lane"])
PYEOF
)"
  run_lane_shard "$i" "$LANE_I" &
  PIDS+=("$!")
done

for pid in "${PIDS[@]}"; do
  wait "$pid"
done

mkdir -p "$(dirname "$OUTPUT")"
if [[ -n "$OUTPUT_JSON" ]]; then
  mkdir -p "$(dirname "$OUTPUT_JSON")"
fi

if [[ "$N_SHARDS" -eq 1 ]]; then
  cp "$TMPD/shard_0.npz" "$OUTPUT"
  if [[ -n "$OUTPUT_JSON" ]]; then
    cp "$TMPD/shard_0.json" "$OUTPUT_JSON"
  fi
  T_ALL_END="$(date +%s)"
  echo "[sharded-kd] Single-shard direct copy -> $OUTPUT (total elapsed=$((T_ALL_END - T_ALL_START))s)"
else
  DS_CFG="$("$PYTHON_BIN" - "$PLAN_JSON" <<'PYEOF'
import json, sys
print(json.load(open(sys.argv[1]))["dataset_config"])
PYEOF
)"
  read -r -a SHARD_NPZS <<< "$("$PYTHON_BIN" - "$N_SHARDS" "$TMPD" <<'PYEOF'
import sys
n, d = int(sys.argv[1]), sys.argv[2]
print(" ".join(f"{d}/shard_{i}.npz" for i in range(n)))
PYEOF
)"
  read -r -a SHARD_JSONS <<< "$("$PYTHON_BIN" - "$N_SHARDS" "$TMPD" <<'PYEOF'
import sys
n, d = int(sys.argv[1]), sys.argv[2]
print(" ".join(f"{d}/shard_{i}.json" for i in range(n)))
PYEOF
)"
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
"$COLAB" --auth oauth2 sessions || true
