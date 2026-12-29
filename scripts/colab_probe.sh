#!/usr/bin/env bash
# Bounded, non-hanging live Colab train.log probe across active sessions.
# Auto-discovers non-empty /tmp/colab_exp_*.json and /tmp/colab_e2e_*.json state
# files (deduplicating symlinks), reads the live session name from each JSON,
# and uses OS-level `timeout --kill-after=5` + `-f <tmpfile>` (never heredocs).
set -euo pipefail

FILTERS=("$@")

TIMEOUT_SEC="${COLAB_PROBE_TIMEOUT_SEC:-25}"
EXEC_TIMEOUT_SEC="${COLAB_PROBE_EXEC_TIMEOUT_SEC:-15}"
STATE_PREFIX="${COLAB_STATE_PREFIX:-}"
TAIL_LINES="${COLAB_PROBE_TAIL_LINES:-10}"

TMP_PY="$(mktemp /tmp/colab_probe_XXXXXX.py)"
trap 'rm -f "$TMP_PY"' EXIT
cat <<PY > "$TMP_PY"
import glob, os, time
logs = sorted(glob.glob('/content/runs/*/train.log'), key=os.path.getmtime, reverse=True)
if not logs:
    print('no train.log')
else:
    st = os.stat(logs[0])
    age = int(max(0.0, time.time() - st.st_mtime))
    with open(logs[0], errors='replace') as f:
        lines = f.readlines()
    eps = [l.strip() for l in lines if l.startswith('[ep ')]
    done = any('Training exit code:' in l for l in lines[-15:])
    stale = ' [STALE-LOG-WARN: age=%ds > 900s!]' % age if (age > 900 and not done) else ''
    print(f'LOG: {logs[0]} (age={age}s, eps={len(eps)}){stale}')
    print(''.join(lines[-${TAIL_LINES}:]), end='')
PY

DISCOVERY_OUT="$(
  STATE_PREFIX="$STATE_PREFIX" python3 - "${FILTERS[@]}" <<'PY'
import glob
import json
import os
import re
import sys

filters = [a.strip() for a in sys.argv[1:] if a.strip()]
state_prefix = os.environ.get("STATE_PREFIX", "").strip()

if state_prefix:
    patterns = [f"{state_prefix}*.json"]
else:
    patterns = ["/tmp/colab_exp_*.json", "/tmp/colab_e2e_*.json"]

paths: list[str] = []
for pat in patterns:
    paths.extend(sorted(glob.glob(pat)))

def _derive_label(session: str, meta: dict) -> str:
    variant = str(meta.get("variant") or "").strip().lower()
    accel = str(meta.get("accelerator") or "").strip().lower()
    if variant == "tpu" or "tpu" in accel:
        base = "tpu"
    elif accel in ("t4", "l4", "a100", "v100", "p100", "h100"):
        base = accel
    else:
        base = re.sub(r"\W+", "_", session).strip("_").lower() or "colab"
    return base

# Group all alias filenames (including symlinks) by resolved realpath.
by_real: dict[str, list[str]] = {}
for p in paths:
    if not os.path.isfile(p):
        continue
    real = os.path.realpath(p)
    by_real.setdefault(real, []).append(p)

discovered: list[tuple[str, str, str, set[str]]] = []
used_labels: dict[str, int] = {}
seen_keys: set[tuple[str, str]] = set()

for real in sorted(by_real):
    try:
        with open(real, encoding="utf-8") as f:
            raw = f.read().strip()
        if not raw:
            continue
        data = json.loads(raw)
    except (OSError, json.JSONDecodeError):
        continue
    if not isinstance(data, dict) or not data:
        continue

    aliases = by_real[real]
    stems = set()
    for a in aliases:
        name = os.path.basename(a)
        stem = name[:-5] if name.endswith(".json") else name
        stems.add(stem)
        for pfx in ("colab_e2e_", "colab_exp_"):
            if stem.startswith(pfx):
                stems.add(stem[len(pfx):])

    for key, entry in data.items():
        if not isinstance(entry, dict):
            continue
        session = str(entry.get("name") or key).strip()
        if not session:
            continue
        dedup_key = (real, session)
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)

        base_label = _derive_label(session, entry)
        count = used_labels.get(base_label, 0) + 1
        used_labels[base_label] = count
        label = base_label if count == 1 else f"{base_label}_{count}"

        match_tokens = {label.lower(), base_label.lower(), session.lower()}
        match_tokens.update(s.lower() for s in stems)
        accel = str(entry.get("accelerator") or "").strip().lower()
        if accel:
            match_tokens.add(accel)
        discovered.append((label, session, real, match_tokens))

if not filters:
    selected = discovered
else:
    selected = []
    seen_sel: set[tuple[str, str]] = set()
    for flt in filters:
        fl = flt.lower()
        matched = False
        for item in discovered:
            label, session, real, tokens = item
            if fl in tokens and (real, session) not in seen_sel:
                seen_sel.add((real, session))
                selected.append(item)
                matched = True
            elif fl in tokens:
                matched = True
        if not matched:
            safe_lbl = re.sub(r"\W+", "_", flt).strip("_") or flt
            print(f"MISSING\t{safe_lbl}\t{flt}\t")

for label, session, real, _ in selected:
    print(f"PROBE\t{label}\t{session}\t{real}")
PY
)"

if [ -z "$DISCOVERY_OUT" ]; then
  echo "(no live colab sessions found)"
  exit 0
fi

while IFS=$'\t' read -r kind label session cfg; do
  [ -z "$kind" ] && continue
  echo "=== ${label} ==="
  if [ "$kind" = "MISSING" ]; then
    echo "(no live session matching ${session})"
    continue
  fi
  echo "SESSION: ${session} (${cfg})"
  PYTHON_KEYRING_BACKEND=keyrings.alt.file.PlaintextKeyring \
    timeout --kill-after=5 "$TIMEOUT_SEC" \
    colab --auth oauth2 --config "$cfg" exec -s "$session" \
    --timeout "$EXEC_TIMEOUT_SEC" -f "$TMP_PY" 2>&1 \
    || echo "(${label} exec failed/timed out)"
done <<< "$DISCOVERY_OUT"
