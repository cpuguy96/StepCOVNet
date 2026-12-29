#!/usr/bin/env bash
# Bounded, non-hanging live Colab train.log probe across active sessions.
# Auto-discovers non-empty ${HOME}/.cache/stepcovnet/colab_sessions/*.json and
# legacy /tmp/colab_*.json state files (deduplicating symlinks, endpoints, and
# session names while preferring newest mtime), reads the live session name
# from each JSON, and uses OS-level `timeout --kill-after=5` + `-f <tmpfile>`.
set -euo pipefail

FILTERS=("$@")

TIMEOUT_SEC="${COLAB_PROBE_TIMEOUT_SEC:-25}"
EXEC_TIMEOUT_SEC="${COLAB_PROBE_EXEC_TIMEOUT_SEC:-15}"
STATE_PREFIX="${COLAB_STATE_PREFIX:-}"
STATE_DIR="${COLAB_STATE_DIR:-$HOME/.cache/stepcovnet/colab_sessions}"
LEGACY_STATE_DIR="${COLAB_LEGACY_STATE_DIR:-/tmp}"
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
  STATE_PREFIX="$STATE_PREFIX" STATE_DIR="$STATE_DIR" LEGACY_STATE_DIR="$LEGACY_STATE_DIR" python3 - "${FILTERS[@]}" <<'PY'
import glob
import json
import os
import re
import sys

filters = [a.strip() for a in sys.argv[1:] if a.strip()]
state_prefix = os.environ.get("STATE_PREFIX", "").strip()
state_dir = os.environ.get("STATE_DIR", "").strip()
legacy_dir = os.environ.get("LEGACY_STATE_DIR", "").strip()
if state_prefix:
    state_prefix = os.path.expanduser(state_prefix)
if state_dir:
    state_dir = os.path.expanduser(state_dir)
if legacy_dir:
    legacy_dir = os.path.expanduser(legacy_dir)

if state_prefix:
    search_specs = [(f"{glob.escape(state_prefix)}*.json", 0)]
else:
    search_specs = []
    if state_dir:
        search_specs.append((os.path.join(glob.escape(state_dir), "*.json"), 1))
    if legacy_dir:
        search_specs.append((os.path.join(glob.escape(legacy_dir), "colab_*.json"), 0))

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
real_meta: dict[str, tuple[int, int]] = {}
for pat, is_pers in search_specs:
    for p in sorted(glob.glob(pat)):
        if not os.path.isfile(p):
            continue
        try:
            mtime_ns = os.stat(p).st_mtime_ns
            real = os.path.realpath(p)
        except OSError:
            continue
        by_real.setdefault(real, []).append(p)
        prev = real_meta.get(real)
        if prev is None or (mtime_ns, is_pers) > prev:
            real_meta[real] = (mtime_ns, is_pers)

# Walk newest mtime first (persistent directory wins ties) so deduplication
# keeps the freshest state file for any duplicate session name or endpoint.
ordered_reals = sorted(
    by_real,
    key=lambda r: (-real_meta[r][0], -real_meta[r][1], r),
)

raw_discovered: list[tuple[str, str, str, dict, set[str]]] = []
seen_sessions: set[str] = set()
seen_endpoints: set[str] = set()

for real in ordered_reals:
    try:
        with open(real, encoding="utf-8") as f:
            raw = f.read().strip()
        if not raw:
            continue
        data = json.loads(raw)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        continue
    if not isinstance(data, dict) or not data:
        continue

    aliases = by_real[real]
    stems = set()
    for a in aliases:
        name = os.path.basename(a)
        stem = name[:-5] if name.endswith(".json") else name
        stems.add(stem)
        for pfx in ("colab_e2e_", "colab_exp_", "colab_"):
            if stem.startswith(pfx):
                stems.add(stem[len(pfx):])

    candidates = data["sessions"] if isinstance(data.get("sessions"), dict) else data
    for key, entry in candidates.items():
        if not isinstance(entry, dict):
            continue
        session = str(entry.get("name") or key).strip()
        if not session:
            continue
        endpoint = str(
            entry.get("endpoint") or entry.get("kernel_id") or entry.get("url") or ""
        ).strip()
        sess_key = session.lower()
        if sess_key in seen_sessions or (endpoint and endpoint in seen_endpoints):
            continue
        seen_sessions.add(sess_key)
        if endpoint:
            seen_endpoints.add(endpoint)

        base_label = _derive_label(session, entry)
        raw_discovered.append((base_label, session, real, entry, set(stems)))

# Sort deterministically before numbering duplicate accelerator labels.
raw_discovered.sort(key=lambda item: (item[0], item[1].lower(), item[2]))
discovered: list[tuple[str, str, str, set[str]]] = []
used_labels: dict[str, int] = {}
for base_label, session, real, entry, stems in raw_discovered:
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
