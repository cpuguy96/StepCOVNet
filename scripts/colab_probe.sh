#!/usr/bin/env bash
# Bounded, non-hanging live Colab train.log probe across active sessions.
# Uses OS-level `timeout --kill-after=5` + `-f <tmpfile>` (never unbounded stdin heredoc).
set -euo pipefail

TIERS=("$@")
if [ "${#TIERS[@]}" -eq 0 ]; then
  TIERS=(l4 t4 tpu)
fi

TIMEOUT_SEC="${COLAB_PROBE_TIMEOUT_SEC:-25}"
EXEC_TIMEOUT_SEC="${COLAB_PROBE_EXEC_TIMEOUT_SEC:-15}"
STATE_PREFIX="${COLAB_STATE_PREFIX:-/tmp/colab_e2e_}"
TAIL_LINES="${COLAB_PROBE_TAIL_LINES:-10}"

TMP_PY="$(mktemp /tmp/colab_probe_XXXXXX.py)"
trap 'rm -f "$TMP_PY"' EXIT
cat <<PY > "$TMP_PY"
import glob, os
logs = sorted(glob.glob('/content/runs/*/train.log'), key=os.path.getmtime, reverse=True)
if not logs:
    print('no train.log')
else:
    print('LOG:', logs[0])
    with open(logs[0], errors='replace') as f:
        print(''.join(f.readlines()[-${TAIL_LINES}:]), end='')
PY

for tier in "${TIERS[@]}"; do
  echo "=== ${tier} ==="
  cfg="${STATE_PREFIX}${tier}.json"
  if [ -f "$cfg" ]; then
    PYTHON_KEYRING_BACKEND=keyrings.alt.file.PlaintextKeyring \
      timeout --kill-after=5 "$TIMEOUT_SEC" \
      colab --auth oauth2 --config "$cfg" exec -s "exp-${tier}" \
      --timeout "$EXEC_TIMEOUT_SEC" -f "$TMP_PY" 2>&1 \
      || echo "(${tier} exec failed/timed out)"
  else
    echo "(${cfg} missing)"
  fi
done
