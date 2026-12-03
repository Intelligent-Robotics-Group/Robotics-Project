#!/usr/bin/env bash
# Run a sequence of experiment trials on macOS.
#
# macOS has no virtual display, so Webots needs a logged-in desktop session and a
# visible window. Run this from Terminal.app in that session, not over SSH. On
# Linux use scripts/run_headless.sh instead.
#
# Usage:
#   bash scripts/run_batch_macos.sh
#   SEEDS="0 1 2 3" SCENARIO=warehouse bash scripts/run_batch_macos.sh
#   OUT=artifacts/my_batch SCENARIO=multi SEEDS="0" bash scripts/run_batch_macos.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

: "${WEBOTS_HOME:=/Applications/Webots.app}"
export WEBOTS_HOME

if [[ "$(uname -s)" != "Darwin" ]]; then
    echo "this script targets macOS; use scripts/run_headless.sh on Linux" >&2
    exit 1
fi
if [[ "$(launchctl managername 2>/dev/null)" != "Aqua" ]]; then
    echo "no desktop session: run from Terminal.app while logged in, not over SSH" >&2
    exit 1
fi
if [[ ! -d "$WEBOTS_HOME" ]]; then
    echo "WEBOTS_HOME not found: $WEBOTS_HOME" >&2
    exit 1
fi

SCENARIO="${SCENARIO:-single}"
SEEDS="${SEEDS:-0 1 2}"
MAX_TIME="${MAX_TIME:-90}"
OUT="${OUT:-artifacts/mac_batch}"
mkdir -p "$OUT"

passed=0
failed=0
for seed in $SEEDS; do
    echo "=== $SCENARIO seed $seed ==="
    # caffeinate keeps the display and the run awake while Webots renders.
    if caffeinate -dimsu uv run python scripts/run_experiment.py \
        --scenario "$SCENARIO" --seed "$seed" --max-time "$MAX_TIME" \
        --show --realtime --output "$OUT/${SCENARIO}_${seed}"; then
        passed=$((passed + 1))
    else
        failed=$((failed + 1))
        echo "  run failed, continuing"
    fi
done

echo "finished: $passed passed, $failed failed; outputs in $OUT"
