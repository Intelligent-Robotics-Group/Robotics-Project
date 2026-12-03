#!/usr/bin/env bash
# Run a launcher under a throw-away X server, for Linux servers and CI.
#
# Usage:
#   scripts/run_headless.sh uv run python scripts/run_experiment.py --scenario single --seed 0
#
# Everything after the script name is executed as given with DISPLAY pointing at a
# virtual screen. Software rendering is the default because CI machines rarely expose
# a GPU. macOS has no equivalent: run Webots from a desktop session instead.
set -euo pipefail

WIDTH="${XVFB_WIDTH:-1280}"
HEIGHT="${XVFB_HEIGHT:-1024}"
DEPTH="${XVFB_DEPTH:-24}"

export LIBGL_ALWAYS_SOFTWARE="${LIBGL_ALWAYS_SOFTWARE:-1}"
export PYTHONUNBUFFERED=1

if ! command -v xvfb-run >/dev/null 2>&1; then
    echo "xvfb-run is missing: sudo apt-get install -y xvfb libgl1 libxkbcommon0 libxrandr2" >&2
    exit 1
fi

exec xvfb-run --auto-servernum --server-args="-screen 0 ${WIDTH}x${HEIGHT}x${DEPTH}" "$@"
