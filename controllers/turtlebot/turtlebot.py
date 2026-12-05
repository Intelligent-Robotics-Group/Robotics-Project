import os
import sys
from pathlib import Path

VENV = Path(__file__).resolve().parents[2] / ".venv"

if Path(sys.prefix).resolve() != VENV.resolve():
    python = VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not python.exists():
        sys.exit(f"{python} is missing, run `uv sync` in the repository root first")
    if os.environ.get("WAREBOT_VENV") == str(VENV):
        sys.exit(f"could not switch to the interpreter in {VENV}")
    os.environ["WAREBOT_VENV"] = str(VENV)
    os.execv(python, [str(python), "-u", *sys.argv])

if "calibrate" in sys.argv[1:]:
    from calibration import run
elif os.environ.get("WAREBOT_MODE") == "auto":
    from autonomous import run
else:
    from session import run

run()
