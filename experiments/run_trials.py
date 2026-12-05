import argparse
import csv
import os
import shutil
import subprocess
import sys
from pathlib import Path

from warebot.config import ExplorationStrategy, LocalizationBackend, load_config
from warebot.simulation.runlog import RUN_COLUMNS

ROOT = Path(__file__).resolve().parents[1]
WORLD = ROOT / "worlds" / "warehouse.wbt"
TRIALS = ROOT / "results" / "trials"
TABLE = ROOT / "results" / "trials.csv"
MAC_WEBOTS = "/Applications/Webots.app/Contents/MacOS/webots"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument(
        "--strategies",
        nargs="+",
        choices=[strategy.value for strategy in ExplorationStrategy],
        default=["lidar_frontier"],
    )
    parser.add_argument(
        "--localization",
        nargs="+",
        choices=[backend.value for backend in LocalizationBackend],
        default=[load_config().localization.backend.value],
    )
    parser.add_argument("--webots", default=MAC_WEBOTS if sys.platform == "darwin" else "webots")
    parser.add_argument("--port", type=int, default=1300)
    parser.add_argument("--timeout", type=float, default=3600.0)
    args = parser.parse_args()
    if shutil.which(args.webots) is None:
        parser.error(f"Webots not found at {args.webots}, pass --webots")

    TABLE.unlink(missing_ok=True)
    rows = [RUN_COLUMNS]
    for strategy in args.strategies:
        for localization in args.localization:
            for seed in args.seeds:
                output = TRIALS / f"{strategy}-{localization}-{seed}"
                run(args.webots, args.port, args.timeout, strategy, localization, seed, output)
                row = result(output, strategy, localization, seed)
                rows.append(row)
                print(f"{strategy} {localization} seed {seed}: {describe(row)}")
    write(TABLE, rows)
    print(f"saved {len(rows) - 1} runs to {TABLE}")
    state = RUN_COLUMNS.index("state")
    return 1 if any(row[state] == "failed" for row in rows[1:]) else 0


def run(
    webots: str,
    port: int,
    timeout: float,
    strategy: str,
    localization: str,
    seed: int,
    output: Path,
) -> None:
    output.mkdir(parents=True, exist_ok=True)
    for name in ("run.csv", "events.csv"):
        (output / name).unlink(missing_ok=True)
    environment = {
        **os.environ,
        "WAREBOT_MODE": "auto",
        "WAREBOT_STRATEGY": strategy,
        "WAREBOT_LOCALIZATION": localization,
        "WAREBOT_SEED": str(seed),
        "WAREBOT_OUTPUT": str(output),
    }
    command = [
        webots,
        "--batch",
        "--minimize",
        "--mode=fast",
        "--stdout",
        "--stderr",
        f"--port={port}",
        str(WORLD),
    ]
    with (output / "webots.log").open("w", encoding="utf-8") as log:
        try:
            subprocess.run(
                command,
                env=environment,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            log.write(f"stopped after {timeout:g} s\n")


def result(output: Path, strategy: str, localization: str, seed: int) -> list[str]:
    path = output / "run.csv"
    if not path.exists():
        return [strategy, localization, str(seed), "failed", *[""] * (len(RUN_COLUMNS) - 4)]
    with path.open(newline="", encoding="utf-8") as file:
        header, row = csv.reader(file)
    if header != RUN_COLUMNS:
        raise ValueError(f"{path} has other columns than expected")
    return row


def describe(row: list[str]) -> str:
    values = dict(zip(RUN_COLUMNS, row, strict=True))
    if values["state"] == "failed":
        return "failed, see webots.log in its folder"
    return (
        f"{values['state']}, delivered {values['delivered']} of {values['cargo']} "
        f"in {float(values['time_s']):.0f} s and {float(values['distance_m']):.0f} m, "
        f"collisions {values['collisions_static']} static {values['collisions_moving']} moving"
    )


def write(path: Path, rows: list[list[str]]) -> None:
    partial = path.with_name(path.name + ".part")
    with partial.open("w", newline="", encoding="utf-8") as file:
        csv.writer(file).writerows(rows)
    partial.replace(path)


if __name__ == "__main__":
    raise SystemExit(main())
