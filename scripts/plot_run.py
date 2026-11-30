"""Draw run trajectories and diagnostics from saved Webots telemetry."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FIELDS = (
    "time_s",
    "estimated_x_m",
    "estimated_y_m",
    "truth_x_m",
    "truth_y_m",
    "position_error_m",
    "camera_coverage_fraction",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, help="figure directory (default: run directory)")
    args = parser.parse_args()

    with (args.run / "telemetry.csv").open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
    if not rows:
        parser.error("telemetry.csv has no observations")
    values = {key: np.array([float(row[key]) for row in rows]) for key in FIELDS}
    summary = json.loads((args.run / "summary.json").read_text(encoding="utf-8"))
    metadata = summary["metadata"]
    scenario = metadata["scenario"].replace("_", " ").title()
    strategy = metadata.get("strategy", "Recorded run").replace("_", " ")
    title = f"{scenario} | {strategy} | seed {metadata['seed']}"
    delivered = f"{summary['delivered']}/{summary['target_deliveries']}"
    outcome = summary["termination_reason"].replace("_", " ")
    output = (args.output or args.run).resolve()
    output.mkdir(parents=True, exist_ok=True)

    truth_x, truth_y = values["truth_x_m"], values["truth_y_m"]
    fig, axis = plt.subplots(figsize=(7.6, 5.8), layout="constrained")
    axis.plot(truth_x, truth_y, color="#20608F", label="Simulator ground truth")
    axis.plot(
        values["estimated_x_m"], values["estimated_y_m"], "--",
        color="#B04A13", label="Estimated pose",
    )
    axis.scatter(truth_x[0], truth_y[0], color="#20608F", zorder=3, label="Start")
    axis.scatter(truth_x[-1], truth_y[-1], marker="X", color="#14283B", zorder=3, label="End")
    axis.set(
        xlabel="x forward from start (m)",
        ylabel="y left from start (m)",
        title=f"{title}\n{delivered} boxes delivered | {outcome}",
    )
    axis.set_aspect("equal", adjustable="box")
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncols=4, fontsize=9)
    axis.grid(alpha=0.23)
    fig.savefig(output / "trajectory.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(8.1, 5.8), sharex=True, layout="constrained")
    fig.suptitle(title)
    axes[0].plot(values["time_s"], values["position_error_m"], color="#B04A13")
    axes[0].set(ylabel="Position error (m)")
    axes[1].plot(values["time_s"], 100 * values["camera_coverage_fraction"], color="#20608F")
    axes[1].set(xlabel="Simulation time (s)", ylabel="Coverage proxy (%)", ylim=(0, 105))
    for axis in axes:
        axis.grid(alpha=0.23)
    fig.savefig(output / "diagnostics.png", dpi=160)
    plt.close(fig)
    print(f"Saved trajectory.png and diagnostics.png in {output}")


if __name__ == "__main__":
    main()
