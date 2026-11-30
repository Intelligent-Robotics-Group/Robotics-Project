"""Plot delivered boxes, mission outcomes, and collisions for paired trials."""

import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

STRATEGIES = (
    ("lidar_frontier", "LiDAR frontier", "#256D94"),
    ("camera_priority", "Local camera grid", "#9E4D20"),
)
SCENARIO_LABELS = {
    "multi_dynamic": "Moving-obstacle scenario",
    "multi": "Fixed five-box scenario",
    "warehouse": "Warehouse scenario",
}


def plot_comparison(data, output):
    runs = {(run["seed"], run["strategy"]): run for run in data["runs"]}
    seeds = sorted({seed for seed, _ in runs})
    expected = {(seed, strategy) for seed in seeds for strategy, _, _ in STRATEGIES}
    if not seeds or len(runs) != len(data["runs"]) or runs.keys() != expected:
        raise ValueError("Expected one trial per seed and strategy")

    target = data["target_deliveries"]
    scenario = data["scenario"]
    scenario_label = SCENARIO_LABELS.get(scenario, scenario.replace("_", " ").capitalize())
    figure = Figure(figsize=(max(8.5, 2 + 1.3 * len(seeds)), 6.4), layout="constrained")
    FigureCanvasAgg(figure)
    deliveries, collisions = figure.subplots(2, 1, sharex=True)
    figure.suptitle(f"Paired strategy comparison · {scenario_label}", fontsize=17)

    positions = np.arange(len(seeds))
    for index, (strategy, label, color) in enumerate(STRATEGIES):
        paired = [runs[seed, strategy] for seed in seeds]
        x = positions + (index - 0.5) * 0.40
        delivered_counts = [run["delivered"] for run in paired]
        collision_counts = [run["collision_episodes"] for run in paired]
        delivery_bars = deliveries.bar(x, delivered_counts, width=0.34, color=color, label=label)
        collision_bars = collisions.bar(x, collision_counts, width=0.34, color=color)
        deliveries.bar_label(
            delivery_bars,
            labels=[
                f"{run['delivered']}/{target}\n{'Pass' if run['success'] else 'Fail'}"
                for run in paired
            ],
            color=color,
            fontsize=10,
            padding=4,
        )
        collisions.bar_label(collision_bars, color=color, fontsize=10, padding=4, fmt="%.0f")

    deliveries.set(ylabel="Delivered boxes", ylim=(0, target + max(1.4, target * 0.24)))
    highest_collision_count = max(run["collision_episodes"] for run in runs.values())
    collisions.set(
        xlabel="Paired random seed",
        ylabel="Collision episodes",
        ylim=(0, highest_collision_count + max(1, highest_collision_count * 0.18)),
    )
    collisions.set_xticks(positions, [str(seed) for seed in seeds])
    figure.legend(
        *deliveries.get_legend_handles_labels(), loc="outside lower center", ncols=2, frameon=False
    )
    for axis in (deliveries, collisions):
        axis.set_axisbelow(True)
        axis.yaxis.set_major_locator(MaxNLocator(integer=True))
        axis.grid(axis="y", color="#DDE5EA", linewidth=0.75)
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(length=0, pad=6)

    figure.savefig(output, format="png", dpi=180)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("comparison", type=Path)
    parser.add_argument("--output", type=Path, help="PNG path (default: beside the input)")
    args = parser.parse_args()
    output = args.output or args.comparison.with_suffix(".png")
    if output.resolve() == args.comparison.resolve():
        parser.error("output must not overwrite the input comparison")

    data = json.loads(args.comparison.read_text(encoding="utf-8"))
    output.parent.mkdir(parents=True, exist_ok=True)
    plot_comparison(data, output)
    print(f"Saved paired strategy plot to {output}")


if __name__ == "__main__":
    main()
