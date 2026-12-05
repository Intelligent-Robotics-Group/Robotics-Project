import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

RESULTS = Path(__file__).resolve().parents[1] / "results"
COLORS = ["#2a78d6", "#eb6834", "#2f9e66", "#8e5cd9", "#c2410c"]
SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
MUTED = "#52514e"
PANELS = [
    ("found", "distance_m", "Distance travelled (m)", "Boxes found"),
    ("delivered", "time_s", "Time (s)", "Boxes delivered"),
]

Rows = list[dict[str, str]]


def read(path: Path) -> Rows:
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def setup(run: dict[str, str]) -> str:
    return f"{run['strategy']}, {run['localization']}"


def curve(run: dict[str, str], event: str, column: str) -> tuple[list[float], list[int]]:
    folder = f"{run['strategy']}-{run['localization']}-{run['seed']}"
    events = read(RESULTS / "trials" / folder / "events.csv")
    at = [float(row[column]) for row in events if row["event"] == event]
    return [0.0, *at, float(run[column])], [0, *range(1, len(at) + 1), len(at)]


def plot(runs: Rows) -> Path:
    finished = [run for run in runs if run["state"] != "failed"]
    strategies = list(dict.fromkeys(setup(run) for run in finished))
    colors = dict(zip(strategies, COLORS, strict=False))
    figure, axes = plt.subplots(1, 2, figsize=(10.4, 4.4), facecolor=SURFACE, sharey=True)
    for panel, (event, column, label, title) in zip(axes, PANELS, strict=True):
        for run in finished:
            panel.step(
                *curve(run, event, column),
                where="post",
                color=colors[setup(run)],
                linewidth=2,
                alpha=0.7,
            )
        panel.set_title(title, color=TEXT, loc="left", fontsize=10)
        panel.set_xlabel(label, color=TEXT)
        panel.set_facecolor(SURFACE)
        panel.grid(axis="y", color="#e4e3df", linewidth=0.8)
        panel.tick_params(colors=MUTED, length=0)
        for spine in panel.spines.values():
            spine.set_visible(False)
    axes[0].set_yticks(range(int(finished[0]["cargo"]) + 1))
    if len(strategies) > 1:
        handles = [plt.Line2D([], [], color=colors[name], linewidth=2) for name in strategies]
        figure.legend(handles, strategies, loc="lower center", ncol=2, frameon=False, fontsize=9)
    figure.suptitle(
        f"One line per run, {', '.join(strategies)}", color=TEXT, x=0.02, ha="left", fontsize=11
    )
    figure.tight_layout(rect=(0, 0.06 if len(strategies) > 1 else 0, 1, 1))
    path = RESULTS / "trials.png"
    figure.savefig(path, dpi=200, facecolor=SURFACE)
    return path


def summary(runs: Rows) -> list[str]:
    groups = defaultdict(list)
    for run in runs:
        groups[setup(run)].append(run)
    done = {
        strategy: {run["seed"] for run in group if run["state"] == "done"}
        for strategy, group in groups.items()
    }
    shared = set.intersection(*done.values())
    lines = [f"seeds on which every strategy delivered every box: {len(shared)}"]
    for strategy, group in groups.items():
        static = sum(int(run["collisions_static"] or 0) for run in group)
        moving = sum(int(run["collisions_moving"] or 0) for run in group)
        line = (
            f"{strategy}: {len(done[strategy])} of {len(group)} runs delivered every box, "
            f"collisions {static} static {moving} moving"
        )
        compared = [run for run in group if run["seed"] in shared]
        if compared:
            times = [float(run["time_s"]) for run in compared]
            travelled = [float(run["distance_m"]) for run in compared]
            line += (
                f", on those seeds mean {mean(times):.0f} s ({min(times):.0f} to {max(times):.0f})"
                f" and {mean(travelled):.0f} m"
            )
        lines.append(line)
    return lines


if __name__ == "__main__":
    trials = read(RESULTS / "trials.csv")
    print(f"saved {plot(trials)}")
    print("\n".join(summary(trials)))
