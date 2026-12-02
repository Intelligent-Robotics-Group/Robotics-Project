import csv
import math
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from warebot.config import load_config

RESULTS = Path(__file__).resolve().parents[1] / "results"
RAMP = ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]
SHADES = {"1.00": "#0d366b", "0.75": "#1c5cab", "0.50": "#3987e5", "0.25": "#86b6ef"}
SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
MUTED = "#52514e"
RELIABLE = 0.9
CENTRAL = 0.3

Rows = list[dict[str, str]]


def load() -> Rows:
    with (RESULTS / "detection.csv").open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def rates(rows: Rows, *keys: str) -> dict[tuple[str, ...], float]:
    hits = defaultdict(list)
    for row in rows:
        hits[tuple(row[key] for key in keys)].append(int(row["detected"]))
    return {key: float(np.mean(values)) for key, values in hits.items()}


def colors(rows: Rows) -> list[str]:
    return list(dict.fromkeys(row["color"] for row in rows))


def edges(values: list[float]) -> np.ndarray:
    step = values[1] - values[0]
    return np.append(np.array(values) - step / 2, values[-1] + step / 2)


def panels(height: float) -> tuple[plt.Figure, np.ndarray]:
    return plt.subplots(2, 2, figsize=(9.6, height), facecolor=SURFACE, sharex=True, sharey=True)


def style(axes: plt.Axes) -> None:
    axes.set_facecolor(SURFACE)
    axes.tick_params(colors=MUTED, length=0)
    for spine in axes.spines.values():
        spine.set_visible(False)


def plot_colors(rows: Rows) -> Path:
    unscreened = [row for row in rows if row["visible_fraction"] == "1.00"]
    rate = rates(unscreened, "color", "nominal_distance_m", "nominal_bearing_rad")
    distances = sorted({float(distance) for _, distance, _ in rate})
    bearings = sorted({float(bearing) for _, _, bearing in rate})
    half_fov = math.degrees(load_config().camera.horizontal_fov / 2)
    figure, grid = panels(7.8)
    for axes, color in zip(grid.flat, colors(rows), strict=True):
        cells = [[rate[color, f"{d:.1f}", f"{b:z.1f}"] for b in bearings] for d in distances]
        mesh = axes.pcolormesh(
            np.degrees(edges(bearings)),
            edges(distances),
            cells,
            cmap=LinearSegmentedColormap.from_list("detection", RAMP),
            vmin=0.0,
            vmax=1.0,
            edgecolors=SURFACE,
            linewidth=1.0,
        )
        for side in (-half_fov, half_fov):
            axes.axvline(side, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
        axes.set_title(f"{color} box", color=TEXT, loc="left", fontsize=10)
        style(axes)
    grid[0, 0].invert_xaxis()
    figure.supxlabel("Bearing of the box (degrees, left of the robot is positive)", color=TEXT)
    figure.supylabel("Distance to the box (m)", color=TEXT)
    figure.suptitle(
        "How often each cargo colour is detected (dashed: camera field of view)",
        color=TEXT,
        x=0.02,
        ha="left",
    )
    figure.tight_layout()
    bar = figure.colorbar(mesh, ax=grid, pad=0.02)
    bar.set_label("Share of trials detected", color=TEXT)
    bar.ax.tick_params(colors=MUTED, length=0)
    bar.outline.set_visible(False)
    path = RESULTS / "detection.png"
    figure.savefig(path, dpi=200, facecolor=SURFACE)
    return path


def plot_occlusion(rows: Rows) -> Path:
    central = [row for row in rows if abs(float(row["nominal_bearing_rad"])) <= CENTRAL + 1e-9]
    rate = rates(central, "color", "visible_fraction", "nominal_distance_m")
    distances = sorted({float(distance) for _, _, distance in rate})
    figure, grid = panels(7.0)
    for axes, color in zip(grid.flat, colors(rows), strict=True):
        for visible, shade in SHADES.items():
            values = [rate[color, visible, f"{d:.1f}"] for d in distances]
            axes.plot(
                distances,
                values,
                color=shade,
                linewidth=2,
                marker="o",
                markersize=4,
                label=f"{float(visible):.0%} of the box visible",
            )
        axes.set_title(f"{color} box", color=TEXT, loc="left", fontsize=10)
        axes.set_ylim(-0.03, 1.03)
        axes.grid(axis="y", color="#e4e3df", linewidth=0.8)
        style(axes)
    handles, labels = grid[0, 0].get_legend_handles_labels()
    figure.legend(
        handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=9, labelcolor=TEXT
    )
    figure.supxlabel("Distance to the box (m)", color=TEXT, y=0.07)
    figure.supylabel("Share of trials detected", color=TEXT)
    figure.suptitle(
        "Detection of a partly hidden box, within 0.3 rad of straight ahead",
        color=TEXT,
        x=0.02,
        ha="left",
    )
    figure.tight_layout(rect=(0, 0.08, 1, 1))
    path = RESULTS / "occlusion.png"
    figure.savefig(path, dpi=200, facecolor=SURFACE)
    return path


def summary(rows: Rows) -> list[str]:
    central = [row for row in rows if abs(float(row["nominal_bearing_rad"])) <= CENTRAL + 1e-9]
    rate = rates(central, "color", "visible_fraction", "nominal_distance_m")
    lines = []
    for color in colors(rows):
        reach = []
        for visible in SHADES:
            good = [float(d) for (c, v, d), value in rate.items() if (c, v) == (color, visible)]
            good = [d for d in good if rate[color, visible, f"{d:.1f}"] >= RELIABLE]
            reach.append(f"{float(visible):.0%} visible up to {max(good):.1f} m" if good else "-")
        lines.append(f"{color}: at least {RELIABLE:.0%} detected with " + ", ".join(reach))
    return lines


if __name__ == "__main__":
    trials = load()
    print(f"saved {plot_colors(trials)}")
    print(f"saved {plot_occlusion(trials)}")
    print("\n".join(summary(trials)))
