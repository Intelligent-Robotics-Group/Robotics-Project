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
SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
MUTED = "#52514e"
RELIABLE = 0.9


def load() -> tuple[list[float], list[float], np.ndarray]:
    hits = defaultdict(list)
    with (RESULTS / "detection.csv").open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            cell = float(row["nominal_distance_m"]), float(row["nominal_bearing_rad"])
            hits[cell].append(int(row["detected"]))
    distances = sorted({distance for distance, _ in hits})
    bearings = sorted({bearing for _, bearing in hits})
    rate = np.array([[np.mean(hits[d, b]) for b in bearings] for d in distances])
    return distances, bearings, rate


def edges(values: list[float]) -> np.ndarray:
    step = values[1] - values[0]
    return np.append(np.array(values) - step / 2, values[-1] + step / 2)


def plot(distances: list[float], bearings: list[float], rate: np.ndarray) -> Path:
    half_fov = math.degrees(load_config().camera.horizontal_fov / 2)
    figure, axes = plt.subplots(figsize=(6.4, 5.2), facecolor=SURFACE)
    axes.set_facecolor(SURFACE)
    mesh = axes.pcolormesh(
        np.degrees(edges(bearings)),
        edges(distances),
        rate,
        cmap=LinearSegmentedColormap.from_list("detection", RAMP),
        vmin=0.0,
        vmax=1.0,
        edgecolors=SURFACE,
        linewidth=1.5,
    )
    for side in (-half_fov, half_fov):
        axes.axvline(side, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
    axes.annotate(
        "camera field of view",
        xy=(half_fov, edges(distances)[-1]),
        xytext=(-4, 4),
        textcoords="offset points",
        ha="left",
        va="bottom",
        fontsize=8,
        color=MUTED,
    )
    axes.invert_xaxis()
    axes.set_xlabel("Bearing of the box (degrees, left of the robot is positive)", color=TEXT)
    axes.set_ylabel("Distance to the box (m)", color=TEXT)
    axes.set_title("How often the red cargo box is detected", color=TEXT, loc="left", pad=22)
    axes.tick_params(colors=MUTED, length=0)
    for spine in axes.spines.values():
        spine.set_visible(False)
    bar = figure.colorbar(mesh, ax=axes, pad=0.03)
    bar.set_label("Share of trials detected", color=TEXT)
    bar.ax.tick_params(colors=MUTED, length=0)
    bar.outline.set_visible(False)
    figure.tight_layout()
    path = RESULTS / "detection.png"
    figure.savefig(path, dpi=200, facecolor=SURFACE)
    return path


def summary(distances: list[float], bearings: list[float], rate: np.ndarray) -> str:
    half_fov = load_config().camera.horizontal_fov / 2
    inside = [index for index, bearing in enumerate(bearings) if abs(bearing) < half_fov]
    reliable = [d for d, row in zip(distances, rate, strict=True) if row[inside].min() >= RELIABLE]
    seen = [d for d, row in zip(distances, rate, strict=True) if row[inside].max() > 0.0]
    return (
        f"inside the field of view: at least {RELIABLE:.0%} of trials detected "
        f"from {reliable[0]:.1f} m to {reliable[-1]:.1f} m, some up to {seen[-1]:.1f} m"
    )


if __name__ == "__main__":
    grid = load()
    print(f"saved {plot(*grid)}")
    print(summary(*grid))
