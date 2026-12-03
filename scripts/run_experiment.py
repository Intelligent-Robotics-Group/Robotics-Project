"""Reproduce sensor-driven cargo missions and save raw evidence locally."""

import argparse
import hashlib
import importlib.metadata
import json
import math
import random
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from webots_runner import ROOT, default_home, run_webots

from warebot.experiments import source_fingerprint


def scenario_world(output, scenario, seed):
    rng = random.Random(seed)
    positions = [(-0.9, -0.3)]
    if scenario in ("multi", "multi_dynamic"):
        positions = [(-0.9, -0.8), (1.3, -1.3), (0.7, 1.1), (2.1, 1.3), (-2.2, 1.1)]
    if scenario == "warehouse":
        positions = [(2.3, 1.4)]
    if scenario == "empty":
        positions = []
    positions = [(x + rng.uniform(-0.08, 0.08), y + rng.uniform(-0.08, 0.08)) for x, y in positions]
    obstacles = [(-0.5, -0.8, 0.1, 2.4), (1.2, 0.6, 1.2, 0.4), (2.0, -1.2, 0.4, 1.0)]
    if scenario != "warehouse":
        obstacles = []
    moving = None
    if scenario == "multi_dynamic":
        # Sample the whole arena; exclude overlaps and the moving fixture's lane.
        positions = []
        for _ in range(5000):
            x, y = rng.uniform(-2.3, 2.4), rng.uniform(-1.45, 1.45)
            if (x + 2.4) ** 2 + (y + 1.4) ** 2 < 0.9**2:
                continue
            if abs(x - 0.1) < 0.45 and abs(y) < 1.4:
                continue
            if any((x - px) ** 2 + (y - py) ** 2 < 0.65**2 for px, py in positions):
                continue
            positions.append((x, y))
            if len(positions) == 5:
                break
        if len(positions) != 5:
            raise RuntimeError("could not sample five non-overlapping cargo positions")
        waypoints = [rng.uniform(-1.0, 1.0)]
        while len(waypoints) < 8:
            candidate = rng.uniform(-1.0, 1.0)
            if abs(candidate - waypoints[-1]) >= 0.4:
                waypoints.append(candidate)
        moving = {
            "x": 0.1,
            "waypoints_y_m": waypoints,
            "speed_mps": 0.12,
            "radius_m": 0.18,
            "motion": "seeded one-dimensional waypoint loop",
        }
    header = f"""#VRML_SIM R2025a utf8
EXTERNPROTO "https://raw.githubusercontent.com/cyberbotics/webots/R2025a/projects/objects/floors/protos/RectangleArena.proto"
EXTERNPROTO "https://raw.githubusercontent.com/cyberbotics/webots/R2025a/projects/robots/robotis/turtlebot/protos/TurtleBot3Burger.proto"
EXTERNPROTO "https://raw.githubusercontent.com/cyberbotics/webots/R2025a/projects/devices/robotis/protos/RobotisLds01.proto"
WorldInfo {{ basicTimeStep 32 randomSeed {seed} }}
Viewpoint {{ orientation -0.577350269 0.577350269 0.577350269 2.094395102 position 0 0 9.5 }}
Background {{ skyColor [ 0.75 0.78 0.82 ] }}
DirectionalLight {{ direction -0.4 -0.3 -1 intensity 2 }}
RectangleArena {{ floorSize 6 4 wallHeight 0.5
  floorAppearance PBRAppearance {{ baseColor 0.82 0.82 0.8 roughness 1 metalness 0 }} }}
DEF DROPOFF Pose {{ translation -2.4 -1.4 0.001 children [ Shape {{
  appearance PBRAppearance {{ baseColor 0.1 0.6 0.25 roughness 1 metalness 0 }}
  geometry Box {{ size 0.6 0.6 0.002 }} }} ] }}
DEF DELIVERY_BAY Pose {{ translation -2.75 -2.3 0 }}
"""
    nodes = []
    colours = ((0.9, 0.05, 0.05), (0.05, 0.05, 0.9), (0.9, 0.9, 0.05), (0.05, 0.9, 0.05))
    for index, (x, y) in enumerate(positions):
        rgb = " ".join(map(str, colours[index % len(colours)]))
        nodes.append(f"""DEF CARGO_{index} Solid {{ translation {x} {y} 0.1 children [
  DEF CARGO_SHAPE_{index} Shape {{
    appearance PBRAppearance {{ baseColor {rgb} roughness 1 metalness 0 }}
    geometry Box {{ size 0.2 0.2 0.2 }} }} ]
  name "cargo {index}" boundingObject USE CARGO_SHAPE_{index} }}""")
    for index, (x, y, width, height) in enumerate(obstacles):
        nodes.append(f"""Solid {{ translation {x} {y} 0.25 children [
  DEF SHELF_{index} Shape {{
    appearance PBRAppearance {{ baseColor 0.35 0.42 0.5 roughness 1 metalness 0 }}
    geometry Box {{ size {width} {height} 0.5 }} }} ] boundingObject USE SHELF_{index} }}""")
    if moving is not None:
        start_y = moving["waypoints_y_m"][0]
        nodes.append(f"""DEF MOVING_OBSTACLE Solid {{
  translation {moving["x"]} {start_y} 0.22
  children [ DEF MOVING_SHAPE Shape {{
    appearance PBRAppearance {{ baseColor 0.3 0.3 0.3 roughness 1 metalness 0 }}
    geometry Cylinder {{ radius 0.18 height 0.44 }} }} ]
  name "seeded moving obstacle" boundingObject USE MOVING_SHAPE }}""")
    tail = """TurtleBot3Burger { translation -2.4 -1.4 0 supervisor TRUE controller "<extern>"
  extensionSlot [ RobotisLds01 { }
    Camera { translation 0.08 0 -0.033 name "camera" fieldOfView 1.085 width 320 height 240 }
  ] }
"""
    world = output / "project/worlds/scenario.wbt"
    world.parent.mkdir(parents=True)
    world.write_text(header + "\n".join(nodes) + "\n" + tail, encoding="utf-8")
    metadata = {
        "scenario": scenario,
        "seed": seed,
        "initial_world_pose": [-2.4, -1.4, 0],
        "cargo_positions_world": positions,
        "obstacles_world": obstacles,
        "floor_size_m": [6, 4],
        "truth_use": "evaluation and virtual cargo handling only",
        "moving_obstacle": moving,
        "layout_distribution": (
            "whole-arena rejection sampling" if moving else "fixed layout with +/-0.08 m jitter"
        ),
        "fixture_sha256": hashlib.sha256(world.read_bytes()).hexdigest(),
    }
    return world, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scenario",
        choices=(
            "single",
            "multi",
            "multi_dynamic",
            "warehouse",
            "empty",
            "pickup-failure",
            "dropoff-failure",
        ),
        default="single",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--strategy", choices=("lidar_frontier", "camera_priority"), default="lidar_frontier"
    )
    parser.add_argument("--max-time", type=float, default=300.0)
    parser.add_argument("--webots-home", type=Path, default=default_home())
    parser.add_argument("--output", type=Path)
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--port", type=int, default=1259)
    parser.add_argument("--realtime", action="store_true")
    args = parser.parse_args()
    if not math.isfinite(args.max_time) or args.max_time <= 0:
        parser.error("--max-time must be finite and positive")
    output = (
        args.output
        or ROOT / "artifacts" / f"{args.scenario}_{args.seed}_{datetime.now():%Y%m%d-%H%M%S-%f}"
    ).resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error("output must be empty; omit --output for a unique directory")
    output.mkdir(parents=True, exist_ok=True)
    world, metadata = scenario_world(output, args.scenario, args.seed)
    metadata.update(
        {"strategy": args.strategy, "max_time_s": args.max_time, "remote_sync_verified": False}
    )
    metadata["python_version"] = sys.version
    metadata["dependencies"] = {
        name: importlib.metadata.version(name) for name in ("numpy", "opencv-python", "matplotlib")
    }
    metadata["source_sha256"] = source_fingerprint(ROOT)
    try:
        metadata["base_commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        metadata["base_commit"] = "unknown"
    config = output / "run_config.json"
    config.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Output: {output}", flush=True)
    exit_code = run_webots(
        args.webots_home,
        world,
        ROOT / "controllers/autonomous/autonomous.py",
        ["--config", config, "--output", output],
        output,
        show=args.show,
        port=args.port,
        realtime=args.realtime,
        timeout=300,
    )
    summary = output / "summary.json"
    if not summary.is_file():
        print(f"No summary (controller exit {exit_code}); inspect webots.log")
        return 1
    if "Error:" in (output / "webots.log").read_text(encoding="utf-8"):
        print("Webots reported an error; inspect webots.log")
        return 1
    result = json.loads(summary.read_text(encoding="utf-8"))
    print(
        json.dumps(
            {
                key: result.get(key)
                for key in (
                    "acceptance_passed",
                    "success",
                    "termination_reason",
                    "delivered",
                    "target_deliveries",
                    "elapsed_s",
                    "collision_episodes",
                    "position_rmse_m",
                )
            },
            indent=2,
        )
    )
    return 0 if exit_code == 0 and result.get("acceptance_passed", result["success"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
