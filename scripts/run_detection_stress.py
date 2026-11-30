"""Run real camera stress fixtures and retain raw data for before/after replay."""

import argparse
import json
from datetime import datetime
from pathlib import Path

from webots_runner import ROOT, default_home, run_webots


def replace_marker(source, marker, replacement):
    if source.count(marker) != 1:
        raise ValueError(f"Expected one stress-world marker: {marker!r}")
    return source.replace(marker, replacement, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--port", type=int, default=1269)
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()
    output = (
        args.output or ROOT / "artifacts" / f"stress_{datetime.now():%Y%m%d-%H%M%S}"
    ).resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error("output must be empty")
    output.mkdir(parents=True, exist_ok=True)
    world = output / "project/worlds/stress.wbt"
    world.parent.mkdir(parents=True)
    source = (ROOT / "worlds/detection_demo.wbt").read_text(encoding="utf-8")
    source = replace_marker(source, "DirectionalLight {", "DEF STRESS_LIGHT DirectionalLight {")
    source = replace_marker(
        source,
        "DEF DEMO_CAMERA Camera {",
        "DEF STRESS_CAMERA Camera {\n      recognition Recognition { segmentation TRUE }",
    )
    for i, colour in enumerate(("RED", "GREEN", "BLUE", "YELLOW")):
        label = " ".join(map(str, ((1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0))[i]))
        source = replace_marker(
            source,
            f"DEF BOX_{colour} Solid {{",
            f"DEF STRESS_BOX_{i} Solid {{\n  recognitionColors [ {label} ]",
        )
        # Only the four cargo materials get a name, independently of segmentation labels.
        marker = f"DEF {colour}_SHAPE Shape {{\n    appearance PBRAppearance {{"
        source = replace_marker(
            source,
            marker,
            f"DEF {colour}_SHAPE Shape {{\n    appearance DEF STRESS_MATERIAL_{i} PBRAppearance {{",
        )
    source += """\nDEF OCCLUDER Solid { name "stress occluder" translation 8 8 0.15 children [
  DEF OCCLUDER_SHAPE Shape {
    appearance PBRAppearance { baseColor 0.4 0.4 0.4 roughness 1 metalness 0 }
    geometry Box { size 0.12 0.16 0.3 } } ] boundingObject USE OCCLUDER_SHAPE }
"""
    world.write_text(source, encoding="utf-8")
    print(f"Output: {output}", flush=True)
    code = run_webots(
        default_home(),
        world,
        ROOT / "controllers/detection_stress/detection_stress.py",
        ["--output", output],
        output,
        port=args.port,
        show=args.show,
        timeout=180,
    )
    summary_path = output / "stress_summary.json"
    if code != 0 or not summary_path.is_file():
        raise RuntimeError(f"Stress capture failed. See {output / 'webots.log'}")
    if "Error:" in (output / "webots.log").read_text(encoding="utf-8"):
        raise RuntimeError("Webots reported an error; fixture results are not validated")
    overall = json.loads(summary_path.read_text(encoding="utf-8"))["overall"]
    print(json.dumps(overall, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
