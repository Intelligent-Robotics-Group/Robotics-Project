"""Camera detection evidence and replay. No simulator truth is used for detection."""

import argparse
import csv
import json
import math
from dataclasses import asdict
from pathlib import Path

import cv2

from warebot.perception.detection import ColorCargoDetector
from warebot.recording import load

FIELDS = (
    "time_s",
    "detected",
    "color",
    "bearing_rad",
    "distance_m",
    "x_forward_m",
    "y_left_m",
    "distance_source",
    "pixel_x",
    "pixel_y",
    "pixel_width",
    "pixel_height",
)


class DetectionDemo:
    """Write CSV rows and periodic raw/annotated images from actual camera frames."""

    def __init__(self, detector: ColorCargoDetector, output: Path, show: bool = False):
        self.detector = detector
        self.output = output
        self.show = show
        output.mkdir(parents=True, exist_ok=True)
        self._file = (output / "detections.csv").open("w", newline="", encoding="utf-8")
        self._csv = csv.DictWriter(self._file, fieldnames=FIELDS)
        self._csv.writeheader()
        self._last_saved = -math.inf
        self._last_status = None
        self._index = 0
        (output / "calibration.json").write_text(
            json.dumps(asdict(detector.config), indent=2), encoding="utf-8"
        )

    def update(self, time, image, scan, *, save_frame=False):
        candidates = self.detector.detect_candidates(image, scan)
        rows = []
        for candidate in candidates:
            detection = candidate.detection
            x, y, width, height = candidate.bbox
            rows.append(
                dict(
                    zip(
                        FIELDS,
                        (
                            time,
                            True,
                            detection.color,
                            detection.bearing,
                            detection.distance,
                            detection.distance * math.cos(detection.bearing),
                            detection.distance * math.sin(detection.bearing),
                            candidate.distance_source,
                            x,
                            y,
                            width,
                            height,
                        ),
                        strict=True,
                    )
                )
            )
        self._csv.writerows(rows or [{"time_s": time, "detected": False}])
        self._file.flush()
        preview = image[:, :, :3].copy()
        for index, candidate in enumerate(candidates, 1):
            x, y, width, height = candidate.bbox
            detection = candidate.detection
            cv2.rectangle(preview, (x, y), (x + width, y + height), (255, 255, 255), 1)
            label = f"#{index}"
            cv2.putText(
                preview,
                label,
                (max(0, x - 10), max(28, y - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.33,
                (255, 255, 255),
                1,
            )
            forward = detection.distance * math.cos(detection.bearing)
            left = detection.distance * math.sin(detection.bearing)
            cv2.putText(
                preview,
                f"#{index} {detection.color}: x={forward:.2f} y={left:+.2f} m",
                (5, 18 + 14 * index),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                (0, 0, 0),
                1,
            )
        status = tuple(candidate.detection.color for candidate in candidates)
        cv2.putText(
            preview,
            f"detected={bool(candidates)} count={len(candidates)}",
            (5, 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (0, 0, 0),
            1,
        )
        if save_frame or time - self._last_saved >= 1.0 or status != self._last_status:
            stem = f"frame_{self._index:05d}"
            for suffix, pixels in (("raw", image), ("detected", preview)):
                # imencode/tofile supports Windows paths containing Chinese.
                ok, encoded = cv2.imencode(".png", pixels)
                if not ok:
                    raise OSError("could not encode camera frame")
                encoded.tofile(self.output / f"{stem}_{suffix}.png")
            positions = [
                (r["color"], round(r["x_forward_m"], 2), round(r["y_left_m"], 2)) for r in rows
            ]
            print(
                f"[detection] t={time:.2f} detected={bool(candidates)} boxes={positions}",
                flush=True,
            )
            self._index += 1
            self._last_saved, self._last_status = time, status
        if self.show:
            cv2.imshow("Cargo detection (x forward, y left; metres)", preview)
            cv2.waitKey(1)
        return candidates

    def close(self):
        self._file.close()
        if self.show:
            cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", nargs="?", type=Path, help="Webots recording .npz")
    parser.add_argument("--image", type=Path, help="single image; uses camera-height distance")
    parser.add_argument("--output", type=Path, default=Path("artifacts/detection_replay"))
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()
    if (args.recording is None) == (args.image is None):
        parser.error("provide either a recording or --image")
    demo = DetectionDemo(ColorCargoDetector(), args.output, args.show)
    try:
        if args.image is not None:
            import numpy as np

            image = cv2.imdecode(np.fromfile(args.image, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                parser.error(f"cannot read {args.image}")
            demo.update(0.0, image, None)
            if args.show:
                cv2.waitKey(0)
        else:
            for frame in load(args.recording):
                if frame.observation.image is not None:
                    demo.update(
                        frame.observation.time, frame.observation.image, frame.observation.scan
                    )
    finally:
        demo.close()


if __name__ == "__main__":
    main()
