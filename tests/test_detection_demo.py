import csv

import cv2
import numpy as np

from warebot.perception.demo import DetectionDemo
from warebot.perception.detection import ColorCargoDetector


def test_demo_logs_presence_and_absence_in_robot_coordinates(tmp_path):
    output = tmp_path / "output_\u68c0\u6d4b"
    demo = DetectionDemo(ColorCargoDetector(), output)
    image = np.full((240, 320, 3), 180, np.uint8)
    image[90:150, 80:120] = (0, 0, 255)
    try:
        demo.update(0.0, image, None)
        demo.update(1.0, np.full_like(image, 180), None)
    finally:
        demo.close()
    with (output / "detections.csv").open(encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    assert len(rows) == 2
    assert rows[0]["detected"] == "True"
    assert rows[0]["color"] == "red"
    assert float(rows[0]["x_forward_m"]) > 0
    assert float(rows[0]["y_left_m"]) > 0  # object is left of the camera centre
    assert rows[0]["distance_source"] == "camera_height"
    assert rows[1]["detected"] == "False"
    assert rows[1]["x_forward_m"] == ""
    preview = cv2.imdecode(np.fromfile(output / "frame_00000_detected.png", np.uint8), 1)
    assert preview.shape == image.shape


def test_red_hue_wraparound_and_bgra_input():
    hsv = np.zeros((240, 320, 3), np.uint8)
    hsv[90:150, 140:180] = (179, 255, 255)
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    bgra = cv2.cvtColor(bgr, cv2.COLOR_BGR2BGRA)
    detections = ColorCargoDetector().detect_candidates(bgra, None)
    assert len(detections) == 1
    assert detections[0].detection.color == "red"
