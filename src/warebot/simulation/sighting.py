import math

from warebot.geometry import distance, wrap_angle
from warebot.types import Detection, Point, Pose2D

BEARING_SLACK = 0.05
RANGE_SLACK = 1.0
HALF_DIAGONAL = 0.141


def seen(pose: Pose2D, detections: list[Detection], cargo: dict[int, Point]) -> set[int]:
    found = set()
    for detection in detections:
        errors = {}
        for index, point in cargo.items():
            away = distance(pose.position, point)
            bearing = math.atan2(point.y - pose.y, point.x - pose.x) - pose.theta
            off = abs(wrap_angle(detection.bearing - bearing))
            error = abs(detection.distance - away)
            if off < BEARING_SLACK + math.atan2(HALF_DIAGONAL, away) and error < RANGE_SLACK:
                errors[index] = error
        if errors:
            found.add(min(errors, key=errors.get))
    return found
