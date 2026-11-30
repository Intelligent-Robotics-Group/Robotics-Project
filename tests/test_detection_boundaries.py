"""Regressions for neighbouring cargo and temporarily occluded mission targets."""

import numpy as np
import pytest

from test_task_planner import box, make_planner
from warebot.perception.detection import ColorCargoDetector
from warebot.types import MissionState, Pose2D


def test_separate_same_colour_boxes_keep_their_visible_gap():
    image = np.full((240, 320, 3), 220, np.uint8)
    image[100:140, 118:153] = (0, 0, 230)
    image[100:140, 156:191] = (0, 0, 230)
    candidates = ColorCargoDetector().detect_candidates(image, None)
    assert len(candidates) == 2
    assert candidates[0].bbox[0] < candidates[1].bbox[0]


def test_occluded_target_does_not_switch_to_a_nearby_same_colour_box():
    planner, _, _ = make_planner()
    pose = Pose2D(0, 0, 0)
    original = planner.step(pose, None, None, [box(1.0)])
    updated = planner.step(pose, None, None, [box(1.3)])
    assert updated.x == pytest.approx(original.x)


def test_arriving_at_an_old_target_without_visual_contact_does_not_pick_up():
    planner, _, handler = make_planner()
    planner.step(Pose2D(0, 0, 0), None, None, [box(1)])
    assert planner.step(Pose2D(0.9, 0, 0), None, None, []) is None
    assert not handler.carrying
    assert planner.state is MissionState.APPROACH


def test_visual_servo_uses_the_associated_box_instead_of_the_nearest_colour():
    planner, _, _ = make_planner()
    planner.step(Pose2D(0, 0, 0), None, None, [box(1)])
    pose = Pose2D(0.5, 0, 0)
    matched = planner.match_target(pose, [box(0.25, bearing=0.7), box(0.5)])
    assert matched.distance == pytest.approx(0.5)


def test_ambiguous_neighbours_do_not_provide_a_visual_pickup_confirmation():
    planner, _, handler = make_planner()
    pose = Pose2D(0, 0, 0)
    planner.step(pose, None, None, [box(0.2)])
    assert planner.step(pose, None, None, [box(0.18, 0.15), box(0.22, -0.15)]) is None
    assert not handler.carrying


def test_sustained_visual_loss_returns_to_exploration_without_counting_delivery():
    planner, _, handler = make_planner(max_target_misses=3)
    pose = Pose2D(0, 0, 0)
    planner.step(pose, None, None, [box(1)])
    for _ in range(3):
        planner.step(pose, None, None, [])
    assert planner.state is MissionState.EXPLORE
    assert planner.delivered == 0
    assert not handler.carrying


def test_failed_dropoff_requires_a_closer_approach_before_retrying():
    planner, _, handler = make_planner()
    planner.step(Pose2D(0, 0, 0), None, None, [box(1)])
    planner.step(Pose2D(0.9, 0, 0), None, None, [box(0.1)])
    handler.dropoff_success = False
    pose = Pose2D(3.8, 0, 0)
    planner.step(pose, None, None, [])
    attempts = planner._dropoff_attempts
    for _ in range(5):
        planner.step(pose, None, None, [])
    assert planner._dropoff_attempts == attempts == 1
    assert planner.state is MissionState.DELIVER


def test_transient_delivery_path_failures_have_a_finite_retry_budget():
    planner, _, _ = make_planner(max_delivery_navigation_failures=3)
    planner.step(Pose2D(0, 0, 0), None, None, [box(1)])
    drop = planner.step(Pose2D(0.9, 0, 0), None, None, [box(0.1)])
    for _ in range(2):
        planner.unreachable(drop)
        assert planner.state is MissionState.DELIVER
        assert planner.delivered == 0
    planner.unreachable(drop)
    assert planner.state is MissionState.FAILED
