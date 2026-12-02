"""Unreachable callbacks must only affect the goal the dispatcher is waiting on."""

from warebot.mission.dispatcher import Dispatcher
from warebot.types import MissionState, Pose2D, Waypoint


class FakeSelector:
    def __init__(self, goal):
        self.goal = goal
        self.exhausted = False
        self.unreachable_calls = []

    def select(self, pose, grid, coverage):
        return self.goal

    def unreachable(self, waypoint):
        self.unreachable_calls.append(waypoint)


class FakeHandler:
    carrying = False

    def pick_up(self):
        return True

    def drop_off(self):
        return True


def exploring_dispatcher(goal):
    selector = FakeSelector(goal)
    dispatcher = Dispatcher(selector, FakeHandler())
    dispatcher.step(Pose2D(0.0, 0.0, 0.0), object(), object(), [])
    return dispatcher, selector


def test_waypoint_matches_position_within_tolerance():
    goal = Waypoint(2.0, 1.0)
    assert goal.matches_position(Waypoint(2.0, 1.0))
    assert goal.matches_position(Waypoint(2.0 + 5e-7, 1.0))
    assert not goal.matches_position(Waypoint(2.0 + 1e-3, 1.0))


def test_callback_for_an_older_goal_is_ignored():
    goal = Waypoint(2.0, 0.0)
    dispatcher, selector = exploring_dispatcher(goal)

    dispatcher.unreachable(Waypoint(5.0, 5.0))

    assert dispatcher.state is MissionState.EXPLORE
    assert selector.unreachable_calls == []


def test_callback_for_the_active_goal_clears_it():
    goal = Waypoint(2.0, 0.0)
    dispatcher, selector = exploring_dispatcher(goal)

    dispatcher.unreachable(Waypoint(2.0, 0.0))

    assert selector.unreachable_calls == [goal]
    assert dispatcher.state is MissionState.EXPLORE
