from warebot.mission.dispatcher import Dispatcher
from warebot.types import Detection, MissionState, Pose2D, Waypoint


class FakeGoalSelector:
    def __init__(self, goal=None, exhausted=False):
        self.goal = goal
        self.exhausted = exhausted

    def select(self, pose, grid, coverage):
        return self.goal


class FakeCargoHandler:
    def __init__(self, pickup_success=True, dropoff_success=True):
        self.pickup_success = pickup_success
        self.dropoff_success = dropoff_success
        self._carrying = False

    @property
    def carrying(self):
        return self._carrying

    def pick_up(self):
        if self.pickup_success:
            self._carrying = True
        return self.pickup_success

    def drop_off(self):
        if self.dropoff_success:
            self._carrying = False
        return self.dropoff_success


def make_dispatcher(
    exploration_goal=None,
    pickup_success=True,
    dropoff_success=True,
    exploration_exhausted=False,
    dropoff_goal=None,
    pickup_distance=0.3,
    dropoff_radius=0.3,
):
    goal_selector = FakeGoalSelector(exploration_goal, exploration_exhausted)
    cargo_handler = FakeCargoHandler(pickup_success, dropoff_success)
    if dropoff_goal is None:
        dropoff_goal = Waypoint(4.0, 0.0)

    dispatcher = Dispatcher(
        goal_selector,
        cargo_handler,
        dropoff_goal,
        pickup_distance=pickup_distance,
        dropoff_radius=dropoff_radius,
    )
    return dispatcher, dropoff_goal


def test_explores_when_no_cargo_is_detected():
    exploration_goal = Waypoint(2.0, 1.0)
    dispatcher, _ = make_dispatcher(exploration_goal)
    result = dispatcher.step(Pose2D(0.0, 0.0, 0.0), None, None, [])
    assert result == exploration_goal
    assert dispatcher.state is MissionState.EXPLORE


def test_waits_when_no_exploration_goal_is_available_yet():
    dispatcher, _ = make_dispatcher()
    result = dispatcher.step(Pose2D(0.0, 0.0, 0.0), None, None, [])
    assert result is None
    assert dispatcher.state is MissionState.EXPLORE


def test_reports_confirmed_exploration_exhaustion():
    dispatcher, _ = make_dispatcher(exploration_exhausted=True)
    result = dispatcher.step(Pose2D(0.0, 0.0, 0.0), None, None, [])
    assert result is None
    assert dispatcher.state is MissionState.EXPLORE_EXHAUSTED


def test_exploration_exhaustion_is_terminal():
    dispatcher, _ = make_dispatcher(exploration_exhausted=True)
    dispatcher.step(Pose2D(0.0, 0.0, 0.0), None, None, [])
    result = dispatcher.step(
        Pose2D(0.0, 0.0, 0.0), None, None,
        [Detection("red", 0.0, 1.0)],
    )
    assert result is None
    assert dispatcher.state is MissionState.EXPLORE_EXHAUSTED


def test_approaches_nearest_detected_cargo():
    dispatcher, _ = make_dispatcher()
    detections = [Detection("blue", 0.0, 2.0), Detection("red", 0.0, 1.0)]
    result = dispatcher.step(Pose2D(0.0, 0.0, 0.0), None, None, detections)
    assert result == Waypoint(1.0, 0.0, 0.0)
    assert dispatcher.state is MissionState.APPROACH


def test_default_dropoff_goal_is_the_world_origin():
    dispatcher = Dispatcher(FakeGoalSelector(), FakeCargoHandler())
    detection = Detection("red", 0.0, 1.0)
    dispatcher.step(Pose2D(0.0, 0.0, 0.0), None, None, [detection])
    result = dispatcher.step(Pose2D(1.0, 0.0, 0.0), None, None, [])
    assert result == Waypoint(0.0, 0.0)
    assert dispatcher.state is MissionState.DELIVER


def test_picks_up_and_delivers_cargo():
    dispatcher, dropoff_goal = make_dispatcher()
    detection = Detection("red", 0.0, 1.0)
    dispatcher.step(Pose2D(0.0, 0.0, 0.0), None, None, [detection])
    pickup_result = dispatcher.step(Pose2D(1.0, 0.0, 0.0), None, None, [])
    dropoff_result = dispatcher.step(Pose2D(4.0, 0.0, 0.0), None, None, [])
    assert pickup_result == dropoff_goal
    assert dropoff_result is None
    assert dispatcher.state is MissionState.DONE


def test_retries_pickup_after_failure():
    dispatcher, _ = make_dispatcher(pickup_success=False)
    detection = Detection("red", 0.0, 1.0)
    dispatcher.step(Pose2D(0.0, 0.0, 0.0), None, None, [detection])
    result = dispatcher.step(Pose2D(1.0, 0.0, 0.0), None, None, [])
    assert result == Waypoint(1.0, 0.0, 0.0)
    assert dispatcher.state is MissionState.APPROACH


def test_retries_dropoff_after_failure():
    dispatcher, dropoff_goal = make_dispatcher(dropoff_success=False)
    detection = Detection("red", 0.0, 1.0)
    dispatcher.step(Pose2D(0.0, 0.0, 0.0), None, None, [detection])
    dispatcher.step(Pose2D(1.0, 0.0, 0.0), None, None, [])
    result = dispatcher.step(Pose2D(4.0, 0.0, 0.0), None, None, [])
    assert result == dropoff_goal
    assert dispatcher.state is MissionState.DELIVER


def test_uses_dropoff_radius_separately_from_pickup_distance():
    dispatcher, dropoff_goal = make_dispatcher(pickup_distance=0.4, dropoff_radius=0.3)
    detection = Detection("red", 0.0, 1.0)
    dispatcher.step(Pose2D(0.0, 0.0, 0.0), None, None, [detection])
    dispatcher.step(Pose2D(1.0, 0.0, 0.0), None, None, [])
    result = dispatcher.step(Pose2D(4.35, 0.0, 0.0), None, None, [])
    assert result == dropoff_goal
    assert dispatcher.state is MissionState.DELIVER
