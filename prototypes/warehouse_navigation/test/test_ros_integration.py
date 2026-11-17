"""Level 2: the real ROS 2 nodes against a fake robot, a latched map and action clients.

Needs a sourced ROS 2 Jazzy environment with nav2_msgs installed. Skipped when rclpy
is not importable. Runs on its own ROS domain (default 87, override with
NAV_TEST_DOMAIN_ID), so it does not talk to a simulator running on the same machine.

    colcon test --packages-select warehouse_navigation --event-handlers console_direct+
    # or, from the package directory after sourcing install/setup.bash:
    python3 -m pytest test/test_ros_integration.py -v

The fake robot is a perfect unicycle: it integrates /cmd_vel (TwistStamped) and
publishes /odom plus the odom -> base_footprint transform, like the TB3 Gazebo plugin.
"""

import math
import os
import threading
import time

import pytest

rclpy = pytest.importorskip('rclpy')
pytest.importorskip('nav2_msgs')

from action_msgs.msg import GoalStatus  # noqa: E402
from geometry_msgs.msg import PoseStamped, TwistStamped  # noqa: E402
from nav2_msgs.action import ComputePathToPose, NavigateToPose  # noqa: E402
from nav_msgs.msg import OccupancyGrid, Odometry, Path  # noqa: E402
from rclpy.action import ActionClient  # noqa: E402
from rclpy.executors import MultiThreadedExecutor  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.parameter import Parameter  # noqa: E402
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy  # noqa: E402
from std_msgs.msg import String  # noqa: E402
from tf2_ros import TransformBroadcaster  # noqa: E402

from nav_test_utils import GridBuilder  # noqa: E402
from warehouse_navigation.navigator_node import Navigator  # noqa: E402
from warehouse_navigation.odom_localisation_node import OdomLocalisation  # noqa: E402
from warehouse_navigation.ros_conversions import (make_pose_stamped, make_transform,  # noqa: E402
                                                  pose2d_from_pose)
from warehouse_navigation.transforms import Pose2D, wrap_angle  # noqa: E402

LATCHED = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                     durability=DurabilityPolicy.TRANSIENT_LOCAL)
START = Pose2D(1.0, 0.5, 0.0)


def build_map():
    """4 m × 3 m room. Wall at x = 2 m with a gap at the top; a closed 0.6 m box top right."""
    b = GridBuilder(4.0, 3.0, border=True)
    b.rect(1.95, 0.0, 2.05, 2.2)
    b.rect(3.15, 2.15, 3.85, 2.2).rect(3.15, 2.8, 3.85, 2.85)
    b.rect(3.15, 2.15, 3.2, 2.85).rect(3.8, 2.15, 3.85, 2.85)
    return b


class FakeRobot(Node):
    def __init__(self, start: Pose2D):
        super().__init__('fake_robot')
        self.lock = threading.Lock()
        self.pose = start
        self.v = self.w = 0.0
        self.cmds = []
        self.trail = []
        self.publishing = True
        self.odom_pub = self.create_publisher(Odometry, '/odom', 10)
        self.tf = TransformBroadcaster(self)
        self.create_subscription(TwistStamped, '/cmd_vel', self._on_cmd, 10)
        self.dt = 0.02
        self.create_timer(self.dt, self._tick)

    def _on_cmd(self, msg):
        with self.lock:
            self.v, self.w = msg.twist.linear.x, msg.twist.angular.z
            self.cmds.append((self.v, self.w))

    def _tick(self):
        with self.lock:
            p = self.pose
            self.pose = Pose2D(p.x + self.v * math.cos(p.yaw) * self.dt,
                               p.y + self.v * math.sin(p.yaw) * self.dt,
                               wrap_angle(p.yaw + self.w * self.dt))
            self.trail.append(self.pose)
            pose, publishing = self.pose, self.publishing
        if not publishing:
            return
        stamp = self.get_clock().now().to_msg()
        odom = Odometry()
        odom.header.frame_id, odom.header.stamp = 'odom', stamp
        odom.child_frame_id = 'base_footprint'
        odom.pose.pose = make_pose_stamped(pose.x, pose.y, pose.yaw, 'odom', stamp).pose
        self.odom_pub.publish(odom)
        self.tf.sendTransform(make_transform('odom', 'base_footprint', pose, stamp))


class MapPublisher(Node):
    def __init__(self, builder):
        super().__init__('test_map_publisher')
        self.pub = self.create_publisher(OccupancyGrid, '/map', LATCHED)
        msg = OccupancyGrid()
        msg.header.frame_id = 'map'
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.info.resolution = builder.resolution
        msg.info.width, msg.info.height = builder.width, builder.height
        msg.info.origin.orientation.w = 1.0
        msg.data = [int(v) for v in builder.values.ravel()]
        self.pub.publish(msg)


class Client(Node):
    def __init__(self):
        super().__init__('test_client')
        self.nav = ActionClient(self, NavigateToPose, 'navigate_to_pose')
        self.plan = ActionClient(self, ComputePathToPose, 'compute_path_to_pose')
        self.goal_pub = self.create_publisher(PoseStamped, '/goal_pose', 10)
        self.statuses, self.plans, self.robot_poses = [], [], []
        self.create_subscription(String, '/navigation/status',
                                 lambda m: self.statuses.append(m.data), LATCHED)
        self.create_subscription(Path, '/plan', lambda m: self.plans.append(m), LATCHED)
        self.create_subscription(PoseStamped, '/robot_pose',
                                 lambda m: self.robot_poses.append(m), 10)


def wait_until(predicate, timeout):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if predicate():
            return True
        time.sleep(0.05)
    return predicate()


@pytest.fixture
def system():
    domain = int(os.environ.get('NAV_TEST_DOMAIN_ID', '87'))
    rclpy.init(domain_id=domain)
    fast = [Parameter('max_linear_speed', value=0.4),
            Parameter('max_angular_speed', value=2.5),
            Parameter('max_linear_accel', value=2.0),
            Parameter('max_angular_accel', value=8.0),
            Parameter('pose_timeout', value=1.0),
            Parameter('map_wait_timeout', value=5.0),
            Parameter('use_stamped_cmd_vel', value=True)]
    robot = FakeRobot(START)
    nodes = {
        'robot': robot,
        'map': MapPublisher(build_map()),
        'localisation': OdomLocalisation(),
        'navigator': Navigator(parameter_overrides=fast),
        'client': Client(),
    }
    executor = MultiThreadedExecutor(num_threads=8)
    for node in nodes.values():
        executor.add_node(node)
    thread = threading.Thread(target=executor.spin, daemon=True)
    thread.start()
    assert nodes['client'].nav.wait_for_server(timeout_sec=10.0)
    # Wait until the navigator has a map and a pose.
    assert wait_until(lambda: nodes['navigator']._costmap is not None, 10.0)
    assert wait_until(lambda: nodes['navigator']._lookup_pose() is not None, 10.0)
    yield nodes
    executor.shutdown()
    thread.join(timeout=5.0)
    for node in nodes.values():
        node.destroy_node()
    rclpy.shutdown()


def send_goal(client, x, y, yaw=None):
    goal = NavigateToPose.Goal()
    goal.pose = make_pose_stamped(x, y, yaw or 0.0, 'map', client.get_clock().now().to_msg())
    if yaw is None:
        q = goal.pose.pose.orientation
        q.x = q.y = q.z = q.w = 0.0
    future = client.nav.send_goal_async(goal)
    assert wait_until(future.done, 5.0)
    handle = future.result()
    assert handle.accepted
    return handle, handle.get_result_async()


# --------------------------------------------------------------------- tests
def test_robot_pose_matches_odometry(system):
    client, robot = system['client'], system['robot']
    assert wait_until(lambda: len(client.robot_poses) > 3, 5.0)
    msg = client.robot_poses[-1]
    assert msg.header.frame_id == 'map'
    p = pose2d_from_pose(msg.pose)
    with robot.lock:
        truth = robot.pose
    assert p.x == pytest.approx(truth.x, abs=0.01)
    assert p.y == pytest.approx(truth.y, abs=0.01)
    assert p.yaw == pytest.approx(truth.yaw, abs=0.01)


def test_tf_chain_map_to_base(system):
    pose = system['navigator']._lookup_pose()
    assert pose.x == pytest.approx(START.x, abs=0.02)
    assert pose.y == pytest.approx(START.y, abs=0.02)


def test_navigate_to_reachable_goal(system):
    client, robot = system['client'], system['robot']
    handle, result = send_goal(client, 1.5, 1.8, math.pi / 2)
    assert wait_until(result.done, 60.0), 'navigation did not finish'
    res = result.result()
    assert res.status == GoalStatus.STATUS_SUCCEEDED
    assert res.result.error_code == 0
    with robot.lock:
        final, cmds = robot.pose, list(robot.cmds)
    assert math.hypot(final.x - 1.5, final.y - 1.8) <= 0.12
    assert abs(wrap_angle(final.yaw - math.pi / 2)) <= 0.2
    assert any(abs(v) > 0.05 for v, _ in cmds), 'never drove forward'
    assert wait_until(lambda: robot.cmds[-1] == (0.0, 0.0), 2.0), 'did not stop'
    # The path the follower used was published, in the map frame.
    assert client.plans and client.plans[-1].header.frame_id == 'map'
    first = client.plans[0].poses[0].pose.position
    assert math.hypot(first.x - START.x, first.y - START.y) < 0.05
    assert wait_until(lambda: client.statuses and client.statuses[-1].startswith('SUCCEEDED'),
                      2.0)


def test_navigates_around_wall(system):
    client, robot = system['client'], system['robot']
    _, result = send_goal(client, 3.0, 0.5)
    assert wait_until(result.done, 90.0)
    assert result.result().status == GoalStatus.STATUS_SUCCEEDED
    with robot.lock:
        trail = list(robot.trail)
    assert max(p.y for p in trail) > 2.2, 'should have gone through the gap'
    assert min(abs(p.x - 2.0) for p in trail if p.y < 2.2) > 0.1, 'clipped the wall'


def test_unreachable_goal_aborts_without_moving(system):
    client, robot = system['client'], system['robot']
    _, result = send_goal(client, 3.5, 2.5)          # inside the closed box
    assert wait_until(result.done, 20.0)
    res = result.result()
    assert res.status == GoalStatus.STATUS_ABORTED
    assert res.result.error_code == 208               # NO_VALID_PATH
    with robot.lock:
        assert all(v == 0.0 and w == 0.0 for v, w in robot.cmds)


def test_compute_path_action(system):
    client = system['client']
    assert client.plan.wait_for_server(timeout_sec=5.0)
    goal = ComputePathToPose.Goal()
    stamp = client.get_clock().now().to_msg()
    goal.start = make_pose_stamped(1.0, 0.5, 0.0, 'map', stamp)
    goal.goal = make_pose_stamped(3.0, 0.5, 0.0, 'map', stamp)
    goal.use_start = True
    future = client.plan.send_goal_async(goal)
    assert wait_until(future.done, 5.0)
    result = future.result().get_result_async()
    assert wait_until(result.done, 10.0)
    res = result.result()
    assert res.status == GoalStatus.STATUS_SUCCEEDED
    assert res.result.error_code == 0
    assert len(res.result.path.poses) > 2
    assert res.result.path.header.frame_id == 'map'


def test_cancel_stops_the_robot(system):
    client, robot = system['client'], system['robot']
    handle, result = send_goal(client, 3.0, 0.5)
    assert wait_until(lambda: any(abs(v) > 0.05 for v, _ in robot.cmds), 10.0)
    handle.cancel_goal_async()
    assert wait_until(result.done, 5.0)
    assert result.result().status == GoalStatus.STATUS_CANCELED
    assert wait_until(lambda: robot.cmds[-1] == (0.0, 0.0), 2.0)


def test_goal_topic_interface(system):
    client = system['client']
    client.goal_pub.publish(make_pose_stamped(1.5, 1.0, 0.0, 'map',
                                              client.get_clock().now().to_msg()))
    assert wait_until(lambda: client.statuses and client.statuses[-1].startswith('SUCCEEDED'),
                      60.0), client.statuses[-3:]


def test_pose_loss_aborts_and_stops(system):
    client, robot = system['client'], system['robot']
    _, result = send_goal(client, 3.0, 0.5)
    assert wait_until(lambda: any(abs(v) > 0.05 for v, _ in robot.cmds), 10.0)
    with robot.lock:
        robot.publishing = False                       # odometry and TF go silent
    assert wait_until(result.done, 10.0)
    res = result.result()
    assert res.status == GoalStatus.STATUS_ABORTED
    assert res.result.error_code == 102                # POSE_UNAVAILABLE
    assert robot.cmds[-1] == (0.0, 0.0)


def test_nonfinite_compute_path_goal_aborts(system):
    client = system['client']
    assert client.plan.wait_for_server(timeout_sec=5.0)
    goal = ComputePathToPose.Goal()
    goal.goal = make_pose_stamped(float('nan'), 1.0, 0.0, 'map',
                                 client.get_clock().now().to_msg())
    goal.use_start = False
    future = client.plan.send_goal_async(goal)
    assert wait_until(future.done, 5.0)
    result = future.result().get_result_async()
    assert wait_until(result.done, 5.0)
    assert result.result().status == GoalStatus.STATUS_ABORTED
    assert result.result().result.error_code == 221


def test_action_preemption_terminates_previous_goal(system):
    client = system['client']
    _, previous = send_goal(client, 3.0, 0.5)
    _, current = send_goal(client, 1.5, 1.0)
    assert wait_until(previous.done, 5.0)
    assert previous.result().status == GoalStatus.STATUS_ABORTED
    assert previous.result().result.error_code == 220
    assert wait_until(current.done, 60.0)
    assert current.result().status == GoalStatus.STATUS_SUCCEEDED
