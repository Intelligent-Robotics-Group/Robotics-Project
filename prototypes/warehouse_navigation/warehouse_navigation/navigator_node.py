import math
import threading
import time
from dataclasses import fields
from typing import Optional

import rclpy
from geometry_msgs.msg import PoseStamped, Twist, TwistStamped
from nav2_msgs.action import ComputePathToPose, NavigateToPose
from nav_msgs.msg import OccupancyGrid, Path
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from std_msgs.msg import Empty, String
from tf2_ros import Buffer, TransformException, TransformListener

from warehouse_navigation.astar import AStarPlanner
from warehouse_navigation.controller import ControllerParams
from warehouse_navigation.costmap import Costmap
from warehouse_navigation.navigation_core import NavigationCore, NavParams, NavState
from warehouse_navigation.occupancy_grid import OccupancyGridMap
from warehouse_navigation.ros_conversions import (costmap_to_msg, declare_param,
                                                  duration_from_seconds,
                                                  goal_yaw_from_pose, make_pose_stamped,
                                                  path_to_msg, pose2d_from_pose,
                                                  pose2d_from_transform)
from warehouse_navigation.status_codes import PLAN_STATUS_TO_CODE, NavErrorCode
from warehouse_navigation.transforms import Pose2D, compose

try:  
    from rclpy.event_handler import SubscriptionEventCallbacks
except ImportError:  # Humble
    from rclpy.qos_event import SubscriptionEventCallbacks

LATCHED = QoSProfile(depth=1, history=HistoryPolicy.KEEP_LAST,
                     reliability=ReliabilityPolicy.RELIABLE,
                     durability=DurabilityPolicy.TRANSIENT_LOCAL)
STOP_TICKS = 5   


def set_result_fields(result, code: NavErrorCode, message: str) -> None:

    if hasattr(result, 'error_code'):
        result.error_code = int(code)
    if hasattr(result, 'error_msg'):
        result.error_msg = message


class Navigator(Node):
    def __init__(self, **kwargs):
        super().__init__('navigator', **kwargs)


        p = self._param
        self.global_frame = p('global_frame', 'map')
        self.base_frame = p('base_frame', 'base_footprint')
        self.map_topic = p('map_topic', '/map')
        self.map_transient_local = p('map_transient_local', True)
        self.cmd_vel_topic = p('cmd_vel_topic', '/cmd_vel')
        self.use_stamped_cmd_vel = p('use_stamped_cmd_vel', True)
        self.plan_topic = p('plan_topic', '/plan')
        self.status_topic = p('status_topic', '/navigation/status')
        self.goal_topic = p('goal_topic', '/goal_pose')
        self.cancel_topic = p('cancel_topic', '/navigation/cancel')
        self.inflated_map_topic = p('inflated_map_topic', '/navigation/inflated_map')
        self.publish_inflated_map = p('publish_inflated_map', True)
        navigate_action = p('navigate_action', 'navigate_to_pose')
        compute_path_action = p('compute_path_action', 'compute_path_to_pose')
        control_frequency = p('control_frequency', 20.0)
        self.transform_tolerance = p('transform_tolerance', 0.5)
        self.feedback_period = 1.0 / max(0.5, p('feedback_frequency', 5.0))
        self.occupied_threshold = p('occupied_threshold', 65)
        self.free_threshold = p('free_threshold', 25)
        self.costmap_args = dict(
            robot_radius=p('robot_radius', 0.105),
            safety_margin=p('safety_margin', 0.07),
            cost_radius=p('cost_radius', 0.45),
            cost_weight=p('cost_weight', 3.0),
            allow_unknown=p('allow_unknown', False),
            unknown_penalty=p('unknown_penalty', 2.0))
        planner = AStarPlanner(
            allow_diagonal=p('allow_diagonal', True),
            goal_search_radius=p('goal_search_radius', 0.5),
            start_escape_radius=p('start_escape_radius', 0.3),
            goal_tie_tolerance=p('goal_tie_tolerance', 0.10))

        ctrl = ControllerParams(**{f.name: p(f.name, f.default) for f in fields(ControllerParams)})
        nav = NavParams(**{f.name: p(f.name, f.default) for f in fields(NavParams)})
        self.core = NavigationCore(nav, planner, ctrl)


        self._lock = threading.RLock()
        self._costmap: Optional[Costmap] = None
        self._map_logged = False
        self._goal_counter = 0
        self._active_goal_id: Optional[int] = None
        self._active_handle = None
        self._goal_start_time = 0.0
        self._outcomes = {}       # goal id -> (NavState, NavErrorCode, message)
        self._last_output = None
        self._last_pose: Optional[Pose2D] = None
        self._stop_ticks = 0


        control_group = MutuallyExclusiveCallbackGroup()
        map_group = MutuallyExclusiveCallbackGroup()
        action_group = ReentrantCallbackGroup()

        self.tf_buffer = Buffer(node=self)
        self.tf_listener = TransformListener(self.tf_buffer, self)

        cmd_type = TwistStamped if self.use_stamped_cmd_vel else Twist
        self.cmd_pub = self.create_publisher(cmd_type, self.cmd_vel_topic, 10)
        self.plan_pub = self.create_publisher(Path, self.plan_topic, LATCHED)
        self.status_pub = self.create_publisher(String, self.status_topic, LATCHED)
        self.inflated_pub = (self.create_publisher(OccupancyGrid, self.inflated_map_topic, LATCHED)
                             if self.publish_inflated_map else None)

        map_qos = QoSProfile(depth=1, history=HistoryPolicy.KEEP_LAST,
                             reliability=ReliabilityPolicy.RELIABLE,
                             durability=(DurabilityPolicy.TRANSIENT_LOCAL
                                         if self.map_transient_local
                                         else DurabilityPolicy.VOLATILE))
        self.create_subscription(
            OccupancyGrid, self.map_topic, self._on_map, map_qos, callback_group=map_group,
            event_callbacks=SubscriptionEventCallbacks(
                incompatible_qos=self._on_map_qos_incompatible))
        self.create_subscription(PoseStamped, self.goal_topic, self._on_goal_topic, 10,
                                 callback_group=action_group)
        self.create_subscription(Empty, self.cancel_topic, self._on_cancel_topic, 10,
                                 callback_group=control_group)

        self.nav_server = ActionServer(
            self, NavigateToPose, navigate_action,
            execute_callback=self._execute_navigate,
            goal_callback=lambda _req: GoalResponse.ACCEPT,
            cancel_callback=lambda _handle: CancelResponse.ACCEPT,
            callback_group=action_group)
        self.plan_server = ActionServer(
            self, ComputePathToPose, compute_path_action,
            execute_callback=self._execute_compute_path,
            goal_callback=lambda _req: GoalResponse.ACCEPT,
            cancel_callback=lambda _handle: CancelResponse.REJECT,
            callback_group=action_group)

        self.create_timer(1.0 / control_frequency, self._control_step,
                          callback_group=control_group)
        self._type_check_timer = self.create_timer(3.0, self._check_cmd_vel_type,
                                                   callback_group=control_group)
        self._publish_status()
        inflation = self.costmap_args['robot_radius'] + self.costmap_args['safety_margin']
        self.get_logger().info(
            f'Navigator ready: action "{navigate_action}", goals on {self.goal_topic}, '
            f'map {self.map_topic}, cmd {self.cmd_vel_topic} '
            f'({"TwistStamped" if self.use_stamped_cmd_vel else "Twist"}), '
            f'inflation {inflation:.3f} m')


    def _param(self, name, default):
        return declare_param(self, name, default)

    def _now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    @property
    def planning_frame(self) -> str:
        costmap = self._costmap
        return costmap.grid.frame_id if costmap is not None else self.global_frame

    def _lookup_pose(self) -> Optional[Pose2D]:

        frame = self.planning_frame
        try:
            t = self.tf_buffer.lookup_transform(frame, self.base_frame, Time())
        except TransformException as exc:
            self.get_logger().warning(f'No TF {frame} -> {self.base_frame}: {exc}',
                                      throttle_duration_sec=2.0)
            return None
        age = (self.get_clock().now() - Time.from_msg(t.header.stamp)).nanoseconds * 1e-9
        if age < 0.0 or age > self.transform_tolerance:
            self.get_logger().warning(
                f'Robot pose is {age:.2f} s old (> {self.transform_tolerance} s); stopping. '
                'Is odometry still being published?', throttle_duration_sec=2.0)
            return None
        try:
            pose = pose2d_from_transform(t)
        except ValueError:
            return None
        self._last_pose = pose
        return pose

    def _to_planning_frame(self, msg: PoseStamped):

        frame = msg.header.frame_id or self.planning_frame
        if not msg.header.frame_id:
            self.get_logger().warning(f'Goal has no frame_id; assuming "{frame}".')
        local = pose2d_from_pose(msg.pose, allow_zero=True)
        yaw = goal_yaw_from_pose(msg.pose)
        if frame == self.planning_frame:
            return local.x, local.y, yaw
        t = self.tf_buffer.lookup_transform(self.planning_frame, frame, Time(),
                                            timeout=Duration(seconds=0.5))
        g = compose(pose2d_from_transform(t), Pose2D(local.x, local.y, yaw or 0.0))
        return g.x, g.y, (g.yaw if yaw is not None else None)

    def _publish_cmd(self, linear: float, angular: float) -> None:
        if self.use_stamped_cmd_vel:
            msg = TwistStamped()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.header.frame_id = self.base_frame
            twist = msg.twist
        else:
            msg = Twist()
            twist = msg
        twist.linear.x = float(linear)
        twist.angular.z = float(angular)
        self.cmd_pub.publish(msg)

    def _publish_status(self) -> None:
        core = self.core
        self.status_pub.publish(
            String(data=f'{core.state.value}:{core.error_code.name}:{core.message}'))

    def _start_goal(self, x: float, y: float, yaw: Optional[float], source: str,
                    handle=None) -> int:
        with self._lock:
            if (self._active_goal_id is not None and self._active_handle is not None
                    and self.core.active):
                self._outcomes[self._active_goal_id] = (
                    NavState.FAILED, NavErrorCode.PREEMPTED, f'preempted by a new goal ({source})')
                self.get_logger().info(f'Goal {self._active_goal_id} preempted.')
            self._goal_counter += 1
            goal_id = self._goal_counter
            self._active_goal_id, self._active_handle = goal_id, handle
            self._last_output = None   
            self._goal_start_time = self._now()
            heading = 'any' if yaw is None else f'{yaw:.2f} rad'
            self.get_logger().info(
                f'Goal {goal_id} from {source}: ({x:.2f}, {y:.2f}) in {self.planning_frame}, '
                f'heading {heading}')

            self._publish_cmd(0.0, 0.0)
            self.core.set_goal(x, y, yaw, self._goal_start_time)
            self._publish_status()
            self._check_finished()
            return goal_id

    def _check_finished(self) -> None:

        if self._active_goal_id is None or self.core.active:
            return
        core = self.core
        if self._active_handle is not None:
            self._outcomes[self._active_goal_id] = (core.state, core.error_code, core.message)
        self._publish_cmd(0.0, 0.0)
        logger = self.get_logger()
        log = logger.info if core.state is NavState.SUCCEEDED else logger.warning
        log(f'Goal {self._active_goal_id} {core.state.value}: {core.message} '
            f'[{core.error_code.name}]')
        self._active_goal_id, self._active_handle = None, None
        self._stop_ticks = STOP_TICKS
        self._publish_status()

    def _on_goal_topic(self, msg: PoseStamped) -> None:
        try:
            x, y, yaw = self._to_planning_frame(msg)
        except ValueError as exc:
            self.status_pub.publish(String(data=f'FAILED:INVALID_GOAL:{exc}'))
            return
        except TransformException as exc:
            self.get_logger().error(f'Cannot transform goal from "{msg.header.frame_id}": {exc}')
            self.status_pub.publish(String(data=f'FAILED:TF_ERROR:{exc}'))
            return
        self._start_goal(x, y, yaw, 'topic')

    def _on_cancel_topic(self, _msg: Empty) -> None:
        with self._lock:
            if self.core.cancel('cancelled via cancel topic'):
                self._check_finished()

    def _control_step(self) -> None:
        with self._lock:
            handle = self._active_handle
            if handle is not None and handle.is_cancel_requested and self.core.active:
                self.core.cancel('cancel requested by action client')
                self._check_finished()

            if self.core.active:
                pose = self._lookup_pose()
                if self.core.state is NavState.PLANNING:
                    self._publish_cmd(0.0, 0.0)
                out = self.core.step(self._now(), pose, self._costmap)
                self._last_output = out
                self._publish_cmd(out.linear, out.angular)
                if out.new_path:
                    plan = self.core.last_plan
                    self.plan_pub.publish(path_to_msg(
                        out.new_path, self.planning_frame, self.get_clock().now().to_msg(),
                        self.core.goal_yaw))
                    self.get_logger().info(
                        f'A* path: {len(out.new_path)} waypoints, {plan.length:.2f} m, '
                        f'{plan.expansions} cells expanded'
                        + (f'; {plan.message}' if plan.message else ''))
                if out.state_changed:
                    self._publish_status()
                self._check_finished()
            elif self._stop_ticks > 0:
                self._publish_cmd(0.0, 0.0)
                self._stop_ticks -= 1

    def stop_robot(self) -> None:
        with self._lock:
            if self.core.active or self._stop_ticks > 0:
                self.core.cancel('navigator shutting down')
                try:
                    self._publish_cmd(0.0, 0.0)
                except Exception:  
                    pass


    def _on_map(self, msg: OccupancyGrid) -> None:
        start = time.monotonic()
        try:
            grid = OccupancyGridMap.from_msg(msg, self.occupied_threshold, self.free_threshold)
            costmap = Costmap(grid, **self.costmap_args)
        except ValueError as exc:
            self.get_logger().error(f'Ignoring invalid map: {exc}')
            return
        with self._lock:
            if self.core.active and grid.frame_id != self.planning_frame:
                self.get_logger().error('Ignoring map frame change during active navigation.')
                return
            self._costmap = costmap
        if self.inflated_pub is not None:
            self.inflated_pub.publish(costmap_to_msg(costmap, msg.header, msg))
        took = time.monotonic() - start
        if not self._map_logged:
            o = grid.origin
            self.get_logger().info(
                f'First map: {grid.width} x {grid.height} cells at {grid.resolution:.3f} m, '
                f'origin ({o.x:.2f}, {o.y:.2f}, {o.yaw:.2f} rad), frame "{grid.frame_id}"; '
                f'costmap built in {took * 1000:.0f} ms')
            if grid.frame_id != self.global_frame:
                self.get_logger().warning(
                    f'Map frame "{grid.frame_id}" differs from global_frame '
                    f'"{self.global_frame}"; planning in "{grid.frame_id}".')
            self._map_logged = True

    def _on_map_qos_incompatible(self, event) -> None:
        self.get_logger().error(
            f'The publisher on {self.map_topic} has QoS incompatible with this subscriber '
            f'(policy id {event.last_policy_kind}). If the mapper publishes VOLATILE, set '
            'map_transient_local:=false; better, make the mapper publish TRANSIENT_LOCAL '
            'like map_server and slam_toolbox do.')

    def _check_cmd_vel_type(self) -> None:
        self._type_check_timer.cancel()
        expected = ('geometry_msgs/msg/TwistStamped' if self.use_stamped_cmd_vel
                    else 'geometry_msgs/msg/Twist')
        for info in self.get_subscriptions_info_by_topic(self.cmd_vel_topic):
            if info.topic_type != expected:
                self.get_logger().error(
                    f'Node "{info.node_name}" subscribes to {self.cmd_vel_topic} as '
                    f'{info.topic_type}, but this navigator publishes {expected}. The robot '
                    f'will not move. Set use_stamped_cmd_vel:={not self.use_stamped_cmd_vel}.')

    def _execute_navigate(self, goal_handle):
        result = NavigateToPose.Result()
        request = goal_handle.request.pose
        try:
            x, y, yaw = self._to_planning_frame(request)
        except ValueError as exc:
            set_result_fields(result, NavErrorCode.INVALID_GOAL, str(exc))
            goal_handle.abort()
            return result
        except TransformException as exc:
            set_result_fields(result, NavErrorCode.TF_ERROR,
                              f'cannot transform goal from "{request.header.frame_id}" to '
                              f'"{self.planning_frame}": {exc}')
            goal_handle.abort()
            return result

        goal_id = self._start_goal(x, y, yaw, 'action', goal_handle)
        feedback = NavigateToPose.Feedback()
        outcome = None
        while rclpy.ok():
            with self._lock:
                outcome = self._outcomes.pop(goal_id, None)
            if outcome is not None:
                break
            self._fill_feedback(feedback, x, y)
            goal_handle.publish_feedback(feedback)
            time.sleep(self.feedback_period)
        if outcome is None:
            outcome = (NavState.FAILED, NavErrorCode.PLANNER_UNKNOWN, 'node shutting down')

        state, code, message = outcome
        if state is NavState.CANCELLED and not goal_handle.is_cancel_requested:
            code = NavErrorCode.CANCELLED   
        set_result_fields(result, code, message)
        if state is NavState.SUCCEEDED:
            goal_handle.succeed()
        elif state is NavState.CANCELLED and goal_handle.is_cancel_requested:
            goal_handle.canceled()
        else:
            goal_handle.abort()
        return result

    def _fill_feedback(self, fb, goal_x: float, goal_y: float) -> None:
        with self._lock:
            out, pose = self._last_output, self._last_pose
            fb.navigation_time = duration_from_seconds(self._now() - self._goal_start_time)
            fb.number_of_recoveries = min(self.core.replans, 32767)
        if pose is not None:
            fb.current_pose = make_pose_stamped(pose.x, pose.y, pose.yaw, self.planning_frame,
                                                self.get_clock().now().to_msg())
        remaining = out.distance_remaining if out is not None else math.nan
        if not math.isfinite(remaining):
            remaining = math.hypot(goal_x - pose.x, goal_y - pose.y) if pose else 0.0
        fb.distance_remaining = float(remaining)
        speed = max(self.core.controller_params.max_linear_speed, 1e-3)
        fb.estimated_time_remaining = duration_from_seconds(remaining / speed)

    def _execute_compute_path(self, goal_handle):
        request = goal_handle.request
        result = ComputePathToPose.Result()
        costmap = self._costmap
        started = time.monotonic()

        def fail(code, message):
            set_result_fields(result, code, message)
            goal_handle.abort()
            return result

        if costmap is None:
            return fail(NavErrorCode.NO_MAP, 'no map received yet')
        try:
            gx, gy, gyaw = self._to_planning_frame(request.goal)
            if request.use_start:
                sx, sy, _ = self._to_planning_frame(request.start)
            else:
                pose = self._lookup_pose()
                if pose is None:
                    return fail(NavErrorCode.TF_ERROR, 'robot pose unavailable')
                sx, sy = pose.x, pose.y
        except ValueError as exc:
            return fail(NavErrorCode.INVALID_GOAL, str(exc))
        except TransformException as exc:
            return fail(NavErrorCode.TF_ERROR, str(exc))

        plan = self.core.planner.plan(costmap, (sx, sy), (gx, gy))   
        result.planning_time = duration_from_seconds(time.monotonic() - started)
        if not plan.success:
            return fail(PLAN_STATUS_TO_CODE[plan.status], plan.message)
        result.path = path_to_msg(plan.path, costmap.grid.frame_id,
                                  self.get_clock().now().to_msg(), gyaw)
        set_result_fields(result, NavErrorCode.NONE, plan.message)
        goal_handle.succeed()
        return result


def main(args=None):

    try:
        from rclpy.signals import SignalHandlerOptions
        rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    except ImportError:
        rclpy.init(args=args)
    node = Navigator()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.stop_robot()
        executor.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
