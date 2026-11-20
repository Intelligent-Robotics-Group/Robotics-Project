#!/usr/bin/env python3
"""Nearest-frontier exploration node for ROS 2 + Nav2.

Subscribes to nav_msgs/OccupancyGrid, finds connected frontier regions,
and sends one goal at a time to Nav2's NavigateToPose action. After a
successful goal, it searches again. A CSV file records each decision.
"""

import csv
import math
import os
from collections import deque
from datetime import datetime, timezone

import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy

from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import OccupancyGrid
from tf2_ros import Buffer, TransformListener, TransformException


class FrontierExplorer(Node):
    def __init__(self):
        super().__init__("frontier_explorer")

        self.declare_parameter("map_topic", "/map")
        self.declare_parameter("action_name", "navigate_to_pose")
        self.declare_parameter("global_frame", "map")
        self.declare_parameter("robot_frame", "base_link")
        self.declare_parameter("free_threshold", 20)
        self.declare_parameter("minimum_frontier_size", 3)
        self.declare_parameter("minimum_goal_distance", 0.35)
        self.declare_parameter("goal_separation", 0.60)
        self.declare_parameter("exploration_period", 2.0)
        self.declare_parameter("result_pause", 1.0)
        self.declare_parameter("record_file", os.path.expanduser("~/frontier_exploration.csv"))

        self.map_topic = self.get_parameter("map_topic").value
        self.global_frame = self.get_parameter("global_frame").value
        self.robot_frame = self.get_parameter("robot_frame").value
        self.free_threshold = int(self.get_parameter("free_threshold").value)
        self.minimum_frontier_size = int(self.get_parameter("minimum_frontier_size").value)
        self.minimum_goal_distance = float(self.get_parameter("minimum_goal_distance").value)
        self.goal_separation = float(self.get_parameter("goal_separation").value)
        self.result_pause = float(self.get_parameter("result_pause").value)
        self.record_file = os.path.expanduser(self.get_parameter("record_file").value)

        qos = QoSProfile(depth=1)
        qos.reliability = ReliabilityPolicy.RELIABLE
        qos.durability = DurabilityPolicy.TRANSIENT_LOCAL
        self.map_sub = self.create_subscription(
            OccupancyGrid, self.map_topic, self.map_callback, qos
        )

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        action_name = self.get_parameter("action_name").value
        self.nav_client = ActionClient(self, NavigateToPose, action_name)

        self.latest_map = None
        self.busy = False
        self.goal_handle = None
        self.pending_result = False
        self.next_attempt_time = 0.0
        self.completed_goals = []
        self.failed_goals = []
        self.exploration_complete = False

        self._prepare_csv()
        period = float(self.get_parameter("exploration_period").value)
        self.timer = self.create_timer(period, self.exploration_tick)

        self.get_logger().info(
            f"Frontier explorer ready. Map: {self.map_topic}; "
            f"Nav2 action: {action_name}; CSV: {self.record_file}"
        )

    def _prepare_csv(self):
        parent = os.path.dirname(self.record_file)
        if parent:
            os.makedirs(parent, exist_ok=True)
        if not os.path.exists(self.record_file):
            with open(self.record_file, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "timestamp_utc", "event", "goal_x", "goal_y",
                    "frontier_cluster_size", "distance_m", "detail"
                ])

    def record(self, event, x="", y="", size="", distance="", detail=""):
        with open(self.record_file, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([
                datetime.now(timezone.utc).isoformat(),
                event, x, y, size, distance, detail
            ])

    def map_callback(self, msg):
        self.latest_map = msg
        # A new map may reveal additional frontiers after a goal was reached.
        if self.exploration_complete:
            self.exploration_complete = False

    @staticmethod
    def quaternion_yaw(q):
        return math.atan2(
            2.0 * (q.w * q.z + q.x * q.y),
            1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        )

    def robot_position(self):
        try:
            transform = self.tf_buffer.lookup_transform(
                self.global_frame, self.robot_frame, rclpy.time.Time()
            )
            t = transform.transform.translation
            return float(t.x), float(t.y)
        except TransformException as exc:
            self.get_logger().warning(f"Waiting for TF {self.global_frame}->{self.robot_frame}: {exc}")
            return None

    def cell_world(self, grid, col, row):
        info = grid.info
        resolution = info.resolution
        local_x = (col + 0.5) * resolution
        local_y = (row + 0.5) * resolution
        yaw = self.quaternion_yaw(info.origin.orientation)
        world_x = info.origin.position.x + math.cos(yaw) * local_x - math.sin(yaw) * local_y
        world_y = info.origin.position.y + math.sin(yaw) * local_x + math.cos(yaw) * local_y
        return world_x, world_y

    def find_frontier_clusters(self, grid):
        width, height = grid.info.width, grid.info.height
        data = grid.data

        def value(x, y):
            if x < 0 or y < 0 or x >= width or y >= height:
                return 100
            return data[y * width + x]

        # A frontier cell is known-free and has at least one unknown neighbour.
        frontier = set()
        neighbours = [(-1, -1), (0, -1), (1, -1),
                      (-1, 0),           (1, 0),
                      (-1, 1),  (0, 1),  (1, 1)]
        for y in range(height):
            for x in range(width):
                if 0 <= value(x, y) <= self.free_threshold:
                    if any(value(x + dx, y + dy) == -1 for dx, dy in neighbours):
                        frontier.add((x, y))

        # Group adjacent frontier cells into regions (8-connectivity).
        clusters = []
        while frontier:
            seed = frontier.pop()
            cluster = [seed]
            queue = deque([seed])
            while queue:
                cx, cy = queue.popleft()
                for dx, dy in neighbours:
                    cell = (cx + dx, cy + dy)
                    if cell in frontier:
                        frontier.remove(cell)
                        cluster.append(cell)
                        queue.append(cell)
            if len(cluster) >= self.minimum_frontier_size:
                clusters.append(cluster)
        return clusters

    def too_close_to_previous_goal(self, x, y):
        for old_x, old_y in self.completed_goals + self.failed_goals:
            if math.hypot(x - old_x, y - old_y) < self.goal_separation:
                return True
        return False

    def select_goal(self, grid, robot_xy):
        rx, ry = robot_xy
        candidates = []
        for cluster in self.find_frontier_clusters(grid):
            # Select the actual frontier cell nearest the cluster centroid.
            mean_x = sum(c[0] for c in cluster) / len(cluster)
            mean_y = sum(c[1] for c in cluster) / len(cluster)
            cell = min(cluster, key=lambda c: (c[0] - mean_x) ** 2 + (c[1] - mean_y) ** 2)
            gx, gy = self.cell_world(grid, cell[0], cell[1])
            distance = math.hypot(gx - rx, gy - ry)
            if distance < self.minimum_goal_distance:
                continue
            if self.too_close_to_previous_goal(gx, gy):
                continue
            candidates.append((distance, gx, gy, len(cluster)))

        if not candidates:
            return None
        return min(candidates, key=lambda item: item[0])

    def exploration_tick(self):
        if self.busy or self.latest_map is None:
            return
        if self.get_clock().now().nanoseconds / 1e9 < self.next_attempt_time:
            return
        if not self.nav_client.server_is_ready():
            self.get_logger().info("Waiting for Nav2 NavigateToPose action server...")
            return

        robot_xy = self.robot_position()
        if robot_xy is None:
            return

        selected = self.select_goal(self.latest_map, robot_xy)
        if selected is None:
            if not self.exploration_complete:
                self.exploration_complete = True
                self.get_logger().info("No reachable frontier candidates remain; exploration complete.")
                self.record("EXPLORATION_COMPLETE", detail="No frontier candidate passed selection filters")
            return

        distance, gx, gy, cluster_size = selected
        self.send_navigation_goal(gx, gy, cluster_size, distance)

    def send_navigation_goal(self, x, y, cluster_size, distance):
        goal = NavigateToPose.Goal()
        goal.pose = PoseStamped()
        goal.pose.header.frame_id = self.global_frame
        goal.pose.header.stamp = self.get_clock().now().to_msg()
        goal.pose.pose.position.x = x
        goal.pose.pose.position.y = y

        robot_xy = self.robot_position()
        if robot_xy is not None:
            yaw = math.atan2(y - robot_xy[1], x - robot_xy[0])
        else:
            yaw = 0.0
        goal.pose.pose.orientation.z = math.sin(yaw / 2.0)
        goal.pose.pose.orientation.w = math.cos(yaw / 2.0)

        self.busy = True
        self.current_goal = (x, y, cluster_size, distance)
        self.record("GOAL_SENT", x, y, cluster_size, distance, "Sent to Nav2 NavigateToPose")
        self.get_logger().info(
            f"Sending frontier goal ({x:.2f}, {y:.2f}); "
            f"cluster={cluster_size}, distance={distance:.2f} m"
        )

        send_future = self.nav_client.send_goal_async(
            goal, feedback_callback=self.feedback_callback
        )
        send_future.add_done_callback(self.goal_response_callback)

    def feedback_callback(self, feedback_msg):
        # Feedback is intentionally lightweight; Nav2 handles path execution.
        pass

    def goal_response_callback(self, future):
        try:
            self.goal_handle = future.result()
        except Exception as exc:
            self.busy = False
            self.get_logger().error(f"Could not send navigation goal: {exc}")
            self.record("GOAL_SEND_ERROR", detail=str(exc))
            return

        if not self.goal_handle.accepted:
            x, y, size, distance = self.current_goal
            self.failed_goals.append((x, y))
            self.busy = False
            self.record("GOAL_REJECTED", x, y, size, distance, "Nav2 rejected goal")
            self.next_attempt_time = self.get_clock().now().nanoseconds / 1e9 + self.result_pause
            self.get_logger().warning("Nav2 rejected the exploration goal.")
            return

        self.get_logger().info("Nav2 accepted the exploration goal.")
        result_future = self.goal_handle.get_result_async()
        result_future.add_done_callback(self.navigation_result_callback)

    def navigation_result_callback(self, future):
        x, y, size, distance = self.current_goal
        try:
            result = future.result()
            status = result.status
        except Exception as exc:
            status = None
            detail = str(exc)
        else:
            detail = f"Nav2 status={status}"

        if status == GoalStatus.STATUS_SUCCEEDED:
            self.completed_goals.append((x, y))
            self.record("GOAL_REACHED", x, y, size, distance, detail)
            self.get_logger().info(
                "Frontier reached. The next exploration cycle will select another goal."
            )
        else:
            self.failed_goals.append((x, y))
            self.record("GOAL_FAILED", x, y, size, distance, detail)
            self.get_logger().warning(f"Frontier navigation did not succeed: {detail}")

        self.busy = False
        self.goal_handle = None
        self.next_attempt_time = self.get_clock().now().nanoseconds / 1e9 + self.result_pause


def main(args=None):
    rclpy.init(args=args)
    node = FrontierExplorer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("Frontier explorer stopped by user.")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
