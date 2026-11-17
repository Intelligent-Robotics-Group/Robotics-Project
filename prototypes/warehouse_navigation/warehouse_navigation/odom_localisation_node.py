import math

import rclpy
from nav_msgs.msg import Odometry
from geometry_msgs.msg import PoseStamped
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from tf2_ros import Buffer, StaticTransformBroadcaster, TransformBroadcaster, TransformException
from tf2_ros import TransformListener

from warehouse_navigation.ros_conversions import (declare_param, make_pose_stamped,
                                                  make_transform, pose2d_from_pose,
                                                  pose2d_from_transform)
from warehouse_navigation.transforms import Pose2D, compose


class OdomLocalisation(Node):
    def __init__(self, **kwargs):
        super().__init__('odom_localisation', **kwargs)
        p = lambda name, default: declare_param(self, name, default) 
        self.odom_topic = p('odom_topic', '/odom')
        self.pose_topic = p('robot_pose_topic', '/robot_pose')
        self.global_frame = p('global_frame', 'map')
        self.odom_frame = p('odom_frame', 'odom')
        self.base_frame = p('base_frame', 'base_footprint')
        self.publish_map_to_odom = p('publish_map_to_odom', True)
        self.initial_pose = Pose2D(p('initial_pose_x', 0.0), p('initial_pose_y', 0.0),
                                   p('initial_pose_yaw', 0.0))
        self.publish_odom_tf = p('publish_odom_tf', False)
        self.odom_timeout = p('odom_timeout', 0.5)

        self.pose_pub = self.create_publisher(PoseStamped, self.pose_topic, 10)

        self.create_subscription(Odometry, self.odom_topic, self._on_odom, qos_profile_sensor_data)

        self.tf_buffer = Buffer(node=self)
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.tf_broadcaster = TransformBroadcaster(self) if self.publish_odom_tf else None
        if self.publish_map_to_odom:
            self.static_broadcaster = StaticTransformBroadcaster(self)
            self.static_broadcaster.sendTransform(make_transform(
                self.global_frame, self.odom_frame, self.initial_pose,
                self.get_clock().now().to_msg()))
            self.get_logger().info(
                f'Publishing static {self.global_frame} -> {self.odom_frame} = '
                f'({self.initial_pose.x:.2f}, {self.initial_pose.y:.2f}, '
                f'{self.initial_pose.yaw:.2f} rad). Odometry-only localisation: '
                'drift is NOT corrected.')

        self.last_odom_time = None
        self.last_odom_pose = None
        self.last_pose = None       
        self.distance_travelled = 0.0  
        self._warned_frame = False
        self.create_timer(1.0, self._watchdog)
        self.get_logger().info(
            f'Listening to {self.odom_topic}; publishing {self.pose_topic} in '
            f'{self.global_frame}')


    def _on_odom(self, msg: Odometry) -> None:
        now = self.get_clock().now()
        stamp = Time.from_msg(msg.header.stamp)
        age = (now - stamp).nanoseconds * 1e-9
        if age < 0.0 or age > self.odom_timeout:
            self.get_logger().warning('Ignoring stale or future-dated odometry.',
                                      throttle_duration_sec=5.0)
            return
        frame = msg.header.frame_id
        child = msg.child_frame_id
        if frame != self.odom_frame or child != self.base_frame:
            self.get_logger().warning(
                f'Ignoring odometry frames {frame!r} -> {child!r}; expected '
                f'{self.odom_frame!r} -> {self.base_frame!r}. Configure the actual frames.',
                throttle_duration_sec=5.0)
            return
        if self.last_odom_time is not None and stamp.nanoseconds <= self.last_odom_time.nanoseconds:
            if now.nanoseconds < self.last_odom_time.nanoseconds:

                self.last_odom_pose = None
            else:
                return
        try:
            odom_pose = pose2d_from_pose(msg.pose.pose)
        except ValueError as exc:
            self.get_logger().warning(f'Ignoring invalid odometry: {exc}',
                                      throttle_duration_sec=5.0)
            return
        map_to_odom = self._map_to_odom(frame, stamp)
        if map_to_odom is None:
            return
        pose = compose(map_to_odom, odom_pose)
        if self.last_odom_pose is not None:

            self.distance_travelled += math.hypot(odom_pose.x - self.last_odom_pose.x,
                                                  odom_pose.y - self.last_odom_pose.y)
        self.last_odom_pose = odom_pose
        self.last_odom_time = stamp
        self.last_pose = pose
        self.pose_pub.publish(make_pose_stamped(pose.x, pose.y, pose.yaw,
                                                self.global_frame, msg.header.stamp))

        if self.tf_broadcaster is not None:
            child = msg.child_frame_id or self.base_frame
            self.tf_broadcaster.sendTransform(
                make_transform(frame, child, odom_pose, msg.header.stamp))

    def _map_to_odom(self, odom_frame: str, stamp):
        if self.publish_map_to_odom:
            return self.initial_pose

        if stamp.nanoseconds == 0:
            return None
        try:
            t = self.tf_buffer.lookup_transform(self.global_frame, odom_frame, stamp,
                                                timeout=Duration(seconds=0.0))
            return pose2d_from_transform(t)
        except (TransformException, ValueError) as exc:
            self.get_logger().warning(
                f'No TF {self.global_frame} -> {odom_frame} yet ({exc}). Not publishing '
                f'{self.pose_topic}: start the mapping/SLAM node that owns this transform, '
                'or set publish_map_to_odom:=true for odometry-only localisation.',
                throttle_duration_sec=5.0)
            return None

    def _watchdog(self) -> None:
        if self.last_odom_time is None:
            self.get_logger().warning(f'No odometry received on {self.odom_topic} yet.',
                                      throttle_duration_sec=5.0)
            return
        age = (self.get_clock().now() - self.last_odom_time).nanoseconds * 1e-9
        if age > self.odom_timeout:
            self.get_logger().warning(f'Odometry is stale ({age:.1f} s old).',
                                      throttle_duration_sec=5.0)


def main(args=None):
    rclpy.init(args=args)
    node = OdomLocalisation()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.get_logger().info(
            f'Odometry distance travelled this run: {node.distance_travelled:.2f} m')
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
