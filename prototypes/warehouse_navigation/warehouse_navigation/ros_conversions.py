import array
import math
from typing import Iterable, Optional, Tuple

from builtin_interfaces.msg import Duration
from geometry_msgs.msg import PoseStamped, TransformStamped
from nav_msgs.msg import OccupancyGrid, Path
from rcl_interfaces.msg import ParameterDescriptor
from std_msgs.msg import Header

from warehouse_navigation.costmap import Costmap
from warehouse_navigation.transforms import (Pose2D, is_zero_quaternion, quaternion_from_yaw,
                                             yaw_from_quaternion)


def declare_param(node, name: str, default):

    value = node.declare_parameter(name, default,
                                   ParameterDescriptor(dynamic_typing=True)).value
    if isinstance(default, bool):
        return bool(value)
    if isinstance(default, float):
        return float(value)
    if isinstance(default, int):
        return int(value)
    return value


def _validated_yaw(q, allow_zero=False):
    components = (q.x, q.y, q.z, q.w)
    if not all(math.isfinite(v) for v in components):
        raise ValueError('quaternion must be finite')
    norm = math.sqrt(sum(v*v for v in components))
    if norm < 1e-9:
        if allow_zero:
            return 0.0
        raise ValueError('zero quaternion is not a measured orientation')
    if not math.isfinite(norm):
        raise ValueError('invalid quaternion norm')
    return yaw_from_quaternion(*(v/norm for v in components))


def pose2d_from_pose(pose, allow_zero=False) -> Pose2D:
    q = pose.orientation
    if not all(math.isfinite(v) for v in (pose.position.x, pose.position.y)):
        raise ValueError('position must be finite')
    return Pose2D(pose.position.x, pose.position.y, _validated_yaw(q, allow_zero))


def pose2d_from_transform(t: TransformStamped) -> Pose2D:

    q = t.transform.rotation
    x, y = t.transform.translation.x, t.transform.translation.y
    if not all(math.isfinite(v) for v in (x, y)):
        raise ValueError('translation must be finite')
    return Pose2D(x, y, _validated_yaw(q))


def goal_yaw_from_pose(pose) -> Optional[float]:

    q = pose.orientation
    if is_zero_quaternion(q.x, q.y, q.z, q.w):
        return None
    return _validated_yaw(q)


def make_pose_stamped(x: float, y: float, yaw: float, frame_id: str, stamp) -> PoseStamped:
    msg = PoseStamped()
    msg.header.frame_id = frame_id
    msg.header.stamp = stamp
    msg.pose.position.x = float(x)
    msg.pose.position.y = float(y)
    qx, qy, qz, qw = quaternion_from_yaw(yaw)
    msg.pose.orientation.x, msg.pose.orientation.y = qx, qy
    msg.pose.orientation.z, msg.pose.orientation.w = qz, qw
    return msg


def make_transform(parent: str, child: str, pose: Pose2D, stamp) -> TransformStamped:
    t = TransformStamped()
    t.header.frame_id = parent
    t.header.stamp = stamp
    t.child_frame_id = child
    t.transform.translation.x = float(pose.x)
    t.transform.translation.y = float(pose.y)
    qx, qy, qz, qw = quaternion_from_yaw(pose.yaw)
    t.transform.rotation.x, t.transform.rotation.y = qx, qy
    t.transform.rotation.z, t.transform.rotation.w = qz, qw
    return t


def path_to_msg(points: Iterable[Tuple[float, float]], frame_id: str, stamp,
                final_yaw: Optional[float] = None) -> Path:

    pts = list(points)
    msg = Path()
    msg.header.frame_id = frame_id
    msg.header.stamp = stamp
    for i, (x, y) in enumerate(pts):
        if i + 1 < len(pts):
            yaw = math.atan2(pts[i + 1][1] - y, pts[i + 1][0] - x)
        elif final_yaw is not None:
            yaw = final_yaw
        elif i > 0:
            yaw = math.atan2(y - pts[i - 1][1], x - pts[i - 1][0])
        else:
            yaw = 0.0
        msg.poses.append(make_pose_stamped(x, y, yaw, frame_id, stamp))
    return msg


def path_from_msg(msg: Path):
    return [(p.pose.position.x, p.pose.position.y) for p in msg.poses]


def costmap_to_msg(costmap: Costmap, header: Header, source: OccupancyGrid) -> OccupancyGrid:

    msg = OccupancyGrid()
    msg.header = header
    msg.info = source.info
    msg.data = array.array('b', costmap.to_occupancy_values().tobytes())
    return msg


def duration_from_seconds(seconds: float) -> Duration:
    seconds = max(0.0, seconds)
    whole = int(seconds)
    return Duration(sec=whole, nanosec=int((seconds - whole) * 1e9))
