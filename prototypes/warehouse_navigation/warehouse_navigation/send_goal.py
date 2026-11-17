import argparse
import csv
import math
import json
import os
import sys
import time
from datetime import datetime

import rclpy
from action_msgs.msg import GoalStatus
from nav2_msgs.action import NavigateToPose
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.time import Time
from rclpy.utilities import remove_ros_args
from tf2_ros import Buffer, TransformException, TransformListener

from warehouse_navigation.ros_conversions import make_pose_stamped, pose2d_from_transform
from warehouse_navigation.status_codes import NavErrorCode
from warehouse_navigation.transforms import wrap_angle

STATUS_NAMES = {GoalStatus.STATUS_SUCCEEDED: 'SUCCEEDED', GoalStatus.STATUS_CANCELED: 'CANCELED',
                GoalStatus.STATUS_ABORTED: 'ABORTED'}
CSV_FIELDS = ['timestamp', 'label', 'start_x', 'start_y', 'start_yaw', 'goal_x', 'goal_y',
              'goal_yaw', 'status', 'error_code', 'error_name', 'error_msg', 'sim_time_s',
              'wall_time_s', 'final_x', 'final_y', 'final_yaw', 'final_distance_m',
              'final_yaw_error_rad', 'replans', 'accepted_goal_x', 'accepted_goal_y',
              'final_accepted_distance_m', 'goal_adjusted']


def parse_args(argv):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--x', type=float, required=True)
    ap.add_argument('--y', type=float, required=True)
    ap.add_argument('--yaw', type=float, default=None,
                    help='goal heading in radians; omit for "any heading"')
    ap.add_argument('--frame', default='map')
    ap.add_argument('--base-frame', default='base_footprint')
    ap.add_argument('--action', default='navigate_to_pose')
    ap.add_argument('--timeout', type=float, default=300.0, help='wall-clock seconds')
    ap.add_argument('--cancel-after', type=float, default=None,
                    help='cancel the goal after this many seconds (tests cancellation)')
    ap.add_argument('--record', default=None, help='append the result to this CSV file')
    ap.add_argument('--label', default='', help='free-text note stored in the CSV')
    return ap.parse_args(argv)


class GoalSender(Node):
    def __init__(self, args):
        super().__init__('send_goal')
        self.args = args
        self.client = ActionClient(self, NavigateToPose, args.action)
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.last_feedback = None

    def pose(self):
        try:
            t = self.tf_buffer.lookup_transform(self.args.frame, self.args.base_frame, Time())
            return pose2d_from_transform(t)
        except (TransformException, ValueError):
            return None

    def wait_for(self, predicate, timeout):
        end = time.monotonic() + timeout
        while rclpy.ok() and time.monotonic() < end:
            if predicate():
                return True
            rclpy.spin_once(self, timeout_sec=0.05)
        return predicate()

    def on_feedback(self, msg):
        fb = msg.feedback
        self.last_feedback = fb
        print(f'\r  remaining {fb.distance_remaining:5.2f} m | '
              f't = {fb.navigation_time.sec:4d} s | replans {fb.number_of_recoveries}   ',
              end='', flush=True)

    def run(self):
        a = self.args
        if not self.client.wait_for_server(timeout_sec=10.0):
            print(f'Action server "{a.action}" not available. Is the navigator running?')
            return 2
        self.wait_for(lambda: self.pose() is not None, 5.0)
        start = self.pose()
        if start is None:
            print(f'Warning: no TF {a.frame} -> {a.base_frame}; start pose not recorded.')

        goal = NavigateToPose.Goal()
        goal.pose = make_pose_stamped(a.x, a.y, a.yaw or 0.0, a.frame,
                                      self.get_clock().now().to_msg())
        if a.yaw is None:   
            q = goal.pose.pose.orientation
            q.x = q.y = q.z = q.w = 0.0
        print(f'Sending goal ({a.x:.2f}, {a.y:.2f}) in "{a.frame}", heading '
              f'{"any" if a.yaw is None else f"{a.yaw:.2f} rad"}')

        sim_t0 = self.get_clock().now()
        wall_t0 = time.monotonic()
        send_future = self.client.send_goal_async(goal, feedback_callback=self.on_feedback)
        self.wait_for(send_future.done, 10.0)
        handle = send_future.result() if send_future.done() else None
        if handle is None or not handle.accepted:
            print('Goal rejected.')
            return 3
        result_future = handle.get_result_async()
        cancelled = False
        while rclpy.ok() and not result_future.done():
            elapsed = time.monotonic() - wall_t0
            if a.cancel_after is not None and not cancelled and elapsed > a.cancel_after:
                print('\n  cancelling...')
                handle.cancel_goal_async()
                cancelled = True
            if elapsed > a.timeout:
                print(f'\nTimed out after {a.timeout:.0f} s; cancelling.')
                handle.cancel_goal_async()
                self.wait_for(result_future.done, 5.0)
                break
            rclpy.spin_once(self, timeout_sec=0.05)
        print()

        sim_elapsed = (self.get_clock().now() - sim_t0).nanoseconds * 1e-9
        wall_elapsed = time.monotonic() - wall_t0
        status, code, msg = 'TIMEOUT', None, ''
        if result_future.done():
            res = result_future.result()
            status = STATUS_NAMES.get(res.status, str(res.status))
            code = getattr(res.result, 'error_code', None)
            msg = getattr(res.result, 'error_msg', '')
        self.wait_for(lambda: False, 0.3)   # let TF catch up with the final pose
        final = self.pose()
        dist = math.hypot(final.x - a.x, final.y - a.y) if final else float('nan')
        accepted = None
        adjusted = ''
        try:
            details = json.loads(msg)
            candidate = details.get('accepted_goal')
            if (isinstance(candidate, list) and len(candidate) == 2
                    and all(isinstance(v, (int, float)) and math.isfinite(v) for v in candidate)):
                accepted = candidate
                adjusted = details.get('goal_adjusted', '')
        except (ValueError, TypeError, AttributeError):
            pass  # Older servers do not expose an accepted target.
        accepted_dist = math.dist(final[:2], accepted) if final and accepted else float('nan')
        yaw_err = (abs(wrap_angle(final.yaw - a.yaw)) if final and a.yaw is not None
                   else float('nan'))
        name = ''
        if code is not None:
            try:
                name = NavErrorCode(code).name
            except ValueError:
                name = 'UNRECOGNISED'
        replans = self.last_feedback.number_of_recoveries if self.last_feedback else 0

        print(f'Result: {status}' + (f' (error {code} {name})' if code else ''))
        if msg:
            print(f'  details: {msg}')
        print(f'  time: {sim_elapsed:.1f} s ROS clock, {wall_elapsed:.1f} s wall')
        if final:
            print(f'  final pose ({final.x:.3f}, {final.y:.3f}, {final.yaw:.3f} rad); '
                  f'distance to requested goal {dist:.3f} m (estimated pose in {a.frame})')

        if a.record:
            row = dict(timestamp=datetime.now().isoformat(timespec='seconds'), label=a.label,
                       start_x=_r(start and start.x), start_y=_r(start and start.y),
                       start_yaw=_r(start and start.yaw), goal_x=a.x, goal_y=a.y,
                       goal_yaw='' if a.yaw is None else a.yaw, status=status,
                       error_code='' if code is None else code, error_name=name, error_msg=msg,
                       sim_time_s=_r(sim_elapsed), wall_time_s=_r(wall_elapsed),
                       final_x=_r(final and final.x), final_y=_r(final and final.y),
                       final_yaw=_r(final and final.yaw), final_distance_m=_r(dist),
                       final_yaw_error_rad=_r(yaw_err), replans=replans,
                       accepted_goal_x=_r(accepted[0]) if accepted else '',
                       accepted_goal_y=_r(accepted[1]) if accepted else '',
                       final_accepted_distance_m=_r(accepted_dist), goal_adjusted=adjusted)
            path = os.path.expanduser(a.record)
            new = not os.path.exists(path)
            if not new:
                with open(path, newline='') as existing:
                    if next(csv.reader(existing), None) != CSV_FIELDS:
                        print('CSV columns differ; use a new recording filename.')
                        return 2
            with open(path, 'a', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
                if new:
                    writer.writeheader()
                writer.writerow(row)
            print(f'  recorded to {path}')
        return 0 if status == 'SUCCEEDED' else 1


def _r(value, digits=3):
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ''
    return round(value, digits)


def main(argv=None):
    argv = sys.argv if argv is None else argv
    rclpy.init(args=argv)
    args = parse_args(remove_ros_args(argv)[1:])
    node = GoalSender(args)
    try:
        code = node.run()
    except KeyboardInterrupt:
        code = 130
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    sys.exit(code)


if __name__ == '__main__':
    main()
