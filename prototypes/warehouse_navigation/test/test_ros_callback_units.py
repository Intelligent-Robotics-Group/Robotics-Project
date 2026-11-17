"""Exercise production callback bodies with small ROS doubles.

These are unit tests, not DDS/TF integration evidence. Loading just function
and class definitions keeps this suite usable on a machine without ROS.
"""
import ast
import math
import threading
import time
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Optional
from unittest.mock import Mock

import pytest

from nav_test_utils import GridBuilder
from warehouse_navigation.costmap import Costmap
from warehouse_navigation.navigation_core import NavigationCore, NavState
from warehouse_navigation.status_codes import NavErrorCode, PLAN_STATUS_TO_CODE
from warehouse_navigation.transforms import Pose2D, compose, yaw_from_quaternion, is_zero_quaternion

ROOT=Path(__file__).parents[1]/'warehouse_navigation'


class FakeTime:
    def __init__(self, seconds=0):
        self.nanoseconds=round(seconds*1e9)
    @classmethod
    def from_msg(cls,msg):
        return cls(msg.sec+msg.nanosec*1e-9)
    def __sub__(self,other):
        return FakeTime((self.nanoseconds-other.nanoseconds)*1e-9)
    def to_msg(self):
        return NS(sec=self.nanoseconds//10**9,nanosec=self.nanoseconds%10**9)


class TransformError(Exception):
    pass


def load_definitions(filename, env):
    tree=ast.parse((ROOT/filename).read_text())
    tree.body=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))]
    exec(compile(tree,str(ROOT/filename),'exec'),env)
    return env


def conversions():
    env=dict(math=math,Pose2D=Pose2D,yaw_from_quaternion=yaw_from_quaternion,
             is_zero_quaternion=is_zero_quaternion,Optional=Optional,
             Tuple=tuple,Iterable=list,TransformStamped=object,Path=object,
             OccupancyGrid=object,Costmap=Costmap,Header=object,Duration=FakeTime,
             PoseStamped=object)
    return load_definitions('ros_conversions.py',env)


def pose(x=0,y=0,yaw=0):
    return NS(position=NS(x=x,y=y),orientation=NS(x=0,y=0,z=math.sin(yaw/2),w=math.cos(yaw/2)))


def odom(seconds=9.9,x=1,parent='odom',child='base_footprint'):
    return NS(header=NS(frame_id=parent,stamp=FakeTime(seconds).to_msg()),
              child_frame_id=child,pose=NS(pose=pose(x=x)))


def localizer():
    env=conversions()
    env.update(Node=object,Odometry=object,Time=FakeTime,TransformException=TransformError,
               compose=compose,make_pose_stamped=lambda *args:args)
    cls=load_definitions('odom_localisation_node.py',env)['OdomLocalisation']
    node=cls.__new__(cls)
    node.get_clock=lambda:NS(now=lambda:FakeTime(10))
    node.get_logger=lambda:Mock()
    node.odom_timeout=.5;node.odom_frame='odom';node.base_frame='base_footprint'
    node.global_frame='map';node.pose_topic='/robot_pose'
    node.publish_map_to_odom=True;node.initial_pose=Pose2D(5,0,0)
    node.last_odom_time=None;node.last_odom_pose=None;node.last_pose=None
    node.distance_travelled=0;node.pose_pub=Mock();node.tf_broadcaster=None
    node.tf_buffer=Mock()
    return node


@pytest.mark.parametrize('change',[dict(seconds=9),dict(seconds=11),dict(parent='wrong'),
                                   dict(child='base_link'),dict(x=float('nan'))])
def test_localizer_rejects_invalid_measurements(change):
    n=localizer();n._on_odom(odom(**change))
    n.pose_pub.publish.assert_not_called()
    assert n.last_odom_time is None


def test_localizer_uses_measurement_time_and_odom_travel_not_slam_jumps():
    n=localizer();n.publish_map_to_odom=False
    def transform(*args,**kwargs):
        offset=5 if args[2].nanoseconds==9_900_000_000 else 10
        return NS(transform=NS(translation=NS(x=offset,y=0),rotation=pose().orientation))
    n.tf_buffer.lookup_transform.side_effect=transform
    n._on_odom(odom(9.9,x=1));n._on_odom(odom(9.95,x=1.1))
    assert n.last_pose.x == pytest.approx(11.1)
    assert n.distance_travelled == pytest.approx(.1)
    calls=n.tf_buffer.lookup_transform.call_args_list
    assert [c.args[2].nanoseconds for c in calls]==[9_900_000_000,9_950_000_000]
    assert n.pose_pub.publish.call_args.args[0][-1].nanosec==950_000_000


def test_localizer_drops_unavailable_historical_transform():
    n=localizer();n.publish_map_to_odom=False
    n.tf_buffer.lookup_transform.side_effect=TransformError('missing history')
    n._on_odom(odom())
    n.pose_pub.publish.assert_not_called()


def test_localizer_drops_out_of_order_data():
    n=localizer();n._on_odom(odom(9.95));n._on_odom(odom(9.9,x=50))
    assert n.pose_pub.publish.call_count==1


def test_quaternion_validation_keeps_zero_goal_convention_only_for_goals():
    convert=conversions()['pose2d_from_pose']
    p=pose();p.orientation.w=0
    with pytest.raises(ValueError):convert(p)
    assert convert(p,allow_zero=True).yaw==0
    p=pose(yaw=1);p.orientation.z*=2;p.orientation.w*=2
    assert convert(p).yaw==pytest.approx(1)


def navigator():
    env=dict(math=math,time=time,threading=threading,Optional=Optional,
             Node=object,PoseStamped=object,OccupancyGrid=object,Pose2D=Pose2D,Empty=object,
             NavState=NavState,NavErrorCode=NavErrorCode,TransformException=TransformError,
             STOP_TICKS=5,PLAN_STATUS_TO_CODE=PLAN_STATUS_TO_CODE,
             ComputePathToPose=NS(Result=lambda:NS()),
             NavigateToPose=NS(Result=lambda:NS()),
             duration_from_seconds=lambda x:x)
    cls=load_definitions('navigator_node.py',env)['Navigator']
    n=cls.__new__(cls);n._lock=threading.RLock();n.core=NavigationCore()
    n._costmap=Costmap(GridBuilder(4,3,border=True).build());n.global_frame='map'
    n._active_goal_id=None;n._active_handle=None;n._goal_counter=0;n._outcomes={}
    n._now=lambda:1.;n._publish_cmd=Mock();n._publish_status=Mock()
    n.get_logger=lambda:Mock();n._stop_ticks=0
    return n


def test_preemption_publishes_zero_before_setting_new_goal():
    n=navigator();n.core.set_goal(3,1,None,0)
    n._active_goal_id=1;n._active_handle=object();n._goal_counter=1
    real=n.core.set_goal
    def check(*args):
        n._publish_cmd.assert_called_with(0.,0.)
        return real(*args)
    n.core.set_goal=check
    n._start_goal(2,1,None,'topic')
    assert n._outcomes[1][1] is NavErrorCode.PREEMPTED


def test_control_publishes_stop_before_planning():
    n=navigator();n._start_goal(2,1,None,'topic');n._publish_cmd.reset_mock()
    n._lookup_pose=lambda:Pose2D(.5,1,0)
    real=n.core.planner.plan
    def check(*args):
        n._publish_cmd.assert_called_with(0.,0.)
        return real(*args)
    n.core.planner.plan=check
    n.plan_pub=Mock();n.get_clock=lambda:NS(now=lambda:FakeTime(1))
    # Supply only message formatting to the production function's globals.
    n._control_step.__func__.__globals__['path_to_msg']=lambda *args:args
    n._control_step()
    assert n.core.state is NavState.FOLLOWING


def test_topic_goals_do_not_accumulate_unclaimed_action_outcomes():
    n=navigator();n._start_goal(2,1,None,'topic')
    n.core.cancel();n._check_finished()
    assert n._outcomes=={}
    n._publish_cmd.assert_called_with(0.,0.)


def test_compute_path_invalid_input_aborts_instead_of_throwing():
    n=navigator();n._to_planning_frame=Mock(side_effect=ValueError('non-finite goal'))
    handle=Mock(request=NS(goal=object()))
    # Typical Jazzy result fields must exist for set_result_fields to fill them.
    n._execute_compute_path.__func__.__globals__['ComputePathToPose']=NS(
        Result=lambda:NS(error_code=0,error_msg=''))
    result=n._execute_compute_path(handle)
    assert result.error_code==NavErrorCode.INVALID_GOAL
    handle.abort.assert_called_once()
