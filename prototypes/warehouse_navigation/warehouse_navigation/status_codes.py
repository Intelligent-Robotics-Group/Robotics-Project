from enum import IntEnum

from warehouse_navigation.astar import PlanStatus


class NavErrorCode(IntEnum):
    NONE = 0


    POSE_UNAVAILABLE = 102       
    PATH_BLOCKED = 103           
    GOAL_TIMEOUT = 104           
    NO_PROGRESS = 105           


    PLANNER_UNKNOWN = 200
    TF_ERROR = 202               
    START_OUTSIDE_MAP = 203
    GOAL_OUTSIDE_MAP = 204
    START_OCCUPIED = 205
    GOAL_OCCUPIED = 206
    NO_VALID_PATH = 208


    NO_MAP = 210                 
    GOAL_UNKNOWN = 211           
    PREEMPTED = 220            
    INVALID_GOAL = 221           
    CANCELLED = 222              


PLAN_STATUS_TO_CODE = {
    PlanStatus.SUCCESS: NavErrorCode.NONE,
    PlanStatus.INVALID_GOAL: NavErrorCode.INVALID_GOAL,
    PlanStatus.START_OUTSIDE_MAP: NavErrorCode.START_OUTSIDE_MAP,
    PlanStatus.GOAL_OUTSIDE_MAP: NavErrorCode.GOAL_OUTSIDE_MAP,
    PlanStatus.START_OCCUPIED: NavErrorCode.START_OCCUPIED,
    PlanStatus.GOAL_OCCUPIED: NavErrorCode.GOAL_OCCUPIED,
    PlanStatus.GOAL_UNKNOWN: NavErrorCode.GOAL_UNKNOWN,
    PlanStatus.NO_VALID_PATH: NavErrorCode.NO_VALID_PATH,
}
