> Updated 17 November 2026: see [correctness fixes and revised behavior](docs/FIXES_2026-11-17.md). Historical test counts and demo records below describe the earlier version. The updated safety and result contract takes precedence.

# warehouse_navigation

Module 3 of the Warehouse Navigation and Cargo Delivery Robot (TurtleBot3 Burger, ROS 2 Jazzy, Gazebo Harmonic): **odometry-based localisation, A\* path planning on the occupancy grid, and pure-pursuit path following.**

Other modules send a goal (`nav2_msgs/action/NavigateToPose`, or a `PoseStamped` on `/goal_pose`). This module plans an obstacle-aware A* path on `/map`, drives the robot along it with `/cmd_vel`, and reports success or a specific failure code. It stops the robot whenever a goal ends.

```
/odom ─▶ odom_localisation ─▶ /robot_pose + TF map→odom
/map + goal + TF ─▶ navigator (A* → pure pursuit) ─▶ /cmd_vel, /plan, /navigation/status
```

## Quick start

```bash
# build (from the workspace root)
colcon build --symlink-install --packages-select warehouse_navigation && source install/setup.bash

# T1: simulator
export TURTLEBOT3_MODEL=burger
ros2 launch turtlebot3_gazebo turtlebot3_world.launch.py
# T2: map + navigation + RViz
ros2 launch warehouse_navigation sim_demo.launch.py map_source:=static initial_x:=-2.0 initial_y:=-0.5
# T3: send a goal
ros2 run warehouse_navigation send_goal --x 0.5 --y 0.5 --ros-args -p use_sim_time:=true
```

## Documents

| Document | For |
|---|---|
| [docs/INTERFACE.md](docs/INTERFACE.md) | Teammates: topics, actions, goal format, frames, status and error codes |
| [docs/RUNNING.md](docs/RUNNING.md) | Install, build, launch, send goals, inspect, test, debug |
| [docs/DESIGN.md](docs/DESIGN.md) | How each part works and why (A*, inflation, frames, pure pursuit, state machine) |
| [docs/DEMO_RECORD.md](docs/DEMO_RECORD.md) | What has been run, the results, and what is still to run in Gazebo |

## Files

| Path | What |
|---|---|
| `warehouse_navigation/transforms.py` | Pose2D, yaw ↔ quaternion, pose composition |
| `warehouse_navigation/occupancy_grid.py` | World ↔ grid conversion (offset and rotated origins), cell classes |
| `warehouse_navigation/costmap.py` | Obstacle inflation + soft clearance cost |
| `warehouse_navigation/astar.py` | A* (8- or 4-connected, no corner cutting, start escape, goal adjustment) |
| `warehouse_navigation/controller.py` | Pure-pursuit follower |
| `warehouse_navigation/navigation_core.py` | Navigation state machine (ROS-free) |
| `warehouse_navigation/status_codes.py` | Error codes shared by every interface |
| `warehouse_navigation/odom_localisation_node.py` | Node: `/odom` → `/robot_pose`, static `map → odom` |
| `warehouse_navigation/navigator_node.py` | Node: actions, topics, TF, map, cmd_vel |
| `warehouse_navigation/send_goal.py` | CLI goal sender and run recorder (CSV) |
| `warehouse_navigation/ros_conversions.py` | Message ↔ plain-Python conversions |
| `launch/navigation.launch.py` | This module only |
| `launch/sim_demo.launch.py` | Map source (static / slam / external) + this module + RViz |
| `config/navigation.yaml` | Every parameter, with units and comments |
| `config/navigation.rviz` | RViz layout: map, costmap, plan, scan, pose |
| `test/` | Unit, closed-loop and ROS integration tests |
| `tools/kinematic_demo.py` | ROS-free warehouse mission with odometry-drift comparison |

## Status (2026-11-10)

* 95 unit and closed-loop tests pass. The ROS integration tests and the Gazebo run are written but **not yet executed**, because the development machine has no ROS. See `docs/DEMO_RECORD.md`.
* Open team decisions: who owns `/map`, and the map-frame contract (INTERFACE.md §7).
