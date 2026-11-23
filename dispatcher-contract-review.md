# MVP Dispatcher Contract Review

## Agreed project setup

The current main branch describes Webots R2025a with plain Python, not ROS 2. The simulation branch provides a Webots MVP world and a keyboard controller.

The mission scope is one cargo box: explore, approach the box, pick it up, deliver it, and stop.

## Mission flow

Normal flow:

`EXPLORE -> APPROACH -> PICKUP -> DELIVER -> DROP -> DONE`

If exploration confirms there are no reachable frontier goals before a cargo box is found, the Dispatcher reports the terminal state `EXPLORE_EXHAUSTED`.

A temporary lack of an exploration goal is not enough to mark exploration exhausted.

## Interfaces

`Mission.step(pose, grid, coverage, detections)` returns a `Waypoint` or `None`.

`CargoHandler` provides `carrying`, `pick_up()`, and `drop_off()`. Pickup and drop-off operations return success or failure.

`GoalSelector.select(...)` returns a `Waypoint` or `None`. The interface also provides an `exhausted` property. It is true only after the exploration module confirms that no reachable frontier remains.

The frontier detection branch currently detects frontier regions but does not yet provide a `GoalSelector` implementation or an exhaustion signal. The separate ROS 2 frontier node reports exhaustion, but it does not match the main branch's Webots and plain Python stack.

## Simulation coordinates and parameters

The simulation branch states that the robot starts on the delivery pad. The project uses the robot's initial pose as the coordinate origin, so the default drop-off waypoint is `(0.0, 0.0)`.

The simulation branch configuration sets `pickup_distance = 0.4` metres and `dropoff_radius = 0.3` metres. The current main branch default configuration sets `pickup_distance = 0.3` metres and does not yet define `dropoff_radius`. Keep both distances configurable and align the values when the branches are integrated.

## Remaining integration points

- Exploration owners need to implement the `GoalSelector.exhausted` property and confirm that `None` means no current goal, while `exhausted` means confirmed completion.
- Navigation failure is not currently an input to `Mission.step`. The integration owners should agree how a failed navigation goal is reported and recovered.
- The dispatcher unit tests are present locally but have not yet been run in the project environment.

## Responsibilities

- Dispatcher / Mission: select the high-level goal and report the mission state.
- Exploration / GoalSelector: detect and select frontier goals and report confirmed exhaustion.
- Cargo detector: return cargo detections in the agreed robot-relative frame.
- Navigation: execute waypoints and report progress or failure.
- Cargo handler: report pickup and drop-off success.

This document covers the single-box MVP only.
