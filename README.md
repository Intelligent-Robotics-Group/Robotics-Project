# Robotics-Project

Group 10, Intelligent Robotics. A TurtleBot3 Burger explores an unmapped warehouse in Webots, spots the cargo boxes using its camera and moves them to the delivery point. Plain Python, not ROS.

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Webots R2025a.

```sh
uv sync
uv run pytest
uv run ruff check
```

## Notes

- Every module implements its interface from `src/warebot/interfaces.py`. Should something need to be changed in the interface, it should be done in a pull request.
- The settings are defined in `config/default.toml`.
- SI units and radians. World coordinate system origin is defined by the robot's initial pose: x-axis to the front, y-axis to the left.
- Grids have `[row, col]`, i.e., `[y, x]` indexes.
- Everything below `src/warebot` does not depend on Webots.
