# Detailed Guide: ML-Assisted Shortest Path Planning

This guide describes how the current planner combines ML outputs, FSM behavior, grid costs, road boundaries, and A* search.

## Flow

1. `cutin_model.pkl` predicts `p_cutin_ml`.
2. `compute_dynamic_risk` combines `p_cutin_ml` with weather, surface, and visibility to produce `p_risk_dynamic`.
3. `behavior_model.pkl` predicts the behavior used by FSM and planning.
4. `plan_path_with_fallback` either brakes or runs A*.

## FSM Cases

- predicted `stop`: command is `brake`; A* rollout is skipped; path is `[start]`.
- predicted `follow`: command is `plan`; A* searches forward while staying lane-centered.
- predicted `yield`: command is `plan`; A* runs with more conservative risk/lane penalties.
- predicted `lane_change`: command is `plan`; goal y is shifted to represent lane change.
- predicted `overtake`: command is `plan`; goal y is shifted more aggressively, with softer local obstacle penalty than `follow` or `yield`.

## Start And Goal

Start is a local-grid representation of the ego vehicle:

`start = (grid_center + lane_offset_m * 3.0, 10)`

For predicted non-stop behavior:

`goal_x = W - 10`

`goal_y` is computed from the road curvature centerline. For `lane_change` and `overtake`, `goal_y` is shifted using a road-width-based lane offset. For `stop`, `goal = start`.

## Cost Map

A* minimizes accumulated path cost:

`total_cost = w_dist * distance_cost + w_risk * risk_cost + w_lane * lane_pref_cost + rule_cost`

- `distance_cost`: pulls the path toward the goal.
- `risk_cost`: obstacle-centered Gaussian risk field.
- `lane_pref_cost`: pulls the path toward the target lane/goal y.
- `rule_cost`: road boundary penalties, overspeed penalty, stop/yield penalty, and hard blocks.

## Obstacle Penalties

`obstacle_penalty_profile` changes obstacle penalties by predicted behavior:

- `follow`: stronger local obstacle penalty.
- `yield`: conservative obstacle penalty.
- `lane_change`: moderate obstacle penalty.
- `overtake`: softer local obstacle penalty to allow legal passing if the corridor is open.
- `stop`: strongest profile, though FSM usually skips A*.

The profile affects:

- `near_mult`: cost multiplier near the obstacle.
- `sigma_mult`: spread of the obstacle risk field.
- `front_band_mult`: penalty in front of the obstacle projection.

## Road Boundaries

The visible green boundaries are:

- `road_upper = road_centerline - half_width_cells`
- `road_lower = road_centerline + half_width_cells`

`road_centerline` is generated from `road_curvature_1pm`. `half_width_cells` is derived from `road_width_m`. These are approximate demo boundaries based on dataset features, not HD-map lane borders.

## Fallback

If A* cannot find a path for a non-stop behavior, `plan_path_with_fallback` retries with softened finite costs while preserving hard `INF` blocks. This keeps legal/safety boundaries intact while making the planner more robust.
