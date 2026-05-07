# Feature Explanation (Current ML + FSM + Grid Planner)

This file explains how the current dataset columns are used by the ML models and by the grid-based planner.

## Dataset Files

- `autonomous_driving_expanded_dataset.csv`: raw dataset.
- `autonomous_driving_fe.csv`: full feature-engineered dataset.
- `autonomous_driving_fe_train.csv`: fixed 70% training split.
- `autonomous_driving_fe_test.csv`: fixed 30% test split.

## ML Targets

- `cutin_label`: binary proxy target used by `cutin_model.pkl`.
- `behavior_label`: multiclass target used by `behavior_model.pkl`.

The planner uses predicted `behavior_label` from `behavior_model.pkl`. The original `behavior_label` in test data is only used for evaluation and visualization labels.

## Original Feature Groups

- Road and traffic context: `obstacle_distance_m`, `relative_speed_mps`, `num_obstacles`, `lane_offset_m`, `traffic_density_veh_per_km`, `road_curvature_1pm`, `road_width_m`, `visibility_range_m`.
- Ego vehicle state: `ego_speed_mps`, `ego_acceleration_mps2`, `steering_angle_deg`, `yaw_rate_rads`, `throttle_position`, `brake_pressure`, `speed_limit_kmh`.
- Categorical context: `weather_condition`, `road_surface_condition`.
- Source risk signal: `risk_probability`.

## Engineered Features

- `closing_rate_mps`: positive part of relative speed.
- `time_to_collision_s`: approximate time to collision.
- `ego_speed_kmh`: ego speed converted to km/h.
- `speed_over_limit_kmh`: ego speed relative to speed limit.
- `brake_throttle_diff`: braking tendency versus throttle tendency.
- `curvature_abs`: absolute road curvature.
- `cutin_label`: binary risk/maneuver proxy.

## Direct Use In Grid Map

- `road_width_m`: defines drivable corridor width and road boundaries.
- `road_curvature_1pm`: bends the road centerline and boundaries.
- `lane_offset_m`: shifts ego start position and obstacle lateral projection.
- `obstacle_distance_m`: projects obstacle along grid x direction.
- `traffic_density_veh_per_km`: increases effective risk weight.
- `relative_speed_mps`: increases risk when ego is closing on an obstacle.
- `num_obstacles`: changes risk spread and secondary obstacle influence.
- `ego_speed_mps`, `speed_limit_kmh`: add forward penalty when ego overspeeds.
- `weather_condition`, `road_surface_condition`, `visibility_range_m`: produce base risk for `p_risk_dynamic`.
- predicted `behavior_label`: controls FSM, goal placement, and behavior-specific obstacle penalties.

## Start And Goal

- `start_x = 10`.
- `start_y = grid_center + lane_offset_m * 3.0`.
- For predicted non-stop behaviors, `goal_x = W - 10`.
- `goal_y` follows the curvature-adjusted centerline.
- `lane_change` and `overtake` shift `goal_y` by a road-width-based lane offset.
- predicted `stop` sets `goal = start` and triggers FSM brake.

## Road Boundary Meaning

The green road boundaries shown in grid images are generated from `road_width_m` around a curvature-based centerline. They are an approximate planning corridor for this dataset, not exact surveyed road edges.
