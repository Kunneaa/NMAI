# Notebook Guide (00 -> 07)

This project is organized as a small ML-assisted path-planning pipeline. The notebooks are numbered in the order they should be run, and shared planning logic lives in `planner_utils.py`.

## Project Layout

- `00_data_standardization_feature_engineering.ipynb`: data cleaning, feature engineering, fixed train/test split.
- `01_ml_train.ipynb`: trains `cutin_model.pkl` and `behavior_model.pkl`.
- `02_risk_model.ipynb`: explains dynamic risk computation on the test set.
- `03_rules.ipynb`: inspects hard safety rule violations.
- `04_costmap.ipynb`: visualizes one predicted-behavior cost map.
- `05_planner_astar.ipynb`: runs FSM + A* for one scenario.
- `06_demo_grid_visualization.ipynb`: renders full test-set grid/path images by batch.
- `07_model_validation_report.ipynb`: validates both ML models.
- `planner_utils.py`: shared risk, FSM, grid map, and A* implementation.

## Run Order

1. `00_data_standardization_feature_engineering.ipynb`
2. `01_ml_train.ipynb`
3. `02_risk_model.ipynb`
4. `03_rules.ipynb`
5. `04_costmap.ipynb`
6. `05_planner_astar.ipynb`
7. `06_demo_grid_visualization.ipynb`
8. `07_model_validation_report.ipynb`

## Data And Models

- Raw data: `autonomous_driving_expanded_dataset.csv`
- Engineered data: `autonomous_driving_fe.csv`
- Train split: `autonomous_driving_fe_train.csv`
- Test split: `autonomous_driving_fe_test.csv`
- Binary risk model: `cutin_model.pkl`
- Multiclass behavior model: `behavior_model.pkl`

## Important Behavior

The planner uses predicted behavior from `behavior_model.pkl`, not ground-truth `behavior_label`, when selecting FSM actions, goals, and behavior-specific cost weights. Ground truth is kept for evaluation, reporting, and image titles.

The current road boundaries are generated from `road_width_m` and `road_curvature_1pm`. They are physically motivated demo boundaries, not HD-map measured lane boundaries.

## Outputs

- `demo_grids_full_test/`: batch-rendered grid/path images from notebook `06`.
- `demo_grids_full_test/demo_grid_full_summary.csv`: per-sample planning summary.
- `validation_artifacts/`: model metrics, predictions, and validation plots from notebook `07`.

## When To Rerun

- If raw data changes: rerun `00 -> 07`.
- If feature engineering changes: rerun `00 -> 07`.
- If model settings change: rerun `01`, then `02`, `04`, `05`, `06`, `07`.
- If `planner_utils.py` changes: rerun `04`, `05`, and `06`.
