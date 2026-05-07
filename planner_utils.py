import heapq
import numpy as np

INF = 1e9
WEATHER_FACTOR = {"clear": 0.08, "night": 0.14, "rain": 0.20, "fog": 0.24}
SURFACE_FACTOR = {"dry": 0.07, "wet": 0.16, "icy": 0.25}


def prob_to_odds(p: float) -> float:
    p = float(np.clip(p, 1e-6, 1 - 1e-6))
    return p / (1 - p)


def odds_to_prob(o: float) -> float:
    return o / (1 + o)


def compute_base_risk(weather_condition: str, road_surface_condition: str, visibility_range_m: float) -> float:
    return min(
        0.95,
        WEATHER_FACTOR.get(str(weather_condition), 0.1)
        + SURFACE_FACTOR.get(str(road_surface_condition), 0.1)
        + max(0.0, (200 - float(visibility_range_m)) / 1000.0),
    )


def compute_dynamic_risk(
    p_cutin_ml: float,
    weather_condition: str,
    road_surface_condition: str,
    visibility_range_m: float,
):
    p_base = compute_base_risk(weather_condition, road_surface_condition, visibility_range_m)
    lr = np.exp((float(p_cutin_ml) - 0.5) * 3.0)
    p_risk_dynamic = float(odds_to_prob(prob_to_odds(p_base) * lr))
    return p_base, p_risk_dynamic


def check_rule_violation(row) -> bool:
    speed_kmh = float(row["ego_speed_mps"]) * 3.6
    return bool(
        (speed_kmh > float(row["speed_limit_kmh"]) + 5)
        or (float(row["obstacle_distance_m"]) < 8 and float(row["relative_speed_mps"]) > 2)
        or (abs(float(row["lane_offset_m"])) > float(row["road_width_m"]) * 0.45)
    )


def obstacle_penalty_profile(label: str):
    profiles = {
        "follow": {"near_mult": 1.35, "sigma_mult": 0.95, "front_band_mult": 1.25},
        "lane_change": {"near_mult": 1.10, "sigma_mult": 1.05, "front_band_mult": 0.95},
        "overtake": {"near_mult": 0.95, "sigma_mult": 1.15, "front_band_mult": 0.85},
        "yield": {"near_mult": 1.45, "sigma_mult": 0.90, "front_band_mult": 1.40},
        "stop": {"near_mult": 1.60, "sigma_mult": 0.85, "front_band_mult": 1.60},
    }
    return profiles.get(label, {"near_mult": 1.2, "sigma_mult": 1.0, "front_band_mult": 1.0})


def behavior_policy(label: str, start, grid_w: int):
    if label == "stop":
        return {"goal": start, "w_dist": 0.05, "w_risk": 3.2, "w_lane": 2.6}
    if label == "follow":
        return {"goal": (start[0], grid_w - 14), "w_dist": 1.0, "w_risk": 2.1, "w_lane": 2.0}
    if label == "yield":
        return {"goal": (start[0], grid_w - 18), "w_dist": 0.7, "w_risk": 2.8, "w_lane": 2.6}
    if label == "lane_change":
        return {"goal": (max(18, min(62, start[0] - 8)), grid_w - 14), "w_dist": 1.0, "w_risk": 1.9, "w_lane": 0.9}
    if label == "overtake":
        return {"goal": (max(18, min(62, start[0] - 10)), grid_w - 10), "w_dist": 1.3, "w_risk": 1.3, "w_lane": 0.6}
    return {"goal": (start[0], grid_w - 10), "w_dist": 1.0, "w_risk": 1.8, "w_lane": 1.0}


def compute_dynamic_start_goal(row, grid_h: int, grid_w: int):
    """Dynamic start, fixed goal_x = W-10."""
    base_start_x = 10

    lane_offset_m = float(row["lane_offset_m"])
    curvature = float(row["road_curvature_1pm"])
    road_width_m = float(row["road_width_m"])
    label = str(row["behavior_label"])

    start_y = int(np.clip(grid_h // 2 + lane_offset_m * 3.0, 8, grid_h - 9))
    start = (start_y, base_start_x)

    goal_x = grid_w - 10

    x_rel = max(goal_x - base_start_x, 0)
    centerline_goal_y = int(np.clip(start_y + np.clip(curvature * (x_rel**2) * 0.6, -14, 14), 8, grid_h - 9))

    lane_shift = max(4, min(10, int(round(road_width_m * 1.5))))

    if label == "stop":
        return start, start
    if label == "yield":
        return start, (centerline_goal_y, goal_x)
    if label == "lane_change":
        return start, (int(np.clip(centerline_goal_y - lane_shift, 8, grid_h - 9)), goal_x)
    if label == "overtake":
        return start, (int(np.clip(centerline_goal_y - (lane_shift + 1), 8, grid_h - 9)), goal_x)
    return start, (centerline_goal_y, goal_x)


def build_physical_cost_map(row, p_cutin_ml: float, grid_h: int = 80, grid_w: int = 120):
    start, goal = compute_dynamic_start_goal(row, grid_h, grid_w)
    pol = behavior_policy(str(row["behavior_label"]), start, grid_w)
    pol["goal"] = goal

    p_base, p_risk = compute_dynamic_risk(
        p_cutin_ml,
        row["weather_condition"],
        row["road_surface_condition"],
        row["visibility_range_m"],
    )

    Y, X = np.indices((grid_h, grid_w))
    x_axis = np.arange(grid_w)
    x_rel_1d = np.clip(x_axis - start[1], a_min=0, a_max=None)

    curvature = float(row["road_curvature_1pm"])
    centerline_1d = start[0] + np.clip(curvature * (x_rel_1d**2) * 0.6, -14, 14)

    cells_per_meter_y = 3.2
    half_width_cells = max(3.0, float(row["road_width_m"]) * 0.5 * cells_per_meter_y)

    centerline_2d = centerline_1d[None, :]
    off_center = np.abs(Y - centerline_2d)

    road_upper = np.clip(centerline_1d - half_width_cells, 0, grid_h - 1)
    road_lower = np.clip(centerline_1d + half_width_cells, 0, grid_h - 1)

    rule_cost = np.zeros((grid_h, grid_w), dtype=float)
    excess = np.maximum(0.0, off_center - half_width_cells)
    rule_cost += (excess**2) * 18.0
    rule_cost[off_center > (half_width_cells + 8.0)] = INF
    rule_cost[:6, :] = INF
    rule_cost[74:, :] = INF

    distance_cost = np.sqrt((Y - goal[0]) ** 2 + (X - goal[1]) ** 2)
    lane_pref_cost = np.abs(Y - goal[0])

    oy = int(np.clip(start[0] + float(row["lane_offset_m"]) * 8, 8, grid_h - 8))
    ox = int(np.clip(start[1] + float(row["obstacle_distance_m"]) * 1.2, 0, grid_w - 1))

    density_norm = np.clip(float(row["traffic_density_veh_per_km"]) / 50.0, 0, 1)
    closing_norm = np.clip(max(float(row["relative_speed_mps"]), 0.0) / 15.0, 0, 1)
    obstacles_norm = np.clip(float(row["num_obstacles"]) / 14.0, 0, 1)

    amp = p_risk * (170 + 120 * density_norm + 80 * closing_norm)
    profile = obstacle_penalty_profile(str(row["behavior_label"]))
    sigma = (6.0 + 6.0 * (1 - obstacles_norm) + 2.0 * (1 - density_norm)) * profile["sigma_mult"]
    risk_cost = amp * np.exp(-((Y - oy) ** 2 + (X - ox) ** 2) / (2 * sigma**2))

    near_radius = 5
    near_mask = ((Y - oy) ** 2 + (X - ox) ** 2) <= (near_radius**2)
    risk_cost[near_mask] *= profile["near_mult"]

    fx0, fx1 = ox + 1, min(grid_w, ox + 12)
    fy0, fy1 = max(0, oy - 4), min(grid_h, oy + 5)
    if fx0 < fx1:
        risk_cost[fy0:fy1, fx0:fx1] *= profile["front_band_mult"]

    if obstacles_norm > 0.45:
        spread = int(6 + 12 * obstacles_norm)
        for dy in (-spread, spread):
            oy2 = int(np.clip(oy + dy, 0, grid_h - 1))
            risk_cost += 0.35 * amp * np.exp(-((Y - oy2) ** 2 + (X - ox) ** 2) / (2 * (sigma * 1.2) ** 2))

    speed_kmh = float(row["ego_speed_mps"]) * 3.6
    over_limit = max(0.0, speed_kmh - float(row["speed_limit_kmh"]))
    if over_limit > 0:
        f0, f1 = start[1] + 6, min(grid_w, start[1] + 28)
        y0 = max(0, int(centerline_1d.mean() - half_width_cells))
        y1 = min(grid_h, int(centerline_1d.mean() + half_width_cells) + 1)
        rule_cost[y0:y1, f0:f1] += 350 + 45 * over_limit

    if str(row["behavior_label"]) in ["stop", "yield"]:
        rule_cost[max(0, start[0] - 6) : min(grid_h, start[0] + 7), start[1] + 2 : min(grid_w, start[1] + 20)] += 1300.0

    violation = check_rule_violation(row)
    if violation:
        rule_cost[max(0, oy - 2) : min(grid_h, oy + 3), max(0, ox - 5) : min(grid_w, ox + 6)] = INF

    w_risk_eff = pol["w_risk"] * (1 + 0.8 * density_norm)

    total_cost = pol["w_dist"] * distance_cost + w_risk_eff * risk_cost + pol["w_lane"] * lane_pref_cost + rule_cost

    meta = {
        "start": start,
        "goal": goal,
        "ox": ox,
        "oy": oy,
        "p_base": float(p_base),
        "p_risk_dynamic": float(p_risk),
        "density_norm": float(density_norm),
        "closing_norm": float(closing_norm),
        "obstacles_norm": float(obstacles_norm),
        "curvature": float(curvature),
        "half_width_cells": float(half_width_cells),
        "road_upper": road_upper.astype(float),
        "road_lower": road_lower.astype(float),
        "road_centerline": centerline_1d.astype(float),
        "w_dist": float(pol["w_dist"]),
        "w_risk": float(w_risk_eff),
        "w_lane": float(pol["w_lane"]),
        "rule_violation": bool(violation),
    }
    return total_cost, meta


def heuristic(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def astar(cost_map, start, goal):
    H, W = cost_map.shape
    moves = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
    pq = [(heuristic(start, goal), 0.0, start)]
    parent = {start: None}
    g_score = {start: 0.0}

    while pq:
        _, g, cur = heapq.heappop(pq)
        if cur == goal:
            path = []
            node = cur
            while node is not None:
                path.append(node)
                node = parent[node]
            return path[::-1], g

        for dy, dx in moves:
            ny, nx = cur[0] + dy, cur[1] + dx
            if ny < 0 or ny >= H or nx < 0 or nx >= W:
                continue
            if cost_map[ny, nx] >= INF:
                continue
            ng = g + np.hypot(dy, dx) + cost_map[ny, nx] * 0.01
            nxt = (ny, nx)
            if nxt not in g_score or ng < g_score[nxt]:
                g_score[nxt] = ng
                parent[nxt] = cur
                heapq.heappush(pq, (ng + heuristic(nxt, goal), ng, nxt))

    return None, np.inf


def plan_path_with_fallback(row, p_cutin_ml: float, grid_h: int = 80, grid_w: int = 120):
    """FSM planner.

    - stop: brake command, skip A* (hold at start)
    - other behaviors: run A* and optional relaxed retry
    """
    total_cost, meta = build_physical_cost_map(row, p_cutin_ml, grid_h=grid_h, grid_w=grid_w)
    label = str(row.get("behavior_label", ""))

    if label == "stop":
        meta = dict(meta)
        meta["fsm_command"] = "brake"
        meta["relaxed_planning"] = False
        return [meta["start"]], 0.0, total_cost, meta, False

    path, score = astar(total_cost, meta["start"], meta["goal"])
    if path is not None:
        meta = dict(meta)
        meta["fsm_command"] = "plan"
        meta["relaxed_planning"] = False
        return path, score, total_cost, meta, False

    relaxed = np.where(total_cost >= INF, total_cost, total_cost * 0.8)
    path2, score2 = astar(relaxed, meta["start"], meta["goal"])
    if path2 is not None:
        meta = dict(meta)
        meta["fsm_command"] = "plan"
        meta["relaxed_planning"] = True
        return path2, score2, relaxed, meta, True

    meta = dict(meta)
    meta["fsm_command"] = "plan"
    meta["relaxed_planning"] = False
    return path, score, total_cost, meta, False
