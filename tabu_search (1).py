"""Hybrid lexicographic Tabu Search for the Multimodal Electric Vehicle Trip
Planning Problem with Time Windows and En-Route Charging (MEVTP-TWEC).

Solutions are compared lexicographically: feasibility first, then trip
completion time, then total trip cost (travel cost + post-charge EV idle cost).

Example
-------
    python tabu_search.py --problem 2 --gamma 0.5 --data-dir data
"""

import argparse
import csv
import itertools
import math
import os
import random
import statistics
import time as pytime  # "time" is the travel-time dictionary
from collections import deque
from contextlib import redirect_stdout
from copy import deepcopy

import pandas as pd

# ------------------------------------------------------------------
# Parameters used in the experiments
# ------------------------------------------------------------------
TABU_TENURE = 7
IMMEDIATE_PICKUP_PROB = 0.50
MAX_BLOCK_NEIGHBORS = 40
MODE_POLISH_TOP_K = 1
STATION_PLAN_START = 1500
MAX_ITER = 10000
NO_IMPROVE_LIMIT = 3000
MAX_TIME_SEC = 3600.0
N_RUNS = 30
SEED_START = 3001

EPS = 1e-6  # tolerance in all comparisons
Q_IDLE = 1.0  # cost per time unit of post-charge EV idle time

# Minimum charging amount per visit. 0 reproduces the experiments; set it with
# --min-charge (0.001 in the MILP model) to enforce it during the search.
MIN_CHARGE = 0.0

# Penalty coefficients of the violation measure
DEFAULT_W_TW_LATE = 100.0
DEFAULT_W_ENERGY = 1e5
DEFAULT_W_UNSERVED = 1e5
DEFAULT_W_INVALID = 1e6

# ------------------------------------------------------------------
# Instance data (set by load_problem)
# ------------------------------------------------------------------
H0, D0 = "D0", "S0"  # start and end depot
T, C, S = [], [], []  # tasks, charging stations, transportation modes
service_time, tw_start, tw_end = {}, {}, {}
time, cost = {}, {}  # keyed by (from, to, mode)
energy_ev = {}  # keyed by (from, to)
charge_time, recharge_rate = {}, {}

# Caches that depend only on the instance data
_STATIC_BEST_MODE_CACHE = {}
_STATIC_STATION_ORDER_CACHE = {}


# ==================================================================
# Route and helper functions
# ==================================================================
class Route:
    """Decision state of a solution and the values computed by evaluate()."""

    def __init__(self):
        self.moves = []
        self.times = []
        self.battery_levels = []
        self.total_time = 0.0
        self.total_cost = 0.0
        self.total_service_time = 0.0
        self.effective_time = 0.0
        self.task_sequence = []
        self.force_charge_map = {}
        self.station_choice_map = {}
        self.immediate_pickup_map = {}
        self.charge_block_end_map = {}
        self.charge_durations = {}
        self.total_charge_duration = 0.0
        self.charge_duration_overrides = {}
        self.task_delay_overrides = {}
        self.pickup_wait = 0.0
        self.wait_extra = 0.0
        self.tw_lateness = 0.0
        self.energy_violation = 0.0
        self.unserved_tasks = set()
        self.time_primary = float("inf")
        self.cost_secondary = float("inf")
        self.infeasibility = float("inf")
        self.obj_key = (float("inf"), float("inf"), float("inf"))
        self.obj = float("inf")
        self.charge_drop_stations = []
        self.num_charge_drops = 0
        self.repeated_charge_stations = {}
        self.repeat_charge_count = 0
        self.station_use_counts = {}
        self.station_use_limit = None
        self.station_use_violations = {}
        self.station_use_violation_count = 0
        self.task_lateness = {}
        self.missing_time_arcs = []
        self.missing_energy_arcs = []
        self.route_discontinuities = []
        self.duplicate_task_count = 0
        self.invalid_route_count = 0


def get_charge_rate(station, B):
    """Return the charging rate of a station (energy per time unit)."""
    rate = recharge_rate.get(station)
    if rate is not None and rate > EPS:
        return float(rate)
    nominal_time = charge_time.get(station)
    if nominal_time is not None and nominal_time > EPS:
        return float(B) / float(nominal_time)
    return 0.0


def required_energy_until_next_charge_or_home(moves, start_idx):
    """Energy needed by the EV from a pickup to the next station or the depot."""
    required = 0.0
    for k in range(start_idx, len(moves)):
        u, v, mode = moves[k]
        if mode != "EV":
            break
        key = (u, v)
        if key not in energy_ev:
            return float("inf")
        required += float(energy_ev[key])
        if v in C or v == D0:
            break
    return required


def _best_available_mode(u, v, modes):
    """Return the fastest available mode on arc (u, v) and its travel time (cached)."""
    modes_key = tuple(modes)
    cache_key = (u, v, modes_key)
    cached = _STATIC_BEST_MODE_CACHE.get(cache_key)
    if cached is not None:
        return cached
    options = [(float(time[u, v, mode]), mode) for mode in modes_key if (u, v, mode) in time]
    if not options:
        result = (None, float("inf"))
    else:
        best_time, best_mode = min(options, key=lambda x: x[0])
        result = (best_mode, best_time)
    _STATIC_BEST_MODE_CACHE[cache_key] = result
    return result


def _advance_task_time(node, current_time):
    """Add time-window waiting and service time of a task to the clock."""
    if node not in T:
        return current_time
    if current_time < tw_start[node]:
        current_time = float(tw_start[node])
    current_time += float(service_time[node])
    return current_time


def _station_selection_cost(current_node, station, next_task, alt_modes):
    """EV time to the station plus the shortest time from it to the next task."""
    to_station = time.get((current_node, station, "EV"), float("inf"))
    direct_ev = time.get((station, next_task, "EV"), float("inf"))
    alt_out = min(
        [time[station, next_task, m] for m in alt_modes if (station, next_task, m) in time],
        default=float("inf"),
    )
    onward = min(direct_ev, alt_out)
    return float(to_station) + float(onward)


# ==================================================================
# Decoder
# ==================================================================
def decode_route(
    B,
    b0,
    P=None,
    force_charge_map=None,
    random_station_selection=False,
    immediate_pickup_prob=IMMEDIATE_PICKUP_PROB,
    station_choice_map=None,
    immediate_pickup_map=None,
    charge_block_end_map=None,
):
    """Decode a task permutation and a charging plan into a route.

    If P is None, a random permutation is used. Decisions that the plan leaves
    open are made randomly when random_station_selection is True and by
    deterministic rules otherwise. Battery and time are tracked only to guide
    the construction; the binding values are computed by evaluate().
    """
    route = Route()
    if P is None:
        P = list(T)
        random.shuffle(P)
    route.task_sequence = list(P)
    if force_charge_map is None:
        force_charge_map = {}
    route.force_charge_map = {
        task: int(force_charge_map.get(task, 0)) for task in route.task_sequence
    }
    station_choice_map = station_choice_map or {}
    immediate_pickup_map = immediate_pickup_map or {}
    charge_block_end_map = charge_block_end_map or {}
    route.station_choice_map = {
        task: station_choice_map[task] for task in route.task_sequence if task in station_choice_map
    }
    route.immediate_pickup_map = {
        task: bool(immediate_pickup_map[task])
        for task in route.task_sequence
        if task in immediate_pickup_map
    }
    route.charge_block_end_map = {
        task: charge_block_end_map[task]
        for task in route.task_sequence
        if task in charge_block_end_map
    }
    pending_tasks = route.task_sequence.copy()
    moves = []
    current_node = H0
    current_battery = float(b0)
    current_time = 0.0
    alt_modes = [m for m in S if m != "EV"]
    station_use_limit = len(T)
    station_use_counts = {station: 0 for station in C}
    max_iterations = max(100, len(route.task_sequence) * 10)
    iteration = 0
    # Main construction loop: one task or one charging block at a time.
    while pending_tasks:
        iteration += 1
        if iteration > max_iterations:
            print(
                f"Warning: iteration guard triggered; {len(pending_tasks)} tasks remain unserved."
            )
            break
        next_task = pending_tasks[0]
        direct_time_exists = (current_node, next_task, "EV") in time
        direct_energy = energy_ev.get((current_node, next_task), float("inf"))
        user_forced = route.force_charge_map.get(next_task, 0) == 1
        should_force_charge = user_forced and current_node not in C
        # A) Travel directly to the next task by EV.
        if (
            direct_time_exists
            and current_battery + EPS >= direct_energy
            and (not should_force_charge)
        ):
            moves.append((current_node, next_task, "EV"))
            current_time += float(time[current_node, next_task, "EV"])
            current_battery = max(0.0, current_battery - float(direct_energy))
            current_node = next_task
            current_time = _advance_task_time(current_node, current_time)
            pending_tasks.pop(0)
            continue
        # B) Travel to a charging station.
        if current_node not in C:
            valid_stations = []
            for station in C:
                if station_use_counts.get(station, 0) >= station_use_limit:
                    continue
                ev_time_key = (current_node, station, "EV")
                ev_energy_key = (current_node, station)
                if ev_time_key not in time or ev_energy_key not in energy_ev:
                    continue
                if float(energy_ev[ev_energy_key]) > current_battery + EPS:
                    continue
                valid_stations.append(station)
            if not valid_stations:
                pending_tasks.pop(0)
                continue
            station_cache_key = (current_node, next_task, tuple(alt_modes))
            sorted_stations = _STATIC_STATION_ORDER_CACHE.get(station_cache_key)
            if sorted_stations is None:
                static_stations = [st for st in C if (current_node, st, "EV") in time]
                sorted_stations = sorted(
                    static_stations,
                    key=lambda st: _station_selection_cost(current_node, st, next_task, alt_modes),
                )
                _STATIC_STATION_ORDER_CACHE[station_cache_key] = tuple(sorted_stations)
            valid_set = set(valid_stations)
            sorted_stations = [st for st in sorted_stations if st in valid_set]
            top_k = sorted_stations[: min(3, len(sorted_stations))]
            preferred_station = route.station_choice_map.get(next_task)
            if preferred_station in valid_stations:
                best_station = preferred_station
            elif random_station_selection and len(sorted_stations) > 1:
                if random.random() < 0.4:
                    best_station = sorted_stations[1]
                else:
                    best_station = random.choice(top_k)
            else:
                best_station = sorted_stations[0]
            moves.append((current_node, best_station, "EV"))
            station_use_counts[best_station] = station_use_counts.get(best_station, 0) + 1
            current_time += float(time[current_node, best_station, "EV"])
            current_battery -= float(energy_ev[current_node, best_station])
            current_battery = max(0.0, current_battery)
            current_node = best_station
        # C) Immediate pickup or non-EV subtour while the EV is charging.
        charging_station = current_node
        charge_start_task = next_task
        planned_block_end = route.charge_block_end_map.get(charge_start_task)
        battery_at_drop = current_battery
        drop_time = current_time
        rate = get_charge_rate(charging_station, B)
        full_duration = max(0.0, (B - battery_at_drop) / rate) if rate > EPS else float("inf")
        alt_current = charging_station
        tasks_done_in_alt = 0
        immediate_pickup = False
        if pending_tasks:
            target = pending_tasks[0]
            target_ev_exists = (charging_station, target, "EV") in time and (
                charging_station,
                target,
            ) in energy_ev
            target_ev_energy = energy_ev.get((charging_station, target), float("inf"))
            immediate_pickup_feasible = (
                target_ev_exists and float(target_ev_energy) <= B + EPS and (rate > EPS)
            )
            if immediate_pickup_feasible:
                if target in route.immediate_pickup_map:
                    immediate_pickup = route.immediate_pickup_map[target]
                elif random_station_selection:
                    immediate_pickup = random.random() < immediate_pickup_prob
                else:
                    best_alt_mode, best_alt_time = _best_available_mode(
                        charging_station, target, alt_modes
                    )
                    back_mode, best_back_time = _best_available_mode(
                        target, charging_station, alt_modes
                    )
                    alt_round_trip = (
                        best_alt_time + best_back_time
                        if best_alt_mode is not None and back_mode is not None
                        else float("inf")
                    )
                    ev_direct_time = float(time[charging_station, target, "EV"])
                    immediate_pickup = ev_direct_time <= alt_round_trip + EPS
        if immediate_pickup:
            max_alt_tasks = 0
        elif planned_block_end in pending_tasks:
            max_alt_tasks = pending_tasks.index(planned_block_end) + 1
        elif random_station_selection:
            max_alt_tasks = random.choice([1, 2, max(1, len(pending_tasks))])
        else:
            max_alt_tasks = len(pending_tasks)
        while pending_tasks and tasks_done_in_alt < max_alt_tasks:
            target = pending_tasks[0]
            best_alt_mode, best_alt_time = _best_available_mode(alt_current, target, alt_modes)
            if best_alt_mode is None:
                break
            back_mode, _ = _best_available_mode(target, charging_station, alt_modes)
            if back_mode is None:
                break
            projected_arrival = current_time + best_alt_time
            projected_start = max(projected_arrival, float(tw_start[target]))
            projected_finish = projected_start + float(service_time[target])
            projected_time_away = projected_finish - drop_time
            will_exceed = projected_time_away > full_duration + EPS
            should_go = False
            force_break_after = False
            if planned_block_end in pending_tasks:
                should_go = True
                force_break_after = target == planned_block_end
            elif tasks_done_in_alt == 0:
                should_go = True
                force_break_after = will_exceed
            elif not will_exceed:
                should_go = True
            elif random_station_selection and random.random() < 0.5:
                should_go = True
                force_break_after = True
            if not should_go:
                break
            moves.append((alt_current, target, best_alt_mode))
            current_time += best_alt_time
            current_node = target
            current_time = _advance_task_time(current_node, current_time)
            alt_current = target
            pending_tasks.pop(0)
            tasks_done_in_alt += 1
            if force_break_after:
                break
        if alt_current != charging_station:
            best_back_mode, best_back_time = _best_available_mode(
                alt_current, charging_station, alt_modes
            )
            if best_back_mode is not None:
                moves.append((alt_current, charging_station, best_back_mode))
                current_time += best_back_time
                current_node = charging_station
            else:
                break
        time_away = max(0.0, current_time - drop_time)
        if rate > EPS:
            if immediate_pickup:
                immediate_charge_duration = max(0.0, (B - float(battery_at_drop)) / rate)
                current_time += immediate_charge_duration
                current_battery = B
            else:
                current_battery = min(B, battery_at_drop + rate * time_away)
        else:
            current_battery = battery_at_drop
        # Randomly assume a full battery at departure when planning ahead.
        if random_station_selection and rate > EPS and (random.random() < 0.5):
            if current_battery + EPS < B:
                current_time += (B - current_battery) / rate
                current_battery = B
        current_node = charging_station
        if pending_tasks:
            target = pending_tasks[0]
            target_energy = energy_ev.get((current_node, target), float("inf"))
            target_arc_exists = (current_node, target, "EV") in time
            if target_arc_exists and target_energy <= B + EPS:
                if current_battery + EPS < target_energy and rate > EPS:
                    wait_needed = (target_energy - current_battery) / rate
                    current_time += wait_needed
                    current_battery = min(B, target_energy)
            elif tasks_done_in_alt == 0:
                pending_tasks.pop(0)
    # D) Return to the depot, with one more charging visit if required.
    close_guard = 0
    while current_node != D0 and close_guard < max(10, len(C) + 2):
        close_guard += 1
        direct_time_key = (current_node, D0, "EV")
        direct_energy_key = (current_node, D0)
        if direct_time_key in time and direct_energy_key in energy_ev:
            needed = float(energy_ev[direct_energy_key])
            if current_battery + EPS >= needed:
                moves.append((current_node, D0, "EV"))
                current_battery = max(0.0, current_battery - needed)
                current_time += float(time[direct_time_key])
                current_node = D0
                break
            if current_node in C and needed <= B + EPS:
                rate = get_charge_rate(current_node, B)
                if rate > EPS:
                    current_time += (needed - current_battery) / rate
                    current_battery = needed
                    continue
        if current_node not in C:
            reachable = []
            for station in C:
                if station_use_counts.get(station, 0) >= station_use_limit:
                    continue
                t_key = (current_node, station, "EV")
                e_key = (current_node, station)
                home_t_key = (station, D0, "EV")
                home_e_key = (station, D0)
                if (
                    t_key in time
                    and e_key in energy_ev
                    and (home_t_key in time)
                    and (home_e_key in energy_ev)
                    and (float(energy_ev[e_key]) <= current_battery + EPS)
                ):
                    reachable.append(station)
            if reachable:
                station = min(
                    reachable,
                    key=lambda st: float(time[current_node, st, "EV"]) + float(time[st, D0, "EV"]),
                )
                moves.append((current_node, station, "EV"))
                station_use_counts[station] = station_use_counts.get(station, 0) + 1
                current_time += float(time[current_node, station, "EV"])
                current_battery -= float(energy_ev[current_node, station])
                current_battery = max(0.0, current_battery)
                current_node = station
                continue
        if direct_time_key in time and direct_energy_key in energy_ev:
            needed = float(energy_ev[direct_energy_key])
            moves.append((current_node, D0, "EV"))
            current_time += float(time[direct_time_key])
            current_battery = max(0.0, current_battery - needed)
            current_node = D0
            break
        break
    route.moves = moves
    route.station_use_counts = dict(station_use_counts)
    route.station_use_limit = station_use_limit
    route.station_use_violations = {
        station: count - station_use_limit
        for station, count in station_use_counts.items()
        if count > station_use_limit
    }
    route.station_use_violation_count = sum(route.station_use_violations.values())
    return route


def decode_and_evaluate(
    B,
    b0,
    P,
    force_charge_map=None,
    random_station_selection=False,
    immediate_pickup_prob=IMMEDIATE_PICKUP_PROB,
    station_choice_map=None,
    immediate_pickup_map=None,
    charge_block_end_map=None,
):
    """Decode a permutation and evaluate the resulting route."""
    route = decode_route(
        B,
        b0,
        P=P,
        force_charge_map=force_charge_map,
        random_station_selection=random_station_selection,
        immediate_pickup_prob=immediate_pickup_prob,
        station_choice_map=station_choice_map,
        immediate_pickup_map=immediate_pickup_map,
        charge_block_end_map=charge_block_end_map,
    )
    evaluate(route, B=B, b0=b0)
    return route


# ==================================================================
# Evaluation
# ==================================================================
def _simulate_route(
    route,
    B,
    b0,
    w_tw_late=DEFAULT_W_TW_LATE,
    w_energy=DEFAULT_W_ENERGY,
    w_unserved=DEFAULT_W_UNSERVED,
    w_invalid=DEFAULT_W_INVALID,
    strict=False,
):
    """Simulate a route and return its objectives, violations, and trace."""
    total_time = 0.0
    total_cost = 0.0
    total_service_time = 0.0
    pickup_wait = 0.0
    wait_extra = 0.0
    tw_lateness = 0.0
    energy_viol = 0.0
    battery = float(b0)
    drop_time = None
    battery_at_drop = None
    drop_station = None
    charge_durations = {}
    total_charge_duration = 0.0
    visited_task_counts = {}
    charge_drop_stations = []
    task_lateness = {}
    missing_time_arcs = []
    missing_energy_arcs = []
    discontinuities = []
    trace = []
    expected_node = H0
    charge_visit_idx = 0
    for idx, (u, v, mode) in enumerate(route.moves):
        move_trace = {
            "idx": idx,
            "u": u,
            "v": v,
            "mode": mode,
            "pickup": None,
            "drop": None,
            "task_wait": 0.0,
            "task_late": 0.0,
            "service_time": 0.0,
            "invalid": [],
        }
        if u != expected_node:
            issue = f"move {idx}: expected {expected_node}, found {u}"
            discontinuities.append(issue)
            move_trace["invalid"].append(issue)
            if strict:
                raise ValueError(issue)
        # 1) Pickup: determine the charging duration and waiting times.
        if mode == "EV" and u in C and (drop_time is not None):
            if drop_station != u:
                issue = f"move {idx}: active charging station is {drop_station}, but EV departs from {u}"
                discontinuities.append(issue)
                move_trace["invalid"].append(issue)
                if strict:
                    raise ValueError(issue)
            arrival_return = total_time
            time_passed = max(0.0, arrival_return - drop_time)
            rate = get_charge_rate(u, B)
            pickup_wait_charge = 0.0
            pickup_wait_extra = 0.0
            if rate > EPS:
                full_needed_duration = max(0.0, (B - float(battery_at_drop)) / rate)
                need_next = required_energy_until_next_charge_or_home(route.moves, idx)
                if math.isfinite(need_next):
                    target_energy = min(B, max(0.0, need_next))
                    required_charge = max(0.0, target_energy - float(battery_at_drop))
                    required_duration = required_charge / rate
                else:
                    required_duration = full_needed_duration
                required_duration = min(full_needed_duration, max(0.0, required_duration))
                if MIN_CHARGE > 0.0:
                    if MIN_CHARGE > B - float(battery_at_drop) + EPS:
                        # The battery is too full to accept the minimum amount.
                        energy_viol += MIN_CHARGE - (B - float(battery_at_drop))
                    required_duration = min(
                        full_needed_duration, max(required_duration, MIN_CHARGE / rate)
                    )
                # Charge while the operator is away, at least as much as required
                # and at most until the battery is full.
                charge_duration_used = min(
                    full_needed_duration, max(required_duration, time_passed)
                )
                override = (getattr(route, "charge_duration_overrides", {}) or {}).get(
                    charge_visit_idx
                )
                if override is not None:
                    charge_duration_used = min(
                        full_needed_duration, max(required_duration, float(override))
                    )
                pickup_wait_extra = max(0.0, time_passed - charge_duration_used)
                pickup_wait_charge = max(0.0, charge_duration_used - time_passed)
                wait_extra += pickup_wait_extra
                pickup_wait += pickup_wait_charge
                if pickup_wait_charge > EPS:
                    total_time += pickup_wait_charge
                battery = min(B, float(battery_at_drop) + rate * charge_duration_used)
            else:
                need_next = None
                required_duration = float("inf")
                charge_duration_used = 0.0
                battery = float(battery_at_drop)
            charge_durations[u] = charge_durations.get(u, 0.0) + charge_duration_used
            total_charge_duration += charge_duration_used
            move_trace["pickup"] = {
                "visit_index": charge_visit_idx,
                "station": u,
                "pickup_node": f"{u}_PU",
                "battery_at_drop": float(battery_at_drop),
                "time_away": time_passed,
                "target_battery": battery,
                "required_segment_energy": need_next,
                "required_duration": required_duration,
                "target_duration": charge_duration_used,
                "charge_duration": charge_duration_used,
                "wait_charge": pickup_wait_charge,
                "wait_extra": pickup_wait_extra,
                "battery_at_departure": battery,
            }
            drop_time = None
            battery_at_drop = None
            drop_station = None
            charge_visit_idx += 1
        # 2) Travel.
        time_key = (u, v, mode)
        if time_key not in time:
            missing_time_arcs.append(time_key)
            move_trace["invalid"].append(f"missing time arc {time_key}")
            if strict:
                raise ValueError(f"Missing travel-time arc: {time_key}")
            travel_time = 0.0
            travel_cost = 0.0
        else:
            travel_time = float(time[time_key])
            travel_cost = float(cost.get(time_key, 0.0))
        battery_before = battery
        if mode == "EV":
            energy_key = (u, v)
            if energy_key not in energy_ev:
                missing_energy_arcs.append(energy_key)
                move_trace["invalid"].append(f"missing energy arc {energy_key}")
                if strict:
                    raise ValueError(f"Missing EV-energy arc: {energy_key}")
                need = 0.0
            else:
                need = float(energy_ev[energy_key])
            if need > battery + EPS:
                energy_viol += need - battery
            battery = max(0.0, battery - need)
        else:
            need = 0.0
        total_time += travel_time
        total_cost += travel_cost
        move_trace.update(
            {
                "travel_time": travel_time,
                "travel_cost": travel_cost,
                "energy_needed": need,
                "battery_before": battery_before,
                "battery_after_travel": battery,
                "time_after_travel": total_time,
            }
        )
        # 3) Drop-off at a charging station.
        if mode == "EV" and v in C:
            drop_time = total_time
            battery_at_drop = battery
            drop_station = v
            rate = get_charge_rate(v, B)
            full_duration = max(0.0, (B - battery_at_drop) / rate) if rate > EPS else float("inf")
            charge_drop_stations.append(v)
            move_trace["drop"] = {
                "station": v,
                "battery_at_drop": battery_at_drop,
                "full_charge_duration": full_duration,
                "rate": rate,
            }
        # 4) Task service.
        if v in T:
            visited_task_counts[v] = visited_task_counts.get(v, 0) + 1
            arrival = total_time
            if arrival < float(tw_start[v]) - EPS:
                task_wait = float(tw_start[v]) - arrival
                total_time += task_wait
                arrival = float(tw_start[v])
            else:
                task_wait = 0.0
            task_delay = max(
                0.0, float((getattr(route, "task_delay_overrides", {}) or {}).get(v, 0.0))
            )
            if task_delay > EPS:
                total_time += task_delay
                arrival += task_delay
                task_wait += task_delay
            late = max(0.0, arrival - float(tw_end[v]))
            tw_lateness += late
            task_lateness[v] = task_lateness.get(v, 0.0) + late
            task_service = float(service_time[v])
            total_service_time += task_service
            total_time += task_service
            move_trace["task_wait"] = task_wait
            move_trace["task_late"] = late
            move_trace["service_time"] = task_service
            move_trace["time_after_task"] = total_time
        expected_node = v
        trace.append(move_trace)
    if expected_node != D0:
        issue = f"route ends at {expected_node}, expected {D0}"
        discontinuities.append(issue)
        if strict:
            raise ValueError(issue)
    visited_tasks = set(visited_task_counts)
    missing_tasks = set(T) - visited_tasks
    duplicate_task_count = sum((max(0, count - 1) for count in visited_task_counts.values()))
    repeated_charge_stations = {}
    for station in charge_drop_stations:
        repeated_charge_stations[station] = repeated_charge_stations.get(station, 0) + 1
    repeated_charge_stations = {
        station: count for station, count in repeated_charge_stations.items() if count > 1
    }
    repeat_charge_count = sum((count - 1 for count in repeated_charge_stations.values()))
    station_use_limit = len(T)
    station_use_counts = {station: charge_drop_stations.count(station) for station in C}
    station_use_violations = {
        station: count - station_use_limit
        for station, count in station_use_counts.items()
        if count > station_use_limit
    }
    station_use_violation_count = sum(station_use_violations.values())
    invalid_route_count = (
        len(missing_time_arcs)
        + len(missing_energy_arcs)
        + len(discontinuities)
        + duplicate_task_count
        + station_use_violation_count
    )
    if energy_viol < EPS:
        energy_viol = 0.0
    if tw_lateness < EPS:
        tw_lateness = 0.0
    if pickup_wait < EPS:
        pickup_wait = 0.0
    if wait_extra < EPS:
        wait_extra = 0.0
    effective_time = total_time - total_service_time
    time_primary = total_time
    cost_secondary = total_cost + Q_IDLE * wait_extra
    # Zero if and only if the route is feasible.
    infeasibility = (
        w_tw_late * tw_lateness
        + w_energy * energy_viol
        + w_unserved * len(missing_tasks)
        + w_invalid * invalid_route_count
    )
    obj_key = (infeasibility, time_primary, cost_secondary)
    obj = infeasibility + time_primary
    return {
        "total_time": total_time,
        "total_cost": total_cost,
        "total_service_time": total_service_time,
        "effective_time": effective_time,
        "pickup_wait": pickup_wait,
        "wait_extra": wait_extra,
        "charge_durations": charge_durations,
        "total_charge_duration": total_charge_duration,
        "tw_lateness": tw_lateness,
        "energy_violation": energy_viol,
        "unserved_tasks": missing_tasks,
        "charge_drop_stations": charge_drop_stations,
        "num_charge_drops": len(charge_drop_stations),
        "repeated_charge_stations": repeated_charge_stations,
        "repeat_charge_count": repeat_charge_count,
        "station_use_counts": station_use_counts,
        "station_use_limit": station_use_limit,
        "station_use_violations": station_use_violations,
        "station_use_violation_count": station_use_violation_count,
        "task_lateness": task_lateness,
        "missing_time_arcs": missing_time_arcs,
        "missing_energy_arcs": missing_energy_arcs,
        "route_discontinuities": discontinuities,
        "duplicate_task_count": duplicate_task_count,
        "invalid_route_count": invalid_route_count,
        "cost_secondary": cost_secondary,
        "time_primary": time_primary,
        "infeasibility": infeasibility,
        "obj_key": obj_key,
        "obj": obj,
        "trace": trace,
        "final_battery": battery,
    }


def _apply_simulation_result(route, result):
    """Copy the simulation result to the route."""
    for field in [
        "total_time",
        "total_cost",
        "total_service_time",
        "effective_time",
        "pickup_wait",
        "wait_extra",
        "charge_durations",
        "total_charge_duration",
        "tw_lateness",
        "energy_violation",
        "unserved_tasks",
        "charge_drop_stations",
        "num_charge_drops",
        "repeated_charge_stations",
        "repeat_charge_count",
        "station_use_counts",
        "station_use_limit",
        "station_use_violations",
        "station_use_violation_count",
        "task_lateness",
        "missing_time_arcs",
        "missing_energy_arcs",
        "route_discontinuities",
        "duplicate_task_count",
        "invalid_route_count",
        "cost_secondary",
        "time_primary",
        "infeasibility",
        "obj_key",
        "obj",
    ]:
        setattr(route, field, result[field])
    route.times = [
        event.get("time_after_task", event["time_after_travel"]) for event in result["trace"]
    ]
    route.battery_levels = [event["battery_after_travel"] for event in result["trace"]]
    return route


def evaluate(
    route,
    B,
    b0,
    w_tw_late=DEFAULT_W_TW_LATE,
    w_energy=DEFAULT_W_ENERGY,
    w_unserved=DEFAULT_W_UNSERVED,
    w_invalid=DEFAULT_W_INVALID,
    strict=False,
):
    """Evaluate a route in place."""
    result = _simulate_route(
        route=route,
        B=B,
        b0=b0,
        w_tw_late=w_tw_late,
        w_energy=w_energy,
        w_unserved=w_unserved,
        w_invalid=w_invalid,
        strict=strict,
    )
    return _apply_simulation_result(route, result)


def lex_key(route):
    """Return (infeasibility, completion time, cost)."""
    return getattr(route, "obj_key", (float("inf"), float("inf"), float("inf")))


def lex_less(a, b, eps=EPS):
    """Return True if route a is lexicographically better than route b.

    The tolerance eps is applied to every component.
    """
    ka, kb = (lex_key(a), lex_key(b))
    for va, vb in zip(ka, kb):
        if va < vb - eps:
            return True
        if va > vb + eps:
            return False
    return False


def make_trial_route(source):
    """Copy only the decision state; derived values are rebuilt by evaluate()."""
    trial = Route()
    trial.moves = list(source.moves)
    trial.task_sequence = list(getattr(source, "task_sequence", []) or [])
    trial.force_charge_map = dict(getattr(source, "force_charge_map", {}) or {})
    trial.station_choice_map = dict(getattr(source, "station_choice_map", {}) or {})
    trial.immediate_pickup_map = dict(getattr(source, "immediate_pickup_map", {}) or {})
    trial.charge_block_end_map = dict(getattr(source, "charge_block_end_map", {}) or {})
    trial.charge_duration_overrides = dict(getattr(source, "charge_duration_overrides", {}) or {})
    trial.task_delay_overrides = dict(getattr(source, "task_delay_overrides", {}) or {})
    if hasattr(source, "_neighbor_operator"):
        trial._neighbor_operator = source._neighbor_operator
    return trial


# ==================================================================
# Refinement procedures
# ==================================================================
def improve_connector_modes(route, B, b0, stats=None, enable_paired_moves=True):
    """Mode refinement: change non-EV modes, first on single arcs, then on pairs."""
    improved = deepcopy(route)
    evaluate(improved, B=B, b0=b0)
    alt_modes = [m for m in S if m != "EV"]
    changed = True
    while changed:
        changed = False
        for idx in range(len(improved.moves)):
            u, v, mode = improved.moves[idx]
            if mode == "EV":
                continue
            candidates = [m for m in alt_modes if m != mode and (u, v, m) in time]
            if not candidates:
                continue
            candidates.sort(
                key=lambda m: (
                    float(time.get((u, v, m), float("inf"))),
                    float(cost.get((u, v, m), float("inf"))),
                )
            )
            for m in candidates:
                trial = make_trial_route(improved)
                trial.moves = list(improved.moves)
                trial.moves[idx] = (u, v, m)
                evaluate(trial, B=B, b0=b0)
                if lex_less(trial, improved):
                    improved = trial
                    changed = True
                    break
    # Joint changes of two arcs within the same charging subtour.
    detour_groups = []
    active_station = None
    active_non_ev_indices = []
    for idx, (u, v, mode) in enumerate(improved.moves):
        if mode == "EV" and v in C:
            active_station = v
            active_non_ev_indices = []
            continue
        if active_station is None:
            continue
        if mode != "EV":
            active_non_ev_indices.append(idx)
            continue
        if mode == "EV" and u == active_station:
            if len(active_non_ev_indices) >= 2:
                detour_groups.append(tuple(active_non_ev_indices))
            active_station = None
            active_non_ev_indices = []
    paired_changed = True
    while enable_paired_moves and paired_changed:
        paired_changed = False
        for group in detour_groups:
            accepted_in_group = False
            for left_pos in range(len(group)):
                for right_pos in range(left_pos + 1, len(group)):
                    left_idx = group[left_pos]
                    right_idx = group[right_pos]
                    lu, lv, left_mode = improved.moves[left_idx]
                    ru, rv, right_mode = improved.moves[right_idx]
                    left_modes = [
                        candidate_mode
                        for candidate_mode in S
                        if candidate_mode != "EV" and (lu, lv, candidate_mode) in time
                    ]
                    right_modes = [
                        candidate_mode
                        for candidate_mode in S
                        if candidate_mode != "EV" and (ru, rv, candidate_mode) in time
                    ]
                    for new_left_mode in left_modes:
                        for new_right_mode in right_modes:
                            if new_left_mode == left_mode and new_right_mode == right_mode:
                                continue
                            if stats is not None:
                                stats["paired_moves_evaluated"] += 1
                            trial = make_trial_route(improved)
                            trial.moves = list(improved.moves)
                            trial.moves[left_idx] = (lu, lv, new_left_mode)
                            trial.moves[right_idx] = (ru, rv, new_right_mode)
                            evaluate(trial, B=B, b0=b0)
                            if lex_less(trial, improved):
                                improved = trial
                                paired_changed = True
                                accepted_in_group = True
                                if stats is not None:
                                    stats["paired_moves_accepted"] += 1
                                break
                        if accepted_in_group:
                            break
                    if accepted_in_group:
                        break
                if accepted_in_group:
                    break
            if paired_changed:
                break
    return improved


def mode_polish_lower_bound(route):
    """Optimistic key used only to rank neighbors for refinement."""
    optimistic_arc_time = float(route.total_time)
    for u, v, mode in route.moves:
        if mode == "EV":
            continue
        current_time = float(time.get((u, v, mode), float("inf")))
        best_time = min(
            (
                float(time[u, v, candidate_mode])
                for candidate_mode in S
                if candidate_mode != "EV"
                and (u, v, candidate_mode) in time
                and ((u, v, candidate_mode) in cost)
            ),
            default=current_time,
        )
        optimistic_arc_time -= max(0.0, current_time - best_time)
    return (
        float(route.infeasibility),
        optimistic_arc_time,
        float(route.time_primary),
        float(route.cost_secondary),
    )


def improve_precharge_slack(route, B, b0, stats=None):
    """Delay the task before a charging visit without increasing completion time.

    The largest admissible delay is found by bisection.
    """
    improved = make_trial_route(route)
    evaluate(improved, B=B, b0=b0)
    schedule_tol = 1e-09
    candidate_tasks = []
    for u, v, mode in improved.moves:
        if mode == "EV" and u in T and (v in C) and (u not in candidate_tasks):
            candidate_tasks.append(u)
    for task in candidate_tasks:
        base = make_trial_route(improved)
        evaluate(base, B=B, b0=b0)
        current_delay = float(base.task_delay_overrides.get(task, 0.0))
        start_time = None
        for event in _simulate_route(base, B=B, b0=b0)["trace"]:
            if event.get("v") == task:
                start_time = (
                    float(event["time_after_travel"])
                    + float(event.get("task_wait", 0.0))
                    - current_delay
                )
                break
        if start_time is None:
            continue
        upper = max(0.0, float(tw_end[task]) - start_time)
        if upper <= current_delay + EPS:
            continue

        def trial_at(delay):
            trial = make_trial_route(base)
            trial.task_delay_overrides[task] = max(0.0, float(delay))
            evaluate(trial, B=B, b0=b0)
            return trial

        upper_trial = trial_at(upper)
        if (
            upper_trial.infeasibility <= base.infeasibility + schedule_tol
            and upper_trial.time_primary <= base.time_primary + schedule_tol
        ):
            best_delay = upper
        else:
            lo, hi = (current_delay, upper)
            for _ in range(50):
                mid = (lo + hi) / 2.0
                trial = trial_at(mid)
                if (
                    trial.infeasibility <= base.infeasibility + schedule_tol
                    and trial.time_primary <= base.time_primary + schedule_tol
                ):
                    lo = mid
                else:
                    hi = mid
            best_delay = lo
        candidate = trial_at(best_delay)
        if lex_less(candidate, improved):
            improved = candidate
            if stats is not None:
                stats["precharge_slack_accepted"] = stats.get("precharge_slack_accepted", 0) + 1
    return improved


def improve_charge_allocation(route, B, b0, stats=None):
    """Charging-duration refinement followed by slack relocation and mode refinement."""
    improved = deepcopy(route)
    evaluate(improved, B=B, b0=b0)
    changed = True
    while changed:
        changed = False
        result = _simulate_route(improved, B=B, b0=b0)
        pickups = [event["pickup"] for event in result["trace"] if event.get("pickup") is not None]
        for pickup in pickups[:-1]:
            rate = get_charge_rate(pickup["station"], B)
            if rate <= EPS:
                continue
            full_duration = max(0.0, (B - float(pickup["battery_at_drop"])) / rate)
            current_duration = float(pickup["target_duration"])
            if full_duration <= current_duration + EPS:
                continue
            if stats is not None:
                stats["charge_transfers_evaluated"] += 1
            trial = make_trial_route(improved)
            overrides = dict(getattr(trial, "charge_duration_overrides", {}) or {})
            overrides[int(pickup["visit_index"])] = full_duration
            trial.charge_duration_overrides = overrides
            evaluate(trial, B=B, b0=b0)
            if lex_less(trial, improved):
                improved = trial
                changed = True
                if stats is not None:
                    stats["charge_transfers_accepted"] += 1
                break
    improved = improve_precharge_slack(improved, B=B, b0=b0, stats=stats)
    improved = improve_connector_modes(improved, B=B, b0=b0, stats=stats, enable_paired_moves=True)
    return improve_precharge_slack(improved, B=B, b0=b0, stats=stats)


# ==================================================================
# Neighborhoods
# ==================================================================
def state_signature(route):
    """Tabu signature: permutation, charging plan, decoded moves, and refinements."""
    seq = tuple(route.task_sequence)
    fmap = getattr(route, "force_charge_map", {}) or {}
    flags = tuple(((task, int(fmap.get(task, 0))) for task in route.task_sequence))
    station_map = getattr(route, "station_choice_map", {}) or {}
    station_choices = tuple(
        ((task, station_map.get(task)) for task in route.task_sequence if task in station_map)
    )
    pickup_map = getattr(route, "immediate_pickup_map", {}) or {}
    pickup_choices = tuple(
        ((task, bool(pickup_map.get(task))) for task in route.task_sequence if task in pickup_map)
    )
    block_map = getattr(route, "charge_block_end_map", {}) or {}
    block_choices = tuple(
        ((task, block_map.get(task)) for task in route.task_sequence if task in block_map)
    )
    moves = tuple(route.moves)
    charge_overrides = tuple(
        sorted(
            (
                (int(idx), round(float(duration), 9))
                for idx, duration in (getattr(route, "charge_duration_overrides", {}) or {}).items()
            )
        )
    )
    task_delays = tuple(
        sorted(
            (
                (task, round(float(delay), 9))
                for task, delay in (getattr(route, "task_delay_overrides", {}) or {}).items()
            )
        )
    )
    return (
        seq,
        flags,
        station_choices,
        pickup_choices,
        block_choices,
        moves,
        charge_overrides,
        task_delays,
    )


def generate_neighbors(
    current,
    B,
    b0,
    immediate_pickup_prob=IMMEDIATE_PICKUP_PROB,
    station_plan_neighbors=True,
    max_block_neighbors=40,
):
    """Generate swap, relocate, block-relocate, charge-flip, and plan neighbors."""
    P0 = current.task_sequence
    n = len(P0)
    force = {t: int(current.force_charge_map.get(t, 0)) for t in P0}
    stations = dict(current.station_choice_map)
    pickups = dict(current.immediate_pickup_map)
    block_ends = dict(current.charge_block_end_map)
    neighbors = []

    def add(operator, P, force_map, station_map, pickup_map, block_map, stochastic=True):
        route = decode_and_evaluate(
            B,
            b0,
            P,
            force_map,
            random_station_selection=stochastic,
            immediate_pickup_prob=immediate_pickup_prob,
            station_choice_map=station_map,
            immediate_pickup_map=pickup_map,
            charge_block_end_map=block_map,
        )
        route._neighbor_operator = operator
        neighbors.append(route)

    # Swap: all pairs of positions.
    for i in range(n):
        for j in range(i + 1, n):
            P = P0.copy()
            P[i], P[j] = P[j], P[i]
            add("swap", P, force, stations, pickups, block_ends)

    # Relocate: the index shift is kept exactly as in the reported experiments.
    # As a result, this operator never moves a task to the last position; that
    # position is reached by the swap and block-relocate operators.
    if n >= 2:
        for from_idx in range(n):
            for to_idx in range(n):
                if from_idx == to_idx:
                    continue
                P = P0.copy()
                task = P.pop(from_idx)
                P.insert(to_idx - 1 if to_idx > from_idx else to_idx, task)
                add("relocate", P, force, stations, pickups, block_ends)

    # Block relocate: blocks of two or three tasks, without duplicates.
    if n >= 3:
        orders = set()
        for block_len in (2, 3):
            for start in range(n - block_len + 1):
                block = P0[start : start + block_len]
                rest = P0[:start] + P0[start + block_len :]
                for idx in range(len(rest) + 1):
                    orders.add(tuple(rest[:idx] + block + rest[idx:]))
        orders.discard(tuple(P0))
        orders = sorted(orders)  # reproducible sampling
        if max_block_neighbors is not None and max_block_neighbors < len(orders):
            orders = random.sample(orders, max_block_neighbors)
        for P in orders:
            add("block", list(P), force, stations, pickups, block_ends)

    # Charge flip: reverse one charging indicator.
    for task in P0:
        maps = [dict(force), dict(stations), dict(pickups), dict(block_ends)]
        maps[0][task] = 1 - maps[0][task]
        if maps[0][task] == 0:
            for plan_map in maps[1:]:
                plan_map.pop(task, None)
        add("charge_flip", P0.copy(), *maps)

    # Charging plan: station, immediate pickup, and last task of the subtour.
    if station_plan_neighbors:
        for idx, task in enumerate(P0):
            for station in C:
                for immediate in (False, True):
                    for end in [task] if immediate else P0[idx : idx + 3]:
                        if (
                            force[task] == 1
                            and stations.get(task) == station
                            and pickups.get(task) is immediate
                            and block_ends.get(task) == end
                        ):
                            continue
                        add(
                            "charging_plan",
                            P0.copy(),
                            {**force, task: 1},
                            {**stations, task: station},
                            {**pickups, task: immediate},
                            {**block_ends, task: end},
                            stochastic=False,
                        )
    return neighbors


# ==================================================================
# Final intensification
# ==================================================================
def intensify_mode_slack_combinations(route, B, b0, combination_limit=500):
    """Evaluate all mode combinations if there are few; otherwise refine sequentially."""
    indices = []
    option_sets = []
    for idx, (u, v, mode) in enumerate(route.moves):
        if mode == "EV":
            continue
        options = [
            candidate_mode
            for candidate_mode in S
            if candidate_mode != "EV"
            and (u, v, candidate_mode) in time
            and ((u, v, candidate_mode) in cost)
        ]
        if options:
            indices.append(idx)
            option_sets.append(options)
    count = math.prod((len(options) for options in option_sets)) if option_sets else 1
    if count > combination_limit:
        candidate = improve_connector_modes(route, B=B, b0=b0)
        return improve_precharge_slack(candidate, B=B, b0=b0)
    best = make_trial_route(route)
    evaluate(best, B=B, b0=b0)
    for combination in itertools.product(*option_sets):
        trial = make_trial_route(route)
        moves = list(trial.moves)
        for idx, candidate_mode in zip(indices, combination):
            u, v, _ = moves[idx]
            moves[idx] = (u, v, candidate_mode)
        trial.moves = moves
        evaluate(trial, B=B, b0=b0)
        if trial.infeasibility > EPS:
            continue
        trial = improve_precharge_slack(trial, B=B, b0=b0)
        if lex_less(trial, best):
            best = trial
    return best


def improve_station_roundtrip_pickups(route, B, b0):
    """Replace non-EV trips c -> t -> c by an EV pickup and a new charging visit."""
    improved = make_trial_route(route)
    evaluate(improved, B=B, b0=b0)
    changed = True
    while changed:
        changed = False
        for idx in range(len(improved.moves) - 1):
            u1, task, mode_out = improved.moves[idx]
            task2, v2, mode_back = improved.moves[idx + 1]
            if (
                u1 not in C
                or task not in T
                or task2 != task
                or (v2 != u1)
                or (mode_out == "EV")
                or (mode_back == "EV")
                or ((u1, task, "EV") not in time)
                or ((task, u1, "EV") not in time)
                or ((u1, task) not in energy_ev)
                or ((task, u1) not in energy_ev)
            ):
                continue
            trial = make_trial_route(improved)
            moves = list(trial.moves)
            moves[idx] = (u1, task, "EV")
            moves[idx + 1] = (task, u1, "EV")
            trial.moves = moves
            trial.charge_duration_overrides = {}
            trial.task_delay_overrides = {}
            evaluate(trial, B=B, b0=b0)
            trial = improve_charge_allocation(trial, B=B, b0=b0)
            if lex_less(trial, improved):
                improved = trial
                changed = True
                break
    return improved


def intensify_station_plan_pairs(route, B, b0, candidate_limit=40):
    """Test all one- and two-visit charging plans for routes with up to seven tasks."""
    sequence = list(route.task_sequence)
    n = len(sequence)
    if not sequence or n > 7 or (not C):
        return route
    plans = []
    for start_idx, task in enumerate(sequence):
        for station in C:
            plans.append((start_idx, start_idx, station, True))
            for end_idx in range(start_idx, min(n, start_idx + 3)):
                plans.append((start_idx, end_idx, station, False))
    plan_sets = [(plan,) for plan in plans]
    plan_sets.extend(
        ((first, second) for first in plans for second in plans if first[1] < second[0])
    )
    raw_candidates = [make_trial_route(route)]
    seen_moves = {tuple(route.moves)}
    for plan_set in plan_sets:
        force_map = {task: 0 for task in sequence}
        station_map = {}
        pickup_map = {}
        block_map = {}
        for start_idx, end_idx, station, immediate in plan_set:
            task = sequence[start_idx]
            force_map[task] = 1
            station_map[task] = station
            pickup_map[task] = immediate
            block_map[task] = sequence[end_idx]
        candidate = decode_and_evaluate(
            B,
            b0,
            sequence,
            force_map,
            random_station_selection=False,
            station_choice_map=station_map,
            immediate_pickup_map=pickup_map,
            charge_block_end_map=block_map,
        )
        move_key = tuple(candidate.moves)
        if move_key in seen_moves or candidate.infeasibility > EPS:
            continue
        seen_moves.add(move_key)
        raw_candidates.append(candidate)
    raw_candidates.sort(key=lex_key)
    best = make_trial_route(route)
    evaluate(best, B=B, b0=b0)
    for candidate in raw_candidates[: max(1, int(candidate_limit))]:
        candidate = intensify_mode_slack_combinations(candidate, B=B, b0=b0)
        if lex_less(candidate, best):
            best = candidate
    return best


# ==================================================================
# Tabu Search
# ==================================================================
def tabu_search(
    B,
    b0,
    tenure=7,
    max_iter=10000,
    max_time_sec=None,
    immediate_pickup_prob=IMMEDIATE_PICKUP_PROB,
    max_block_neighbors=40,
    mode_polish_top_k=1,
    station_plan_start_iter=1500,
    no_improve_limit=3000,
    verbose=False,
):
    """Run the hybrid lexicographic Tabu Search and return the best route."""
    t_start = pytime.time()
    best = decode_route(
        B, b0, random_station_selection=True, immediate_pickup_prob=immediate_pickup_prob
    )
    evaluate(best, B=B, b0=b0)
    if not getattr(best, "force_charge_map", None):
        best.force_charge_map = {task: 0 for task in best.task_sequence}
    best = improve_connector_modes(best, B=B, b0=b0)
    best = improve_charge_allocation(best, B=B, b0=b0)
    current = deepcopy(best)
    best_improvement_history = []
    tabu = deque(maxlen=tenure)
    tabu.append(state_signature(current))
    mode_polish_cache = {}
    polish_stats = {
        "neighbors_generated": 0,
        "feasible_neighbors": 0,
        "polish_candidates": 0,
        "polish_cache_hits": 0,
        "polish_cache_misses": 0,
        "adaptive_expand_to_3": 0,
        "adaptive_expand_to_5": 0,
        "paired_moves_evaluated": 0,
        "paired_moves_accepted": 0,
        "charge_transfers_evaluated": 0,
        "charge_transfers_accepted": 0,
        "block_moves_generated": 0,
        "block_moves_feasible": 0,
        "block_moves_accepted": 0,
    }
    best_improvement_history.append(
        {
            "iteration": 0,
            "elapsed_time": 0.0,
            "primary": float(best.time_primary),
            "secondary": float(best.cost_secondary),
        }
    )
    iters_done = 0
    stop_reason = "max_iter"
    last_best_iteration = 0
    for it in range(max_iter):
        station_plan_start = min(station_plan_start_iter, max_iter // 2)
        # Activate the charging-plan neighborhood from the best solution.
        if it == station_plan_start and it > 0:
            current = deepcopy(best)
            tabu.clear()
            tabu.append(state_signature(current))
        if max_time_sec is not None and pytime.time() - t_start >= max_time_sec:
            stop_reason = "time_limit"
            if verbose:
                print(f"[TABU] Time limit reached at iteration {it}.")
            break
        if no_improve_limit is not None and it - last_best_iteration >= no_improve_limit:
            stop_reason = "no_improve_limit"
            iters_done = it
            if verbose:
                print(f"[TABU] No-improvement limit reached at iteration {it}.")
            break
        neighbors = generate_neighbors(
            current,
            B,
            b0,
            immediate_pickup_prob=immediate_pickup_prob,
            station_plan_neighbors=it >= station_plan_start,
            max_block_neighbors=max_block_neighbors,
        )
        polish_stats["neighbors_generated"] += len(neighbors)
        polish_stats["block_moves_generated"] += sum(
            (getattr(route, "_neighbor_operator", None) == "block" for route in neighbors)
        )
        feasible_indices = [
            idx for idx, route in enumerate(neighbors) if route.infeasibility <= EPS
        ]
        polish_stats["feasible_neighbors"] += len(feasible_indices)
        polish_stats["block_moves_feasible"] += sum(
            (
                getattr(neighbors[idx], "_neighbor_operator", None) == "block"
                for idx in feasible_indices
            )
        )
        # Selective refinement of the most promising feasible neighbors.
        feasible_indices.sort(key=lambda idx: mode_polish_lower_bound(neighbors[idx]))
        polished_indices = set()

        def polish_one(idx):
            raw_route = neighbors[idx]
            cache_key = tuple(raw_route.moves)
            cached = mode_polish_cache.get(cache_key)
            if cached is None:
                polished = improve_connector_modes(
                    raw_route, B=B, b0=b0, stats=polish_stats, enable_paired_moves=False
                )
                polished = improve_charge_allocation(polished, B=B, b0=b0, stats=polish_stats)
                mode_polish_cache[cache_key] = (
                    tuple(polished.moves),
                    tuple(
                        sorted(
                            (
                                (int(visit_idx), float(duration))
                                for visit_idx, duration in (
                                    polished.charge_duration_overrides or {}
                                ).items()
                            )
                        )
                    ),
                    tuple(
                        sorted(
                            (
                                (task, float(delay))
                                for task, delay in (polished.task_delay_overrides or {}).items()
                            )
                        )
                    ),
                )
                polish_stats["polish_cache_misses"] += 1
            else:
                polished = raw_route
                cached_moves, cached_overrides, cached_delays = cached
                overrides = dict(cached_overrides)
                delays = dict(cached_delays)
                if (
                    tuple(raw_route.moves) != cached_moves
                    or raw_route.charge_duration_overrides != overrides
                    or raw_route.task_delay_overrides != delays
                ):
                    polished.moves = list(cached_moves)
                    polished.charge_duration_overrides = overrides
                    polished.task_delay_overrides = delays
                    evaluate(polished, B=B, b0=b0)
                polish_stats["polish_cache_hits"] += 1
            neighbors[idx] = polished
            polished_indices.add(idx)

        def polish_prefix(prefix_size):
            for idx in feasible_indices[:prefix_size]:
                if idx not in polished_indices:
                    polish_one(idx)

        if mode_polish_top_k is None:
            polish_prefix(len(feasible_indices))
        else:
            initial_k = min(max(0, int(mode_polish_top_k)), len(feasible_indices))
            polish_prefix(initial_k)
            improves_best = any((lex_less(neighbors[idx], best) for idx in polished_indices))
            if not improves_best and len(feasible_indices) > initial_k:
                next_k = min(3, len(feasible_indices))
                if next_k > initial_k:
                    polish_stats["adaptive_expand_to_3"] += 1
                    polish_prefix(next_k)
            improves_best = any((lex_less(neighbors[idx], best) for idx in polished_indices))
            if not improves_best and len(feasible_indices) > len(polished_indices):
                next_k = min(5, len(feasible_indices))
                if next_k > len(polished_indices):
                    polish_stats["adaptive_expand_to_5"] += 1
                    polish_prefix(next_k)
        polish_stats["polish_candidates"] += len(polished_indices)
        # Best admissible neighbor (tabu status or aspiration criterion).
        best_candidate = None
        for r in neighbors:
            signature = state_signature(r)
            admissible = signature not in tabu or lex_less(r, best)
            if not admissible:
                continue
            if best_candidate is None or lex_less(r, best_candidate):
                best_candidate = r
        if best_candidate is None:
            stop_reason = "no_admissible_neighbor"
            break
        iters_done = it + 1
        current = best_candidate
        if getattr(current, "_neighbor_operator", None) == "block":
            polish_stats["block_moves_accepted"] += 1
        tabu.append(state_signature(current))
        if lex_less(current, best):
            if current.infeasibility <= EPS:
                current = improve_connector_modes(current, B=B, b0=b0)
                current = improve_charge_allocation(current, B=B, b0=b0)
            best = deepcopy(current)
            best_improvement_history.append(
                {
                    "iteration": iters_done,
                    "elapsed_time": pytime.time() - t_start,
                    "primary": float(best.time_primary),
                    "secondary": float(best.cost_secondary),
                }
            )
            last_best_iteration = iters_done
    # Final intensification.
    best = intensify_station_plan_pairs(best, B=B, b0=b0)
    best = improve_station_roundtrip_pickups(best, B=B, b0=b0)
    best = improve_connector_modes(best, B=B, b0=b0)
    best = improve_charge_allocation(best, B=B, b0=b0)
    best.tabu_iters_done = iters_done
    best.tabu_stop_reason = stop_reason
    best.mode_polish_stats = polish_stats
    best.best_improvement_history = best_improvement_history
    return best


# ==================================================================
# Input, output, and command line
# ==================================================================
def validate_input_data(df, task_df, charging_df, ev_df):
    """Check required columns, charging data, and time windows."""
    required_columns = {
        "mode": {"from", "to", "mode", "time", "cost"},
        "task": {"task_node", "service_time_min", "time_window_start", "time_window_end"},
        "charging": {"station", "charge_capacity", "recharge_rate"},
        "ev": {"from", "to", "energy_consumed"},
    }
    frames = {"mode": df, "task": task_df, "charging": charging_df, "ev": ev_df}
    errors = []
    for name, frame in frames.items():
        missing = required_columns[name] - set(frame.columns)
        if missing:
            errors.append(f"{name} CSV missing columns: {sorted(missing)}")
    charging_required = required_columns["charging"]
    if not charging_df.empty and charging_required.issubset(charging_df.columns):
        if (pd.to_numeric(charging_df["recharge_rate"], errors="coerce") <= 0).any():
            errors.append("All recharge_rate values must be positive.")
        if (pd.to_numeric(charging_df["charge_capacity"], errors="coerce") <= 0).any():
            errors.append("All charge_capacity values must be positive.")
    task_required = required_columns["task"]
    if not task_df.empty and task_required.issubset(task_df.columns):
        starts = pd.to_numeric(task_df["time_window_start"], errors="coerce")
        ends = pd.to_numeric(task_df["time_window_end"], errors="coerce")
        invalid_windows = ends < starts
        if invalid_windows.any():
            bad_tasks = task_df.loc[invalid_windows, "task_node"].tolist()
            errors.append(f"Invalid time windows for tasks: {bad_tasks}")
    if errors:
        raise ValueError("\n".join(errors))


def _sanity_check_solution(best, B, b0):
    """Recompute the objectives and return True if the solution is feasible."""
    evaluate(best, B=B, b0=b0)
    reconstructed_time = float(best.total_time)
    reconstructed_cost = float(best.total_cost) + Q_IDLE * float(best.wait_extra)
    if abs(reconstructed_time - float(best.time_primary)) > 1e-06:
        raise AssertionError(
            f"Primary-time reconstruction mismatch: {reconstructed_time} vs {best.time_primary}"
        )
    if abs(reconstructed_cost - float(best.cost_secondary)) > 1e-06:
        raise AssertionError(
            f"Secondary-cost reconstruction mismatch: {reconstructed_cost} vs {best.cost_secondary}"
        )
    feasible_by_components = (
        best.tw_lateness <= EPS
        and best.energy_violation <= EPS
        and (len(best.unserved_tasks) == 0)
        and (best.invalid_route_count == 0)
    )
    feasible_by_key = best.infeasibility <= EPS
    if feasible_by_components != feasible_by_key:
        raise AssertionError(
            "Feasibility mismatch between component diagnostics and obj_key layer."
        )
    return feasible_by_components


def load_problem(problem_id, gamma=None, data_dir="."):
    """Read the four CSV files of an instance and return the battery capacity."""
    global T, C, S, service_time, tw_start, tw_end, time, cost, energy_ev
    global charge_time, recharge_rate

    suffix = "" if gamma is None else "_tight"
    task_suffix = "" if gamma is None else f"_tight_{gamma}"
    df, task_df, charging_df, ev_df = (
        pd.read_csv(os.path.join(data_dir, name))
        for name in (
            f"mode_{problem_id}{suffix}.csv",
            f"tasks_{problem_id}{task_suffix}.csv",
            f"charge_{problem_id}{suffix}.csv",
            f"ev_consumption_{problem_id}{suffix}.csv",
        )
    )
    validate_input_data(df, task_df, charging_df, ev_df)

    capacity = charging_df["charge_capacity"].astype(float)
    if not capacity.eq(capacity.iloc[0]).all():
        raise ValueError("All charge_capacity values must be identical.")
    nodes = set(df["from"]).union(df["to"])
    for depot in (H0, D0):
        if depot not in nodes:
            raise ValueError(f"Depot node {depot} is not in the mode file.")

    T = task_df["task_node"].tolist()
    C = charging_df["station"].tolist()
    S = df["mode"].unique().tolist()
    recharge_rate = dict(zip(C, charging_df["recharge_rate"].astype(float)))
    charge_time = {c: float(q) / recharge_rate[c] for c, q in zip(C, capacity)}
    service_time = {node: 0.0 for node in [H0, D0, *C]}
    service_time.update(zip(T, task_df["service_time_min"].astype(float)))
    tw_start = dict(zip(T, task_df["time_window_start"].astype(float)))
    tw_end = dict(zip(T, task_df["time_window_end"].astype(float)))
    arcs = list(zip(df["from"], df["to"], df["mode"]))
    time = dict(zip(arcs, df["time"].astype(float)))
    cost = dict(zip(arcs, df["cost"].astype(float)))
    energy_ev = dict(zip(zip(ev_df["from"], ev_df["to"]), ev_df["energy_consumed"].astype(float)))
    _STATIC_BEST_MODE_CACHE.clear()
    _STATIC_STATION_ORDER_CACHE.clear()
    return float(capacity.iloc[0])


def print_report(route, B, b0):
    """Print objectives, search statistics, and the route step by step."""
    result = _simulate_route(route, B, b0)
    print(f"Trip completion time (F1): {result['time_primary']:.6f}")
    print(f"Total trip cost (F2)     : {result['cost_secondary']:.6f}")
    print(f"  Travel cost            : {result['total_cost']:.6f}")
    print(f"  Post-charge idle time  : {result['wait_extra']:.6f}")
    print(f"Feasible                 : {result['infeasibility'] <= EPS}")
    print(f"Time-window lateness     : {result['tw_lateness']:.6f}")
    print(f"Energy violation         : {result['energy_violation']:.6f}")
    print(f"Unserved tasks           : {sorted(result['unserved_tasks'])}")
    print(f"Structural violations    : {result['invalid_route_count']}")
    print(f"Total charging duration  : {result['total_charge_duration']:.6f}")
    amounts = [
        move["pickup"]["target_battery"] - move["pickup"]["battery_at_drop"]
        for move in result["trace"]
        if move.get("pickup")
    ]
    if amounts:
        print(f"Smallest charging amount : {min(amounts):.6f}")
    print(f"Operator pickup waiting  : {result['pickup_wait']:.6f}")
    print(f"Iterations / stop reason : {route.tabu_iters_done} / {route.tabu_stop_reason}")
    print(f"Task order               : {' -> '.join(map(str, route.task_sequence))}")
    print(f"Search statistics        : {route.mode_polish_stats}")
    print("\nRoute")
    for event in result["trace"]:
        pickup = event["pickup"]
        if pickup is not None:
            print(
                f"     pickup at {pickup['station']}: "
                f"away={pickup['time_away']:.2f}, "
                f"charging={pickup['charge_duration']:.2f}, "
                f"waiting={pickup['wait_charge']:.2f}, "
                f"idle={pickup['wait_extra']:.2f}, "
                f"battery {pickup['battery_at_drop']:.2f} -> "
                f"{pickup['battery_at_departure']:.2f}"
            )
        print(
            f"{event['idx'] + 1:3d}. {event['u']} -> {event['v']} ({event['mode']}): "
            f"time={event['travel_time']:.2f}, cost={event['travel_cost']:.2f}, "
            f"arrival={event['time_after_travel']:.2f}, "
            f"battery={event['battery_after_travel']:.2f}"
        )
        if event["v"] in T:
            print(
                f"     task {event['v']}: wait={event['task_wait']:.2f}, "
                f"late={event['task_late']:.2f}, service={event['service_time']:.2f}"
            )


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_summary(path, rows, args):
    """Write descriptive statistics over the independent runs."""
    feasible = [r for r in rows if r["feasible"]]
    with open(path, "w", encoding="utf-8") as fp:
        fp.write(f"Problem {args.problem}, gamma={args.gamma}\n")
        fp.write(f"Seeds: {rows[0]['seed']}-{rows[-1]['seed']}\n")
        fp.write(f"Feasible runs: {len(feasible)}/{len(rows)}\n")
        fp.write(
            f"max_iter={args.max_iter}, no_improve={args.no_improve}, "
            f"time_limit={args.time_limit}, tenure={TABU_TENURE}, "
            f"p_IP={IMMEDIATE_PICKUP_PROB}, N_B={MAX_BLOCK_NEIGHBORS}, "
            f"k_MP={MODE_POLISH_TOP_K}, k_SP={STATION_PLAN_START}, "
            f"min_charge={args.min_charge:g}\n\n"
        )
        fp.write(f"{'Metric':<16}{'Mean':>14}{'SD':>14}{'Min':>14}{'Max':>14}\n")
        for name, data in (
            ("primary_time", feasible),
            ("secondary_cost", feasible),
            ("runtime_sec", rows),
            ("iterations", rows),
        ):
            values = [float(r[name]) for r in data]
            if not values:
                continue
            sd = statistics.stdev(values) if len(values) > 1 else 0.0
            fp.write(
                f"{name:<16}{statistics.mean(values):>14.6f}{sd:>14.6f}"
                f"{min(values):>14.6f}{max(values):>14.6f}\n"
            )


def run_key(row):
    return row["infeasibility"], row["primary_time"], row["secondary_cost"]


def save_results(rows, best_route, best_row, args, B, b0):
    """Write all output files; called after every run so that no result is lost."""
    stem = f"P{args.problem}" + ("" if args.gamma is None else f"_gamma{args.gamma}")
    prefix = os.path.join(args.output_dir, stem)
    write_csv(prefix + "_runs.csv", rows)
    write_csv(prefix + "_best_history.csv", best_route.best_improvement_history)
    write_summary(prefix + "_summary.txt", rows, args)
    with open(prefix + "_best.txt", "w", encoding="utf-8") as fp, redirect_stdout(fp):
        print(f"Best of {len(rows)} runs (seed {best_row['seed']})")
        print_report(best_route, B, b0)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Hybrid lexicographic Tabu Search for the MEVTP-TWEC"
    )
    parser.add_argument("--problem", required=True, help="number in the file names")
    parser.add_argument(
        "--gamma",
        default=None,
        help="time-window setting, 1.0 or 0.5 (omit for files without '_tight')",
    )
    parser.add_argument("--data-dir", default=".")
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--runs", type=int, default=N_RUNS)
    parser.add_argument("--seed-start", type=int, default=SEED_START)
    parser.add_argument("--max-iter", type=int, default=MAX_ITER)
    parser.add_argument("--no-improve", type=int, default=NO_IMPROVE_LIMIT)
    parser.add_argument("--time-limit", type=float, default=MAX_TIME_SEC)
    parser.add_argument(
        "--min-charge",
        type=float,
        default=MIN_CHARGE,
        help="minimum charging amount per visit (0: not enforced, as in the paper)",
    )
    return parser.parse_args()


def main():
    global MIN_CHARGE
    args = parse_args()
    if args.min_charge < 0:
        raise SystemExit("--min-charge must not be negative.")
    MIN_CHARGE = args.min_charge
    B = b0 = load_problem(args.problem, args.gamma, args.data_dir)
    os.makedirs(args.output_dir, exist_ok=True)

    rows, best_route, best_row = [], None, None
    for run, seed in enumerate(range(args.seed_start, args.seed_start + args.runs), 1):
        random.seed(seed)
        start = pytime.time()
        route = tabu_search(
            B,
            b0,
            tenure=TABU_TENURE,
            max_iter=args.max_iter,
            max_time_sec=args.time_limit,
            immediate_pickup_prob=IMMEDIATE_PICKUP_PROB,
            max_block_neighbors=MAX_BLOCK_NEIGHBORS,
            mode_polish_top_k=MODE_POLISH_TOP_K,
            station_plan_start_iter=STATION_PLAN_START,
            no_improve_limit=args.no_improve,
        )
        runtime = pytime.time() - start
        feasible = _sanity_check_solution(route, B, b0)
        last = route.best_improvement_history[-1]
        row = {
            "run": run,
            "seed": seed,
            "feasible": feasible,
            "primary_time": route.time_primary,
            "secondary_cost": route.cost_secondary,
            "infeasibility": route.infeasibility,
            "runtime_sec": runtime,
            "iterations": route.tabu_iters_done,
            "stop_reason": route.tabu_stop_reason,
            "final_best_iteration": last["iteration"],
            "final_best_time_sec": last["elapsed_time"],
            "tw_lateness": route.tw_lateness,
            "energy_violation": route.energy_violation,
            "unserved_count": len(route.unserved_tasks),
            "invalid_route_count": route.invalid_route_count,
            "charge_drops": len(route.charge_drop_stations),
            "extra_wait_ell": route.wait_extra,
            "pickup_wait": route.pickup_wait,
            "arc_cost": route.total_cost,
        }
        rows.append(row)
        if best_row is None or run_key(row) < run_key(best_row):
            best_route, best_row = deepcopy(route), row
        save_results(rows, best_route, best_row, args, B, b0)
        print(
            f"run {run:2d}/{args.runs} seed={seed} feasible={feasible} "
            f"F1={route.time_primary:.4f} F2={route.cost_secondary:.4f} "
            f"time={runtime:.1f}s iterations={route.tabu_iters_done} "
            f"({route.tabu_stop_reason})",
            flush=True,
        )

    print(f"Results written to {args.output_dir}")


if __name__ == "__main__":
    main()
