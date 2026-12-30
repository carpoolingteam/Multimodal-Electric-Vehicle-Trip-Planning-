"""
ALNS v8.4 — General benchmark version
=====================================

General-purpose ALNS for all problem instances.

Main features
-------------
1) Consecutive k=0 charge blocks are allowed.
2) Feasible and infeasible SA temperatures are separated.
3) Two-charge-block insertion is included.
4) TW-critical destroy operator is included.
5) The search cannot stop for stagnation before finding a feasible solution.
6) Split/merge neighborhood supports k=1 <-> two consecutive k=0 blocks.
7) Fast bounded relocate and instance-size-dependent search settings are used.
8) Expensive charge polishing is reserved for new best feasible solutions.

This file contains no Problem-10-specific warm start, Gurobi incumbent,
oracle test, or instance-specific intensification code.
The representation and decoder remain aligned with the v8 MIP grammar.
"""

from __future__ import annotations

import math
import os
import random
import time as pytime
from dataclasses import dataclass, field
from copy import deepcopy
from typing import Dict, List, Tuple, Optional, Set, Sequence

import pandas as pd

# ============================================================================
# CONSTANTS
# ============================================================================

EPS = 1e-6

M_CHARGE_LINK = 1000.0
MIN_POSITIVE_CHARGE = 1.0 / M_CHARGE_LINK

# Search penalties only; NOT objectives.
P_STRUCT = 1e6
P_UNSERVED = 1e5
P_ENERGY = 1e5
P_TW = 1e2

LEX_PRIMARY = "cost"


def set_lex_primary(which: str) -> None:
    global LEX_PRIMARY
    if which not in ("cost", "time"):
        raise ValueError("LEX_PRIMARY must be 'cost' or 'time'.")
    LEX_PRIMARY = which


# ============================================================================
# DATA
# ============================================================================

@dataclass
class ProblemData:
    tasks: List[str]
    stations: List[str]
    pickup_of: Dict[str, str]
    modes: List[str]
    pedestrian_mode: str
    start: str
    end: str
    B: float
    b0: float
    q_idle: float
    station_capacity: int

    service: Dict[str, float]
    tw_start: Dict[str, float]
    tw_end: Dict[str, float]
    recharge_rate: Dict[str, float]
    travel_time: Dict[Tuple[str, str, str], float]
    travel_cost: Dict[Tuple[str, str, str], float]
    energy: Dict[Tuple[str, str], float]

    _non_ev_cache: Dict[Tuple[str, str], List[Tuple[float, float, str]]] = \
        field(default_factory=dict, repr=False)

    @property
    def non_ev_modes(self) -> List[str]:
        return [m for m in self.modes if m != "EV"]

    def is_pickup(self, node: str) -> bool:
        return node.endswith("_PU")

    def is_station(self, node: str) -> bool:
        return node in self.recharge_rate and not self.is_pickup(node)

    def ev_arc_ok(self, u: str, v: str) -> bool:
        return (u, v, "EV") in self.travel_time and (u, v) in self.energy

    def ev_energy(self, u: str, v: str) -> float:
        return self.energy.get((u, v), float("inf"))

    def non_ev_options(self, u: str, v: str) -> List[Tuple[float, float, str]]:
        key = (u, v)
        if key in self._non_ev_cache:
            return self._non_ev_cache[key]

        opts = []
        for m in self.non_ev_modes:
            k = (u, v, m)
            if k in self.travel_time:
                opts.append((
                    float(self.travel_time[k]),
                    float(self.travel_cost.get(k, 0.0)),
                    m
                ))
        opts.sort()
        self._non_ev_cache[key] = opts
        return opts

    def default_non_ev_mode(self, u: str, v: str) -> Optional[str]:
        opts = self.non_ev_options(u, v)
        if not opts:
            return None
        if LEX_PRIMARY == "cost":
            return min(opts, key=lambda o: (o[1], o[0]))[2]
        return min(opts, key=lambda o: (o[0], o[1]))[2]

    @classmethod
    def from_csv(
            cls,
            problem_id: int,
            tight: str = "1.0",
            q_idle: float = 1.0,
            data_dir: str = ".",
    ):
        p = lambda name: os.path.join(data_dir, name)

        df = pd.read_csv(p(f"mode_{problem_id}_tight.csv"))
        task_df = pd.read_csv(p(f"tasks_{problem_id}_tight_{tight}.csv"))
        charging_df = pd.read_csv(p(f"charge_{problem_id}_tight.csv"))
        ev_df = pd.read_csv(p(f"ev_consumption_{problem_id}_tight.csv"))

        return cls.from_frames(
            df, task_df, charging_df, ev_df, q_idle=q_idle
        )

    @classmethod
    def from_frames(
            cls,
            df,
            task_df,
            charging_df,
            ev_df,
            q_idle: float = 1.0,
    ):
        df = df.copy()
        task_df = task_df.copy()
        charging_df = charging_df.copy()
        ev_df = ev_df.copy()

        for col in ("from", "to"):
            df[col] = df[col].astype(str)
            ev_df[col] = ev_df[col].astype(str)

        df["mode"] = df["mode"].astype(str)
        task_df["task_node"] = task_df["task_node"].astype(str)
        charging_df["station"] = charging_df["station"].astype(str)

        _validate_frames(df, task_df, charging_df, ev_df)

        caps = charging_df["charge_capacity"].astype(float)
        B = float(caps.iloc[0])
        if not caps.eq(B).all():
            raise ValueError("MIP assumes one common battery capacity.")

        tasks = task_df["task_node"].tolist()
        stations = charging_df["station"].tolist()
        modes = df["mode"].unique().tolist()

        ped = [m for m in modes if str(m).strip().lower() == "pedestrian"]
        if not ped:
            raise ValueError("Mode data must contain 'pedestrian'.")
        pedestrian_mode = ped[0]

        start, end = "D0", "S0"
        all_nodes = set(df["from"]) | set(df["to"])
        if start not in all_nodes or end not in all_nodes:
            raise ValueError(f"{start}/{end} not found in mode data.")

        service = {
            str(r["task_node"]): float(r["service_time_min"])
            for _, r in task_df.iterrows()
        }
        tw_start = {
            str(r["task_node"]): float(r["time_window_start"])
            for _, r in task_df.iterrows()
        }
        tw_end = {
            str(r["task_node"]): float(r["time_window_end"])
            for _, r in task_df.iterrows()
        }
        recharge_rate = {
            str(r["station"]): float(r["recharge_rate"])
            for _, r in charging_df.iterrows()
        }

        travel_time = {
            (str(r["from"]), str(r["to"]), str(r["mode"])): float(r["time"])
            for _, r in df.iterrows()
        }
        travel_cost = {
            (str(r["from"]), str(r["to"]), str(r["mode"])): float(r["cost"])
            for _, r in df.iterrows()
        }
        energy = {
            (str(r["from"]), str(r["to"])): float(r["energy_consumed"])
            for _, r in ev_df.iterrows()
        }

        # Pickup nodes inherit physical station connections.
        pickup_of = {c: f"{c}_PU" for c in stations}
        nodes = sorted(all_nodes | set(pickup_of.values()) | {end})

        new_time = {}
        new_cost = {}
        new_energy = {}

        for c, c_pu in pickup_of.items():
            for j in nodes:
                for s in modes:
                    if (c, j, s) in travel_time:
                        new_time[(c_pu, j, s)] = travel_time[(c, j, s)]
                        new_cost[(c_pu, j, s)] = travel_cost.get((c, j, s), 0.0)
                if (c, j) in energy:
                    new_energy[(c_pu, j)] = energy[(c, j)]

            for i in nodes:
                for s in modes:
                    if (i, c, s) in travel_time:
                        new_time[(i, c_pu, s)] = travel_time[(i, c, s)]
                        new_cost[(i, c_pu, s)] = travel_cost.get((i, c, s), 0.0)
                if (i, c) in energy:
                    new_energy[(i, c_pu)] = energy[(i, c)]

        travel_time.update(new_time)
        travel_cost.update(new_cost)
        energy.update(new_energy)

        for c, c_pu in pickup_of.items():
            travel_time[(c, c_pu, pedestrian_mode)] = 0.0
            travel_cost[(c, c_pu, pedestrian_mode)] = 0.0

        # Remove invalid H1/H0 arcs.
        for key in list(travel_time.keys()):
            i, j, _s = key
            if i == end or j == start or i == j:
                travel_time.pop(key, None)
                travel_cost.pop(key, None)

        # H0 only EV departure, H1 only EV arrival.
        for key in list(travel_time.keys()):
            i, j, s = key
            if s != "EV" and (i == start or j == end):
                travel_time.pop(key, None)
                travel_cost.pop(key, None)

        return cls(
            tasks=tasks,
            stations=stations,
            pickup_of=pickup_of,
            modes=modes,
            pedestrian_mode=pedestrian_mode,
            start=start,
            end=end,
            B=B,
            b0=B,
            q_idle=float(q_idle),
            station_capacity=len(tasks),
            service=service,
            tw_start=tw_start,
            tw_end=tw_end,
            recharge_rate=recharge_rate,
            travel_time=travel_time,
            travel_cost=travel_cost,
            energy=energy,
        )


def _validate_frames(df, task_df, charging_df, ev_df):
    required = {
        "mode": {"from", "to", "mode", "time", "cost"},
        "task": {
            "task_node",
            "service_time_min",
            "time_window_start",
            "time_window_end",
        },
        "charge": {"station", "charge_capacity", "recharge_rate"},
        "ev": {"from", "to", "energy_consumed"},
    }

    frames = {
        "mode": df,
        "task": task_df,
        "charge": charging_df,
        "ev": ev_df,
    }

    errors = []
    for name, cols in required.items():
        miss = cols - set(frames[name].columns)
        if miss:
            errors.append(f"{name}: missing columns {sorted(miss)}")

    if errors:
        raise ValueError("\n".join(errors))

    if (charging_df["recharge_rate"].astype(float) <= 0).any():
        raise ValueError("All recharge_rate values must be positive.")

    if (
            task_df["time_window_end"].astype(float)
            < task_df["time_window_start"].astype(float)
    ).any():
        raise ValueError("Found task with tw_end < tw_start.")


# ============================================================================
# SOLUTION REPRESENTATION
# ============================================================================

@dataclass
class ChargeBlock:
    pos: int
    station: str
    k: int = 0
    modes: Optional[List[str]] = None
    charge_to: Optional[float] = None

    def copy(self) -> "ChargeBlock":
        return ChargeBlock(
            self.pos,
            self.station,
            self.k,
            None if self.modes is None else list(self.modes),
            self.charge_to,
        )

    def signature(self) -> Tuple:
        return (
            self.pos,
            self.station,
            self.k,
            tuple(self.modes) if self.modes else None,
            self.charge_to,
        )


@dataclass
class Solution:
    order: List[str]
    blocks: List[ChargeBlock] = field(default_factory=list)
    moves: List[Tuple[str, str, str]] = field(default_factory=list)

    completion_time: float = float("inf")
    arc_cost: float = float("inf")
    ell_total: float = float("inf")
    trip_cost: float = float("inf")

    struct_violation: int = 0
    unserved: Set[str] = field(default_factory=set)
    energy_violation: float = 0.0
    tw_lateness: float = 0.0

    arrival: Dict[str, float] = field(default_factory=dict)
    departure: Dict[str, float] = field(default_factory=dict)
    service_start: Dict[str, float] = field(default_factory=dict)
    battery: Dict[str, float] = field(default_factory=dict)
    task_wait: Dict[str, float] = field(default_factory=dict)
    task_lateness: Dict[str, float] = field(default_factory=dict)
    charge_duration: Dict[str, float] = field(default_factory=dict)
    pickup_wait: Dict[str, float] = field(default_factory=dict)
    ell: Dict[str, float] = field(default_factory=dict)
    station_uses: Dict[str, int] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)

    @property
    def feasible(self) -> bool:
        return (
                self.struct_violation == 0
                and not self.unserved
                and self.energy_violation <= EPS
                and self.tw_lateness <= EPS
        )

    def copy(self) -> "Solution":
        return deepcopy(self)

    def signature(self) -> Tuple:
        return (
            tuple(self.order),
            tuple(b.signature() for b in self.blocks),
        )


# ============================================================================
# BLOCK NORMALIZATION
# ============================================================================

def normalize_blocks(
        blocks: Sequence[ChargeBlock],
        n: int,
) -> List[ChargeBlock]:
    """
    Legal rule:
        next.pos >= prev.pos + prev.k + 1

    Therefore consecutive k=0 blocks at positions p and p+1 ARE legal.
    """
    out: List[ChargeBlock] = []

    for b in sorted(
            (b.copy() for b in blocks),
            key=lambda x: (x.pos, x.k),
    ):
        b.pos = max(0, min(int(b.pos), n))
        b.k = max(0, int(b.k))

        if b.pos + b.k > n:
            b.k = n - b.pos

        if out:
            prev = out[-1]
            min_pos = prev.pos + prev.k + 1
            if b.pos < min_pos:
                continue

        if b.modes is not None and len(b.modes) != b.k + 1:
            b.modes = None

        out.append(b)

    return out


# ============================================================================
# DECODER
# ============================================================================

class Decoder:
    def __init__(self, data: ProblemData):
        self.d = data

    def build_moves(
            self,
            order: List[str],
            blocks: List[ChargeBlock],
    ) -> List[Tuple[str, str, str]]:
        d = self.d
        moves = []

        blocks = sorted(blocks, key=lambda b: b.pos)
        bi = 0
        current = d.start
        i = 0
        n = len(order)

        while True:
            blk = (
                blocks[bi]
                if bi < len(blocks) and blocks[bi].pos == i
                else None
            )

            if blk is not None:
                bi += 1

                c = blk.station
                c_pu = d.pickup_of[c]

                moves.append((current, c, "EV"))

                chain = [c] + list(order[i:i + blk.k]) + [c_pu]

                for a in range(len(chain) - 1):
                    u, v = chain[a], chain[a + 1]

                    if blk.modes is not None and a < len(blk.modes):
                        mode = blk.modes[a]
                    elif blk.k == 0:
                        mode = d.pedestrian_mode
                    else:
                        mode = (
                                d.default_non_ev_mode(u, v)
                                or d.pedestrian_mode
                        )

                    moves.append((u, v, mode))

                current = c_pu
                i += blk.k
                continue

            if i >= n:
                break

            moves.append((current, order[i], "EV"))
            current = order[i]
            i += 1

        moves.append((current, d.end, "EV"))
        return moves

    def decode(
            self,
            order: List[str],
            blocks: Sequence[ChargeBlock],
    ) -> Solution:
        blocks = normalize_blocks(blocks, len(order))
        sol = Solution(order=list(order), blocks=blocks)
        sol.moves = self.build_moves(sol.order, sol.blocks)
        self.evaluate(sol)
        return sol

    def _forward_ev_energy(
            self,
            moves,
            start_idx: int,
    ) -> float:
        d = self.d
        req = 0.0

        for k in range(start_idx, len(moves)):
            u, v, mode = moves[k]

            if mode != "EV":
                break

            e = d.energy.get((u, v))
            if e is None:
                return float("inf")

            req += e

            if d.is_station(v) or v == d.end:
                break

        return req

    def evaluate(self, sol: Solution) -> Solution:
        d = self.d
        moves = sol.moves

        t_now = 0.0
        battery = float(d.b0)
        arc_cost = 0.0

        arrival = {d.start: 0.0}
        departure = {d.start: 0.0}
        s_start = {}
        bat = {d.start: float(d.b0)}
        task_wait = {}
        task_lateness = {}
        charge_dur = {}
        pick_wait = {}
        ell = {}

        struct = 0
        energy_viol = 0.0
        tw_late = 0.0
        notes = []
        visited = {}
        station_uses = {s: 0 for s in d.stations}

        drop_station = None
        drop_arrival = None
        drop_battery = None
        drop_block = None
        drop_count = 0

        task_set = set(d.tasks)
        expected = d.start

        if not moves:
            sol.struct_violation = 1
            return sol

        for idx, (u, v, mode) in enumerate(moves):
            if u != expected:
                struct += 1
                notes.append(
                    f"chain break @{idx}: expected {expected}, got {u}"
                )

            key = (u, v, mode)

            if key not in d.travel_time:
                struct += 1
                notes.append(f"undefined arc @{idx}: {u}->{v} ({mode})")
                tt, cc = 0.0, 0.0
            else:
                tt = float(d.travel_time[key])
                cc = float(d.travel_cost.get(key, 0.0))

            # Pickup departure / charging event.
            if mode == "EV" and d.is_pickup(u):
                if (
                        drop_station is None
                        or d.pickup_of.get(drop_station) != u
                ):
                    struct += 1
                    notes.append(
                        f"pickup without matching drop @{idx}: {u}"
                    )
                else:
                    c = drop_station
                    rate = float(d.recharge_rate[c])

                    a_c = float(drop_arrival)
                    b_c = float(drop_battery)
                    a_cpu = t_now

                    D = max(0.0, a_cpu - a_c)

                    delta_max = max(
                        0.0,
                        (d.B - b_c) / rate,
                    )

                    delta_floor = MIN_POSITIVE_CHARGE / rate

                    need = self._forward_ev_energy(moves, idx)

                    if math.isfinite(need):
                        if need > d.B + EPS:
                            energy_viol += need - d.B
                            notes.append(
                                f"{c}: next EV leg requires {need:.4f} > B"
                            )

                        delta_min = max(
                            0.0,
                            (min(need, d.B) - b_c) / rate,
                        )
                    else:
                        delta_min = delta_max

                    delta_min = max(delta_min, delta_floor)

                    if delta_min > delta_max + EPS:
                        energy_viol += (
                                               delta_min - delta_max
                                       ) * rate
                        delta = delta_max
                    else:
                        delta = min(
                            delta_max,
                            max(delta_min, D),
                        )

                        blk_target = (
                            drop_block.charge_to
                            if drop_block
                            else None
                        )

                        if blk_target is not None:
                            want = (
                                           float(blk_target) - b_c
                                   ) / rate
                            delta = min(
                                delta_max,
                                max(delta_min, want),
                            )

                    pw = max(0.0, delta - D)
                    el = max(0.0, D - delta)

                    t_now = a_c + delta + el
                    battery = min(
                        d.B,
                        b_c + rate * delta,
                    )

                    charge_dur[c] = (
                            charge_dur.get(c, 0.0) + delta
                    )
                    pick_wait[c] = (
                            pick_wait.get(c, 0.0) + pw
                    )
                    ell[c] = ell.get(c, 0.0) + el

                    arrival[u] = a_cpu
                    departure[u] = t_now
                    bat[u] = battery

                    drop_station = None
                    drop_arrival = None
                    drop_battery = None
                    drop_block = None

            # Grammar checks.
            if d.is_station(u) and mode == "EV":
                struct += 1
                notes.append(
                    f"EV departure from drop station forbidden @{idx}: {u}"
                )

            if d.is_station(v) and mode != "EV":
                struct += 1
                notes.append(
                    f"non-EV arrival to station forbidden @{idx}: {v}"
                )

            if d.is_pickup(v) and mode == "EV":
                struct += 1
                notes.append(
                    f"EV arrival to pickup forbidden @{idx}: {v}"
                )

            if d.is_pickup(u) and mode != "EV":
                struct += 1
                notes.append(
                    f"pickup must depart by EV @{idx}: {u}"
                )

            # Arc movement.
            if mode == "EV":
                e = d.energy.get((u, v))

                if e is None:
                    struct += 1
                    notes.append(
                        f"missing energy for EV arc @{idx}: {u}->{v}"
                    )
                    e = 0.0

                if e > battery + EPS:
                    energy_viol += e - battery

                battery = max(
                    0.0,
                    battery - float(e),
                )

            t_now += tt
            arc_cost += cc

            # Arrival node.
            if v in task_set:
                visited[v] = visited.get(v, 0) + 1

                a_t = t_now
                st = max(a_t, d.tw_start[v])
                late = max(0.0, st - d.tw_end[v])

                tw_late += late

                arrival[v] = a_t
                s_start[v] = st
                task_wait[v] = st - a_t
                task_lateness[v] = late

                t_now = st + d.service[v]

                departure[v] = t_now
                bat[v] = battery

            elif d.is_station(v):
                if drop_station is not None:
                    struct += 1
                    notes.append(
                        f"new drop before pickup @{idx}: {v}"
                    )

                drop_station = v
                drop_arrival = t_now
                drop_battery = battery

                drop_block = (
                    sol.blocks[drop_count]
                    if drop_count < len(sol.blocks)
                    else None
                )
                drop_count += 1

                arrival[v] = t_now
                departure[v] = t_now
                bat[v] = battery

                station_uses[v] = (
                        station_uses.get(v, 0) + 1
                )

            elif d.is_pickup(v):
                arrival[v] = t_now
                bat[v] = battery

            else:
                arrival[v] = t_now
                departure[v] = t_now
                bat[v] = battery

            expected = v

        if expected != d.end:
            struct += 1
            notes.append(
                f"route does not end at {d.end}: {expected}"
            )

        if drop_station is not None:
            struct += 1
            notes.append(
                f"EV left at station {drop_station}"
            )

        unserved = set(d.tasks) - set(visited)

        dup = sum(
            max(0, c - 1)
            for c in visited.values()
        )

        if dup:
            struct += dup
            notes.append(
                f"{dup} duplicate task visits"
            )

        for s, count in station_uses.items():
            if count > d.station_capacity:
                struct += count - d.station_capacity
                notes.append(
                    f"{s}: station clone capacity exceeded "
                    f"({count}>{d.station_capacity})"
                )

        sol.completion_time = float(t_now)
        sol.arc_cost = float(arc_cost)
        sol.ell_total = float(sum(ell.values()))
        sol.trip_cost = float(
            arc_cost + d.q_idle * sol.ell_total
        )

        sol.struct_violation = int(struct)
        sol.unserved = unserved
        sol.energy_violation = (
            0.0
            if energy_viol < EPS
            else float(energy_viol)
        )
        sol.tw_lateness = (
            0.0
            if tw_late < EPS
            else float(tw_late)
        )

        sol.arrival = arrival
        sol.departure = departure
        sol.service_start = s_start
        sol.battery = bat
        sol.task_wait = task_wait
        sol.task_lateness = task_lateness
        sol.charge_duration = charge_dur
        sol.pickup_wait = pick_wait
        sol.ell = ell
        sol.station_uses = station_uses
        sol.notes = notes

        return sol

    def evaluate_arc_list(
            self,
            arcs: List[Tuple[str, str, str]],
    ) -> Solution:
        sol = Solution(order=[], blocks=[])
        sol.moves = list(arcs)
        self.evaluate(sol)

        task_set = set(self.d.tasks)
        sol.order = [
            v
            for (_u, v, _m) in arcs
            if v in task_set
        ]

        return sol


# ============================================================================
# OBJECTIVE / SEARCH KEYS
# ============================================================================

def lex_key(s: Solution) -> Tuple[float, float]:
    if LEX_PRIMARY == "cost":
        return (
            float(s.trip_cost),
            float(s.completion_time),
        )

    return (
        float(s.completion_time),
        float(s.trip_cost),
    )


def violation_score(s: Solution) -> float:
    return (
            P_STRUCT * float(s.struct_violation)
            + P_UNSERVED * float(len(s.unserved))
            + P_ENERGY * float(s.energy_violation)
            + P_TW * float(s.tw_lateness)
    )


def search_key(s: Solution) -> Tuple:
    if s.feasible:
        return (0, 0.0) + lex_key(s)

    return (
        1,
        violation_score(s),
    ) + lex_key(s)


def better(
        a: Solution,
        b: Optional[Solution],
) -> bool:
    return (
            b is None
            or search_key(a) < search_key(b)
    )


def better_feasible(
        a: Solution,
        b: Optional[Solution],
) -> bool:
    if not a.feasible:
        return False

    if b is None:
        return True

    return lex_key(a) < lex_key(b)


def accept_sa(
        cand: Solution,
        cur: Solution,
        temp_obj: float,
        temp_viol: float,
) -> bool:
    """

    - infeasible -> feasible: always
    - feasible -> infeasible: never
    - infeasible <-> infeasible: relative violation deterioration
    - feasible <-> feasible: original lexicographic SA
    """
    if cand.feasible and not cur.feasible:
        return True

    if cur.feasible and not cand.feasible:
        return False

    if not cand.feasible:
        vc = violation_score(cand)
        vk = violation_score(cur)

        if vc <= vk + EPS:
            return True

        relative_delta = (
                                 vc - vk
                         ) / max(1.0, abs(vk))

        if temp_viol <= 1e-12:
            return False

        return (
                random.random()
                < math.exp(
            -relative_delta / temp_viol
        )
        )

    k1 = lex_key(cand)
    k2 = lex_key(cur)

    if k1[0] < k2[0] - EPS:
        return True

    if k1[0] > k2[0] + EPS:
        if temp_obj <= 1e-12:
            return False

        return (
                random.random()
                < math.exp(
            -(k1[0] - k2[0]) / temp_obj
        )
        )

    if k1[1] <= k2[1] + EPS:
        return True

    scale = (
            max(1.0, abs(k2[1]))
            / max(1.0, abs(k2[0]))
    )

    t2 = max(
        1e-12,
        temp_obj * scale,
    )

    return (
            random.random()
            < math.exp(
        -(k1[1] - k2[1]) / t2
    )
    )


# ============================================================================
# STRUCTURAL HELPERS
# ============================================================================

def shift_blocks_for_insert(
        blocks: Sequence[ChargeBlock],
        p: int,
        join_block_at_p: bool,
) -> List[ChargeBlock]:
    out = []

    for b in blocks:
        nb = b.copy()

        if b.pos > p:
            nb.pos += 1

        elif b.pos == p:
            if join_block_at_p:
                nb.k += 1
                nb.modes = None
                nb.charge_to = None
            else:
                nb.pos += 1

        elif b.pos + b.k > p:
            nb.k += 1
            nb.modes = None
            nb.charge_to = None

        out.append(nb)

    return out


def shift_blocks_for_removal(
        blocks: Sequence[ChargeBlock],
        removed_positions: Sequence[int],
) -> List[ChargeBlock]:
    rem = sorted(set(removed_positions))
    out = []

    for b in blocks:
        before = sum(
            1
            for r in rem
            if r < b.pos
        )

        inside = sum(
            1
            for r in rem
            if b.pos <= r < b.pos + b.k
        )

        nb = b.copy()
        nb.pos = b.pos - before
        nb.k = b.k - inside

        if inside:
            nb.modes = None
            nb.charge_to = None

        out.append(nb)

    return out


# ============================================================================
# INITIAL SOLUTION
# ============================================================================

def greedy_blocks_for_order(
        order: List[str],
        d: ProblemData,
) -> List[ChargeBlock]:
    blocks = []
    current = d.start
    battery = float(d.b0)

    i = 0
    n = len(order)

    uses = {s: 0 for s in d.stations}
    guard = 0

    def can_escape(
            node: str,
            bat_value: float,
            tasks_left: int,
    ) -> bool:
        station_ok = any(
            d.ev_arc_ok(node, c)
            and d.ev_energy(node, c) <= bat_value + EPS
            for c in d.stations
        )

        if tasks_left > 0:
            return station_ok

        return (
                station_ok
                or (
                        d.ev_arc_ok(node, d.end)
                        and d.ev_energy(node, d.end)
                        <= bat_value + EPS
                )
        )

    while i <= n and guard < 4 * (n + 2):
        guard += 1

        target = (
            order[i]
            if i < n
            else d.end
        )

        if (
                d.ev_arc_ok(current, target)
                and d.ev_energy(current, target)
                <= battery + EPS
        ):
            if i == n:
                return blocks

            after = (
                    battery
                    - d.ev_energy(current, target)
            )

            if can_escape(
                    target,
                    after,
                    n - (i + 1),
            ):
                battery = after
                current = target
                i += 1
                continue

        min_pos = (
            0
            if not blocks
            else (
                    blocks[-1].pos
                    + blocks[-1].k
                    + 1
            )
        )

        if i < min_pos:
            if i < n and blocks:
                last = blocks[-1]

                chain_tail = (
                    order[
                        last.pos + last.k - 1
                        ]
                    if last.k > 0
                    else last.station
                )

                c_pu = d.pickup_of[
                    last.station
                ]

                if (
                        d.non_ev_options(
                            chain_tail,
                            order[i],
                        )
                        and d.non_ev_options(
                    order[i],
                    c_pu,
                )
                ):
                    last.k += 1
                    last.modes = None
                    i += 1
                    continue

            return blocks

        best = None

        for c in d.stations:
            if uses[c] >= d.station_capacity:
                continue

            if not d.ev_arc_ok(current, c):
                continue

            if (
                    d.ev_energy(current, c)
                    > battery + EPS
            ):
                continue

            c_pu = d.pickup_of[c]

            if not d.ev_arc_ok(c_pu, target):
                continue

            if (
                    d.ev_energy(c_pu, target)
                    > d.B + EPS
            ):
                continue

            score = (
                    d.travel_time[
                        (current, c, "EV")
                    ]
                    + d.travel_time[
                        (c_pu, target, "EV")
                    ]
            )

            if best is None or score < best[0]:
                best = (score, c)

        if best is None:
            return blocks

        c = best[1]

        blocks.append(
            ChargeBlock(
                pos=i,
                station=c,
                k=0,
            )
        )

        uses[c] += 1
        battery = d.B
        current = d.pickup_of[c]

    return blocks


def initial_solution(
        dec: Decoder,
        random_trials: int = 50,
) -> Solution:
    d = dec.d
    cands = []

    deterministic_orders = [
        sorted(
            d.tasks,
            key=lambda t: (
                d.tw_end[t],
                d.tw_start[t],
            ),
        ),
        sorted(
            d.tasks,
            key=lambda t: (
                d.tw_start[t],
                d.tw_end[t],
            ),
        ),
        sorted(
            d.tasks,
            key=lambda t: (
                0.5 * (
                        d.tw_start[t]
                        + d.tw_end[t]
                ),
                d.tw_end[t],
            ),
        ),
    ]

    for o in deterministic_orders:
        cands.append(
            dec.decode(
                o,
                greedy_blocks_for_order(o, d),
            )
        )

    for _ in range(max(1, random_trials)):
        o = list(d.tasks)
        random.shuffle(o)

        blocks = greedy_blocks_for_order(
            o, d
        )

        # Mild block diversification only.
        for b in blocks:
            if random.random() < 0.25:
                b.k = random.choice(
                    (0, 0, 1, 2)
                )

        cands.append(
            dec.decode(o, blocks)
        )

    best = min(
        cands,
        key=search_key,
    )

    return improve_blocks(
        best,
        dec,
        max_new_blocks=24,
        pair_moves=False,
        pair_budget=0,
        add_pair_blocks=True,
        add_pair_budget=35,
        split_merge_budget=80,
        max_rounds=6,
    )


# ============================================================================
# LOCAL SEARCH
# ============================================================================

def improve_charge_levels(
        sol: Solution,
        dec: Decoder,
        *,
        quick: bool = False,
) -> Solution:
    d = dec.d
    best = sol

    levels = (
        [None, d.B]
        if quick
        else [
            None,
            d.B,
            0.90 * d.B,
            0.75 * d.B,
            0.60 * d.B,
            0.45 * d.B,
            0.30 * d.B,
        ]
    )

    for bi in range(len(best.blocks)):
        for lv in levels:
            nb = [
                x.copy()
                for x in best.blocks
            ]

            nb[bi].charge_to = lv

            cand = dec.decode(
                best.order,
                nb,
            )

            if better(cand, best):
                best = cand

    return best


def improve_charge_pairs(
        sol: Solution,
        dec: Decoder,
) -> Solution:
    d = dec.d
    best = sol

    levels = [
        None,
        d.B,
        0.90 * d.B,
        0.75 * d.B,
        0.60 * d.B,
        0.45 * d.B,
        0.30 * d.B,
    ]

    for i in range(
            len(best.blocks) - 1
    ):
        for lv1 in levels:
            for lv2 in levels:
                nb = [
                    x.copy()
                    for x in best.blocks
                ]

                nb[i].charge_to = lv1
                nb[i + 1].charge_to = lv2

                cand = dec.decode(
                    best.order,
                    nb,
                )

                if better(cand, best):
                    best = cand

    return best


def improve_modes(
        sol: Solution,
        dec: Decoder,
) -> Solution:
    d = dec.d
    best = sol

    def chain_of(
            sol_: Solution,
            bi: int,
    ) -> List[str]:
        b = sol_.blocks[bi]

        return (
                [b.station]
                + list(
            sol_.order[
            b.pos:b.pos + b.k
            ]
        )
                + [d.pickup_of[b.station]]
        )

    def modes_of(
            sol_: Solution,
            bi: int,
    ) -> List[str]:
        b = sol_.blocks[bi]

        if (
                b.modes is not None
                and len(b.modes) == b.k + 1
        ):
            return list(b.modes)

        ch = chain_of(sol_, bi)

        if b.k == 0:
            return [d.pedestrian_mode]

        return [
            (
                    d.default_non_ev_mode(
                        ch[a],
                        ch[a + 1],
                    )
                    or d.pedestrian_mode
            )
            for a in range(
                len(ch) - 1
            )
        ]

    bi = 0

    while bi < len(best.blocks):
        if best.blocks[bi].k == 0:
            bi += 1
            continue

        ai = 0

        while ai < best.blocks[bi].k + 1:
            ch = chain_of(best, bi)
            cur_modes = modes_of(best, bi)

            u, v = (
                ch[ai],
                ch[ai + 1],
            )

            for _t, _c, m in d.non_ev_options(
                    u, v
            ):
                if m == cur_modes[ai]:
                    continue

                nb = [
                    b.copy()
                    for b in best.blocks
                ]

                mm = list(cur_modes)
                mm[ai] = m
                nb[bi].modes = mm

                cand = dec.decode(
                    best.order,
                    nb,
                )

                if better(cand, best):
                    best = cand
                    cur_modes = mm

            ai += 1

        bi += 1

    return best


def improve_split_merge(
        sol: Solution,
        dec: Decoder,
        *,
        station_limit: Optional[int] = None,
        budget: int = 100,
) -> Solution:
    """Fast structural neighborhood for k=1 <-> two consecutive k=0 blocks.

    SPLIT is the critical Problem-10 move:
        [station -> task -> pickup]  (k=1)
    becomes
        [station -> pickup] -> task -> [station -> pickup]
    where the two physical station choices may differ.

    MERGE supplies the reverse move so the search is not one-way.
    """
    d = dec.d
    best = sol
    n = len(best.order)
    attempts = 0

    def station_candidates(preferred: Sequence[str]) -> List[str]:
        vals: List[str] = []
        for s in preferred:
            if s in d.stations and s not in vals:
                vals.append(s)
        rest = [s for s in d.stations if s not in vals]
        random.shuffle(rest)
        vals.extend(rest)
        if station_limit is not None:
            vals = vals[:max(1, station_limit)]
        return vals

    # ------------------------------------------------------------------
    # SPLIT k=1 -> k=0 + k=0
    # ------------------------------------------------------------------
    base_blocks = [b.copy() for b in best.blocks]
    split_indices = [i for i, b in enumerate(base_blocks) if b.k == 1]
    random.shuffle(split_indices)

    for bi in split_indices:
        b = base_blocks[bi]
        s1_list = station_candidates([b.station])
        s2_list = station_candidates([b.station])

        for s1 in s1_list:
            for s2 in s2_list:
                attempts += 1
                if attempts > budget:
                    break

                nb = [x.copy() for j, x in enumerate(base_blocks) if j != bi]
                nb.append(ChargeBlock(pos=b.pos, station=s1, k=0))
                nb.append(ChargeBlock(pos=b.pos + 1, station=s2, k=0))

                norm = normalize_blocks(nb, n)
                if len(norm) != len(base_blocks) + 1:
                    continue

                cand = dec.decode(best.order, norm)
                cand = improve_charge_levels(cand, dec, quick=True)

                if better(cand, best):
                    best = cand
                    return best

            if attempts > budget:
                break
        if attempts > budget:
            break

    # ------------------------------------------------------------------
    # MERGE adjacent k=0 + k=0 -> k=1
    # ------------------------------------------------------------------
    base_blocks = [b.copy() for b in best.blocks]
    adjacent = []
    for i in range(len(base_blocks) - 1):
        a, b = base_blocks[i], base_blocks[i + 1]
        if a.k == 0 and b.k == 0 and b.pos == a.pos + 1:
            adjacent.append((i, i + 1))

    random.shuffle(adjacent)

    for i, j in adjacent:
        a, b = base_blocks[i], base_blocks[j]
        stations = station_candidates([a.station, b.station])

        for st in stations:
            attempts += 1
            if attempts > budget:
                break

            nb = [x.copy() for z, x in enumerate(base_blocks) if z not in (i, j)]
            nb.append(ChargeBlock(pos=a.pos, station=st, k=1))

            norm = normalize_blocks(nb, n)
            if len(norm) != len(base_blocks) - 1:
                continue

            cand = dec.decode(best.order, norm)
            cand = improve_modes(cand, dec)
            cand = improve_charge_levels(cand, dec, quick=True)

            if better(cand, best):
                best = cand
                return best

        if attempts > budget:
            break

    return best


def improve_blocks(
        sol: Solution,
        dec: Decoder,
        *,
        max_new_blocks: int = 24,
        pair_moves: bool = False,
        pair_budget: int = 30,
        add_pair_blocks: bool = True,
        add_pair_budget: int = 40,
        split_merge_budget: int = 80,
        max_rounds: int = 8,
) -> Solution:
    """Fast block local search.

    The v8.1 version was too expensive because it nested wide block search,
    pair moves, pair insertion, mode search and pair-charge optimization.
    This version prioritizes the structurally important moves and keeps each call
    bounded.
    """
    d = dec.d
    best = sol

    for _round in range(max(1, max_rounds)):
        changed = False
        n = len(best.order)

        # 1) Critical split/merge neighborhood first.
        cand = improve_split_merge(
            best,
            dec,
            station_limit=min(5, max(1, len(d.stations))),
            budget=split_merge_budget,
        )
        if better(cand, best):
            best = cand
            changed = True
            continue

        # 2) Single existing-block edits: cheap bounded neighborhood.
        block_indices = list(range(len(best.blocks)))
        random.shuffle(block_indices)

        for bi in block_indices:
            b0 = best.blocks[bi]
            station_list = [b0.station] + [s for s in d.stations if s != b0.station]
            # current station first; shuffle the alternatives
            if len(station_list) > 1:
                tail = station_list[1:]
                random.shuffle(tail)
                station_list = [station_list[0]] + tail

            variants: List[List[ChargeBlock]] = []

            # Removal is useful especially for excessive charging.
            variants.append([
                b.copy()
                for j, b in enumerate(best.blocks)
                if j != bi
            ])

            for st in station_list[:min(5, len(station_list))]:
                for dk in (-1, 0, 1):
                    for dp in (-1, 0, 1):
                        if dk == 0 and dp == 0 and st == b0.station:
                            continue

                        nb = [b.copy() for b in best.blocks]
                        nb[bi].station = st
                        nb[bi].k = max(0, nb[bi].k + dk)
                        nb[bi].pos = max(0, min(n, nb[bi].pos + dp))
                        nb[bi].modes = None
                        nb[bi].charge_to = None
                        variants.append(nb)

            random.shuffle(variants)

            for v in variants:
                cand = dec.decode(best.order, v)

                if any(b.k >= 1 for b in cand.blocks):
                    cand = improve_modes(cand, dec)

                cand = improve_charge_levels(cand, dec, quick=True)

                if better(cand, best):
                    best = cand
                    changed = True
                    break

            if changed:
                break

        if changed:
            continue

        # 3) Add one block.  Every position remains legal candidate;
        # normalize_blocks decides legality.
        positions = list(range(n + 1))
        random.shuffle(positions)
        attempts = 0

        for p in positions:
            stations = list(d.stations)
            random.shuffle(stations)

            for st in stations[:min(5, len(stations))]:
                # k=0 first: Problem 10 needs many of these.
                for k in (0, 1):
                    if p + k > n:
                        continue

                    attempts += 1
                    if attempts > max_new_blocks:
                        break

                    nb = [b.copy() for b in best.blocks]
                    nb.append(ChargeBlock(pos=p, station=st, k=k))
                    norm = normalize_blocks(nb, n)

                    if len(norm) != len(best.blocks) + 1:
                        continue

                    cand = dec.decode(best.order, norm)
                    if k >= 1:
                        cand = improve_modes(cand, dec)
                    cand = improve_charge_levels(cand, dec, quick=True)

                    if better(cand, best):
                        best = cand
                        changed = True
                        break

                if changed or attempts > max_new_blocks:
                    break
            if changed or attempts > max_new_blocks:
                break

        if changed:
            continue

        # 4) Small joint insertion of two k=0 blocks. Kept, but tightly bounded.
        if add_pair_blocks:
            pos_pairs = [
                (p1, p2)
                for p1 in range(n + 1)
                for p2 in range(p1 + 1, n + 1)
            ]
            random.shuffle(pos_pairs)
            attempts = 0

            for p1, p2 in pos_pairs:
                s1s = list(d.stations)
                s2s = list(d.stations)
                random.shuffle(s1s)
                random.shuffle(s2s)

                for s1 in s1s[:min(4, len(s1s))]:
                    for s2 in s2s[:min(4, len(s2s))]:
                        attempts += 1
                        if attempts > add_pair_budget:
                            break

                        nb = [b.copy() for b in best.blocks]
                        nb.append(ChargeBlock(pos=p1, station=s1, k=0))
                        nb.append(ChargeBlock(pos=p2, station=s2, k=0))

                        norm = normalize_blocks(nb, n)
                        if len(norm) != len(best.blocks) + 2:
                            continue

                        cand = dec.decode(best.order, norm)
                        cand = improve_charge_levels(cand, dec, quick=True)

                        if better(cand, best):
                            best = cand
                            changed = True
                            break

                    if changed or attempts > add_pair_budget:
                        break
                if changed or attempts > add_pair_budget:
                    break

        if not changed:
            break

    # Cheap final polish only.  NO improve_charge_pairs here.
    best = improve_modes(best, dec)
    best = improve_charge_levels(best, dec, quick=True)
    return best


def fast_relocate_refine(
        sol: Solution,
        dec: Decoder,
        *,
        max_distance: int = 3,
        move_budget: int = 30,
        block_budget: int = 12,
        split_merge_budget: int = 30,
) -> Solution:
    """Bounded task-relocate search.

    Each task is moved only a few positions, which is exactly the sort of
    difference observed between the ALNS and Gurobi Problem-10 task orders.
    """
    best = sol
    n = len(best.order)

    if n < 2:
        return best

    moves = []
    for i in range(n):
        for delta in range(-max_distance, max_distance + 1):
            if delta == 0:
                continue
            j = i + delta
            if 0 <= j < n:
                moves.append((i, j))

    random.shuffle(moves)
    moves = moves[:max(1, move_budget)]

    for i, j in moves:
        base_order = list(best.order)
        base_blocks = [b.copy() for b in best.blocks]

        task = base_order[i]
        reduced = base_order[:i] + base_order[i + 1:]
        shifted = shift_blocks_for_removal(base_blocks, [i])

        # j is a target index in the original ordering. Convert after removal.
        insert_at = j if j < i else j
        insert_at = max(0, min(len(reduced), insert_at))

        new_order = list(reduced)
        new_order.insert(insert_at, task)
        new_blocks = shift_blocks_for_insert(
            shifted,
            insert_at,
            join_block_at_p=False,
        )

        cand = dec.decode(new_order, new_blocks)

        # Only a very small structural polish; do not launch the full v8.1
        # nested local search.
        cand = improve_blocks(
            cand,
            dec,
            max_new_blocks=block_budget,
            pair_moves=False,
            pair_budget=0,
            add_pair_blocks=True,
            add_pair_budget=block_budget,
            split_merge_budget=split_merge_budget,
            max_rounds=3,
        )

        if better(cand, best):
            best = cand
            # first improvement keeps this neighborhood fast
            return best

    return best


def deep_polish(
        sol: Solution,
        dec: Decoder,
        *,
        rounds: int = 2,
) -> Solution:
    """Expensive polishing reserved for new best feasible solutions."""
    best = sol

    for _ in range(max(1, rounds)):
        prev = best

        best = improve_split_merge(
            best,
            dec,
            station_limit=None,
            budget=250,
        )

        best = fast_relocate_refine(
            best,
            dec,
            max_distance=4,
            move_budget=80,
            block_budget=24,
            split_merge_budget=80,
        )

        best = improve_blocks(
            best,
            dec,
            max_new_blocks=40,
            pair_moves=False,
            pair_budget=0,
            add_pair_blocks=True,
            add_pair_budget=80,
            split_merge_budget=150,
            max_rounds=8,
        )

        best = improve_charge_levels(best, dec, quick=False)

        if len(best.blocks) >= 2:
            best = improve_charge_pairs(best, dec)

        if not better(best, prev):
            break

    return best


# ============================================================================
# DESTROY
# ============================================================================

@dataclass
class Partial:
    order: List[str]
    blocks: List[ChargeBlock]
    removed: List[str]


def _make_partial(
        sol: Solution,
        remove_idx: Sequence[int],
) -> Partial:
    idx = sorted(set(remove_idx))
    idx_set = set(idx)

    removed = [
        sol.order[i]
        for i in idx
    ]

    remaining = [
        t
        for i, t in enumerate(sol.order)
        if i not in idx_set
    ]

    blocks = shift_blocks_for_removal(
        sol.blocks,
        idx,
    )

    return Partial(
        remaining,
        normalize_blocks(
            blocks,
            len(remaining),
        ),
        removed,
    )


def destroy_random(
        sol: Solution,
        q: int,
        d: ProblemData,
) -> Partial:
    k = min(
        max(1, q),
        len(sol.order),
    )

    return _make_partial(
        sol,
        random.sample(
            range(len(sol.order)),
            k,
        ),
    )


def destroy_segment(
        sol: Solution,
        q: int,
        d: ProblemData,
) -> Partial:
    k = min(
        max(1, q),
        len(sol.order),
    )

    s = random.randint(
        0,
        len(sol.order) - k,
    )

    return _make_partial(
        sol,
        range(s, s + k),
    )


def destroy_shaw(
        sol: Solution,
        q: int,
        d: ProblemData,
) -> Partial:
    seed_i = random.randrange(
        len(sol.order)
    )
    seed = sol.order[seed_i]

    c0 = 0.5 * (
            d.tw_start[seed]
            + d.tw_end[seed]
    )
    w0 = (
            d.tw_end[seed]
            - d.tw_start[seed]
    )

    scored = []

    for i, t in enumerate(sol.order):
        c = 0.5 * (
                d.tw_start[t]
                + d.tw_end[t]
        )
        w = (
                d.tw_end[t]
                - d.tw_start[t]
        )

        scored.append((
            abs(c - c0)
            + 0.1 * abs(w - w0),
            i,
        ))

    scored.sort()

    k = min(
        max(1, q),
        len(sol.order),
    )

    return _make_partial(
        sol,
        [
            i
            for _s, i
            in scored[:k]
        ],
    )


def destroy_charge(
        sol: Solution,
        q: int,
        d: ProblemData,
) -> Partial:
    if not sol.blocks:
        return destroy_random(
            sol, q, d
        )

    bidx = random.randrange(
        len(sol.blocks)
    )
    blk = sol.blocks[bidx]

    idx = list(
        range(
            blk.pos,
            min(
                len(sol.order),
                blk.pos + max(1, blk.k),
            ),
        )
    )

    if not idx:
        idx = [
            min(
                blk.pos,
                len(sol.order) - 1,
            )
        ]

    part = _make_partial(
        sol,
        idx,
    )

    # Remove the corresponding normalized block if still present.
    if bidx < len(part.blocks):
        part.blocks = [
            b
            for j, b in enumerate(part.blocks)
            if j != bidx
        ]

    part.blocks = normalize_blocks(
        part.blocks,
        len(part.order),
    )

    return part


def destroy_tw_critical(
        sol: Solution,
        q: int,
        d: ProblemData,
) -> Partial:
    """

    Prefer tasks currently late; otherwise tasks with the smallest
    remaining time-window slack.
    """
    scored = []

    for i, t in enumerate(sol.order):
        late = sol.task_lateness.get(
            t, 0.0
        )

        st = sol.service_start.get(
            t,
            sol.arrival.get(
                t,
                d.tw_start[t],
            ),
        )

        slack = (
                d.tw_end[t]
                - st
        )

        # Lower score = more critical.
        score = (
                -10000.0 * late
                + slack
        )

        scored.append(
            (score, i)
        )

    scored.sort(
        key=lambda x: x[0]
    )

    k = min(
        max(1, q),
        len(sol.order),
    )

    chosen = [
        i
        for _score, i
        in scored[:k]
    ]

    return _make_partial(
        sol,
        chosen,
    )


DESTROY_OPS = [
    destroy_random,
    destroy_segment,
    destroy_shaw,
    destroy_charge,
    destroy_tw_critical,
]

DESTROY_NAMES = [
    "random",
    "segment",
    "shaw",
    "charge",
    "tw_critical",
]


# ============================================================================
# REPAIR
# ============================================================================

def _insert_options(
        dec: Decoder,
        order: List[str],
        blocks: List[ChargeBlock],
        task: str,
        *,
        station_limit: int = 4,
        position_limit: Optional[int] = None,
):
    d = dec.d
    n = len(order)

    positions = list(
        range(n + 1)
    )

    if (
            position_limit is not None
            and len(positions) > position_limit
    ):
        positions = random.sample(
            positions,
            position_limit,
        )

    stations = list(d.stations)
    random.shuffle(stations)

    stations = stations[
               :max(
                   1,
                   station_limit,
               )
               ]

    opts = []

    for p in positions:
        new_order = (
                order[:p]
                + [task]
                + order[p:]
        )

        # a) EV service.
        b1 = shift_blocks_for_insert(
            blocks,
            p,
            join_block_at_p=False,
        )
        opts.append(
            (new_order, b1)
        )

        # b) Join block starting at p.
        if any(
                b.pos == p
                for b in blocks
        ):
            b2 = shift_blocks_for_insert(
                blocks,
                p,
                join_block_at_p=True,
            )
            opts.append(
                (new_order, b2)
            )

        # c) New charging block.
        for st in stations:
            for k in (0, 1):
                nb = [
                    b.copy()
                    for b in b1
                ]

                nb.append(
                    ChargeBlock(
                        pos=p,
                        station=st,
                        k=k,
                    )
                )

                opts.append(
                    (new_order, nb)
                )

    scored = []

    for o, b in opts:
        cand = dec.decode(
            o, b
        )

        if any(
                x.k >= 1
                for x in cand.blocks
        ):
            cand = improve_modes(
                cand,
                dec,
            )

        scored.append((
            search_key(cand),
            o,
            cand.blocks,
            cand,
        ))

    scored.sort(
        key=lambda x: x[0]
    )

    return scored


def repair_greedy(
        part: Partial,
        dec: Decoder,
        cfg: "ALNSConfig",
) -> Solution:
    order = list(part.order)
    blocks = [
        b.copy()
        for b in part.blocks
    ]

    tasks = list(part.removed)
    random.shuffle(tasks)

    for t in tasks:
        opts = _insert_options(
            dec,
            order,
            blocks,
            t,
            station_limit=cfg.insert_station_limit,
            position_limit=cfg.insert_position_limit,
        )

        if not opts:
            order = order + [t]
        else:
            _k, order, blocks, _c = opts[0]

    return dec.decode(
        order,
        blocks,
    )


def _regret(
        k1: Tuple,
        k2: Tuple,
) -> float:
    if k1[0] != k2[0]:
        return 1e12

    if (
            k1[0] == 1
            and abs(k2[1] - k1[1]) > EPS
    ):
        return (
                k2[1] - k1[1]
        )

    if k2[2] > k1[2] + EPS:
        return (
                k2[2] - k1[2]
        )

    return max(
        0.0,
        k2[3] - k1[3],
    ) / max(
        1.0,
        abs(k1[3]),
    )


def repair_regret2(
        part: Partial,
        dec: Decoder,
        cfg: "ALNSConfig",
) -> Solution:
    order = list(part.order)
    blocks = [
        b.copy()
        for b in part.blocks
    ]
    pending = list(part.removed)

    while pending:
        chosen = None
        chosen_opts = None
        best_r = -1.0
        best_k = None

        for t in pending:
            opts = _insert_options(
                dec,
                order,
                blocks,
                t,
                station_limit=cfg.insert_station_limit,
                position_limit=cfg.insert_position_limit,
            )

            if not opts:
                continue

            r = (
                _regret(
                    opts[0][0],
                    opts[1][0],
                )
                if len(opts) > 1
                else 1e12
            )

            if (
                    r > best_r + EPS
                    or (
                    abs(r - best_r) <= EPS
                    and (
                            best_k is None
                            or opts[0][0] < best_k
                    )
            )
            ):
                chosen = t
                chosen_opts = opts
                best_r = r
                best_k = opts[0][0]

        if chosen is None:
            order = (
                    order
                    + [pending.pop(0)]
            )
            continue

        _k, order, blocks, _c = (
            chosen_opts[0]
        )

        pending.remove(chosen)

    return dec.decode(
        order,
        blocks,
    )


def repair_random(
        part: Partial,
        dec: Decoder,
        cfg: "ALNSConfig",
) -> Solution:
    d = dec.d

    order = list(part.order)
    blocks = [
        b.copy()
        for b in part.blocks
    ]

    for t in part.removed:
        p = random.randint(
            0,
            len(order),
        )

        blocks = shift_blocks_for_insert(
            blocks,
            p,
            join_block_at_p=(
                    random.random() < 0.30
            ),
        )

        order = (
                order[:p]
                + [t]
                + order[p:]
        )

        if random.random() < 0.35:
            blocks.append(
                ChargeBlock(
                    pos=p,
                    station=random.choice(
                        d.stations
                    ),
                    k=random.choice(
                        (0, 0, 0, 1)
                    ),
                )
            )

    return dec.decode(
        order,
        blocks,
    )


REPAIR_OPS = [
    repair_greedy,
    repair_regret2,
    repair_random,
]

REPAIR_NAMES = [
    "greedy",
    "regret2",
    "random",
]


# ============================================================================
# ALNS
# ============================================================================

@dataclass
class ALNSConfig:
    max_iter: int = 10000
    max_time_sec: Optional[float] = None

    segment_length: int = 50
    reaction_factor: float = 0.20

    sigma_best: float = 10.0
    sigma_improve: float = 6.0
    sigma_accept: float = 2.0

    remove_ratio: float = 0.50
    min_remove: int = 1

    temp_w: float = 0.05
    final_temp_ratio: float = 1e-3

    viol_temp0: float = 0.15
    viol_final_temp_ratio: float = 0.05

    initial_random_trials: int = 50

    # Fast ordinary local search.
    block_polish: bool = True
    block_max_new: int = 18
    pair_budget: int = 0

    add_pair_blocks: bool = True
    add_pair_budget: int = 30
    split_merge_budget: int = 60
    block_max_rounds: int = 5

    # Fast bounded relocate.
    joint_local_search: bool = True
    joint_max_order_moves: Optional[int] = 20
    joint_max_passes: int = 1
    relocate_distance: int = 3

    insert_station_limit: int = 5
    insert_position_limit: Optional[int] = None

    # Expensive search only after a new feasible incumbent.
    deep_polish_new_best: bool = True
    deep_polish_rounds: int = 1

    no_improve_limit: Optional[int] = 2000
    verbose: bool = True


def config_for_instance(
        n_tasks: int,
        n_stations: int,
        *,
        max_time_sec: Optional[float] = None,
        verbose: bool = True,
) -> ALNSConfig:
    if n_tasks <= 6:
        return ALNSConfig(
            max_iter=4000,
            max_time_sec=max_time_sec,
            remove_ratio=0.45,
            initial_random_trials=35,
            block_max_new=24,
            add_pair_budget=35,
            split_merge_budget=70,
            block_max_rounds=6,
            joint_max_order_moves=30,
            joint_max_passes=1,
            insert_station_limit=max(3, n_stations),
            deep_polish_rounds=1,
            no_improve_limit=1000,
            verbose=verbose,
        )

    if n_tasks <= 10:
        return ALNSConfig(
            max_iter=12000,
            max_time_sec=max_time_sec,
            remove_ratio=0.50,
            initial_random_trials=55,
            block_max_new=18,
            pair_budget=0,
            add_pair_blocks=True,
            add_pair_budget=30,
            split_merge_budget=70,
            block_max_rounds=5,
            joint_local_search=True,
            joint_max_order_moves=22,
            joint_max_passes=1,
            relocate_distance=3,
            insert_station_limit=max(3, min(5, n_stations)),
            insert_position_limit=None,
            viol_temp0=0.15,
            viol_final_temp_ratio=0.05,
            deep_polish_new_best=True,
            deep_polish_rounds=1,
            no_improve_limit=2500,
            verbose=verbose,
        )

    return ALNSConfig(
        max_iter=15000,
        max_time_sec=max_time_sec,
        remove_ratio=0.45,
        initial_random_trials=50,
        block_max_new=12,
        pair_budget=0,
        add_pair_blocks=True,
        add_pair_budget=20,
        split_merge_budget=40,
        block_max_rounds=4,
        joint_max_order_moves=14,
        joint_max_passes=1,
        relocate_distance=2,
        insert_station_limit=3,
        insert_position_limit=12,
        deep_polish_new_best=True,
        deep_polish_rounds=1,
        no_improve_limit=3000,
        verbose=verbose,
    )


def _choose_q(
        n: int,
        cfg: ALNSConfig,
) -> int:
    if n <= 1:
        return 1

    lo = min(
        max(1, cfg.min_remove),
        n - 1,
    )

    hi = min(
        n - 1,
        max(
            lo,
            int(
                math.ceil(
                    cfg.remove_ratio * n
                )
            ),
        ),
    )

    return random.randint(
        lo, hi
    )


def _pick(weights) -> int:
    return random.choices(
        range(len(weights)),
        weights=weights,
        k=1,
    )[0]


def _update(
        weights,
        scores,
        counts,
        rho,
):
    return [
        max(
            0.1,
            (
                    (1 - rho) * w
                    + rho * (s / c)
            )
            if c
            else w,
        )
        for w, s, c
        in zip(
            weights,
            scores,
            counts,
        )
    ]


def alns_search(
        dec: Decoder,
        cfg: ALNSConfig,
) -> Solution:
    current = initial_solution(
        dec,
        cfg.initial_random_trials,
    )

    # Initial solution may already be heavily polished.
    # One cheap split/merge pass is useful before ALNS starts.
    current = improve_split_merge(
        current,
        dec,
        station_limit=min(5, max(1, len(dec.d.stations))),
        budget=cfg.split_merge_budget,
    )

    best_feas = (
        current.copy()
        if current.feasible
        else None
    )
    best_any = current.copy()

    # Deep-polish an initially feasible solution once.
    if best_feas is not None and cfg.deep_polish_new_best:
        polished = deep_polish(
            best_feas,
            dec,
            rounds=cfg.deep_polish_rounds,
        )
        if better_feasible(polished, best_feas):
            best_feas = polished.copy()
            current = polished.copy()
            best_any = polished.copy()

    ref = max(1.0, lex_key(current)[0])
    t0 = max(
        1e-6,
        cfg.temp_w * ref / math.log(2.0),
    )

    alpha_obj = (
            cfg.final_temp_ratio
            ** (1.0 / max(1, cfg.max_iter))
    )
    alpha_viol = (
            cfg.viol_final_temp_ratio
            ** (1.0 / max(1, cfg.max_iter))
    )

    temp_obj = t0
    temp_viol = max(1e-6, cfg.viol_temp0)

    dw = [1.0] * len(DESTROY_OPS)
    rw = [1.0] * len(REPAIR_OPS)

    ds = [0.0] * len(dw)
    rs = [0.0] * len(rw)
    dc = [0] * len(dw)
    rc = [0] * len(rw)

    start = pytime.time()
    since_best = 0

    if cfg.verbose:
        print(
            f"[v8.4] init "
            f"feasible={current.feasible} "
            f"V={violation_score(current):.3f} "
            f"TW={current.tw_lateness:.3f} "
            f"E={current.energy_violation:.3f} "
            f"T={current.completion_time:.3f} "
            f"C={current.trip_cost:.3f} "
            f"blocks={len(current.blocks)} "
            f"lex={LEX_PRIMARY} "
            f"Tobj0={temp_obj:.3f} "
            f"Tviol0={temp_viol:.3f}"
        )

    for it in range(cfg.max_iter):
        if (
                cfg.max_time_sec is not None
                and pytime.time() - start >= cfg.max_time_sec
        ):
            break

        di = _pick(dw)
        ri = _pick(rw)
        q = _choose_q(len(current.order), cfg)

        part = DESTROY_OPS[di](
            current,
            q,
            dec.d,
        )

        cand = REPAIR_OPS[ri](
            part,
            dec,
            cfg,
        )

        # Cheap structure-first polishing.
        if cfg.block_polish:
            cand = improve_blocks(
                cand,
                dec,
                max_new_blocks=cfg.block_max_new,
                pair_moves=False,
                pair_budget=0,
                add_pair_blocks=cfg.add_pair_blocks,
                add_pair_budget=cfg.add_pair_budget,
                split_merge_budget=cfg.split_merge_budget,
                max_rounds=cfg.block_max_rounds,
            )

        # Bounded relocate rather than old exhaustive joint_refine.
        if cfg.joint_local_search:
            cand = fast_relocate_refine(
                cand,
                dec,
                max_distance=cfg.relocate_distance,
                move_budget=(
                    20
                    if cfg.joint_max_order_moves is None
                    else cfg.joint_max_order_moves
                ),
                block_budget=max(8, cfg.block_max_new // 2),
                split_merge_budget=max(20, cfg.split_merge_budget // 2),
            )

        accepted = accept_sa(
            cand,
            current,
            temp_obj,
            temp_viol,
        )

        reward = 0.0
        improved = False

        if accepted:
            if better(cand, current):
                reward = cfg.sigma_improve
            else:
                reward = cfg.sigma_accept
            current = cand.copy()

        # -------------------------------------------------------------
        # New best feasible:
        # only HERE do we spend time on pair-charge and deeper search.
        # -------------------------------------------------------------
        if better_feasible(cand, best_feas):
            candidate_best = cand

            if cfg.deep_polish_new_best:
                candidate_best = deep_polish(
                    candidate_best,
                    dec,
                    rounds=cfg.deep_polish_rounds,
                )

            if better_feasible(candidate_best, best_feas):
                best_feas = candidate_best.copy()
                improved = True
                reward = cfg.sigma_best

                # Keep the search near the newly polished incumbent.
                if better(candidate_best, current):
                    current = candidate_best.copy()

                if cfg.verbose:
                    print(
                        f"[v8.4] NEW FEASIBLE/BEST "
                        f"it={it + 1} "
                        f"T={candidate_best.completion_time:.3f} "
                        f"C={candidate_best.trip_cost:.6f} "
                        f"blocks={len(candidate_best.blocks)} "
                        f"order={' -> '.join(candidate_best.order)}"
                    )

        if better(cand, best_any):
            best_any = cand.copy()
            if best_feas is None:
                improved = True
            reward = max(reward, cfg.sigma_best)

        if best_feas is not None and better(best_feas, best_any):
            best_any = best_feas.copy()

        since_best = 0 if improved else since_best + 1

        ds[di] += reward
        rs[ri] += reward
        dc[di] += 1
        rc[ri] += 1

        if (it + 1) % cfg.segment_length == 0:
            dw = _update(
                dw, ds, dc, cfg.reaction_factor
            )
            rw = _update(
                rw, rs, rc, cfg.reaction_factor
            )
            ds = [0.0] * len(dw)
            rs = [0.0] * len(rw)
            dc = [0] * len(dw)
            rc = [0] * len(rw)

        temp_obj *= alpha_obj
        temp_viol *= alpha_viol

        if (
                cfg.verbose
                and (
                it == 0
                or (it + 1) % 50 == 0
        )
        ):
            bf = best_feas
            best_text = (
                "-"
                if bf is None
                else (
                    f"(T={bf.completion_time:.2f},"
                    f"C={bf.trip_cost:.2f},"
                    f"B={len(bf.blocks)})"
                )
            )

            print(
                f"[v8.4] it={it + 1:5d} "
                f"curF={current.feasible} "
                f"V={violation_score(current):.2f} "
                f"TW={current.tw_lateness:.3f} "
                f"E={current.energy_violation:.3f} "
                f"cur=(T={current.completion_time:.2f},"
                f"C={current.trip_cost:.2f},"
                f"B={len(current.blocks)}) "
                f"best={best_text} "
                f"Tobj={temp_obj:.3f} "
                f"Tv={temp_viol:.4f} "
                f"d={DESTROY_NAMES[di]} "
                f"r={REPAIR_NAMES[ri]} "
                f"q={q} "
                f"acc={accepted}"
            )

        # Never stop before first feasible solution.
        if (
                best_feas is not None
                and cfg.no_improve_limit
                and since_best >= cfg.no_improve_limit
        ):
            if cfg.verbose:
                print(
                    f"[v8.4] stopped: "
                    f"{since_best} iterations "
                    f"without best-feasible improvement"
                )
            break

    result = (
        best_feas
        if best_feas is not None
        else best_any
    )

    # One final deep polish is affordable and deterministic enough to be useful.
    if result.feasible:
        final_polished = deep_polish(
            result,
            dec,
            rounds=max(1, cfg.deep_polish_rounds),
        )
        if better_feasible(final_polished, result):
            result = final_polished

    if cfg.verbose:
        print(
            f"[v8.4] finished "
            f"runtime={pytime.time() - start:.2f}s "
            f"feasible={result.feasible} "
            f"TW={result.tw_lateness:.6f} "
            f"E={result.energy_violation:.6f} "
            f"T={result.completion_time:.6f} "
            f"C={result.trip_cost:.6f} "
            f"blocks={len(result.blocks)}"
        )

    return result


# ============================================================================
# REPORTING
# ============================================================================

def print_solution(
        sol: Solution,
        d: ProblemData,
):
    line = "=" * 100

    print("\n" + line)
    print(
        f"ALNS v8.4 SOLUTION "
        f"(lex primary: {LEX_PRIMARY})"
    )
    print(line)

    print(
        f"Feasible                    : "
        f"{'YES' if sol.feasible else 'NO'}"
    )
    print(
        f"a[S0] completion time       : "
        f"{sol.completion_time:.6f}"
    )
    print(
        f"Arc cost                    : "
        f"{sol.arc_cost:.6f}"
    )
    print(
        f"Post-charge idle cost       : "
        f"{d.q_idle * sol.ell_total:.6f}"
    )
    print(
        f"Total trip cost             : "
        f"{sol.trip_cost:.6f}"
    )
    print(
        f"TW lateness                 : "
        f"{sol.tw_lateness:.6f}"
    )
    print(
        f"Energy violation            : "
        f"{sol.energy_violation:.6f}"
    )
    print(
        f"Structural violation        : "
        f"{sol.struct_violation}"
    )
    print(
        f"Unserved                    : "
        f"{sorted(sol.unserved)}"
    )

    late_tasks = {
        k: round(v, 6)
        for k, v in sol.task_lateness.items()
        if v > EPS
    }

    print(
        f"Late tasks                  : "
        f"{late_tasks if late_tasks else 'none'}"
    )

    if sol.notes:
        print("Notes:")
        for note in sol.notes[:12]:
            print(f"   - {note}")

    print("\nTask order:")
    print(
        " -> ".join(sol.order)
    )

    print(
        "\nCharge blocks "
        "(pos, station, non-EV chain):"
    )

    if sol.blocks:
        for b in sol.blocks:
            served = sol.order[
                     b.pos:b.pos + b.k
                     ]

            print(
                f"   pos={b.pos:2d} "
                f"{b.station:>6} "
                f"k={b.k} "
                f"nonEV="
                f"{served if served else '(walk only)'} "
                f"charge_to={b.charge_to}"
            )
    else:
        print("   (none)")

    print("\nRoute:")

    for i, (u, v, m) in enumerate(
            sol.moves,
            1,
    ):
        tt = d.travel_time.get(
            (u, v, m),
            float("nan"),
        )

        cc = d.travel_cost.get(
            (u, v, m),
            0.0,
        )

        print(
            f"  {i:2d}. "
            f"{u:>8} -> {v:<8} "
            f"{m:<12} "
            f"t={tt:8.2f} "
            f"c={cc:8.2f}"
        )

    print("\nCharge durations:")
    print(
        "  "
        + (
            str({
                k: round(v, 4)
                for k, v
                in sol.charge_duration.items()
            })
            if sol.charge_duration
            else "none"
        )
    )

    print("Pickup waits:")
    print(
        "  "
        + (
                str({
                    k: round(v, 4)
                    for k, v
                    in sol.pickup_wait.items()
                    if v > EPS
                })
                or "none"
        )
    )

    print("ell:")
    print(
        "  "
        + (
                str({
                    k: round(v, 4)
                    for k, v
                    in sol.ell.items()
                    if v > EPS
                })
                or "none"
        )
    )

    print("Task waits:")
    print(
        "  "
        + (
                str({
                    k: round(v, 4)
                    for k, v
                    in sol.task_wait.items()
                    if v > EPS
                })
                or "none"
        )
    )

    print("Task lateness:")
    print(
        "  "
        + (
                str({
                    k: round(v, 4)
                    for k, v
                    in sol.task_lateness.items()
                    if v > EPS
                })
                or "none"
        )
    )

    print(line)


def save_report(
        sol: Solution,
        d: ProblemData,
        problem_id,
        tight,
        seed,
        runtime: float,
        output_dir: str = "results1",
) -> str:
    os.makedirs(
        output_dir,
        exist_ok=True,
    )

    path = os.path.join(
        output_dir,
        f"alns_v8_4_problem_time_{problem_id}_tight_{tight}.txt",
    )

    with open(
            path,
            "w",
            encoding="utf-8",
    ) as f:
        f.write(
            f"ALNS v8.4 | "
            f"PROBLEM={problem_id} | "
            f"TIGHT={tight} | "
            f"SEED={seed} | "
            f"LEX_PRIMARY={LEX_PRIMARY} | "
            f"RUNTIME={runtime:.3f}s\n"
        )

        f.write(
            f"FEASIBLE="
            f"{'YES' if sol.feasible else 'NO'}\n"
        )

        f.write(
            f"COMPLETION_TIME_a_S0="
            f"{sol.completion_time:.6f}\n"
        )

        f.write(
            f"ARC_COST="
            f"{sol.arc_cost:.6f}\n"
        )

        f.write(
            f"IDLE_COST="
            f"{d.q_idle * sol.ell_total:.6f}\n"
        )

        f.write(
            f"TOTAL_TRIP_COST="
            f"{sol.trip_cost:.6f}\n"
        )

        f.write(
            f"TW_LATENESS="
            f"{sol.tw_lateness:.6f} "
            f"ENERGY_VIOL="
            f"{sol.energy_violation:.6f} "
            f"STRUCT="
            f"{sol.struct_violation}\n"
        )

        f.write(
            "ORDER="
            + " -> ".join(sol.order)
            + "\n"
        )

        f.write(
            "BLOCKS="
            + repr([
                (
                    b.pos,
                    b.station,
                    b.k,
                    b.charge_to,
                )
                for b in sol.blocks
            ])
            + "\n"
        )

        f.write("ARCS:\n")

        for u, v, m in sol.moves:
            f.write(
                f"  {u} -> {v} ({m}) "
                f"t="
                f"{d.travel_time.get((u, v, m), float('nan')):.6f} "
                f"c="
                f"{d.travel_cost.get((u, v, m), 0.0):.6f}\n"
            )

        f.write(
            "CHARGE_DURATION="
            + repr(sol.charge_duration)
            + "\n"
        )

        f.write(
            "PICKUP_WAIT="
            + repr(sol.pickup_wait)
            + "\n"
        )

        f.write(
            "ELL="
            + repr(sol.ell)
            + "\n"
        )

        f.write(
            "TASK_WAIT="
            + repr(sol.task_wait)
            + "\n"
        )

        f.write(
            "TASK_LATENESS="
            + repr(sol.task_lateness)
            + "\n"
        )

        f.write(
            "ARRIVAL="
            + repr({
                k: round(v, 4)
                for k, v
                in sol.arrival.items()
            })
            + "\n"
        )

        f.write(
            "BATTERY="
            + repr({
                k: round(v, 4)
                for k, v
                in sol.battery.items()
            })
            + "\n"
        )

    return path


# ============================================================================
# SOLVE
# ============================================================================

def solve_instance(
        problem_id,
        tight: str,
        seed: int = 3,
        q_idle: float = 1.0,
        max_time_sec: Optional[float] = None,
        data_dir: str = ".",
        output_dir: str = "results",
        verbose: bool = True,
):
    random.seed(seed)

    data = ProblemData.from_csv(
        problem_id,
        tight,
        q_idle=q_idle,
        data_dir=data_dir,
    )

    dec = Decoder(data)

    cfg = config_for_instance(
        len(data.tasks),
        len(data.stations),
        max_time_sec=max_time_sec,
        verbose=verbose,
    )

    t0 = pytime.time()

    best = alns_search(
        dec,
        cfg,
    )

    runtime = (
            pytime.time()
            - t0
    )

    dec.evaluate(best)

    report_path = save_report(
        best,
        data,
        problem_id,
        tight,
        seed,
        runtime,
        output_dir=output_dir,
    )

    if verbose:
        print(f"Report saved: {report_path}")

    return (
        best,
        data,
        runtime,
    )


def run_batch(
        problem_ids: Sequence,
        tights: Sequence[str] = ("0.5", "1.0"),
        seed: int = 3,
        q_idle: float = 1.0,
        max_time_sec: Optional[float] = 600.0,
        data_dir: str = ".",
        output_dir: str = "results",
        summary_csv: str = "results/summary_v8_4.csv",
):
    rows = []

    for pid in problem_ids:
        for tg in tights:
            try:
                sol, data, rt = solve_instance(
                    pid,
                    tg,
                    seed=seed,
                    q_idle=q_idle,
                    max_time_sec=max_time_sec,
                    data_dir=data_dir,
                    output_dir=output_dir,
                    verbose=False,
                )

            except FileNotFoundError as exc:
                print(
                    f"[skip] problem {pid} "
                    f"tight {tg}: {exc}"
                )
                continue

            except Exception as exc:
                print(
                    f"[ERROR] problem {pid} "
                    f"tight {tg}: {exc}"
                )
                continue

            rows.append({
                "problem": pid,
                "tight": tg,
                "seed": seed,
                "tasks": len(data.tasks),
                "stations": len(data.stations),
                "feasible": (
                    "YES"
                    if sol.feasible
                    else "NO"
                ),
                "completion_time": round(
                    sol.completion_time,
                    6,
                ),
                "arc_cost": round(
                    sol.arc_cost,
                    6,
                ),
                "idle_cost": round(
                    data.q_idle
                    * sol.ell_total,
                    6,
                ),
                "trip_cost": round(
                    sol.trip_cost,
                    6,
                ),
                "tw_lateness": round(
                    sol.tw_lateness,
                    6,
                ),
                "energy_violation": round(
                    sol.energy_violation,
                    6,
                ),
                "blocks": len(
                    sol.blocks
                ),
                "runtime_sec": round(
                    rt,
                    2,
                ),
            })

            print(
                f"p{pid:<3} "
                f"tight={tg:<4} "
                f"feas={rows[-1]['feasible']:<3} "
                f"TW={sol.tw_lateness:9.4f} "
                f"T={sol.completion_time:11.4f} "
                f"C={sol.trip_cost:10.4f} "
                f"B={len(sol.blocks):2d} "
                f"{rt:7.1f}s"
            )

    if rows:
        os.makedirs(
            os.path.dirname(summary_csv) or ".",
            exist_ok=True,
        )

        pd.DataFrame(
            rows
        ).to_csv(
            summary_csv,
            index=False,
        )

        print(
            f"\nSummary saved: "
            f"{summary_csv}"
        )

    return rows


# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    # Change only these values for a single-instance run.
    PROBLEM_ID = 11
    TIGHT = "1.0"
    SEED = 3
    Q_IDLE = 1.0
    MAX_TIME_SEC = None

    DATA_DIR = "."
    OUTPUT_DIR = "results"

    #set_lex_primary("cost")
    set_lex_primary("time")
    best, data, runtime = solve_instance(
        PROBLEM_ID,
        TIGHT,
        seed=SEED,
        q_idle=Q_IDLE,
        max_time_sec=MAX_TIME_SEC,
        data_dir=DATA_DIR,
        output_dir=OUTPUT_DIR,
        verbose=True,
    )

    print_solution(best, data)
    print(f"\nRuntime: {runtime:.1f}s")
