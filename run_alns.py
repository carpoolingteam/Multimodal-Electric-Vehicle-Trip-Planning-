"""Reproduce the final ALNS benchmark experiments.

Run directly from PyCharm (edit the defaults below), or from the terminal:
    python run_alns.py --benchmark set2 --instances 6
    python run_alns.py --benchmark set1 --instances 5:0.5 5:1.0

Instance IDs refer to the CSV filenames, not necessarily the paper's
renumbered instance labels. Each run uses the published parameters.
"""

from __future__ import annotations

import argparse
import math
import time
import random
import traceback
import multiprocessing as mp
from pathlib import Path
from queue import Empty

import numpy as np
import pandas as pd
import alns

# Edit these defaults for a direct run in PyCharm.
BENCHMARK = "set2"
SELECTED_INSTANCES = [(6, "NA")]
SEEDS = list(range(3001, 3031))

# Fixed experimental protocol.
LEX_PRIMARY = "time"
MAX_ITER = 500
HARD_TIME_LIMIT_SEC = 3600.0
Q_IDLE = 1.0
BASE_DIR = Path(__file__).resolve().parent

FINAL_PARAMS = {
    "temp_w": 0.15,
    "reaction_factor": 0.10,
    "viol_temp0": 0.05,
    "remove_ratio": 0.75,
}

FIXED_PARAMS = {
    "segment_length": 50,
    "sigma_best": 15.0,
    "sigma_improve": 8.0,
    "sigma_accept": 3.0,
    "final_temp_ratio": 1e-3,
    "viol_final_temp_ratio": 0.05,
    "min_remove": 2,
}


def instance_label(pid, tight):
    return f"ETSP-P{pid}" if tight == "NA" else f"Original-{pid} (gamma={tight})"


def get_output_paths(out_dir, pid, tight):
    stem = f"instance_{pid}" if tight == "NA" else f"instance_{pid}_gamma_{tight}"
    return out_dir / f"{stem}_raw.csv", out_dir / f"{stem}_summary.csv"


def first_existing(base_dir, candidates):
    for name in candidates:
        p = base_dir / name
        if p.exists():
            return p
    raise FileNotFoundError(
        f"None exists in {base_dir}: {candidates}"
    )


def load_problem(pid, tight, data_dir):
    if tight != "NA":
        return alns.ProblemData.from_csv(
            pid, tight, q_idle=Q_IDLE, data_dir=str(data_dir)
        )

    mode_path = first_existing(
        data_dir,
        [f"mode_{pid}.csv", f"mode_{pid}_tight.csv"],
    )

    task_path = first_existing(
        data_dir,
        [
            f"tasks_{pid}.csv",
            f"task_{pid}.csv",
            f"tasks_{pid}_tight.csv",
        ],
    )

    charge_path = first_existing(
        data_dir,
        [
            f"charge_{pid}.csv",
            f"charging_{pid}.csv",
            f"charge_{pid}_tight.csv",
        ],
    )

    ev_path = first_existing(
        data_dir,
        [
            f"ev_consumption_{pid}.csv",
            f"ev_{pid}.csv",
            f"ev_consumption_{pid}_tight.csv",
        ],
    )

    return alns.ProblemData.from_frames(
        pd.read_csv(mode_path),
        pd.read_csv(task_path),
        pd.read_csv(charge_path),
        pd.read_csv(ev_path),
        q_idle=Q_IDLE,
    )


def make_cfg(data):
    cfg = alns.config_for_instance(
        len(data.tasks),
        len(data.stations),
        max_time_sec=None,
        verbose=False,
    )
    cfg.max_iter = MAX_ITER
    cfg.max_time_sec = None
    cfg.no_improve_limit = None
    cfg.verbose = False

    for k, v in FIXED_PARAMS.items():
        setattr(cfg, k, v)

    for k, v in FINAL_PARAMS.items():
        setattr(cfg, k, v)

    return cfg


def solution_snapshot(sol, pid, tight, seed, iteration, elapsed_search_sec):
    primary, secondary = alns.lex_key(sol)

    return {
        "objective_order": LEX_PRIMARY,
        "experiment": "FINAL_30RUN_HARD3600",
        "problem": instance_label(pid, tight),
        "benchmark": "set2" if tight == "NA" else "set1",
        "problem_id": int(pid),
        "tight": str(tight),
        "seed": int(seed),
        "max_iter": int(MAX_ITER),
        "hard_time_limit_sec": float(HARD_TIME_LIMIT_SEC),

        "temp_w": float(FINAL_PARAMS["temp_w"]),
        "reaction_factor": float(FINAL_PARAMS["reaction_factor"]),
        "viol_temp0": float(FINAL_PARAMS["viol_temp0"]),
        "remove_ratio": float(FINAL_PARAMS["remove_ratio"]),

        "segment_length": int(FIXED_PARAMS["segment_length"]),
        "sigma_best": float(FIXED_PARAMS["sigma_best"]),
        "sigma_improve": float(FIXED_PARAMS["sigma_improve"]),
        "sigma_accept": float(FIXED_PARAMS["sigma_accept"]),
        "final_temp_ratio": float(FIXED_PARAMS["final_temp_ratio"]),
        "viol_final_temp_ratio": float(FIXED_PARAMS["viol_final_temp_ratio"]),
        "min_remove": int(FIXED_PARAMS["min_remove"]),

        "feasible": int(sol.feasible),
        "primary": float(primary),
        "secondary": float(secondary),
        "completion_time": float(sol.completion_time),
        "trip_cost": float(sol.trip_cost),
        "violation": float(alns.violation_score(sol)),
        "tw_lateness": float(sol.tw_lateness),
        "energy_violation": float(sol.energy_violation),
        "struct_violation": int(sol.struct_violation),
        "unserved_count": int(len(sol.unserved)),
        "blocks": int(len(sol.blocks)),

        "iteration_reached": int(iteration),
        "snapshot_search_sec": float(elapsed_search_sec),
    }


def alns_search_hard_worker(dec, cfg, pid, tight, seed, msg_queue, start_event):
    search_start = time.perf_counter()
    start_event.set()

    def elapsed():
        return time.perf_counter() - search_start

    def send_snapshot(sol, iteration, label):
        try:
            msg_queue.put({
                "type": "snapshot",
                "label": label,
                "payload": solution_snapshot(
                    sol, pid, tight, seed, iteration, elapsed()
                ),
            })
        except Exception:
            pass

    current = alns.initial_solution(
        dec,
        cfg.initial_random_trials,
    )

    send_snapshot(current, 0, "initial")

    current = alns.improve_split_merge(
        current,
        dec,
        station_limit=min(5, max(1, len(dec.d.stations))),
        budget=cfg.split_merge_budget,
    )

    best_feas = current.copy() if current.feasible else None
    best_any = current.copy()

    send_snapshot(
        best_feas if best_feas is not None else best_any,
        0,
        "after_initial_split_merge",
    )

    if best_feas is not None and cfg.deep_polish_new_best:
        send_snapshot(best_feas, 0, "pre_initial_deep_polish")

        polished = alns.deep_polish(
            best_feas,
            dec,
            rounds=cfg.deep_polish_rounds,
        )

        if alns.better_feasible(polished, best_feas):
            best_feas = polished.copy()
            current = polished.copy()
            best_any = polished.copy()
            send_snapshot(best_feas, 0, "post_initial_deep_polish")

    ref = max(1.0, alns.lex_key(current)[0])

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

    dw = [1.0] * len(alns.DESTROY_OPS)
    rw = [1.0] * len(alns.REPAIR_OPS)

    ds = [0.0] * len(dw)
    rs = [0.0] * len(rw)
    dc = [0] * len(dw)
    rc = [0] * len(rw)

    since_best = 0
    iterations_done = 0
    stop_reason = "max_iter"

    for it in range(cfg.max_iter):

        if elapsed() >= HARD_TIME_LIMIT_SEC:
            stop_reason = "time_limit"
            break

        iterations_done = it + 1

        di = alns._pick(dw)
        ri = alns._pick(rw)
        q = alns._choose_q(len(current.order), cfg)

        part = alns.DESTROY_OPS[di](
            current,
            q,
            dec.d,
        )

        cand = alns.REPAIR_OPS[ri](
            part,
            dec,
            cfg,
        )

        if cfg.block_polish:
            cand = alns.improve_blocks(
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

        if cfg.joint_local_search:
            cand = alns.fast_relocate_refine(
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

        accepted = alns.accept_sa(
            cand,
            current,
            temp_obj,
            temp_viol,
        )

        reward = 0.0
        improved = False

        if accepted:
            if alns.better(cand, current):
                reward = cfg.sigma_improve
            else:
                reward = cfg.sigma_accept

            current = cand.copy()

        if alns.better_feasible(cand, best_feas):

            send_snapshot(
                cand,
                it + 1,
                "new_feasible_pre_deep_polish",
            )

            candidate_best = cand

            if cfg.deep_polish_new_best:
                candidate_best = alns.deep_polish(
                    candidate_best,
                    dec,
                    rounds=cfg.deep_polish_rounds,
                )

            if alns.better_feasible(candidate_best, best_feas):
                best_feas = candidate_best.copy()
                improved = True
                reward = cfg.sigma_best

                send_snapshot(
                    best_feas,
                    it + 1,
                    "new_feasible_best",
                )

                if alns.better(candidate_best, current):
                    current = candidate_best.copy()

        if alns.better(cand, best_any):
            best_any = cand.copy()

            if best_feas is None:
                improved = True
                send_snapshot(
                    best_any,
                    it + 1,
                    "new_best_any",
                )

            reward = max(
                reward,
                cfg.sigma_best,
            )

        if best_feas is not None and alns.better(best_feas, best_any):
            best_any = best_feas.copy()

        since_best = 0 if improved else since_best + 1

        ds[di] += reward
        rs[ri] += reward
        dc[di] += 1
        rc[ri] += 1

        if (it + 1) % cfg.segment_length == 0:
            dw = alns._update(
                dw,
                ds,
                dc,
                cfg.reaction_factor,
            )

            rw = alns._update(
                rw,
                rs,
                rc,
                cfg.reaction_factor,
            )

            ds = [0.0] * len(dw)
            rs = [0.0] * len(rw)
            dc = [0] * len(dw)
            rc = [0] * len(rw)

        temp_obj *= alpha_obj
        temp_viol *= alpha_viol

        if (
            best_feas is not None
            and cfg.no_improve_limit
            and since_best >= cfg.no_improve_limit
        ):
            stop_reason = "no_improve_limit"
            break

    result = best_feas if best_feas is not None else best_any

    send_snapshot(
        result,
        iterations_done,
        "end_of_main_loop",
    )

    # Preserve original final deep-polish only if the search still has time.
    if result.feasible and elapsed() < HARD_TIME_LIMIT_SEC:
        send_snapshot(
            result,
            iterations_done,
            "pre_final_deep_polish",
        )

        final_polished = alns.deep_polish(
            result,
            dec,
            rounds=max(1, cfg.deep_polish_rounds),
        )

        if alns.better_feasible(final_polished, result):
            result = final_polished

            send_snapshot(
                result,
                iterations_done,
                "post_final_deep_polish",
            )

    search_runtime = elapsed()

    if search_runtime >= HARD_TIME_LIMIT_SEC:
        stop_reason = "time_limit"

    final_payload = solution_snapshot(
        result,
        pid,
        tight,
        seed,
        iterations_done,
        min(search_runtime, HARD_TIME_LIMIT_SEC),
    )

    msg_queue.put({
        "type": "final",
        "payload": final_payload,
        "iterations_done": int(iterations_done),
        "search_runtime_sec": float(search_runtime),
        "stop_reason": stop_reason,
    })


def worker_entry(pid, tight, seed, data_dir, msg_queue, start_event):
    try:
        random.seed(seed)
        np.random.seed(seed)

        alns.set_lex_primary(LEX_PRIMARY)

        # Data loading is OUTSIDE the 3600-second ALNS budget.
        data = load_problem(pid, tight, data_dir)

        dec = alns.Decoder(data)
        cfg = make_cfg(data)

        # ALNS search budget starts inside alns_search_hard_worker().
        alns_search_hard_worker(
            dec,
            cfg,
            pid,
            tight,
            seed,
            msg_queue,
            start_event,
        )

    except Exception:
        msg_queue.put({
            "type": "error",
            "traceback": traceback.format_exc(),
        })
        start_event.set()


def run_one_hard(pid, tight, seed, data_dir):
    ctx = mp.get_context("spawn")

    msg_queue = ctx.Queue()
    start_event = ctx.Event()

    proc = ctx.Process(
        target=worker_entry,
        args=(
            pid,
            tight,
            seed,
            data_dir,
            msg_queue,
            start_event,
        ),
    )

    proc.start()

    # Wait for data loading to finish and ALNS search to actually start.
    if not start_event.wait(timeout=300.0):
        proc.terminate()
        proc.join()
        raise RuntimeError(
            "Worker did not start ALNS search within 300 seconds."
        )

    parent_search_start = time.perf_counter()

    latest_snapshot = None
    final_message = None
    error_message = None
    hard_timeout = False

    while True:

        while True:
            try:
                msg = msg_queue.get_nowait()
            except Empty:
                break

            if msg.get("type") == "snapshot":
                latest_snapshot = msg["payload"]

            elif msg.get("type") == "final":
                final_message = msg
                latest_snapshot = msg["payload"]

            elif msg.get("type") == "error":
                error_message = msg["traceback"]

        if error_message:
            if proc.is_alive():
                proc.terminate()
            proc.join()
            raise RuntimeError(error_message)

        if not proc.is_alive():
            break

        elapsed_parent = (
            time.perf_counter()
            - parent_search_start
        )

        if elapsed_parent >= HARD_TIME_LIMIT_SEC:
            hard_timeout = True

            # TRUE HARD STOP at 3600 s.
            proc.terminate()
            proc.join(timeout=10.0)

            if proc.is_alive():
                proc.kill()
                proc.join()

            break

        time.sleep(0.05)

    while True:
        try:
            msg = msg_queue.get_nowait()
        except Empty:
            break

        if msg.get("type") == "snapshot":
            latest_snapshot = msg["payload"]

        elif msg.get("type") == "final":
            final_message = msg
            latest_snapshot = msg["payload"]

        elif msg.get("type") == "error":
            error_message = msg["traceback"]

    if error_message:
        raise RuntimeError(error_message)

    if latest_snapshot is None:
        raise RuntimeError(
            "No best-so-far snapshot was received before timeout."
        )

    if hard_timeout:
        official_runtime_sec = HARD_TIME_LIMIT_SEC
        stop_reason = "hard_time_limit"

    elif final_message is not None:
        official_runtime_sec = min(
            float(final_message["search_runtime_sec"]),
            HARD_TIME_LIMIT_SEC,
        )
        stop_reason = str(final_message["stop_reason"])

    else:
        official_runtime_sec = min(
            time.perf_counter() - parent_search_start,
            HARD_TIME_LIMIT_SEC,
        )
        stop_reason = "worker_finished"

    row = dict(latest_snapshot)

    row["runtime_sec"] = float(official_runtime_sec)
    row["runtime_min"] = float(official_runtime_sec / 60.0)
    row["stop_reason"] = stop_reason
    row["hard_timeout"] = int(hard_timeout)

    return row


def summarize_instance(df):
    f = df[df["feasible"].astype(int) == 1]

    return {
        "problem": str(df["problem"].iloc[0]),
        "benchmark": str(df["benchmark"].iloc[0]),
        "problem_id": int(df["problem_id"].iloc[0]),
        "tight": str(df["tight"].iloc[0]),
        "runs": int(len(df)),
        "feasible_runs": int(df["feasible"].sum()),
        "feasibility_rate": float(df["feasible"].mean()),
        "hard_timeout_runs": int(df["hard_timeout"].sum()),

        "mean_primary_feasible": (
            float(f["primary"].mean())
            if len(f)
            else np.nan
        ),

        "std_primary_feasible": (
            float(f["primary"].std(ddof=1))
            if len(f) > 1
            else 0.0
        ),

        "median_primary_feasible": (
            float(f["primary"].median())
            if len(f)
            else np.nan
        ),

        "best_primary_feasible": (
            float(f["primary"].min())
            if len(f)
            else np.nan
        ),

        "best_secondary_feasible": (
            float(f.sort_values(["primary", "secondary"]).iloc[0]["secondary"])
            if len(f) else np.nan
        ),

        "worst_primary_feasible": (
            float(f["primary"].max())
            if len(f)
            else np.nan
        ),

        "mean_secondary_feasible": (
            float(f["secondary"].mean())
            if len(f)
            else np.nan
        ),

        "std_secondary_feasible": (
            float(f["secondary"].std(ddof=1))
            if len(f) > 1
            else 0.0
        ),

        "mean_runtime_min": float(
            df["runtime_sec"].mean() / 60.0
        ),

        "std_runtime_min": (
            float(
                df["runtime_sec"].std(ddof=1) / 60.0
            )
            if len(df) > 1
            else 0.0
        ),

        "min_runtime_min": float(
            df["runtime_sec"].min() / 60.0
        ),

        "max_runtime_min": float(
            df["runtime_sec"].max() / 60.0
        ),

        "mean_iteration_reached": float(
            df["iteration_reached"].mean()
        ),
    }


def load_existing(raw_file):
    if not raw_file.exists():
        return pd.DataFrame()

    df = pd.read_csv(raw_file, dtype={"tight": str}, keep_default_na=False)

    return (
        df
        .drop_duplicates(
            subset=["seed"],
            keep="last",
        )
        .sort_values("seed")
        .reset_index(drop=True)
    )


def save_progress(rows, raw_file, summary_file):
    df = pd.DataFrame(rows)

    if len(df) == 0:
        return df

    df = (
        df
        .drop_duplicates(
            subset=["seed"],
            keep="last",
        )
        .sort_values("seed")
        .reset_index(drop=True)
    )

    # These writes happen AFTER the ALNS search, so they are not timed.
    df.to_csv(
        raw_file,
        index=False,
    )

    pd.DataFrame([
        summarize_instance(df)
    ]).to_csv(
        summary_file,
        index=False,
    )

    return df


def rebuild_combined_summary(out_dir):
    rows = []

    for pth in sorted(
        out_dir.glob(
            "instance_*_summary.csv"
        )
    ):
        try:
            x = pd.read_csv(pth)

            if len(x):
                rows.append(
                    x.iloc[0].to_dict()
                )

        except Exception as exc:
            raise RuntimeError(f"Cannot read summary {pth}") from exc

    if rows:
        pd.DataFrame(
            rows
        ).sort_values(
            [
                "problem_id",
                "tight",
            ]
        ).to_csv(
            out_dir / "combined_summary.csv",
            index=False,
        )


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", choices=("set1", "set2"), default=BENCHMARK)
    parser.add_argument("--instances", nargs="+", metavar="ID[:GAMMA]",
                        help="Set 1: e.g. 5:0.5 5:1.0; Set 2: e.g. 1 6 10")
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--data-dir", type=Path,
                        help="Default: script directory for set1; etsp/ for set2")
    parser.add_argument("--out-dir", type=Path,
                        help="Default: results/<benchmark> beside the script")
    args = parser.parse_args()
    if args.instances is None:
        if args.benchmark != BENCHMARK:
            parser.error("Specify --instances when changing benchmark.")
        args.instances = [
            str(pid) if gamma == "NA" else f"{pid}:{gamma}"
            for pid, gamma in SELECTED_INSTANCES
        ]
    selected = []
    for item in args.instances:
        pid, sep, gamma = item.partition(":")
        try:
            pid = int(pid)
            if pid < 1:
                raise ValueError()
        except ValueError:
            parser.error(f"Invalid instance ID: {item}")
        if args.benchmark == "set1":
            if not sep or gamma not in ("0.5", "1.0"):
                parser.error("Set 1 requires ID:0.5 or ID:1.0.")
        else:
            if sep:
                parser.error("Set 2 instance IDs do not take a gamma value.")
            gamma = "NA"
        if (pid, gamma) not in selected:
            selected.append((pid, gamma))
    args.instances = selected
    args.seeds = list(dict.fromkeys(args.seeds))
    if not args.instances or not args.seeds:
        parser.error("Select at least one instance and one seed.")
    if any(seed < 0 or seed >= 2**32 for seed in args.seeds):
        parser.error("Seeds must be within [0, 2**32).")
    args.data_dir = (args.data_dir or (
        BASE_DIR if args.benchmark == "set1" else BASE_DIR / "etsp"
    )).resolve()
    args.out_dir = (args.out_dir or BASE_DIR / "results" / args.benchmark).resolve()
    return args


def main():
    args = parse_args()
    alns.set_lex_primary(LEX_PRIMARY)
    if not args.data_dir.is_dir():
        raise FileNotFoundError(f"Data directory not found: {args.data_dir}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"ALNS | {args.benchmark} | {MAX_ITER} iterations or {HARD_TIME_LIMIT_SEC:g} s")
    print(f"Data: {args.data_dir}\nOutput: {args.out_dir}")
    print(f"Seeds: {args.seeds}")
    print("Timing excludes data loading and output writing.")
    for pid, tight in args.instances:
        label = instance_label(pid, tight)
        raw_file, summary_file = get_output_paths(args.out_dir, pid, tight)
        existing = load_existing(raw_file)
        if not existing.empty:
            # Prevent accidental mixing of benchmarks, settings or seed batches.
            expected = {"benchmark": args.benchmark, "problem_id": pid,
                        "tight": tight, "objective_order": LEX_PRIMARY,
                        "max_iter": MAX_ITER, "hard_time_limit_sec": HARD_TIME_LIMIT_SEC,
                        **FINAL_PARAMS, **FIXED_PARAMS}
            for key, value in expected.items():
                if key not in existing or not (existing[key] == value).all():
                    raise ValueError(f"Incompatible existing results: {raw_file} ({key}). "
                                     "Use a separate output directory.")
            if not set(existing["seed"]).issubset(args.seeds):
                raise ValueError(f"Existing results contain seeds outside the requested batch: {raw_file}. "
                                 "Use a separate output directory or include all existing seeds.")
        rows = existing.to_dict("records")
        completed = set(existing["seed"]) if not existing.empty else set()
        missing = [seed for seed in args.seeds if seed not in completed]
        print(f"\n{label}: {len(completed)}/{len(args.seeds)} runs completed")
        for seed in missing:
            try:
                print(f"START {label}, seed={seed}", flush=True)
                row = run_one_hard(pid, tight, seed, args.data_dir)
                rows.append(row)
                save_progress(rows, raw_file, summary_file)
                rebuild_combined_summary(args.out_dir)
                print(f"DONE seed={seed} | feasible={row['feasible']} | "
                      f"F1={row['completion_time']:.6f} | F2={row['trip_cost']:.6f} | "
                      f"runtime={row['runtime_sec']:.2f}s | stop={row['stop_reason']}")
            except Exception:
                with (args.out_dir / "errors.log").open("a", encoding="utf-8") as fh:
                    fh.write(f"\n{label}, seed={seed}\n{traceback.format_exc()}\n")
                raise
        save_progress(rows, raw_file, summary_file)
        rebuild_combined_summary(args.out_dir)
        print(pd.DataFrame([summarize_instance(pd.DataFrame(rows))]).to_string(index=False))
    print(f"\nCombined summary: {args.out_dir / 'combined_summary.csv'}")


if __name__ == "__main__":
    mp.freeze_support()
    main()
