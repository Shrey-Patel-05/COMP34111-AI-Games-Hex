"""Play a paired agent matchup from held-out Fusekipedia positions."""

# Run these from the repository root with the coursework Docker container running.
# Prepare the Fusekipedia positions once per checkout.
# docker exec -w /home/hex hex sh -c \
#   'test -f .cache/hex-experiment/positions.json || python3 -m experiments.hex_experiment prepare'
#
# Run the 48-game SpeedyHexZero JEPA vs regular HexZero JEPA benchmark.
# docker exec -w /home/hex hex python3 -m experiments.run_model_benchmark \
#   --out .cache/hex-experiment/jepa-paired

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
from hashlib import sha256
import json
import logging
from math import isfinite
import os
from pathlib import Path
from queue import SimpleQueue
from random import Random
from statistics import mean, median
from time import perf_counter

from experiments.azalea_benchmark import run as benchmark
from experiments.fusekipedia import PHASES
from experiments.hex_experiment import CACHE, load_samples, percentile, positive
from src.Colour import Colour


DEFAULT_MOVE_LIMIT = 2.0
DEFAULT_AGENTS = {
    "speedy-jepa": "experiments.model_benchmark_agents SpeedyJEPA",
    "regular-jepa": "experiments.model_benchmark_agents RegularJEPA",
}
JEPA_INPUTS = (
    Path("agents/HexZero/HexZeroAgent.py"),
    Path("agents/HexZero/model.py"),
    Path("agents/HexZero/swap_book_11x11.json"),
    Path("agents/HexZero/jepa_epoch4.pt"),
    Path("agents/SpeedyHexZero/SpeedyHexZeroAgent.py"),
    Path("agents/SpeedyHexZero/SpeedyHexZeroJEPAAgent.py"),
    Path("agents/SpeedyHexZero/model.py"),
    Path("agents/SpeedyHexZero/swap_book_11x11.json"),
    Path("agents/SpeedyHexZero/int8_calib_jepa_epoch4_11x11.json"),
)


def load_boards(positions, boards_per_phase):
    held_out = load_samples(positions, "final", None)
    groups = [[sample for sample in held_out if sample.phase == phase][:boards_per_phase]
              for phase in PHASES]
    if any(len(group) < boards_per_phase for group in groups):
        raise ValueError(f"Fewer than {boards_per_phase} held-out boards in a starting phase")
    return [sample for group in zip(*groups, strict=True) for sample in group]


def make_plan(args, agents, samples, cpus):
    sources = {
        Path("experiments/run_model_benchmark.py"),
        Path("experiments/azalea_benchmark/run.py"),
    }
    for spec in agents.values():
        module, _ = spec.split()
        source = Path(*module.split(".")).with_suffix(".py")
        if source.is_file():
            sources.add(source)
        if module == "experiments.model_benchmark_agents":
            sources.update(JEPA_INPUTS)
    return {
        "positions_sha256": sha256(args.positions.read_bytes()).hexdigest(),
        "boards": [sample.game_id for sample in samples],
        "agents": [{"name": name, "spec": spec} for name, spec in agents.items()],
        "source_checksums": {str(path): sha256(path.read_bytes()).hexdigest()
                             for path in sorted(sources)},
        "affinity": cpus,
        "seed": args.seed,
        "per_move_wall_limit_seconds": args.move_limit,
        "game_wall_limit_seconds_per_agent": benchmark.Game.MAXIMUM_TIME / 1e9,
    }


def play_pair(sample, seeds, schedule, completed, agents, move_limit):
    rows = []
    cpu = next(iter(os.sched_getaffinity(0)))
    for seats in schedule:
        key = f"{sample.game_id}/{seats[0]}-red"
        if key in completed:
            continue
        start = perf_counter()
        result = benchmark.play(sample, seats, seeds, agents=agents, move_limit=move_limit)
        rows.append({
            "key": key, "game_id": sample.game_id, "phase": sample.phase,
            "stones": sample.stones, "first_to_move": sample.to_move, "seats": seats,
            "seeds": seeds, "cpu": cpu, "elapsed_seconds": perf_counter() - start, **result,
        })
    return rows


def move_stats(rows, name):
    wall = [ns / 1e6 for row in rows for ns in row["moves_wall_ns"][name]]
    cpu = [ns / 1e6 for row in rows for ns in row["moves_cpu_ns"][name]]
    return {
        "moves": len(wall),
        "mean_ms": mean(wall) if wall else None,
        "median_ms": median(wall) if wall else None,
        "p95_ms": percentile(wall, .95),
        "max_ms": max(wall, default=None),
        "mean_cpu_ms": mean(cpu) if cpu else None,
        "total_move_seconds": sum(wall) / 1000,
        "mean_game_move_seconds": sum(wall) / 1000 / len(rows),
    }


def score(rows, names):
    wins = Counter(row["winner"] for row in rows)
    return {"games": len(rows), "wins": {name: wins[name] for name in names}}


def summarize(rows, samples, names):
    positions = []
    for sample in samples:
        games = [row for row in rows if row["game_id"] == sample.game_id]
        positions.append({
            "game_id": sample.game_id, "phase": sample.phase, "stones": sample.stones,
            "first_to_move": sample.to_move, "score": score(games, names),
            "games": [
                {
                    "red": row["seats"][0], "blue": row["seats"][1],
                    "winner": row["winner"], "end": row["end"],
                    "timings": {name: move_stats([row], name) for name in names},
                }
                for row in games
            ],
        })
    agents = {}
    for name in names:
        wins = [row for row in rows if row["winner"] == name]
        moves_first = sum(row["seats"][row["first_to_move"] == "B"] == name for row in wins)
        agents[name] = {
            "wins": len(wins),
            "timeouts": sum(row["end"] == "TIMEOUT" and row["winner"] != name for row in rows),
            "red": sum(row["seats"][0] == name for row in wins),
            "blue": sum(row["seats"][1] == name for row in wins),
            "moves_first": moves_first,
            "moves_second": len(wins) - moves_first,
            **move_stats(rows, name),
        }
    return {
        "games": len(rows),
        "end_reasons": dict(Counter(row["end"] for row in rows)),
        "agents": agents,
        "phases": {phase: score([row for row in rows if row["phase"] == phase], names)
                   for phase in PHASES},
        "positions": positions,
    }


def run_games(out, plan, samples, agents):
    plan_path = out / "plan.json"
    log = out / "games.jsonl"
    if plan_path.exists():
        if json.loads(plan_path.read_text()) != plan:
            raise ValueError("Existing results use a different run plan. Choose a new --out directory.")
    elif log.exists():
        raise ValueError("Existing game records have no run plan. Choose a new --out directory.")
    else:
        plan_path.write_text(json.dumps(plan, indent=2) + "\n")

    rows = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
    completed = {row["key"] for row in rows}
    names = tuple(agents)
    rng = Random(plan["seed"])
    total = 2 * len(samples)
    available = SimpleQueue()
    for cpu in plan["affinity"]:
        available.put(cpu)
    with ThreadPoolExecutor(
        max_workers=len(plan["affinity"]),
        initializer=lambda: os.sched_setaffinity(0, {available.get()}),
    ) as pool, log.open("a", buffering=1) as output:
        jobs = []
        for sample in samples:
            seeds = tuple(rng.getrandbits(31) for _ in Colour)
            schedule = [names, names[::-1]]
            rng.shuffle(schedule)
            jobs.append(pool.submit(
                play_pair, sample, seeds, schedule, completed,
                agents, plan["per_move_wall_limit_seconds"],
            ))
        for job in as_completed(jobs):
            for row in job.result():
                output.write(json.dumps(row) + "\n")
                rows.append(row)
                print(f"{len(rows)}/{total} {row['phase']} {row['key']} "
                      f"{row['winner']} {row['end']}", flush=True)

    if len(rows) != total or len({row["key"] for row in rows}) != total:
        raise RuntimeError(f"Expected {total} distinct game records")
    (out / "summary.json").write_text(json.dumps(summarize(rows, samples, names), indent=2) + "\n")
    print(f"Results saved to {out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--agent", action="append", nargs=3, metavar=("NAME", "MODULE", "CLASS"),
        help="specify twice for a custom pairing (default: Speedy JEPA vs regular JEPA)",
    )
    parser.add_argument("--positions", type=Path, default=CACHE / "positions.json")
    parser.add_argument("--boards-per-phase", type=positive, default=8)
    parser.add_argument("--seed", type=int, default=34111)
    parser.add_argument(
        "--move-limit", type=float, default=DEFAULT_MOVE_LIMIT,
        help="hard wall-clock deadline per move in seconds (default: %(default)s)",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not isfinite(args.move_limit) or args.move_limit <= 0:
        parser.error("--move-limit must be a finite positive number")
    agents = DEFAULT_AGENTS
    if args.agent is not None:
        agents = {name: f"{module} {cls}" for name, module, cls in args.agent}
        if len(args.agent) != 2 or len(agents) != 2:
            parser.error("pass --agent exactly twice with two distinct names")
    if not hasattr(os, "sched_getaffinity"):
        parser.error("run this benchmark inside the Linux coursework container")

    benchmark.logger.setLevel(logging.WARNING)
    os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                      NUMBA_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="")
    samples = load_boards(args.positions, args.boards_per_phase)
    cpus = sorted(os.sched_getaffinity(0))[:2]
    plan = make_plan(args, agents, samples, cpus)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / ".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_games(args.out, plan, samples, agents)


if __name__ == "__main__":
    main()
