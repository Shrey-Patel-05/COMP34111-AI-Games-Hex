"""Tune the hybrid's leaf score on the pilot split and evaluate it on held-out boards."""

import argparse
from collections import Counter
import fcntl
from importlib.metadata import version
import json
import logging
import os
from pathlib import Path
import platform
from random import Random
from statistics import mean
from tempfile import TemporaryDirectory

from agents.Baselines.WeightedHybridAgent import LEAF_WEIGHTS
from agents.QLearningAgent.QLearningAgent import ContinuationQLearningAgent
from experiments.fusekipedia import PHASES
from experiments.hex_experiment import CACHE, load_samples, logger, percentile
from src.Colour import Colour
from . import run as azalea
from .leaf_agents import TracedHybridAgent, TracedWeightedHybridAgent
from .prepare import CHECKPOINT, REVISION, SOURCE, digest


SEED = 34111
DEVELOPMENT_PER_PHASE = 3
FINAL_PER_PHASE = 8
FINAL_OPPONENTS = ("azalea", "q-learning", "old-hybrid")
AGENTS = {**azalea.AGENTS, "old-hybrid": TracedHybridAgent}


def sample_boards(path, split, per_phase):
    samples = load_samples(path, split, None)
    groups = [[sample for sample in samples if sample.phase == phase][:per_phase] for phase in PHASES]
    if any(len(group) != per_phase for group in groups):
        raise ValueError(f"Expected {per_phase} positions in each {split} phase")
    return [sample for board_set in zip(*groups, strict=True) for sample in board_set]


def board_seeds(samples):
    rng = Random(SEED)
    seeds = {}
    original_schedule = list(range(2 * len(azalea.MATCHUPS)))
    for sample in samples:
        seeds[sample.game_id] = tuple(rng.getrandbits(31) for _ in Colour)
        # Reproduce the seed stream used by the original 192-game run.
        rng.shuffle(original_schedule)
    return seeds


def game_stats(rows, agent):
    wins_by_phase = {}
    depth = {}
    for phase in (*PHASES, "all"):
        games = [row for row in rows if phase == "all" or row["phase"] == phase]
        wins_by_phase[phase] = {"games": len(games), "wins": sum(row["winner"] == agent for row in games)}
        search = [turn for row in games for turn in row["search"][agent] if turn["searched"]]
        completed = sum(turn["depth_two"] for turn in search)
        shortlisted = sum(turn["shortlisted"] for turn in search)
        depth[phase] = {"search_turns": len(search), "shortlisted": shortlisted, "depth_two": completed,
                        "depth_two_per_search_turn": completed / len(search) if search else None,
                        "depth_two_fraction": completed / shortlisted if shortlisted else None,
                        "turns_with_depth_three": sum(turn["depth_three"] > 0 for turn in search)}
    wall = [ns / 1e6 for row in rows for ns in row["moves_wall_ns"][agent]]
    cpu = [ns / 1e6 for row in rows for ns in row["moves_cpu_ns"][agent]]
    slots = [{"winner": row["winner"], "searched": str(move["q_slot"]["cell"]) in move["depth_two_scores"],
              "played": move["q_slot"]["cell"] == move["played"]}
             for row in rows for move in row["search"][agent] if move.get("q_slot")]
    games_with_play = [row for row in rows if any(t.get("q_slot") and t["q_slot"]["cell"] == t["played"]
                                                for t in row["search"][agent])]
    return {"wins": wins_by_phase, "depth": depth, "ends": Counter(row["end"] for row in rows),
            "q_slot": {"inserted": len(slots), "searched_depth_two": sum(t["searched"] for t in slots),
                       "played": sum(t["played"] for t in slots), "games_with_play": len(games_with_play),
                       "wins_with_play": sum(row["winner"] == agent for row in games_with_play)},
            "timeouts": sum(row["end"] == "TIMEOUT" and row["winner"] != agent for row in rows),
            "wall_ms": {"mean": mean(wall), "p95": percentile(wall, .95)},
            "cpu_ms": {"mean": mean(cpu), "p95": percentile(cpu, .95)}}


def play_game(sample, seats, seeds, contender, weight, mobility, *,
              agents=AGENTS, contender_type=TracedWeightedHybridAgent):
    with TemporaryDirectory(prefix="hex-leaf-") as directory:
        os.environ.update(HEX_LEAF_TRACE_DIR=directory, HEX_LEAF_WEIGHT=str(weight),
                          HEX_LEAF_MOBILITY=str(int(mobility)))
        result = azalea.play(sample, seats, seeds, agents={**agents, contender: contender_type})
        result["search"] = {}
        for colour, agent in zip(Colour, seats, strict=True):
            path = Path(directory) / f"{colour.name}.jsonl"
            result["search"][agent] = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
        return result


def save_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(path)


def record_plan(path, plan):
    if path.exists() and json.loads(path.read_text()) != plan:
        raise ValueError(f"Run configuration changed for {path.parent}")
    save_json(path, plan)


def run_stage(directory, samples, configurations, seeds, *, play=play_game):
    directory.mkdir(parents=True, exist_ok=True)
    record_plan(directory / "plan.json", {"boards": [s.game_id for s in samples],
                "configurations": configurations, "seeds": {key: list(value) for key, value in seeds.items()}})
    records_path = directory / "games.jsonl"
    rows = [json.loads(line) for line in records_path.read_text().splitlines()] if records_path.exists() else []
    completed = {row["key"] for row in rows}
    rng = Random(SEED)
    total = len(samples) * len(configurations) * 2
    with records_path.open("a", buffering=1) as output:
        for sample in samples:
            fixtures = []
            for config in configurations:
                pair = (config["name"], config["opponent"])
                fixtures.extend((config, seats) for seats in (pair, pair[::-1]))
            rng.shuffle(fixtures)
            for config, seats in fixtures:
                contender, opponent = config["name"], config["opponent"]
                matchup = f"{contender}/{opponent}"
                key = f"{sample.game_id}/{matchup}/{seats[0]}-red"
                if key in completed:
                    continue
                seed = seeds[sample.game_id]
                result = play(sample, seats, seed, contender, config["weight"], config["mobility"])
                row = {"key": key, "game_id": sample.game_id, "phase": sample.phase, "matchup": matchup,
                       "seats": seats, "seeds": seed, **result}
                output.write(json.dumps(row) + "\n")
                rows.append(row)
                print(f"{directory.name} {len(rows)}/{total} {key} {row['winner']} {row['end']}", flush=True)
    summary = {}
    for config in configurations:
        contender, opponent = config["name"], config["opponent"]
        matchup = f"{contender}/{opponent}"
        games = [row for row in rows if row["matchup"] == matchup]
        summary[matchup] = {agent: game_stats(games, agent) for agent in (contender, opponent)}
    save_json(directory / "summary.json", summary)
    return summary


def configuration(weight, mobility=False, *, opponent="azalea", name=None):
    label = f"lambda-{weight:g}" + ("-mobility" if mobility else "")
    return {"name": name or label, "weight": weight, "mobility": mobility, "opponent": opponent}


def selection_score(summary, config):
    name = config["name"]
    score = summary[f"{name}/azalea"][name]
    wins = score["wins"]
    return (wins["early"]["wins"] + wins["middle"]["wins"], wins["all"]["wins"],
            -score["timeouts"], score["depth"]["all"]["depth_two_per_search_turn"] or 0,
            -config["weight"], not config["mobility"])


def benchmark_runtime(positions):
    logger.setLevel(logging.WARNING)
    cpu = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {cpu})
    os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                      NUMBA_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="")
    sources = [path for folder in ("src", "agents/Baselines", "experiments/azalea_benchmark",
                                    str(SOURCE / "azalea"))
               for path in sorted(Path(folder).rglob("*.py"))]
    weights = ContinuationQLearningAgent.weights_path.relative_to(Path.cwd())
    sources.extend([weights, weights.with_name("QLearningAgent.py"), Path("experiments/fusekipedia.py"),
                    Path("experiments/hex_experiment.py")])
    return {"positions_sha256": digest(positions), "seed": SEED,
            "azalea_revision": REVISION, "azalea_checkpoint_sha256": digest(CHECKPOINT),
            "source_checksums": {str(path): digest(path) for path in sources},
            "cpu": cpu, "architecture": platform.machine(), "python": platform.python_version(),
            "package_versions": {name: version(name) for name in ("numpy", "torch", "numba", "llvmlite")},
            "search_seconds": TracedWeightedHybridAgent.MOVE_TIME_SECONDS,
            "move_limit_seconds": azalea.MOVE_LIMIT,
            "two_distance_cap": "twice the board size"}


def run(args):
    plan = benchmark_runtime(args.positions)
    development = sample_boards(args.positions, "pilot", DEVELOPMENT_PER_PHASE)
    final = sample_boards(args.positions, "final", FINAL_PER_PHASE)
    if {sample.game_id for sample in development} & {sample.game_id for sample in final}:
        raise ValueError("Development and final boards must be disjoint")
    plan["selection_order"] = ["early and middle wins", "total wins", "fewer timeouts",
                               "depth two completions per search turn", "lower lambda", "no mobility"]
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        record_plan(args.out / "plan.json", plan)
        grid = [configuration(weight) for weight in LEAF_WEIGHTS]
        seeds = board_seeds(development)
        screen = run_stage(args.out / "weight-screen", development, grid, seeds)
        weighted = max(grid[1:], key=lambda config: selection_score(screen, config))
        mobility = configuration(weighted["weight"], mobility=True)
        mobility_results = run_stage(args.out / "mobility", development, [mobility], seeds)
        chosen = max((weighted, mobility), key=lambda config: selection_score(screen | mobility_results, config))
        record_plan(args.out / "frozen.json", {"selected_weighted": weighted, "selected_for_final": chosen})
        print(f"Frozen benchmark configuration {chosen}", flush=True)
        configs = [configuration(chosen["weight"], chosen["mobility"], opponent=opponent, name="new-hybrid")
                   for opponent in FINAL_OPPONENTS]
        run_stage(args.out / "final", final, configs, board_seeds(final))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--positions", type=Path, default=CACHE / "positions.json")
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args())
