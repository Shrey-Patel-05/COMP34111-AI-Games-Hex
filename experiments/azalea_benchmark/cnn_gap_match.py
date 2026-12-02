"""Test CNN and refit Q root nominations on unused Fusekipedia starting boards."""

import argparse
import fcntl
import json
import os
from pathlib import Path

from agents.CNNAgent.SearchAgent import CNN11ReplayAgent
from experiments.azalea_benchmark.cnn_gap_audit import DEVELOPMENT, FROZEN, HELD_OUT, HYBRID, OUTPUT, read_games
from experiments.azalea_benchmark.gap_agents import CNNSlotHybridAgent, RefitQSlotHybridAgent
from experiments.azalea_benchmark.leaf_agents import TracedFastWeightedHybridAgent
from experiments.azalea_benchmark.prepare import digest
from experiments.azalea_benchmark.weighted_experiment import (
    AGENTS, benchmark_runtime, board_seeds, configuration, game_stats, play_game, record_plan, run_stage,
    save_json,
)
from experiments.fusekipedia import PHASES
from experiments.hex_experiment import CACHE, load_samples, positive
from src.Colour import Colour


CONTENDERS = {"cnn-slot": CNNSlotHybridAgent, "refit-q-slot": RefitQSlotHybridAgent}


def boards_for_match(path, per_phase):
    used = {game["game_id"] for source in (DEVELOPMENT, HELD_OUT) for game in read_games(source)}
    remaining = [sample for sample in load_samples(path, "final", None) if sample.game_id not in used]
    groups = [[sample for sample in remaining if sample.phase == phase][:per_phase] for phase in PHASES]
    if any(len(group) != per_phase for group in groups):
        raise ValueError(f"Expected {per_phase} previously unused starting boards per phase")
    return [sample for board_set in zip(*groups, strict=True) for sample in board_set]


def play(sample, seats, seeds, contender, weight, mobility):
    return play_game(sample, seats, seeds, contender, weight, mobility,
                     agents={**AGENTS, HYBRID: TracedFastWeightedHybridAgent},
                     contender_type=CONTENDERS[contender])


def run(args, samples, seeds, configs):
    os.environ["HEX_GAP_LINEAR_WEIGHTS"] = str(args.weights.resolve())
    plan = benchmark_runtime(args.positions)
    sources = [*CNN11ReplayAgent.checkpoint.parent.glob("*.py"), CNN11ReplayAgent.checkpoint,
               FROZEN, args.weights, DEVELOPMENT, HELD_OUT]
    plan["experiment_checksums"] = {str(path): digest(path) for path in sources}
    directory = args.out / f"worker-{args.shard + 1}"
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        record_plan(directory / "runtime.json", plan)
        selected = samples[args.shard::args.shards]
        run_stage(directory, selected, configs, {s.game_id: seeds[s.game_id] for s in selected}, play=play)


def summarize(args, samples, seeds):
    rows = [game for shard in range(args.shards)
            for game in read_games(args.out / f"worker-{shard + 1}/games.jsonl")]
    expected = {(sample.game_id, contender, red) for sample in samples for contender in CONTENDERS
                for red in (contender, HYBRID)}
    keys = {(game["game_id"], game["matchup"].split("/")[0], game["seats"][0]) for game in rows}
    if keys != expected or len(rows) != len(expected) or any(
            tuple(game["seeds"]) != seeds[game["game_id"]] for game in rows):
        raise ValueError("Recorded games do not match the planned boards, seats, and seeds")

    plans = [json.loads((args.out / f"worker-{shard + 1}/runtime.json").read_text())
             for shard in range(args.shards)]
    if any({key: value for key, value in plan.items() if key != "cpu"} !=
           {key: value for key, value in plans[0].items() if key != "cpu"} for plan in plans):
        raise ValueError("Benchmark workers used different settings or sources")

    summary = {}
    for contender in CONTENDERS:
        matchup = f"{contender}/{HYBRID}"
        games = [row for row in rows if row["matchup"] == matchup]
        summary[matchup] = {agent: game_stats(games, agent) for agent in (contender, HYBRID)}
        for agent, stats in summary[matchup].items():
            stats["wins_by_colour"] = {colour.name: sum(game["winner"] == agent
                and game["seats"][colour.value] == agent for game in games) for colour in Colour}
    (args.out / "games.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    save_json(args.out / "summary.json", summary)
    print(f"Verified {len(rows)} games on {len(samples)} starting boards.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--positions", type=Path, default=CACHE / "positions.json")
    parser.add_argument("--weights", type=Path, default=OUTPUT / "linear-q-gap-weights.json")
    parser.add_argument("--out", type=Path, default=OUTPUT / "match")
    parser.add_argument("--boards-per-phase", type=positive, default=8)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=positive, default=1)
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards:
        parser.error("match shard must be in [0, shards)")

    samples = boards_for_match(args.positions, args.boards_per_phase)
    seeds = board_seeds(samples)
    frozen = json.loads(FROZEN.read_text())["selected_for_final"]
    configs = [configuration(frozen["weight"], frozen["mobility"], opponent=HYBRID, name=contender)
               for contender in CONTENDERS]
    if args.summarize:
        summarize(args, samples, seeds)
    else:
        run(args, samples, seeds, configs)


if __name__ == "__main__":
    main()
