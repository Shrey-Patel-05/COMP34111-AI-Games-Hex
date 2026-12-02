"""Benchmark CNN11Replay against Azalea and the compiled mobility hybrid."""

import argparse
import fcntl
import json
from pathlib import Path

from agents.CNNAgent.SearchAgent import CNN11ReplayAgent
from agents.QLearningAgent.QLearningAgent import QLearningAgent
from experiments.azalea_benchmark.cnn_gap_audit import FROZEN, HELD_OUT, HYBRID
from experiments.azalea_benchmark.gap_agents import WarmCNN11ReplayAgent
from experiments.azalea_benchmark.leaf_agents import TracedFastWeightedHybridAgent
from experiments.azalea_benchmark.prepare import digest
from experiments.azalea_benchmark.weighted_experiment import (
    AGENTS, FINAL_PER_PHASE, benchmark_runtime, board_seeds, configuration, play_game,
    record_plan, run_stage, sample_boards,
)
from experiments.hex_experiment import CACHE, positive


CNN = "cnn11replay"


def play(sample, seats, seeds, contender, weight, mobility):
    return play_game(sample, seats, seeds, contender, weight, mobility,
                     agents={**AGENTS, HYBRID: TracedFastWeightedHybridAgent},
                     contender_type=WarmCNN11ReplayAgent)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--positions", type=Path, default=CACHE / "positions.json")
    parser.add_argument("--frozen", type=Path, default=FROZEN)
    parser.add_argument("--out", type=Path, default=HELD_OUT.parent)
    parser.add_argument("--boards-per-phase", type=positive, default=FINAL_PER_PHASE)
    args = parser.parse_args()

    plan = benchmark_runtime(args.positions)
    sources = [*CNN11ReplayAgent.checkpoint.parent.glob("*.py"), CNN11ReplayAgent.checkpoint,
               QLearningAgent.weights_path, args.frozen]
    plan["source_checksums"].update({str(path): digest(path) for path in sorted(sources)})
    frozen = json.loads(args.frozen.read_text())["selected_for_final"]
    samples = sample_boards(args.positions, "final", args.boards_per_phase)
    configs = [configuration(frozen["weight"], frozen["mobility"], opponent=opponent, name=CNN)
               for opponent in ("azalea", HYBRID)]
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        record_plan(args.out / "runtime.json", plan)
        run_stage(args.out, samples, configs, board_seeds(samples), play=play)


if __name__ == "__main__":
    main()
