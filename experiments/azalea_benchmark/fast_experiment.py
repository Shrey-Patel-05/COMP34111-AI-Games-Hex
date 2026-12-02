"""Compare the compiled frozen evaluator with its Python implementation and Azalea."""

import argparse
import fcntl
from functools import partial
import json
from pathlib import Path

from .leaf_agents import TracedFastWeightedHybridAgent, TracedWeightedHybridAgent
from .weighted_experiment import (
    AGENTS, CACHE, FINAL_PER_PHASE, benchmark_runtime, board_seeds, configuration,
    play_game, record_plan, run_stage, sample_boards,
)


def run(args):
    plan = benchmark_runtime(args.positions)
    frozen = json.loads(args.frozen.read_text())["selected_for_final"]
    final = sample_boards(args.positions, "final", FINAL_PER_PHASE)
    configs = [configuration(frozen["weight"], frozen["mobility"], opponent=opponent, name="fast-hybrid")
               for opponent in ("azalea", "weighted-hybrid")]
    play = partial(play_game, agents={**AGENTS, "weighted-hybrid": TracedWeightedHybridAgent},
                   contender_type=TracedFastWeightedHybridAgent)

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        record_plan(args.out / "runtime.json", plan)
        run_stage(args.out, final, configs, board_seeds(final), play=play)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--positions", type=Path, default=CACHE / "positions.json")
    parser.add_argument("--frozen", type=Path, default=CACHE / "weighted-hybrid/frozen.json")
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args())
