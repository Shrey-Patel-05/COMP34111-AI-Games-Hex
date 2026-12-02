"""Audit same-board Azalea preferences and test one added Q candidate."""

import argparse
import fcntl
from functools import partial
import json
from pathlib import Path

from .audit import AzaleaAudit, summarize_audit
from .leaf_agents import TracedFastWeightedHybridAgent, TracedQSlotHybridAgent
from .weighted_experiment import (
    AGENTS, CACHE, DEVELOPMENT_PER_PHASE, FINAL_PER_PHASE, benchmark_runtime, board_seeds,
    configuration, play_game, record_plan, run_stage, sample_boards, save_json,
)


def run(args):
    plan = benchmark_runtime(args.positions)
    plan["azalea_audit_top"] = args.audit_top
    frozen = json.loads(args.frozen.read_text())["selected_for_final"]
    configs = [configuration(frozen["weight"], frozen["mobility"], opponent="compiled-hybrid", name="q-slot")]
    development = sample_boards(args.positions, "pilot", DEVELOPMENT_PER_PHASE)
    final = sample_boards(args.positions, "final", FINAL_PER_PHASE)
    if {s.game_id for s in development} & {s.game_id for s in final}:
        raise ValueError("Development and final boards must be disjoint")
    play = partial(play_game, agents={**AGENTS, "compiled-hybrid": TracedFastWeightedHybridAgent},
                   contender_type=TracedQSlotHybridAgent)
    audit = AzaleaAudit(args.audit_top)

    def play_and_audit(sample, seats, seeds, contender, weight, mobility):
        result = play(sample, seats, seeds, contender, weight, mobility)
        audit.add_rankings(result, seats, seeds)
        return result

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        record_plan(args.out / "runtime.json", plan)
        directory = args.out / "development"
        run_stage(directory, development, configs, board_seeds(development), play=play_and_audit)
        records = [json.loads(line) for line in (directory / "games.jsonl").read_text().splitlines()]
        save_json(directory / "audit-summary.json", summarize_audit(records))
        run_stage(args.out / "final", final, configs, board_seeds(final), play=play)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--positions", type=Path, default=CACHE / "positions.json")
    parser.add_argument("--frozen", type=Path, default=CACHE / "weighted-hybrid/frozen.json")
    parser.add_argument("--audit-top", type=int, choices=range(1, 11), default=3)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args())
