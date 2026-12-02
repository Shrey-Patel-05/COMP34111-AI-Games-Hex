"""Run an empty-board Hex round robin, including self-play."""

import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations_with_replacement
import json
import logging
from pathlib import Path
from random import Random
from statistics import mean

from agents.Baselines.AlphaBetaAgent import AlphaBetaAgent
from agents.Baselines.CombinedRankingAgent import CombinedRankingAgent
from agents.Baselines.UCTAgent import UCTAgent
from agents.DefaultAgents.NaiveAgent import NaiveAgent
from agents.QLearningAgent.QLearningAgent import ContinuationQLearningAgent
from experiments.hex_experiment import logger, percentile, play, positive
from src.Colour import Colour


AGENTS = {
    "mcts": UCTAgent,
    "alpha_beta": AlphaBetaAgent,
    "combined": CombinedRankingAgent,
    "q_learning": ContinuationQLearningAgent,
    "random": NaiveAgent,
}
SEATS = ("contender", "reference")


def schedule(pairs_per_matchup, seed):
    rng = Random(seed)
    fixtures = list(combinations_with_replacement(AGENTS, 2))
    for number in range(1, pairs_per_matchup + 1):
        rng.shuffle(fixtures)
        for first, second in fixtures:
            seeds = (rng.getrandbits(31), rng.getrandbits(31))
            for index in (0, 1):
                left, right = (first, second) if index == 0 else (second, first)
                yield {
                    "key": f"{first}/{second}/{number}/{index}",
                    "initial_red": left, "initial_blue": right,
                    "seeds": seeds if index == 0 else seeds[::-1],
                }


def stats(appearances):
    times_ms = [ns / 1e6 for row, seat in appearances for ns in row["moves_ns"][seat]]
    wins = sum(row["winner"] == seat for row, seat in appearances)
    return {
        "wins": wins,
        "games": len(appearances),
        "win_rate": wins / len(appearances),
        "start_red_wins": sum(seat == "contender" and row["winner"] == seat for row, seat in appearances),
        "start_blue_wins": sum(seat == "reference" and row["winner"] == seat for row, seat in appearances),
        "mean_ms": mean(times_ms) if times_ms else None,
        "p95_ms": percentile(times_ms, .95),
        "timed_moves": len(times_ms),
    }


def summarize(rows):
    appearances = {name: {opponent: [] for opponent in AGENTS} for name in AGENTS}
    for row in rows:
        red, blue = row["initial_red"], row["initial_blue"]
        appearances[red][blue].append((row, "contender"))
        appearances[blue][red].append((row, "reference"))

    matrix = {}
    overall = {}
    for name, matchups in appearances.items():
        matrix[name] = {opp: stats(games) for opp, games in matchups.items()}
        overall[name] = stats([item for opp, games in matchups.items() if opp != name for item in games])
        self_games = matrix[name][name]
        self_games["self_play_games"] = self_games["games"] // 2
    return {
        "games": len(rows),
        "swaps": sum(bool(row.get("swapped")) for row in rows),
        "end_reasons": dict(Counter(row["end"] for row in rows)),
        "games_with_rule_warnings": sum(bool(row.get("warnings")) for row in rows),
        "matrix": matrix,
        "overall_excluding_self_play": overall,
    }


def run(args):
    logger.setLevel(logging.WARNING)
    fixtures = list(schedule(args.pairs, args.seed))
    source_paths = [
        path for directory in ("agents/Baselines", "src")
        for path in sorted(Path(directory).glob("*.py"))
    ] + [
        Path(__file__), Path("experiments/hex_experiment.py"),
        Path("agents/DefaultAgents/NaiveAgent.py"),
        Path("agents/QLearningAgent/QLearningAgent.py"),
        ContinuationQLearningAgent.weights_path,
    ]
    plan = {
        "board_size": 11, "seed": args.seed, "pairs_per_matchup": args.pairs,
        "agents": {name: f"{agent.__module__} {agent.__name__}" for name, agent in AGENTS.items()},
        "internal_move_budgets_seconds": {
            name: getattr(agent, "MOVE_TIME_SECONDS", None) for name, agent in AGENTS.items()
        },
        "source_file_checksums": {str(path.resolve().relative_to(Path.cwd())): sha256(path.read_bytes()).hexdigest()
                                  for path in source_paths},
    }
    args.out.mkdir(parents=True, exist_ok=True)
    plan_path = args.out / "plan.json"
    if plan_path.exists() and json.loads(plan_path.read_text()) != plan:
        raise ValueError("The output directory belongs to a different run")
    plan_path.write_text(json.dumps(plan, indent=2) + "\n")
    records_path = args.out / "games.jsonl"
    rows = [json.loads(line) for line in records_path.read_text().splitlines()] if records_path.exists() else []
    completed = {row["key"] for row in rows}
    with records_path.open("a", buffering=1) as output:
        for fixture in fixtures:
            if fixture["key"] in completed:
                continue
            red, blue = fixture["initial_red"], fixture["initial_blue"]
            result = play(None, AGENTS[red], AGENTS[blue], Colour.RED, fixture["seeds"])
            row = {**fixture, **result}
            output.write(json.dumps(row) + "\n")
            rows.append(row)
            print(f"{len(rows)}/{len(fixtures)} games complete ({red} vs {blue}, {result['end']})", flush=True)
    (args.out / "summary.json").write_text(json.dumps(summarize(rows), indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pairs", type=positive, default=2)
    parser.add_argument("--seed", type=int, default=34111)
    run(parser.parse_args())
