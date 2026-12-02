"""Run colour-swapped head-to-head matches on the Fusekipedia pilot."""

import argparse
from collections import Counter
from hashlib import sha256
import json
import logging
from pathlib import Path
from random import Random
from statistics import mean

from agents.Baselines.AlphaBetaAgent import AlphaBetaAgent
from agents.Baselines.CombinedRankingAgent import CombinedRankingAgent
from agents.Baselines.DisagreementAgent import DisagreementAgent
from agents.Baselines.HybridRankingAgent import HybridRankingAgent
from agents.QLearningAgent.QLearningAgent import ContinuationQLearningAgent
from experiments.hex_experiment import CACHE, load_samples, logger, percentile, play, positive
from src.Colour import Colour


REFERENCES = {"ordinary": AlphaBetaAgent, "adaptive": DisagreementAgent}
PILOT_REFERENCES = {**REFERENCES, "combined": CombinedRankingAgent}
MATCHUPS = {
    "combined": (CombinedRankingAgent, REFERENCES),
    "q-learning": (ContinuationQLearningAgent, PILOT_REFERENCES),
    "hybrid": (HybridRankingAgent, PILOT_REFERENCES),
}


def tally(rows):
    wins = sum(row["winner"] == "contender" for row in rows)
    return {"wins": wins, "games": len(rows)}


def summarize(rows):
    board_results = {}
    for row in rows:
        board_results.setdefault(row["game_id"], []).append(int(row["winner"] == "contender"))
    points = [mean(pair) for pair in board_results.values()]
    board_scores = Counter(sum(pair) for pair in board_results.values())
    rng = Random(0)
    draws = [mean(rng.choices(points, k=len(points))) for _ in range(4_000)]
    timing = {}
    for role in ("contender", "reference"):
        times = [ns / 1e6 for row in rows for ns in row["moves_ns"][role]]
        timing[role] = {"mean_ms": mean(times) if times else None, "p95_ms": percentile(times, .95)}
    return {
        **tally(rows), "win_rate": mean(points),
        "bootstrap_95": [percentile(draws, .025), percentile(draws, .975)],
        "boards_with_two_wins": board_scores[2], "boards_with_one_win": board_scores[1],
        "boards_with_no_wins": board_scores[0],
        "by_colour": {colour.name: tally([row for row in rows if row["colour"] == colour.name])
                      for colour in (Colour.RED, Colour.BLUE)},
        "by_starting_phase": {phase: tally([row for row in rows if row["starting_phase"] == phase])
                              for phase in ("early", "middle", "late")},
        "move_times": timing,
    }


def run(args):
    logger.setLevel(logging.WARNING)
    contender, opponents = MATCHUPS[args.contender]
    samples = load_samples(args.positions, "pilot", args.limit)
    if not samples:
        raise ValueError("No pilot boards available")
    plan = {
        "positions_sha256": sha256(args.positions.read_bytes()).hexdigest(),
        "source_file_checksums": {str(path): sha256(path.read_bytes()).hexdigest()
                                  for directory in ("agents/Baselines", "experiments", "src")
                                  for path in sorted(Path(directory).glob("*.py"))},
        "game_ids": [sample.game_id for sample in samples],
        "contender": args.contender,
        "references": list(opponents),
        "seed": args.seed,
        "reference_budgets_seconds": {name: agent.MOVE_TIME_SECONDS for name, agent in opponents.items()},
        "contender_budget_seconds": getattr(contender, "MOVE_TIME_SECONDS", None),
    }
    if args.contender in ("q-learning", "hybrid"):
        weights = ContinuationQLearningAgent.weights_path.relative_to(Path.cwd())
        for path in (weights, weights.with_name("QLearningAgent.py")):
            plan["source_file_checksums"][str(path)] = sha256(path.read_bytes()).hexdigest()
    args.out.mkdir(parents=True, exist_ok=True)
    plan_path = args.out / "plan.json"
    if plan_path.exists() and json.loads(plan_path.read_text()) != plan:
        raise ValueError("The output directory belongs to a different run")
    plan_path.write_text(json.dumps(plan, indent=2) + "\n")

    records_path = args.out / "games.jsonl"
    rows = [json.loads(line) for line in records_path.read_text().splitlines()] if records_path.exists() else []
    completed = {row["key"] for row in rows}
    rng = Random(args.seed)
    total = 2 * len(opponents) * len(samples)
    with records_path.open("a", buffering=1) as output:
        for index, sample in enumerate(samples):
            seed_by_colour = (rng.getrandbits(31), rng.getrandbits(31))
            colours = (Colour.RED, Colour.BLUE) if index % 2 == 0 else (Colour.BLUE, Colour.RED)
            for colour in colours:
                seeds = seed_by_colour if colour == Colour.RED else seed_by_colour[::-1]
                references = list(opponents)
                if (index + colour.value) % 2:
                    references.reverse()
                for name in references:
                    key = f"{sample.game_id}/{name}/{colour.name}"
                    if key in completed:
                        continue
                    result = play(sample, contender, opponents[name], colour, seeds)
                    if result["end"] != "WIN" or result["warnings"]:
                        raise RuntimeError(f"{key}: {result}")
                    row = {"key": key, "game_id": sample.game_id, "starting_phase": sample.phase,
                           "opponent": name, "colour": colour.name, "seeds": seeds, **result}
                    output.write(json.dumps(row) + "\n")
                    rows.append(row)
            print(f"{len(rows)}/{total} games complete ({sample.game_id}, {sample.phase})", flush=True)
    summary = {name: summarize([row for row in rows if row["opponent"] == name]) for name in opponents}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--positions", type=Path, default=CACHE / "positions.json")
    parser.add_argument("--contender", choices=MATCHUPS, default="combined")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=34111)
    parser.add_argument("--limit", type=positive)
    run(parser.parse_args())
