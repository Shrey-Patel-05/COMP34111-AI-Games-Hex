"""Fine-tune an opening checkpoint on 11×11 Hex continuations."""

import argparse
import json
import random
from pathlib import Path

from agents.QLearningAgent.QLearningAgent import BLUE, FEATURES, RED
from agents.QLearningAgent.train_q_learning import INITIAL, play


SIZE = 11
OPPONENTS = {
    "heuristic": INITIAL,
    "blocking": (0.0, 0.20, 0.52, 0.04, 0.02, 0.85),
    "connection": (0.0, 0.52, 0.20, 0.04, 0.02, 0.85),
}
TRAINING_OPPONENTS = ("heuristic", "blocking")
TRAINING_SEED, VALIDATION_SEED, TEST_SEED = 179, 6_000_042, 7_000_042


def measure(weights, opening, opponents, seed, games, *, free_choice=False):
    results = {}
    for name in opponents:
        branches = {"placement": (RED, False), "swap": (RED, True), "blue": (BLUE, None)}
        if free_choice:
            branches["free_choice"] = RED, None
        results[name] = {}
        for branch, (side, swap) in branches.items():
            wins = swaps = 0
            for i in range(games):
                sample_seed = seed + i
                won, _, swapped = play(
                    SIZE, side, weights, OPPONENTS[name], random.Random(sample_seed),
                    opening=opening if side == RED else None, force_swap=swap,
                    turn_two_rng=random.Random(sample_seed + 10_000_000),
                )
                wins += won
                swaps += swapped
            results[name][branch] = {"wins": wins, "games": games, "swaps": swaps}
    return results


def quality(results):
    red = [row[branch]["wins"] for row in results.values() for branch in ("placement", "swap")]
    placement = sum(row["placement"]["wins"] for row in results.values())
    blue = sum(row["blue"]["wins"] for row in results.values())
    return min(red), sum(red), placement, blue


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--focus", choices=("placement", "swap"), default="placement")
    parser.add_argument("--model", type=Path, help="Save the selected model with 11×11-specific weights")
    args = parser.parse_args()
    checkpoint = json.loads(args.checkpoint.read_text(encoding="utf-8"))
    if tuple(checkpoint["features"]) != FEATURES or len(checkpoint["weights"]) != len(FEATURES):
        parser.error("Checkpoint features do not match the agent")
    row, col = checkpoint["openings"][str(SIZE)]
    opening = row * SIZE + col
    training_cells = [opening, 120 - opening, 10 * SIZE + 7, 9 * SIZE + 8]
    rng = random.Random(TRAINING_SEED)
    weights = list(checkpoint.get("weights_by_size", {}).get(str(SIZE), checkpoint["weights"]))
    baseline = tuple(weights)
    validation = measure(baseline, opening, TRAINING_OPPONENTS, VALIDATION_SEED, 3)
    best_score = quality(validation)
    best_weights, best_game = baseline, 0
    snapshots = [{"games": 0, "weights": baseline, "validation": validation}]
    print(f"Baseline validation: {validation}", flush=True)

    other_branch = "placement" if args.focus == "swap" else "swap"
    schedule = [args.focus] * 40 + [other_branch] * 12 + ["blue"] * 8
    training = {branch: {"wins": 0, "games": 0} for branch in ("placement", "swap", "blue")}
    for block in range(3):
        rng.shuffle(schedule)
        for i, branch in enumerate(schedule):
            side = BLUE if branch == "blue" else RED
            forced = None if side == BLUE else branch == "swap"
            episode = block * len(schedule) + i
            won, _, _ = play(
                SIZE, side, weights, OPPONENTS[rng.choice(TRAINING_OPPONENTS)], rng,
                opening=rng.choice(training_cells) if side == RED else None,
                force_swap=forced, turn_two_rng=random.Random(rng.randrange(2**31)),
                epsilon=0.12 - 0.09 * episode / 179, alpha=0.005,
            )
            training[branch]["wins"] += won
            training[branch]["games"] += 1
        snapshot = tuple(weights)
        validation = measure(snapshot, opening, TRAINING_OPPONENTS, VALIDATION_SEED, 3)
        games = (block + 1) * len(schedule)
        snapshots.append({"games": games, "weights": snapshot, "validation": validation})
        blue_floor = all(
            validation[name]["blue"]["wins"] >= snapshots[0]["validation"][name]["blue"]["wins"]
            for name in TRAINING_OPPONENTS
        )
        if blue_floor and quality(validation) > best_score:
            best_score = quality(validation)
            best_weights, best_game = snapshot, games
        print(f"After {games} games: {validation}", flush=True)

    report = {
        "features": FEATURES,
        "openings": checkpoint["openings"],
        "weights": best_weights,
        "selected_after_games": best_game,
        "training": {
            "size": SIZE, "seed": TRAINING_SEED, "alpha": 0.005, "gamma": 0.98,
            "epsilon_start": 0.12, "epsilon_end": 0.03,
            "opening_cells": [divmod(cell, SIZE) for cell in training_cells],
            "opponents": TRAINING_OPPONENTS, "focus": args.focus, "results": training,
        },
        "opponents": OPPONENTS,
        "validation_seed": VALIDATION_SEED,
        "test_seed": TEST_SEED,
        "snapshots": snapshots,
        "test": {},
    }
    test = report["test"]
    test["baseline"] = measure(baseline, opening, OPPONENTS, TEST_SEED, 6, free_choice=True)
    test["selected"] = (
        measure(best_weights, opening, OPPONENTS, TEST_SEED, 6, free_choice=True)
        if best_game else test["baseline"]
    )
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.model:
        model = {
            **checkpoint,
            "weights_by_size": {**checkpoint.get("weights_by_size", {}), str(SIZE): best_weights},
        }
        args.model.write_text(json.dumps(model, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"selected_after_games": best_game, "test": test}, indent=2))


if __name__ == "__main__":
    main()
