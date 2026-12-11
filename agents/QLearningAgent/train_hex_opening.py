"""Fit an opening policy against a heuristic that can swap or place."""

import argparse
import json
import random
from pathlib import Path

from agents.QLearningAgent.QLearningAgent import BLUE, FEATURES, RED, greedy, legal_actions
from agents.QLearningAgent.train_q_learning import play


def measure(size, weights, seed, games, opening=None, force_swap=None, side=RED):
    wins = swaps = 0
    for i in range(games):
        won, _, swapped = play(
            size, side, weights, "heuristic", random.Random(seed + i),
            opening=opening, force_swap=force_swap,
        )
        wins += won
        swaps += swapped
    return {"wins": wins, "games": games, "swaps": swaps}


def opening_quality(row):
    return row["worst_win_rate"], row["swap"]["wins"] + row["placement"]["wins"]


def rank_openings(size, weights, cells, seed, games):
    results = []
    for cell in cells:
        swap = measure(size, weights, seed, games, cell, True)
        placement = measure(size, weights, seed, games, cell, False)
        results.append({
            "cell": divmod(cell, size), "swap": swap, "placement": placement,
            "worst_win_rate": min(swap["wins"], placement["wins"]) / games,
        })
    return sorted(results, key=lambda row: (
        -row["worst_win_rate"], -row["swap"]["wins"] - row["placement"]["wins"], row["cell"],
    ))


def fit_continuation(weights, seed):
    weights = list(weights)
    rng = random.Random(seed)
    schedule = [(cell, swap) for cell in range(25) for swap in (False, True)]
    wins = {"swap": 0, "placement": 0}
    # Each pass visits every opening in each branch once, in shuffled order.
    for epoch in range(20):
        rng.shuffle(schedule)
        epsilon = 0.20 + (0.03 - 0.20) * epoch / 19
        for cell, swap in schedule:
            won, _, _ = play(
                5, RED, weights, "heuristic", rng, epsilon=epsilon, alpha=0.01,
                opening=cell, force_swap=swap,
            )
            wins["swap" if swap else "placement"] += won
    return tuple(weights), wins


def index(cell, size):
    x, y = cell
    return x * size + y


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--model", type=Path, help="Save the experimental agent checkpoint")
    args = parser.parse_args()
    checkpoint = json.loads(args.checkpoint.read_text(encoding="utf-8"))
    original = tuple(checkpoint["weights"])
    if tuple(checkpoint["features"]) != FEATURES or len(original) != len(FEATURES):
        parser.error("Checkpoint features do not match the agent")

    training_seed, sweep_seed, transfer_seed, test_seed = 73, 3_000_042, 4_000_042, 5_000_042
    original_sweep = rank_openings(5, original, range(25), sweep_seed, 12)
    print(f"5x5 frozen sweep best: {original_sweep[0]}", flush=True)
    weights, sweep = original, original_sweep
    continuation = None
    if sweep[0]["worst_win_rate"] < 0.5:
        trial, wins = fit_continuation(original, training_seed)
        trial_sweep = rank_openings(5, trial, range(25), sweep_seed, 12)
        continuation = {"games_per_branch": 500, "wins": wins, "weights": trial, "sweep": trial_sweep}
        print(f"5x5 after continuation training: {trial_sweep[0]}", flush=True)
        if opening_quality(trial_sweep[0]) > opening_quality(sweep[0]):
            weights, sweep = trial, trial_sweep

    # Map the top four relative locations to 11×11 and also test the usual opener.
    candidates = {index(tuple(round(coord * 10 / 4) for coord in row["cell"]), 11) for row in sweep[:4]}
    empty = [0] * 121
    baseline_opening, _, _ = greedy(empty, 11, RED, legal_actions(empty, 11, 1), original)
    candidates.add(baseline_opening)
    transfer = rank_openings(11, weights, sorted(candidates), transfer_seed, 6)
    print(f"11x11 shortlist best: {transfer[0]}", flush=True)

    report = {
        "features": FEATURES, "weights": weights,
        "seeds": {"training": training_seed, "sweep": sweep_seed, "transfer": transfer_seed, "test": test_seed},
        "original_sweep_5x5": original_sweep, "continuation_training": continuation,
        "shortlist_11x11": transfer, "final": {},
    }
    for size, cell in ((5, sweep[0]["cell"]), (11, transfer[0]["cell"])):
        opening = index(cell, size)
        report["final"][size] = {
            "selected_opening": cell,
            "starting_red": {
                "baseline": measure(size, original, test_seed, 24),
                "swap": measure(size, weights, test_seed, 24, opening, True),
                "placement": measure(size, weights, test_seed, 24, opening, False),
                "free_choice": measure(size, weights, test_seed, 24, opening),
            },
            "starting_blue": {
                "baseline": measure(size, original, test_seed, 24, side=BLUE),
                "selected_weights": measure(size, weights, test_seed, 24, side=BLUE),
            },
        }
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.model:
        model = {
            "features": FEATURES,
            "weights": weights,
            "openings": {size: row["selected_opening"] for size, row in report["final"].items()},
        }
        args.model.write_text(json.dumps(model, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["final"], indent=2))


if __name__ == "__main__":
    main()
