"""Train and benchmark the linear Hex agent with seeded opponents."""

import argparse
import json
import random
from pathlib import Path
from statistics import mean, median, quantiles
from time import perf_counter

from agents.QLearningAgent.QLearningAgent import (
    BLUE, FEATURES, RED, WEIGHTS_PATH, afterstate, greedy, legal_actions, score,
)
from src.Board import Board
from src.Colour import Colour


INITIAL = (0.0, 0.30, 0.30, 0.04, 0.02, 0.65)
COLOURS = {RED: Colour.RED, BLUE: Colour.BLUE}
OPPONENTS = ("random", "heuristic")


def update(weights, sample, target, alpha):
    vector, prediction = sample
    step = alpha * (target - prediction)
    for i, value in enumerate(vector):
        weights[i] += step * value


def play(size, starting_side, weights, opponent, rng, *, epsilon=0.0,
         alpha=0.0, gamma=0.98, opening=None, force_swap=None, turn_two_rng=None):
    board = Board(size)
    cells = [0] * (size * size)
    side = RED
    turn = 1
    pending = None
    times = []
    swapped = False

    while True:
        actions = legal_actions(cells, size, turn)
        if turn == 1 and opening is not None:
            # The opening is prescribed. Learn from the continuation.
            action = opening
        elif turn == 2 and force_swap is True:
            action = -1
        elif side == starting_side:
            if turn == 2 and force_swap is False:
                actions.remove(-1)
            start = perf_counter()
            if pending is not None:
                _, _, next_value = greedy(cells, size, side, actions, weights)
                update(weights, pending, gamma * next_value, alpha)
            if alpha and rng.random() < epsilon:
                action = rng.choice(actions)
                vector = afterstate(cells, size, side, action)
                value = score(weights, vector)
            else:
                action, vector, value = greedy(cells, size, side, actions, weights)
            times.append((perf_counter() - start) * 1000)
            if alpha:
                pending = vector, value
        elif opponent == "random":
            # Match the bundled baseline's 50% turn-two swap probability.
            action = -1 if turn == 2 and force_swap is None and rng.random() < 0.5 else rng.choice(
                actions[:-1] if turn == 2 else actions
            )
        else:
            if turn == 2 and force_swap is False:
                actions.remove(-1)
            tie_rng = turn_two_rng if turn == 2 and turn_two_rng is not None else rng
            tie_rng.shuffle(actions)
            opponent_weights = INITIAL if opponent == "heuristic" else opponent
            action, _, _ = greedy(cells, size, side, actions, opponent_weights)

        if action == -1:
            opening_index = cells.index(RED)
            row, column = board.swap_opening()
            cells[opening_index] = 0
            cells[row * size + column] = BLUE
            swapped = True
        else:
            cells[action] = side
            board.set_tile_colour(*divmod(action, size), COLOURS[side])
            if board.has_ended(COLOURS[side]):
                won = side == starting_side
                if pending is not None:
                    update(weights, pending, 1.0 if won else -1.0, alpha)
                return won, times, swapped
        side = -side
        turn += 1


def evaluate(size, weights, games_per_side, seed):
    results = {}
    for opponent in OPPONENTS:
        results[opponent] = {}
        for side in (RED, BLUE):
            wins = swaps = 0
            timings = []
            for i in range(games_per_side):
                won, times, swapped = play(
                    size, side, weights, opponent, random.Random(seed + i),
                )
                wins += won
                swaps += swapped
                timings.extend(times)
            results[opponent][COLOURS[side].name] = {
                "wins": wins,
                "games": games_per_side,
                "win_rate": wins / games_per_side,
                "games_with_swap": swaps,
                "decisions": len(timings),
                "mean_ms": round(mean(timings), 3),
                "median_ms": round(median(timings), 3),
                "p95_ms": round(quantiles(timings, n=100, method="inclusive")[94], 3)
                if len(timings) > 1 else round(timings[0], 3),
            }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=5)
    parser.add_argument("--episodes", type=int, default=800)
    parser.add_argument("--heuristic-pairs", type=int, default=1,
                        help="Heuristic Red/Blue pairs per random Red/Blue pair")
    parser.add_argument("--eval-games-per-side", type=int, default=50)
    parser.add_argument("--extra-eval-size", type=int)
    parser.add_argument("--extra-games-per-side", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--evaluation-seed", type=int)
    parser.add_argument("--alpha", type=float, default=0.03)
    parser.add_argument("--gamma", type=float, default=0.98)
    parser.add_argument("--weights", type=Path, default=WEIGHTS_PATH.with_name("weights.json"))
    parser.add_argument("--stats", type=Path)
    args = parser.parse_args()
    if args.size < 2 or args.episodes < 1 or args.eval_games_per_side < 1:
        parser.error("Require size >= 2 and positive episode and evaluation counts")
    if args.heuristic_pairs < 1:
        parser.error("Require at least one heuristic pair per random pair")
    if not 0 < args.alpha <= 1 or not 0 <= args.gamma <= 1:
        parser.error("Require 0 < alpha <= 1 and 0 <= gamma <= 1")
    if args.extra_eval_size is not None and (args.extra_eval_size < 2 or args.extra_games_per_side < 1):
        parser.error("Require extra evaluation size >= 2 and a positive game count")

    weights = list(INITIAL)
    training_rng = random.Random(args.seed)
    evaluation_seed = args.evaluation_seed if args.evaluation_seed is not None else args.seed + 1_000_000
    training = {opponent: {"games": 0, "wins": 0} for opponent in OPPONENTS}
    start = perf_counter()
    for i in range(args.episodes):
        opponent = "random" if (i // 2) % (args.heuristic_pairs + 1) == 0 else "heuristic"
        side = RED if i % 2 == 0 else BLUE
        epsilon = 0.30 + (0.03 - 0.30) * i / max(1, args.episodes - 1)
        won, _, _ = play(
            args.size, side, weights, opponent, training_rng,
            epsilon=epsilon, alpha=args.alpha, gamma=args.gamma,
        )
        training[opponent]["games"] += 1
        training[opponent]["wins"] += won
    training_seconds = round(perf_counter() - start, 2)

    config = {
        "size": args.size, "episodes": args.episodes, "seed": args.seed,
        "alpha": args.alpha, "gamma": args.gamma, "epsilon_start": 0.30,
        "epsilon_end": 0.03, "heuristic_pairs_per_random_pair": args.heuristic_pairs,
    }
    checkpoint = {"features": FEATURES, "weights": weights, "training": config}
    report = {
        **checkpoint,
        "initial_weights": INITIAL,
        "training_seconds": training_seconds,
        "training_results": training,
        "evaluation_seed": evaluation_seed,
        "initial": evaluate(args.size, INITIAL, args.eval_games_per_side, evaluation_seed),
        "trained": evaluate(args.size, tuple(weights), args.eval_games_per_side, evaluation_seed),
    }
    if args.extra_eval_size is not None:
        report["extra_evaluation"] = {
            "size": args.extra_eval_size,
            "initial": evaluate(args.extra_eval_size, INITIAL, args.extra_games_per_side, evaluation_seed),
            "trained": evaluate(args.extra_eval_size, tuple(weights), args.extra_games_per_side, evaluation_seed),
        }
    args.weights.write_text(json.dumps(checkpoint, indent=2) + "\n", encoding="utf-8")
    output = json.dumps(report, indent=2)
    if args.stats:
        args.stats.write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
