"""Compare replay CNN lookahead with tactical greedy play on paired openings."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import random
from time import perf_counter

import torch

from agents.CNNAgent.SearchAgent import CNN11ReplayAgent, search
from agents.QLearningAgent.QLearningAgent import BLUE, RED, WEIGHTS_PATH, greedy, legal_actions
from train_hex_replay import SIZE, TEST_OPENINGS, game, load_model, tactical
from train_q_learning import INITIAL


def compare(match):
    name, side, opening = match
    torch.set_num_threads(1)
    model = load_model(CNN11ReplayAgent.checkpoint)
    linear = tuple(json.loads(WEIGHTS_PATH.read_text(encoding="utf-8"))["weights"])
    weights = linear if name == "linear_q" else INITIAL

    def opponent(cells, side, turn):
        return greedy(cells, SIZE, side, legal_actions(cells, SIZE, turn), weights)[0]

    result = {"opponent": name, "colour": "Red" if side == RED else "Blue", "opening": opening}
    policies = {
        "tactical": lambda cells, side, turn: tactical(model, cells, side, turn),
        "search": lambda cells, side, turn: search(model, linear, cells, SIZE, side, turn),
    }
    for label, policy in policies.items():
        move_seconds = 0.0
        def timed(cells, side, turn):
            nonlocal move_seconds
            start = perf_counter()
            move = policy(cells, side, turn)
            move_seconds += perf_counter() - start
            return move

        won, history = game(timed, opponent, side, opening=opening)
        result[label] = {
            "won": won,
            "first_move": divmod(history[0][3], SIZE),
            "moves": sum(entry[1] == side for entry in history) - (side == RED and opening is not None),
            "move_seconds": round(move_seconds, 6),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--stats", type=Path, default=Path("docs/cnn-lookahead-stats.json"))
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    seed = 46
    available = [
        (row, column)
        for row in range(SIZE) for column in range(SIZE)
        if (row, column) not in TEST_OPENINGS
    ]
    openings = [*TEST_OPENINGS, *random.Random(seed).sample(available, 19)]
    matches = [
        (opponent, side, opening)
        for opening in openings
        for opponent in ("linear_q", "heuristic")
        for side in (RED, BLUE)
    ]
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for result in pool.map(compare, matches):
            results.append(result)
            if len(results) % 10 == 0:
                print(f"Completed {len(results)}/{len(matches)} pairs.", flush=True)
    report = {
        "checkpoint": CNN11ReplayAgent.checkpoint.name,
        "opening_seed": seed,
        "board_size": SIZE,
        "matches": results,
    }
    args.stats.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
