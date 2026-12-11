"""Train a CNN on Hex afterstates using bootstrapped next-move targets."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import random
from time import perf_counter

import torch
from torch.nn import functional as F

from agents.CNNAgent.CNNAgent import CHECKPOINT, HexCNN, afterstates
from agents.QLearningAgent.QLearningAgent import (
    BLUE, RED, WEIGHTS_PATH, greedy, legal_actions,
)
from agents.QLearningAgent.train_q_learning import COLOURS, INITIAL
from src.Board import Board


def update(model, optimizer, position, target):
    optimizer.zero_grad()
    loss = F.mse_loss(model(position), target.reshape(1))
    loss.backward()
    optimizer.step()


def play(model, size, learner, opponent, rng, *, optimizer=None,
         target_model=None, gamma=0.98, epsilon=0.0, shuffle_ties=True):
    board = Board(size)
    cells = [0] * (size * size)
    side = RED
    turn = 1
    pending = None
    while True:
        actions = legal_actions(cells, size, turn)
        if side == learner:
            positions = afterstates(cells, size, side, actions)
            if pending is not None:
                with torch.no_grad():
                    target = gamma * target_model(positions).max()
                update(model, optimizer, pending, target)
            if optimizer is not None and rng.random() < epsilon:
                index = rng.randrange(len(actions))
            else:
                with torch.no_grad():
                    index = model(positions).argmax().item()
            action = actions[index]
            if optimizer is not None:
                pending = positions[index:index + 1].clone()
        elif opponent is None:
            if turn == 2:
                action = -1 if rng.random() < 0.5 else rng.choice(actions[:-1])
            else:
                action = rng.choice(actions)
        else:
            if shuffle_ties:
                rng.shuffle(actions)
            action, _, _ = greedy(cells, size, side, actions, opponent)

        if action == -1:
            opening = cells.index(RED)
            row, column = board.swap_opening()
            cells[opening] = 0
            cells[row * size + column] = BLUE
        else:
            cells[action] = side
            board.set_tile_colour(*divmod(action, size), COLOURS[side])
            if board.has_ended(COLOURS[side]):
                won = side == learner
                if pending is not None:
                    update(model, optimizer, pending, torch.tensor(1.0 if won else -1.0))
                return won
        side = -side
        turn += 1


def evaluate(model, size, games, seed, learned_linear):
    opponents = {"random": None, "heuristic": INITIAL, "linear_q_random_ties": learned_linear}
    return {
        name: {
            COLOURS[side].name: {
                "wins": sum(
                    play(model, size, side, weights, random.Random(seed + i))
                    for i in range(games)
                ),
                "games": games,
            }
            for side in (RED, BLUE)
        }
        for name, weights in opponents.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=5)
    parser.add_argument("--episodes", type=int, default=800)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--alpha", type=float, default=0.001)
    parser.add_argument("--gamma", type=float, default=0.98)
    parser.add_argument("--eval-games-per-side", type=int, default=32)
    parser.add_argument("--extra-eval-size", type=int, default=11)
    parser.add_argument("--extra-games-per-side", type=int, default=8)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--init-checkpoint", type=Path,
                        help="Start from trained weights and use a fresh optimizer")
    parser.add_argument("--opponent", choices=("mixed", "linear-q"), default="mixed",
                        help="Train against random and heuristic opponents, or the frozen linear Q agent")
    parser.add_argument("--stats", type=Path, default=Path("docs/cnn-q-learning-stats.json"))
    args = parser.parse_args()
    if min(args.size, args.extra_eval_size) < 2:
        parser.error("Board sizes must be at least 2")
    if min(args.episodes, args.eval_games_per_side, args.extra_games_per_side) < 1:
        parser.error("Game counts must be positive")
    if not 0 < args.alpha <= 1 or not 0 <= args.gamma <= 1:
        parser.error("Require 0 < alpha <= 1 and 0 <= gamma <= 1")

    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    model = HexCNN()
    if args.init_checkpoint is not None:
        model.load_state_dict(torch.load(args.init_checkpoint, map_location="cpu", weights_only=True))
    target_model = deepcopy(model).eval()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.alpha)
    eval_seed = args.seed + 1_000_000
    sizes = {args.size: args.eval_games_per_side}
    if args.extra_eval_size != args.size:
        sizes[args.extra_eval_size] = args.extra_games_per_side
    learned_linear = tuple(json.loads(WEIGHTS_PATH.read_text(encoding="utf-8"))["weights"])
    initial = {
        size: evaluate(model, size, games, eval_seed, learned_linear)
        for size, games in sizes.items()
    }
    print("Initial evaluation complete.", flush=True)

    start = perf_counter()
    recent_wins = 0
    for episode in range(args.episodes):
        epsilon = 0.30 - 0.27 * episode / max(1, args.episodes - 1)
        side = RED if episode % 2 == 0 else BLUE
        opponent = learned_linear
        if args.opponent == "mixed":
            opponent = None if (episode // 2) % 2 == 0 else INITIAL
        recent_wins += play(
            model, args.size, side, opponent, rng,
            optimizer=optimizer, target_model=target_model, gamma=args.gamma, epsilon=epsilon,
            shuffle_ties=args.opponent == "mixed",
        )
        if (episode + 1) % 10 == 0:
            target_model.load_state_dict(model.state_dict())
        if (episode + 1) % 100 == 0:
            print(f"Episode {episode + 1}/{args.episodes}, {recent_wins}/100 wins", flush=True)
            recent_wins = 0
    training_seconds = round(perf_counter() - start, 2)

    model.eval()
    trained = {
        size: evaluate(model, size, games, eval_seed, learned_linear)
        for size, games in sizes.items()
    }
    report = {
        "seed": args.seed,
        "evaluation_seed": eval_seed,
        "training_size": args.size,
        "training_opponent": args.opponent,
        "initial_checkpoint": str(args.init_checkpoint) if args.init_checkpoint else None,
        "episodes": args.episodes,
        "alpha": args.alpha,
        "gamma": args.gamma,
        "epsilon_start": 0.30,
        "epsilon_end": 0.03,
        "target_sync_games": 10,
        "training_seconds": training_seconds,
        "initial": initial,
        "trained": trained,
    }
    torch.save(model.state_dict(), args.checkpoint)
    args.stats.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {args.checkpoint} and {args.stats}.", flush=True)


if __name__ == "__main__":
    main()
