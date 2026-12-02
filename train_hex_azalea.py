"""Fine-tune the replay CNN against Azalea and evaluate paired continuations."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from io import StringIO
from itertools import cycle, islice
import json
import logging
import os
from pathlib import Path
from random import Random

import torch
from torch.nn import functional as F

from agents.CNNAgent.CNNAgent import afterstates
from agents.CNNAgent.SearchAgent import CNN11AzaleaAgent, CNN11ReplayAgent
from agents.QLearningAgent.QLearningAgent import legal_actions
from experiments.azalea_benchmark.agent import PretrainedAzaleaAgent
from experiments.hex_experiment import CACHE, load_samples
from src.Colour import Colour
from src.Game import Game, logger
from src.Player import Player


class TrainingCNN(CNN11ReplayAgent):
    def choose_action(self, cells, size, side, turn):
        actions = legal_actions(cells, size, turn)
        if self.epsilon and self.rng.random() < self.epsilon:
            action = self.rng.choice(actions)
        else:
            action = super().choose_action(cells, size, side, turn)
        if self.epsilon:
            self.trajectory.append((cells, size, side, turn, action))
        return action


def init_worker(checkpoint):
    global cnn, azalea
    torch.set_num_threads(1)
    logger.setLevel(logging.CRITICAL)
    azalea = PretrainedAzaleaAgent(Colour.BLUE)
    TrainingCNN.checkpoint = checkpoint
    cnn = TrainingCNN(Colour.RED)


def play(match):
    sample, colour, seed, epsilon = match
    cnn.colour = colour
    cnn.epsilon = epsilon
    cnn.rng = Random(seed)
    cnn.trajectory = []
    azalea.colour = Colour.opposite(colour)
    azalea.policy.seed(seed)
    azalea.previous_board = None
    azalea.batch_seconds = azalea.initial_batch_seconds
    players = (Player("CNN", cnn), Player("Azalea", azalea))
    if colour == Colour.BLUE:
        players = players[::-1]
    log = StringIO()
    result = Game(*players, logDest=log, starting_position=sample.starting_position()).run()
    if result is None or result["win_method"] != "WIN":
        raise RuntimeError(log.getvalue())
    won = result["winner"] == "CNN"
    row = {"game_id": sample.game_id, "phase": sample.phase, "cnn_colour": colour.name,
           "seed": seed, "won": won, "turns": result["total_turns"]}
    return row, cnn.trajectory


def run_games(matches, checkpoint, workers, label):
    with ProcessPoolExecutor(max_workers=workers, initializer=init_worker,
                             initargs=(checkpoint,)) as pool:
        results = []
        for index, result in enumerate(pool.map(play, matches), 1):
            results.append(result)
            if index % 10 == 0 or index == len(matches):
                print(f"{label}: {index}/{len(matches)} games.", flush=True)
        return results


def fine_tune(model, games):
    positions, targets = [], []
    with torch.no_grad():
        for row, trajectory in games:
            target = 1.0 if row["won"] else -1.0
            for cells, size, side, turn, action in reversed(trajectory):
                positions.append(afterstates(cells, size, side, [action]))
                targets.append(target)
                actions = legal_actions(cells, size, turn)
                target = 0.98 * model(afterstates(cells, size, side, actions)).max().item()
    if not positions:
        raise RuntimeError("Training games produced no CNN moves")
    inputs = torch.cat(positions)
    labels = torch.tensor(targets)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)
    model.train()
    for _ in range(4):
        for indices in torch.randperm(len(labels)).split(32):
            optimizer.zero_grad()
            loss = F.mse_loss(model(inputs[indices]), labels[indices])
            loss.backward()
            optimizer.step()
    return len(labels)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--games", type=int, default=96)
    parser.add_argument("--init-checkpoint", type=Path, default=CNN11ReplayAgent.checkpoint)
    parser.add_argument("--seed", type=int, default=47)
    parser.add_argument("--checkpoint", type=Path, default=CNN11AzaleaAgent.checkpoint)
    parser.add_argument("--report", type=Path, default=Path("docs/cnn-azalea-training-stats.json"))
    args = parser.parse_args()
    if args.workers < 1 or args.games < 2 or args.games % 2:
        parser.error("Use positive workers and a positive even game count")
    initial = args.init_checkpoint
    if args.checkpoint.resolve() == initial.resolve():
        parser.error("Use a separate output checkpoint")
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    manifest = CACHE / "positions.json"
    pilot = load_samples(manifest, "pilot", None)
    final = load_samples(manifest, "final", None)
    rng = Random(46)
    held_out = [
        sample for phase, count in (("early", 4), ("middle", 3), ("late", 3))
        for sample in rng.sample([row for row in final if row.phase == phase], count)
    ]
    pairs = args.games // 2
    training = [
        (sample, colour, args.seed * 100 + index, 0.12 if index < pairs // 2 else 0.06)
        for index, sample in enumerate(islice(cycle(pilot), pairs))
        for colour in (Colour.RED, Colour.BLUE)
    ]
    evaluation = [
        (sample, colour, 46 + index, 0.0)
        for index, sample in enumerate(held_out)
        for colour in (Colour.RED, Colour.BLUE)
    ]
    games = run_games(training, initial, args.workers, "Training")
    model = CNN11ReplayAgent(Colour.RED).model
    model.load_state_dict(torch.load(initial, map_location="cpu", weights_only=True))
    examples = fine_tune(model, games)
    torch.save(model.state_dict(), args.checkpoint)
    print(f"Saved {args.checkpoint} after training on {examples} decisions.", flush=True)
    before = run_games(evaluation, initial, args.workers, "Starting weights")
    after = run_games(evaluation, args.checkpoint, args.workers, "Fine-tuned weights")
    report = {
        "starting_checkpoint": initial.name,
        "trained_checkpoint": args.checkpoint.name,
        "seed": args.seed,
        "workers": args.workers,
        "training_examples": examples,
        "training": [row for row, _ in games],
        "before": [row for row, _ in before],
        "after": [row for row, _ in after],
    }
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
