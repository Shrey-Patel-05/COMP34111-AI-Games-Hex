"""Compare reply selection and Azalea move supervision on fresh continuations."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from io import StringIO
import json
import logging
from math import ceil
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from torch.nn import functional as F

from agents.CNNAgent.CNNAgent import afterstates
from agents.CNNAgent.SearchAgent import (
    CNN11AzaleaPolicyAgent, CNN11AzaleaRootAgent, CNN11DiverseReplyAgent, CNN11ReplayAgent,
    diverse_replies, played, tactical_candidates, winning_moves,
)
from agents.QLearningAgent.QLearningAgent import (
    BLUE, RED, afterstate, legal_actions, score,
)
from experiments.azalea_benchmark.agent import PretrainedAzaleaAgent
from experiments.fusekipedia import select_samples
from experiments.hex_experiment import CACHE, load_samples
from src.Board import Board
from src.Colour import Colour
from src.Game import Game, logger
from src.Player import Player


AGENTS = {"replay": CNN11ReplayAgent, "diverse": CNN11DiverseReplyAgent,
          "distilled": CNN11AzaleaPolicyAgent}
COLOURS = {Colour.RED: RED, Colour.BLUE: BLUE, None: 0}
SYMBOLS = {RED: "R", BLUE: "B", 0: "0"}
SIZE = 11


def load_position(sample):
    position = sample.starting_position()
    cells = [COLOURS[tile.colour] for row in position.board.tiles for tile in row]
    return position, cells, COLOURS[position.to_move], position.turns_played + 1


def initialise(checkpoint=None, split_policy=False):
    global teacher, agents
    torch.set_num_threads(1)
    logger.setLevel(logging.CRITICAL)
    teacher = PretrainedAzaleaAgent(Colour.RED)
    agents = {}
    if checkpoint is not None:
        lineup = ({"replay": CNN11ReplayAgent, "split": CNN11AzaleaRootAgent}
                  if split_policy else AGENTS)
        agents = {
            name: cls(Colour.RED, checkpoint if name in {"distilled", "split"} else cls.checkpoint)
            for name, cls in lineup.items()
        }


def label(sample):
    position, cells, side, turn = load_position(sample)
    teacher.colour = position.to_move
    ranking = teacher.rank_position(turn, position.board, SIZE * SIZE, int(sample.game_id))
    return cells, side, turn, ranking


def fit(examples, checkpoint, *, initial=CNN11ReplayAgent.checkpoint, epochs=8):
    model = CNN11ReplayAgent.load_model(initial).train()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0003)
    batches = []
    for cells, side, turn, ranking in examples:
        actions = legal_actions(cells, SIZE, turn)
        weights = {entry["cell"]: entry["visits"] ** 0.5 for entry in ranking}
        if not any(weights.values()):
            weights = {entry["cell"]: entry["prior"] for entry in ranking}
        target = torch.tensor([weights.get(action, 0.0) for action in actions])
        batches.append((afterstates(cells, SIZE, side, actions), target / target.sum()))
    for epoch in range(epochs):
        losses = []
        for indices in torch.randperm(len(batches)).split(8):
            inputs, targets = zip(*(batches[index] for index in indices.tolist()))
            logits = model(torch.cat(inputs)).split([len(target) for target in targets])
            loss = torch.stack([
                -(target * F.log_softmax(5 * prediction, dim=0)).sum()
                for prediction, target in zip(logits, targets)
            ]).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        print(f"Distillation epoch {epoch + 1}: loss {sum(losses) / len(losses):.3f}", flush=True)
    torch.save(model.state_dict(), checkpoint)


@torch.inference_mode()
def coverage(sample):
    position, cells, side, turn = load_position(sample)
    teacher.colour = position.to_move
    top = teacher.rank_position(turn, position.board, 1, int(sample.game_id))[0]["cell"]
    result = {}
    for name in ("replay", "distilled"):
        wins, candidates = tactical_candidates(agents[name].model, cells, SIZE, side, turn)
        result[name] = top in (wins or [action for action, _ in candidates[:6]])
    move = agents["replay"].choose_action(cells, SIZE, side, turn)
    if move in winning_moves(cells, SIZE, side):
        return result, None
    after = played(cells, SIZE, side, move)
    if winning_moves(after, SIZE, -side):
        return result, None
    board = Board.from_string("\n".join(
        " ".join(SYMBOLS[cell] for cell in after[offset:offset + SIZE])
        for offset in range(0, len(after), SIZE)
    ))
    teacher.colour = Colour.opposite(position.to_move)
    reply = teacher.rank_position(turn + 1, board, 1, int(sample.game_id))[0]["cell"]
    opponent = -side
    weights = agents["replay"].reply_model.weights_by_size.get(SIZE, agents["replay"].reply_model.weights)
    replies = sorted(legal_actions(after, SIZE, turn + 1),
                     key=lambda action: score(weights, afterstate(after, SIZE, opponent, action)),
                     reverse=True)
    diverse = diverse_replies(after, SIZE, opponent, replies, 3, perf_counter() + 0.004)
    return result, {"replay": reply in replies[:3], "diverse": reply in diverse}


def play(match):
    sample, colour, name, opponent_name = match
    agent = agents[name]
    agent.colour = colour
    opponent = teacher if opponent_name == "azalea" else agents[opponent_name]
    opponent.colour = Colour.opposite(colour)
    if opponent is teacher:
        teacher.policy.seed(int(sample.game_id))
        teacher.previous_board = None
        teacher.batch_seconds = teacher.initial_batch_seconds
    timings = []
    make_move = agent.make_move

    def timed(*args):
        start = perf_counter()
        move = make_move(*args)
        timings.append(1000 * (perf_counter() - start))
        return move

    agent.make_move = timed
    try:
        players = (Player("CNN", agent), Player(opponent_name, opponent))
        if colour == Colour.BLUE:
            players = players[::-1]
        log = StringIO()
        result = Game(*players, logDest=log, starting_position=sample.starting_position()).run()
        if result is None or result["win_method"] not in {"WIN", "TIMEOUT"}:
            raise RuntimeError(log.getvalue())
    finally:
        del agent.make_move
    return {"game_id": sample.game_id, "phase": sample.phase, "colour": colour.name,
            "agent": name, "opponent": opponent_name,
            "won": result["winner"] == "CNN", "end": result["win_method"],
            "move_ms": [round(value, 3) for value in timings]}


def collect(pool, task, entries, label_name):
    results = []
    for result in pool.map(task, entries):
        results.append(result)
        if len(results) % 12 == 0 or len(results) == len(entries):
            print(f"{label_name}: {len(results)}/{len(entries)}", flush=True)
    return results


def summarize(games):
    summary = {}
    for opponent in sorted({row["opponent"] for row in games}):
        for name in sorted({row["agent"] for row in games if row["opponent"] == opponent}):
            rows = [row for row in games if row["agent"] == name and row["opponent"] == opponent]
            times = sorted(value for row in rows for value in row["move_ms"])
            summary[f"{name}_vs_{opponent}"] = {
                "wins": sum(row["won"] for row in rows), "games": len(rows),
                "median_move_ms": median(times), "p95_move_ms": times[ceil(.95 * len(times)) - 1],
                "timeouts": sum(row["end"] == "TIMEOUT" for row in rows),
            }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--split-policy", action="store_true",
                        help="Evaluate the saved policy at the root with replay continuation scores")
    args = parser.parse_args()
    if args.out is None:
        args.out = CACHE / ("azalea-cnn-split" if args.split_policy else "azalea-cnn-moves")
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.manual_seed(49)
    previous = tuple(sample for split in ("pilot", "final")
                     for sample in load_samples(CACHE / "positions.json", split, None))
    positions = select_samples(
        CACHE / "fusekipedia.sqlite3", 49,
        {"early": 42, "middle": 42, "late": 0},
        {"early": 12, "middle": 12, "late": 1}, exclude=previous,
    )
    training, evaluation = (positions["splits"][split] for split in ("pilot", "final"))
    if args.split_policy:
        checkpoint = CNN11AzaleaPolicyAgent.checkpoint
        matchups = (("split", "azalea"), ("split", "replay"))
    else:
        checkpoint = args.out / CNN11AzaleaPolicyAgent.checkpoint.name
        with ProcessPoolExecutor(max_workers=args.workers, initializer=initialise) as pool:
            examples = collect(pool, label, training, "Azalea labels")
        fit(examples, checkpoint)
        matchups = tuple((name, "azalea") for name in AGENTS)
    matches = [(sample, colour, name, opponent) for sample in evaluation
               for colour in (Colour.RED, Colour.BLUE) for name, opponent in matchups]
    audits = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialise,
                             initargs=(checkpoint, args.split_policy)) as pool:
        if not args.split_policy:
            audits = collect(pool, coverage, evaluation, "Coverage")
            (args.out / "coverage.json").write_text(json.dumps(audits, indent=2))
        games = collect(pool, play, matches, "Evaluation")
    summary = summarize(games)
    report = {"training_boards": [sample.game_id for sample in training],
              "coverage": audits, "summary": summary, "games": games}
    (args.out / "results.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
