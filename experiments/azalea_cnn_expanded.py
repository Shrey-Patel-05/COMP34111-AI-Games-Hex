"""Test a two-distance root slot and train a larger Azalea move-ranking policy."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import torch

from agents.CNNAgent.SearchAgent import (
    CNN11AzaleaExpandedRootAgent, CNN11AzaleaHybridRootAgent, CNN11AzaleaRootAgent,
    played, root_candidates, tactical_candidates, winning_moves,
)
from experiments import azalea_cnn_moves as bench
from experiments.fusekipedia import select_samples
from experiments.hex_experiment import CACHE, load_samples
from src.Board import Board
from src.Colour import Colour


CONTINUATION_PLIES = 10
EPOCHS = 24


def initialise_training():
    bench.initialise()
    bench.agents["split"] = CNN11AzaleaRootAgent(Colour.RED)


def initialise_evaluation(checkpoint):
    initialise_training()
    bench.agents["hybrid"] = CNN11AzaleaHybridRootAgent(Colour.RED)
    bench.agents["expanded"] = CNN11AzaleaExpandedRootAgent(Colour.RED, checkpoint)


def board_from_cells(cells):
    return Board.from_string("\n".join(
        " ".join(bench.SYMBOLS[cell] for cell in cells[offset:offset + bench.SIZE])
        for offset in range(0, len(cells), bench.SIZE)
    ))


@torch.inference_mode()
def label_line(sample):
    position, cells, side, turn = bench.load_position(sample)
    student = bench.agents["split"]
    colour = position.to_move
    examples = []
    for ply in range(CONTINUATION_PLIES):
        bench.teacher.colour = colour
        ranking = bench.teacher.rank_position(
            turn, board_from_cells(cells), bench.SIZE * bench.SIZE, int(sample.game_id) + ply
        )
        wins, candidates = tactical_candidates(student.model, cells, bench.SIZE, side, turn)
        shortlist = wins or [action for action, _ in candidates[:6]]
        missed = ranking[0]["cell"] not in shortlist
        examples.append(((cells, side, turn, ranking), missed))
        move = (student.choose_action(cells, bench.SIZE, side, turn)
                if ply % 2 == 0 else ranking[0]["cell"])
        if move in winning_moves(cells, bench.SIZE, side):
            break
        cells = played(cells, bench.SIZE, side, move)
        colour = Colour.opposite(colour)
        side = -side
        turn += 1
    return examples


@torch.inference_mode()
def audit(sample):
    position, cells, side, turn = bench.load_position(sample)
    bench.teacher.colour = position.to_move
    preferred = bench.teacher.rank_position(
        turn, position.board, 1, int(sample.game_id)
    )[0]["cell"]
    coverage = {}
    for name, agent in bench.agents.items():
        wins, candidates = tactical_candidates(agent.model, cells, bench.SIZE, side, turn)
        shortlist = wins or [action for action, _ in root_candidates(
            cells, bench.SIZE, candidates, 6, use_two_distance=agent.root_two_distance
        )]
        coverage[name] = preferred in shortlist
    return {"game_id": sample.game_id, "phase": sample.phase, "covered": coverage}


def positions():
    manifest = CACHE / "positions.json"
    database = CACHE / "fusekipedia.sqlite3"
    historic = tuple(row for split in ("pilot", "final")
                     for row in load_samples(manifest, split, None))
    prior = select_samples(
        database, 49, {"early": 42, "middle": 42, "late": 0},
        {"early": 12, "middle": 12, "late": 1}, exclude=historic,
    )["splits"]
    excluded = historic + tuple(prior["pilot"] + prior["final"])
    fresh = select_samples(
        database, 50, 0, {"early": 8, "middle": 8, "late": 0}, exclude=excluded,
    )["splits"]["final"]
    return prior["pilot"], fresh


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", type=Path, default=CACHE / "azalea-cnn-expanded")
    parser.add_argument("--azalea-only", action="store_true",
                        help="Evaluate all variants against Azalea using the saved expanded checkpoint")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.manual_seed(50)
    training, evaluation = positions()
    checkpoint = args.out / CNN11AzaleaExpandedRootAgent.checkpoint.name
    if args.azalea_only:
        games = [(board, colour, name, "azalea") for board in evaluation
                 for colour in (Colour.RED, Colour.BLUE) for name in ("split", "hybrid", "expanded")]
        with ProcessPoolExecutor(max_workers=args.workers, initializer=initialise_evaluation,
                                 initargs=(checkpoint,)) as pool:
            results = bench.collect(pool, bench.play, games, "Games against Azalea")
        summary = bench.summarize(results)
        (args.out / "azalea-results.json").write_text(json.dumps(
            {"summary": summary, "games": results}, indent=2
        ))
        print(json.dumps(summary, indent=2), flush=True)
        return

    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialise_training) as pool:
        lines = bench.collect(pool, label_line, training, "Labelled continuations")
    labelled = [entry for line in lines for entry in line]
    missed = [example for example, was_missed in labelled if was_missed]
    examples = [example for example, _ in labelled] + missed
    print(f"Training on {len(labelled)} labelled positions, including {len(missed)} shortlist misses.",
          flush=True)
    bench.fit(examples, checkpoint, initial=CNN11AzaleaRootAgent.checkpoint, epochs=EPOCHS)
    matchups = (("hybrid", "split"), ("expanded", "hybrid"), ("expanded", "split"))
    games = [(board, colour, name, opponent) for board in evaluation
             for colour in (Colour.RED, Colour.BLUE) for name, opponent in matchups]
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialise_evaluation,
                             initargs=(checkpoint,)) as pool:
        coverage = bench.collect(pool, audit, evaluation, "Root coverage")
        results = bench.collect(pool, bench.play, games, "Head-to-head games")
    summary = bench.summarize(results)
    report = {"training_boards": [sample.game_id for sample in training],
              "labelled_positions": len(labelled), "upweighted_misses": len(missed),
              "epochs": EPOCHS, "coverage": coverage, "summary": summary, "games": results}
    (args.out / "results.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
