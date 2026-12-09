"""Scale Azalea move supervision and compare direct play with replay lookahead."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from random import Random

import torch
from torch.nn import functional as F

from agents.CNNAgent.CNNAgent import afterstates
from agents.CNNAgent.SearchAgent import (
    CNN11AzaleaExpandedRootAgent, played, tactical_candidates, winning_moves,
)
from agents.QLearningAgent.QLearningAgent import legal_actions
from experiments import azalea_cnn_moves as bench
from experiments.azalea_cnn_expanded import board_from_cells, positions
from experiments.fusekipedia import select_samples
from experiments.hex_experiment import CACHE, load_samples
from src.Colour import Colour


CHECKPOINT = "weights_11x11_azalea_scaled.pt"
OLD_CHECKPOINT = CNN11AzaleaExpandedRootAgent.checkpoint


class CNN11AzaleaScaledAgent(CNN11AzaleaExpandedRootAgent):
    checkpoint = OLD_CHECKPOINT.with_name(CHECKPOINT)


class CNN11AzaleaScaledDirectAgent(CNN11AzaleaScaledAgent):
    def choose_action(self, cells, size, side, turn):
        wins, candidates = tactical_candidates(self.model, cells, size, side, turn)
        return wins[0] if wins else candidates[0][0]


def initialise_labels():
    bench.initialise()
    bench.agents["old"] = CNN11AzaleaExpandedRootAgent(Colour.RED)


def initialise_games(checkpoint):
    initialise_labels()
    bench.agents["search"] = CNN11AzaleaScaledAgent(Colour.RED, checkpoint)
    bench.agents["direct"] = CNN11AzaleaScaledDirectAgent(Colour.RED, checkpoint)


def dataset():
    prior_train, prior_test = positions()
    historic = tuple(row for split in ("pilot", "final")
                     for row in load_samples(CACHE / "positions.json", split, None))
    database = CACHE / "fusekipedia.sqlite3"
    previous = select_samples(
        database, 49, {"early": 42, "middle": 42, "late": 0},
        {"early": 12, "middle": 12, "late": 1}, exclude=historic,
    )["splits"]["final"]
    reserved = historic + tuple(prior_train + prior_test + previous)
    fresh = select_samples(
        database, 51, {"early": 8, "middle": 0, "late": 0},
        {"early": 8, "middle": 0, "late": 0}, exclude=reserved,
    )["splits"]
    more = select_samples(
        database, 52, {"early": 2, "middle": 0, "late": 0}, 0,
        exclude=reserved + tuple(fresh["pilot"] + fresh["final"]),
    )["splits"]["pilot"]
    pilot = load_samples(CACHE / "positions.json", "pilot", None)
    return prior_train + more + pilot, fresh["pilot"], fresh["final"]


@torch.inference_mode()
def label_line(job):
    sample, variation, plies = job
    rng = Random(int(sample.game_id) * 100 + variation)
    position, cells, side, turn = bench.load_position(sample)
    colour = position.to_move
    model = bench.agents["old"].model
    examples = []
    for ply in range(plies):
        bench.teacher.colour = colour
        ranking = bench.teacher.rank_position(
            turn, board_from_cells(cells), bench.SIZE * bench.SIZE, rng.randrange(2**31)
        )
        examples.append([cells, side, turn, ranking])
        if ply % 2 == variation % 2:
            wins, candidates = tactical_candidates(model, cells, bench.SIZE, side, turn)
            # Branch occasionally so the teacher sees several continuations per source game.
            choices = candidates[:4] if ply < 8 and variation else candidates[:1]
            move = wins[0] if wins else rng.choice(choices)[0]
        else:
            move = ranking[0]["cell"]
        if move in winning_moves(cells, bench.SIZE, side):
            break
        cells = played(cells, bench.SIZE, side, move)
        colour = Colour.opposite(colour)
        side = -side
        turn += 1
    return examples


def label_jobs(pool, jobs, path, target=None):
    done = set()
    distinct = {}

    def remember(row):
        done.add(tuple(row["job"]))
        for example in row["examples"]:
            cells, side, _, _ = example
            distinct.setdefault((tuple(cells), side), example)

    if path.exists():
        for line in path.read_text().splitlines():
            remember(json.loads(line))
    pending = [job for job in jobs if (job[0].game_id, job[1], job[2]) not in done]
    # Keep only one small wave in flight so reaching the target stops teacher work.
    with path.open("a") as file:
        for start in range(0, len(pending), 16):
            if target is not None and len(distinct) >= target:
                break
            wave = pending[start:start + 16]
            for (sample, variation, plies), examples in zip(wave, pool.map(label_line, wave)):
                row = {"job": [sample.game_id, variation, plies], "examples": examples}
                file.write(json.dumps(row) + "\n")
                file.flush()
                remember(row)
            print(f"{path.stem}: {len(distinct)} distinct positions from {len(done)} lines", flush=True)
    if target is not None and len(distinct) < target:
        raise RuntimeError(f"Collected {len(distinct)} distinct positions, below target {target}")
    return list(distinct.values())


def encode(example, rng=None):
    cells, side, turn, ranking = example
    actions = legal_actions(cells, bench.SIZE, turn)
    if rng is not None:
        preferred = [entry["cell"] for entry in ranking[:12]]
        remaining = [move for move in actions if move not in preferred]
        actions = preferred + rng.sample(remaining, min(12, len(remaining)))
    visits = {entry["cell"]: entry["visits"] ** 0.5 for entry in ranking}
    if not any(visits.values()):
        visits = {entry["cell"]: entry["prior"] for entry in ranking}
    targets = torch.tensor([visits.get(action, 0.0) for action in actions])
    return afterstates(cells, bench.SIZE, side, actions), targets / targets.sum(), actions.index(ranking[0]["cell"])


@torch.inference_mode()
def validate(model, batches):
    losses, coverage = [], 0
    for inputs, target, preferred in batches:
        logits = model(inputs)
        losses.append(-(target * F.log_softmax(5 * logits, dim=0)).sum().item())
        coverage += preferred in logits.topk(min(6, len(logits))).indices.tolist()
    return {"loss": sum(losses) / len(losses), "top_six": coverage, "positions": len(batches)}


def fit(training, validation, output, max_epochs):
    torch.manual_seed(53)
    model = CNN11AzaleaExpandedRootAgent.load_model(OLD_CHECKPOINT)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0002)
    rng = Random(53)
    train_batches = [encode(example, rng) for example in training]
    validation_batches = [encode(example) for example in validation]
    baseline = validate(model, validation_batches)
    history = [{"epoch": 0, **baseline}]
    print(f"Starting validation: {baseline}", flush=True)
    best = None
    best_epoch = 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        for indices in torch.randperm(len(train_batches)).split(32):
            inputs, targets, _ = zip(*(train_batches[index] for index in indices.tolist()))
            logits = model(torch.cat(inputs)).split([len(target) for target in targets])
            loss = torch.stack([
                -(target * F.log_softmax(5 * prediction, dim=0)).sum()
                for prediction, target in zip(logits, targets)
            ]).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        if epoch % 2 and epoch != max_epochs:
            continue
        model.eval()
        metrics = validate(model, validation_batches)
        history.append({"epoch": epoch, **metrics})
        torch.save(model.state_dict(), output / f"epoch-{epoch:02}.pt")
        key = (metrics["loss"], -metrics["top_six"])
        if best is None or key < best:
            best, best_epoch = key, epoch
            torch.save(model.state_dict(), output / CHECKPOINT)
        (output / "validation.json").write_text(json.dumps(
            {"best_epoch": best_epoch, "history": history}, indent=2
        ))
        print(f"Epoch {epoch}: {metrics}; best epoch {best_epoch}", flush=True)
        if epoch >= 8 and epoch - best_epoch >= 6:
            break
    return best_epoch, history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--target", type=int, default=5000)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--evaluate-epoch", type=int, help="Run the match test for a saved epoch")
    parser.add_argument("--out", type=Path, default=CACHE / "azalea-cnn-scale")
    args = parser.parse_args()
    if min(args.workers, args.target, args.epochs) < 1:
        parser.error("Workers, positions, and epochs must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    training, validation, testing = dataset()
    print(f"Sources: {len(training)} training, {len(validation)} validation, {len(testing)} test",
          flush=True)
    if args.evaluate_epoch is None:
        jobs = [(sample, variation, 34) for variation in range(3) for sample in training]
        with ProcessPoolExecutor(max_workers=args.workers, initializer=initialise_labels) as pool:
            train_labels = label_jobs(pool, jobs, args.out / "training-labels.jsonl", args.target)
            val_labels = label_jobs(pool, [(sample, 0, 8) for sample in validation],
                                   args.out / "validation-labels.jsonl")
        if {(tuple(row[0]), row[1]) for row in train_labels} & {
            (tuple(row[0]), row[1]) for row in val_labels
        }:
            raise RuntimeError("Training and validation contain a duplicate position")
        train_labels = Random(53).sample(train_labels, args.target)
        best_epoch, history = fit(train_labels, val_labels, args.out, args.epochs)
        checkpoint = args.out / CHECKPOINT
        report_path = args.out / "results.json"
    else:
        best_epoch = args.evaluate_epoch
        checkpoint = args.out / f"epoch-{best_epoch:02}.pt"
        if not checkpoint.is_file():
            parser.error(f"Missing saved checkpoint {checkpoint}")
        history = json.loads((args.out / "validation.json").read_text())["history"]
        report_path = args.out / f"results-epoch-{best_epoch:02}.json"
    matchups = (("direct", "search"), ("search", "old"), ("direct", "azalea"), ("search", "azalea"))
    matches = [(board, colour, name, opponent) for board in testing
               for colour in (Colour.RED, Colour.BLUE) for name, opponent in matchups]
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialise_games,
                             initargs=(checkpoint,)) as pool:
        games = bench.collect(pool, bench.play, matches, "Held-out games")
    summary = bench.summarize(games)
    report = {"labelled_positions": args.target, "evaluated_epoch": best_epoch,
              "validation": history, "training_sources": [board.game_id for board in training],
              "validation_sources": [board.game_id for board in validation],
              "test_sources": [board.game_id for board in testing], "summary": summary, "games": games}
    report_path.write_text(json.dumps(report, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
