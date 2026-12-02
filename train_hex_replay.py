"""Diagnose losses, train on alternative continuations, and benchmark search."""

import argparse
from copy import deepcopy
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from agents.CNNAgent.CNNAgent import CNN11Agent, CNN11LinearAgent, HexCNN, afterstates
from agents.CNNAgent.SearchAgent import (
    CNN11ReplayAgent, played, ranked, search, tactical_candidates, winning_moves,
)
from agents.QLearningAgent.QLearningAgent import BLUE, RED, WEIGHTS_PATH, greedy, legal_actions
from train_q_learning import INITIAL


SIZE = 11
TEST_OPENINGS = (None, (5, 5), (2, 8), (8, 2), (0, 5), (4, 7))
REPORT = Path("docs/cnn-replay-stats.json")


def load_model(path):
    model = HexCNN()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()


def tactical(model, cells, side, turn):
    wins, candidates = tactical_candidates(model, cells, SIZE, side, turn)
    return wins[0] if wins else candidates[0][0]


@torch.inference_mode()
def game(policy, opponent, learner, *, opening=None, start=None):
    cells, turn = start if start is not None else ([0] * (SIZE * SIZE), 1)
    history = []
    while True:
        side = RED if turn % 2 else BLUE
        if turn == 1 and opening is not None:
            action = opening[0] * SIZE + opening[1]
        else:
            action = (policy if side == learner else opponent)(cells, side, turn)
        history.append((cells, side, turn, action))
        if action in winning_moves(cells, SIZE, side):
            return side == learner, history
        cells = played(cells, SIZE, side, action)
        turn += 1


def coordinate(action):
    return "swap" if action == -1 else divmod(action, SIZE)


def replay_examples(model, older, linear, baseline):
    diagnostics = {}
    examples = []
    continuation = lambda cells, side, turn: tactical(model, cells, side, turn)
    for learner in (RED, BLUE):
        won, history = game(baseline, linear, learner)
        turns = [entry for entry in history if entry[1] == learner]
        missed = None
        for cells, side, turn, action in turns:
            wins = winning_moves(cells, SIZE, side)
            if wins and action not in wins:
                missed = {"turn": turn, "played": coordinate(action),
                          "winning_moves": [coordinate(move) for move in wins]}
                break
            if action in wins:
                continue
            threats = winning_moves(played(cells, SIZE, side, action), SIZE, -side)
            safe = [
                move for move in legal_actions(cells, SIZE, turn)
                if threats and not winning_moves(played(cells, SIZE, side, move), SIZE, -side)
            ]
            if safe:
                missed = {"turn": turn, "played": coordinate(action),
                          "opponent_wins_at": [coordinate(move) for move in threats],
                          "safe_moves": [coordinate(move) for move in safe]}
                break
        label = "Red" if learner == RED else "Blue"
        diagnostics[label] = {
            "won": won, "opening": coordinate(history[0][3]),
            "blue_reply": coordinate(history[1][3]), "first_missed_tactic": missed,
        }
        selected = [turns[0], turns[len(turns) // 2], turns[-1]]
        if missed:
            selected.append(next(entry for entry in turns if entry[2] == missed["turn"]))
        for cells, side, turn, action in {entry[2]: entry for entry in selected}.values():
            with torch.no_grad():
                wins, candidates = tactical_candidates(model, cells, SIZE, side, turn)
            alternatives = [*wins[:1], *(move for move, _ in candidates[:3]), action]
            if turn == 2:
                alternatives.append(-1)
            for move in dict.fromkeys(alternatives):
                with torch.no_grad():
                    encoded = afterstates(cells, SIZE, side, [move])
                outcome = move in wins
                if not outcome:
                    outcome, _ = game(
                        continuation, linear, learner,
                        start=(played(cells, SIZE, side, move), turn + 1),
                    )
                examples.append((encoded, 1.0 if outcome else -1.0))
        print(f"Replayed {label}: {diagnostics[label]}", flush=True)

    heuristic = lambda cells, side, turn: greedy(
        cells, SIZE, side, legal_actions(cells, SIZE, turn), INITIAL
    )[0]
    for opponent in (heuristic, older):
        for learner in (RED, BLUE):
            for opening in ((1, 3), (7, 7)):
                won, history = game(continuation, opponent, learner, opening=opening)
                for cells, side, turn, action in history:
                    if side == learner and turn > 1:
                        examples.append((afterstates(cells, SIZE, side, [action]), 1.0 if won else -1.0))
    return diagnostics, examples


def benchmark(policy, opponents):
    result = {}
    for name, opponent in opponents.items():
        result[name] = {}
        for learner, label in ((RED, "Red"), (BLUE, "Blue")):
            result[name][label] = [
                {"opening": opening, "won": game(policy, opponent, learner, opening=opening)[0]}
                for opening in TEST_OPENINGS
            ]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=CNN11ReplayAgent.checkpoint)
    parser.add_argument("--stats", type=Path, default=REPORT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(45)
    model = load_model(CNN11LinearAgent.checkpoint)
    older_model = load_model(CNN11Agent.checkpoint)
    weights = tuple(json.loads(WEIGHTS_PATH.read_text(encoding="utf-8"))["weights"])
    baseline = lambda cells, side, turn: ranked(model, cells, SIZE, side, turn)[0][0]
    older = lambda cells, side, turn: ranked(older_model, cells, SIZE, side, turn)[0][0]
    linear = lambda cells, side, turn: greedy(
        cells, SIZE, side, legal_actions(cells, SIZE, turn), weights
    )[0]
    heuristic = lambda cells, side, turn: greedy(
        cells, SIZE, side, legal_actions(cells, SIZE, turn), INITIAL
    )[0]
    diagnostics, examples = replay_examples(model, older, linear, baseline)
    trained = deepcopy(model)
    positions = torch.cat([position for position, _ in examples])
    targets = torch.tensor([target for _, target in examples])
    optimizer = torch.optim.Adam(trained.parameters(), lr=0.0001)
    for _ in range(5):
        for indices in torch.randperm(len(examples)).split(32):
            optimizer.zero_grad()
            loss = F.mse_loss(trained(positions[indices]), targets[indices])
            loss.backward()
            optimizer.step()
    print(f"Trained on {len(examples)} replay positions.", flush=True)
    torch.save(trained.state_dict(), args.checkpoint)
    policies = {
        "cnn": baseline,
        "search": lambda cells, side, turn: search(model, weights, cells, SIZE, side, turn),
        "replay_search": lambda cells, side, turn: search(trained, weights, cells, SIZE, side, turn),
    }
    results = {}
    for name, policy in policies.items():
        results[name] = benchmark(policy, {"linear_q": linear, "heuristic": heuristic})
        print(f"Finished {name} benchmark.", flush=True)
    report = {"diagnostics": diagnostics, "training_examples": len(examples), "evaluation": results}
    args.stats.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
