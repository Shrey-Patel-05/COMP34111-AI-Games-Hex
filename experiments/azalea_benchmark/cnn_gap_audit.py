"""Measure how often learned policies recover moves omitted by the Hex hybrid."""

import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
from time import perf_counter_ns

import torch
from torch.nn import functional as F

from agents.Baselines.FastWeightedHybridAgent import FastWeightedHybridAgent
from agents.Baselines.position import Position
from agents.CNNAgent.CNNAgent import afterstates
from agents.CNNAgent.SearchAgent import CNN11ReplayAgent
from agents.QLearningAgent.QLearningAgent import (
    BLUE, RED, ContinuationQLearningAgent, afterstate, legal_actions, score,
)
from experiments.azalea_benchmark.audit import AzaleaAudit
from experiments.azalea_benchmark.prepare import digest
from experiments.azalea_benchmark.weighted_experiment import save_json
from experiments.hex_experiment import CACHE, percentile
from src.Board import Board
from src.Colour import Colour


HYBRID = "compiled-hybrid"
DEVELOPMENT = CACHE / "q-slot/development/games.jsonl"
HELD_OUT = CACHE / "cnn11replay-benchmark/games.jsonl"
OUTPUT = CACHE / "cnn-gap-audit"
FROZEN = CACHE / "weighted-hybrid/frozen.json"


class SlotProbe(FastWeightedHybridAgent):
    """Replay the hybrid's tactical admission checks without the match clock."""

    def eligible(self, position, shortlist, actions):
        self.outside = set(actions).difference(shortlist)
        self.allowed = []
        self.deadline = float("inf")
        if len(shortlist) < 2:
            return self.allowed
        opponent = Colour.opposite(self.colour)
        if position.shortest_path(opponent) <= 2:
            self._screen_forks(position, opponent, list(shortlist), actions)
        else:
            self._offer_root_slot(position, shortlist, actions)
        return self.allowed

    def _offer_root_slot(self, position, shortlist, candidates, survives=None):
        if len(shortlist) >= 2:
            self.allowed = [cell for cell in candidates if cell in self.outside
                            and cell not in shortlist and (survives is None or survives(cell))]
        return shortlist

    def depth_two(self, position, cell):
        bound = position.win_score + 1
        return self._search_root_candidate(position, cell, 2, -bound, bound)


@dataclass
class Gap:
    game: dict
    trace: dict
    actions: list[int]
    target: int
    q: torch.Tensor
    cnn: torch.Tensor
    replay_move: int
    time_ms: dict
    target_depth_two: float


def read_games(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def label(args):
    games = [game for game in read_games(args.games) if game["search"].get(HYBRID)]
    board_ids = list(dict.fromkeys(game["game_id"] for game in games))
    selected = set(board_ids[args.shard::args.shards])
    audit = AzaleaAudit(top=3)
    labelled = []
    for game in games:
        if game["game_id"] not in selected:
            continue
        audit.add_rankings(game, game["seats"], game["seeds"])
        labelled.append(game)
    args.out.mkdir(parents=True, exist_ok=True)
    save_json(args.out / f"held-out-{args.shard + 1}-of-{args.shards}.json", labelled)
    print(f"Labelled {len(labelled)} games from {len(selected)} held-out boards.", flush=True)


def collect(games, cnn, cnn_features, agents):
    counts = Counter()
    gaps = []
    for game in games:
        side = Colour(game["seats"].index(HYBRID))
        probe = agents[side]
        sign = RED if side == Colour.RED else BLUE
        for trace in game["search"][HYBRID]:
            ranking = trace.get("azalea_ranked")
            if not ranking:
                continue
            counts[ranking[0]["status"]] += 1
            if ranking[0]["status"] != "omitted":
                continue
            shortlist = trace["shortlist"]
            if len(shortlist) < 2:
                counts["protected_single_candidate"] += 1
                continue
            rows = trace["board"].split(",")
            board = Board.from_string("\n".join(" ".join(row) for row in rows), len(rows))
            position = Position(board)
            codes = {None: 0, Colour.RED: RED, Colour.BLUE: BLUE}
            cells = [codes[stone] for stone in position.cells]
            actions = probe.eligible(position, shortlist, legal_actions(cells, board.size, trace["turn"]))
            target = ranking[0]["cell"]
            if target not in actions:
                counts["target_ineligible_after_screening"] += 1
                continue

            start = perf_counter_ns()
            q = torch.tensor([afterstate(cells, board.size, sign, action) for action in actions],
                             dtype=torch.float64)
            q_ms = (perf_counter_ns() - start) / 1e6
            start = perf_counter_ns()
            with torch.no_grad():
                features = cnn_features(afterstates(cells, board.size, sign, actions))
            cnn_ms = (perf_counter_ns() - start) / 1e6
            start = perf_counter_ns()
            replay_move = cnn.choose_action(cells, board.size, sign, trace["turn"])
            replay_ms = (perf_counter_ns() - start) / 1e6
            gaps.append(Gap(game, trace, actions, target, q, features, replay_move,
                            {"linear_q": q_ms, "cnn": cnn_ms, "cnn11replay": replay_ms},
                            probe.depth_two(position, target)))
    counts["eligible_omissions"] = len(gaps)
    assert counts["omitted"] == sum(counts[name] for name in (
        "eligible_omissions", "protected_single_candidate", "target_ineligible_after_screening",
    ))
    return counts, gaps


def fit(gaps, field, initial):
    """Fit a regularized listwise ranker on eligible excluded moves only."""
    examples = [getattr(gap, field) for gap in gaps]
    centered = [values - values.mean(dim=0) for values in examples]
    scale = torch.cat(centered).square().mean(dim=0).sqrt().clamp_min(1e-4)
    design = torch.nn.utils.rnn.pad_sequence(centered, batch_first=True)
    padded = torch.arange(design.shape[1]) >= torch.tensor([len(x) for x in examples])[:, None]
    targets = torch.tensor([gap.actions.index(gap.target) for gap in gaps])
    offset = torch.zeros_like(initial, requires_grad=True)
    optimizer = torch.optim.Adam([offset], lr=0.05)
    for _ in range(100):
        optimizer.zero_grad()
        logits = (design @ (initial + offset / scale)).masked_fill(padded, float("-inf"))
        loss = F.cross_entropy(logits, targets) + 0.02 * offset.square().sum()
        loss.backward()
        optimizer.step()
    return (initial + offset / scale).detach()


def ranking(values, actions):
    return [actions[index] for index in values.argsort(descending=True, stable=True).tolist()]


def gap_results(gaps, q_initial, cnn_initial, q_fit, cnn_fit):
    results = []
    for gap in gaps:
        q_values = [score(q_initial.tolist(), features) for features in gap.q.tolist()]
        rankings = {
            "linear_q": [action for _, action in sorted(zip(q_values, gap.actions),
                                                        key=lambda item: item[0], reverse=True)],
            "cnn": ranking(gap.cnn @ cnn_initial, gap.actions),
            "linear_q_azalea_fit": ranking(gap.q @ q_fit, gap.actions),
            "cnn_azalea_fit": ranking(gap.cnn @ cnn_fit, gap.actions),
            "cnn11replay": [gap.replay_move],
        }
        results.append({"game": gap.game["key"], "board_id": gap.game["game_id"],
                        "phase": gap.game["phase"], "turn": gap.trace["turn"],
                        "target": gap.target, "existing_shortlist": gap.trace["shortlist"],
                        "target_rank": {name: (order.index(gap.target) + 1 if gap.target in order else None)
                                        for name, order in rankings.items()},
                        "nominated": {name: order[0] for name, order in rankings.items()},
                        "time_ms": gap.time_ms,
                        "depth_two_delta": gap.target_depth_two - max(gap.trace["depth_two_scores"].values())})
    return results


def metrics(results):
    model_names = results[0]["target_rank"]
    policies = {}
    for name in model_names:
        ranks = [row["target_rank"][name] for row in results]
        policy = {"top_one": ranks.count(1)}
        if name != "cnn11replay":
            policy.update(top_three=sum(rank <= 3 for rank in ranks),
                          mean_reciprocal_rank=sum(1 / rank for rank in ranks) / len(ranks))
        times = [row["time_ms"][name] for row in results if name in row["time_ms"]]
        if times:
            policy["scoring_ms"] = {"median": percentile(times, 0.5), "p95": percentile(times, 0.95)}
        policies[name] = policy
    return {"model": policies, "azalea_depth_two_vs_best_recorded": Counter(
        "better" if row["depth_two_delta"] > 0 else "worse" if row["depth_two_delta"] < 0 else "tied"
        for row in results), "eligible_by_phase": Counter(row["phase"] for row in results)}


def evaluate(args):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if not torch.backends.nnpack.is_available():
        torch.backends.nnpack.set_flags(False)
    training = read_games(args.development)
    paths = [args.out / f"held-out-{shard + 1}-of-{args.shards}.json" for shard in range(args.shards)]
    held_out = [game for path in paths for game in json.loads(path.read_text())]
    expected = {game["key"] for game in read_games(args.held_out) if game["search"].get(HYBRID)}
    if len(held_out) != len(expected) or {game["key"] for game in held_out} != expected:
        raise ValueError("The held-out labels do not cover the expected games")
    train_ids = {game["game_id"] for game in training}
    test_ids = {game["game_id"] for game in held_out}
    if train_ids & test_ids:
        raise ValueError("Training and hold-out must use different starting boards")
    frozen = json.loads(FROZEN.read_text())["selected_for_final"]
    probes = {side: SlotProbe(side, frozen["weight"], frozen["mobility"]) for side in Colour}
    cnn = CNN11ReplayAgent(Colour.RED)
    cnn_features = torch.nn.Sequential(*list(cnn.model.children())[:-3])
    head = cnn.model[-3]
    with torch.no_grad():
        cnn_features(torch.zeros(112, 2, 11, 11))
    checkpoint = json.loads(ContinuationQLearningAgent.weights_path.read_text())
    q_initial = torch.tensor(checkpoint["weights_by_size"]["11"], dtype=torch.float64)
    cnn_initial = head.weight.detach().flatten().clone()

    train_counts, train_gaps = collect(training, cnn, cnn_features, probes)
    print(f"Collected {len(train_gaps)} training gaps from {len(train_ids)} starting boards.", flush=True)
    q_fit = fit(train_gaps, "q", q_initial)
    cnn_fit = fit(train_gaps, "cnn", cnn_initial)
    test_counts, test_gaps = collect(held_out, cnn, cnn_features, probes)
    print(f"Collected {len(test_gaps)} held-out gaps from {len(test_ids)} starting boards.", flush=True)

    train_results = gap_results(train_gaps, q_initial, cnn_initial, q_fit, cnn_fit)
    test_results = gap_results(test_gaps, q_initial, cnn_initial, q_fit, cnn_fit)
    save_json(args.out / "summary.json", {
        "training": {"starting_boards": sorted(train_ids), "counts": train_counts, **metrics(train_results)},
        "held_out": {"starting_boards": sorted(test_ids), "counts": test_counts, **metrics(test_results)},
        "inputs_sha256": {str(path): digest(path) for path in
                          (args.development, args.held_out, FROZEN, *paths, CNN11ReplayAgent.checkpoint,
                           ContinuationQLearningAgent.weights_path)},
    })
    save_json(args.out / "turns.json", {"training": train_results, "held_out": test_results})
    checkpoint["weights_by_size"]["11"] = q_fit.tolist()
    save_json(args.out / "linear-q-gap-weights.json", checkpoint)
    with torch.no_grad():
        head.weight.copy_(cnn_fit.unsqueeze(0))
    torch.save(cnn.model.state_dict(), args.out / "cnn-gap-weights.pt")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    labels = stages.add_parser("label")
    labels.add_argument("--games", type=Path, default=HELD_OUT)
    labels.add_argument("--out", type=Path, default=OUTPUT)
    labels.add_argument("--shard", type=int, default=0)
    labels.add_argument("--shards", type=int, default=1)
    labels.set_defaults(execute=label)
    assessment = stages.add_parser("evaluate")
    assessment.add_argument("--development", type=Path, default=DEVELOPMENT)
    assessment.add_argument("--held-out", type=Path, default=HELD_OUT)
    assessment.add_argument("--out", type=Path, default=OUTPUT)
    assessment.add_argument("--shards", type=int, default=4)
    assessment.set_defaults(execute=evaluate)
    args = parser.parse_args()
    if args.stage == "label" and not 0 <= args.shard < args.shards:
        parser.error("label shard must be in [0, shards)")
    args.execute(args)


if __name__ == "__main__":
    main()
