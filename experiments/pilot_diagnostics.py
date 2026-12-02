"""Trace the adaptive UCT pilot and replay the challenger orders on identical roots."""

import argparse
from hashlib import sha256
import json
import logging
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import agents.Baselines.DisagreementAgent as adaptive
from agents.Baselines.AlphaBetaAgent import SearchTimeout
from agents.Baselines.position import Position
from agents.Baselines.UCTAgent import UCTAgent
from experiments.hex_experiment import CACHE, load_samples, logger, play
from src.Board import Board
from src.Colour import Colour


class TracedDisagreementAgent(adaptive.DisagreementAgent):
    """Record root calls while delegating move selection to the original agent."""

    def make_move(self, turn, board, opp_move):
        self.trace = {"turn": turn, "searches": []}
        self.started = perf_counter()
        move = super().make_move(turn, board, opp_move)
        self.trace["think_ms"] = (perf_counter() - self.started) * 1000
        self.trace.update(board=board.to_protocol_string(), picked=move.x * board.size + move.y)
        with open(os.environ["HEX_DIAGNOSTICS_TRACE"], "a") as output:
            output.write(json.dumps(self.trace) + "\n")
        return move

    def _choose_move(self, position, candidates, scores):
        first_ms = (perf_counter() - self.started) * 1000
        self.trace.update(candidates=candidates, first_scores=scores, first_ms=first_ms)
        rank = adaptive.two_distance_scores

        def capture_second(*args):
            start = perf_counter()
            result = rank(*args)
            self.trace.update(second_ms=(perf_counter() - start) * 1000, second_scores=result)
            return result

        with patch.object(adaptive, "two_distance_scores", capture_second):
            return super()._choose_move(position, candidates, scores)

    def _search_move(self, position, cell, colour, depth, alpha, beta):
        search = super()._search_move
        self._search_move = search  # Only trace the outer call, outside recursive search.
        start = perf_counter()
        score = None
        try:
            score = search(position, cell, colour, depth, alpha, beta)
            return score
        finally:
            elapsed_ms = (perf_counter() - start) * 1000
            self.trace["searches"].append({
                "cell": cell, "depth": depth, "score": score, "alpha": alpha,
                "remaining_ms": (self.deadline - start) * 1000, "elapsed_ms": elapsed_ms,
            })
            del self._search_move


def replay_challengers(row, colour, reverse):
    """Compare orderings from the observed depth-2 results and completed leader."""
    searches = row["searches"]
    deep = [item for item in searches if item["depth"] == 3]
    if len(deep) < 2 or deep[1]["remaining_ms"] <= 0:
        return
    shallow = {item["cell"]: item["score"] for item in searches
               if item["depth"] == 2 and item["score"] is not None}
    leader = deep[0]["cell"]
    challengers = [cell for cell, score in shallow.items()
                   if cell != leader and shallow[leader] - score <= adaptive.DisagreementAgent.MAX_SHALLOW_GAP]
    first = adaptive.average_ranks({int(k): v for k, v in row["first_scores"].items()})
    second = adaptive.average_ranks({int(k): v for k, v in row["second_scores"].items()})
    orders = {
        "disagreement": sorted(challengers, key=lambda cell: (
            abs(first[cell] - second[cell]), shallow[cell],
        ), reverse=True),
        "close_score": sorted(challengers, key=shallow.__getitem__, reverse=True),
    }
    observed = [item["cell"] for item in deep[1:]]
    if observed != orders["disagreement"][:len(observed)]:
        raise RuntimeError("Recorded challenger order differs from reconstructed order")
    board = Board.from_string("\n".join(" ".join(line) for line in row["board"].split(",")), 11)
    position = Position(board)
    agent = adaptive.DisagreementAgent(colour)
    budget_ms = deep[1]["remaining_ms"]
    row["replays"] = {}
    for name in (reversed(orders) if reverse else orders):
        order = orders[name]
        score, picked = deep[0]["score"], leader
        attempted, completed = [], []
        agent.deadline = perf_counter() + budget_ms / 1000
        for cell in order:
            if perf_counter() >= agent.deadline:
                break
            attempted.append(cell)
            try:
                value = agent._search_move(position, cell, colour, 3, score, position.win_score + 1)
            except SearchTimeout:
                break
            completed.append(cell)
            if value > score:
                score, picked = value, cell
        row["replays"][name] = {"order": order, "attempted": attempted, "completed": completed,
                                "picked": picked}


def collect(pilot: Path, positions: Path, out: Path):
    logger.setLevel(logging.WARNING)
    plan = json.loads((pilot / "plan.json").read_text())
    if sha256(positions.read_bytes()).hexdigest() != plan["positions_sha256"]:
        raise ValueError("Positions differ from the original pilot")
    for path, digest in plan["source_file_checksums"].items():
        if sha256(Path(path).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Pilot source differs at {path}")
    samples = {sample.game_id: sample for sample in load_samples(positions, "pilot", None)}
    games = [json.loads(line) for line in (pilot / "games.jsonl").read_text().splitlines()]
    adaptive_games = [row for row in games if row["variant"] == "adaptive" and row["opponent"] == "uct"]
    if {(row["game_id"], row["colour"]) for row in adaptive_games} != {
        (game, colour.name) for game in samples for colour in (Colour.RED, Colour.BLUE)
    } or len(adaptive_games) != 2 * len(samples):
        raise ValueError("Expected one adaptive UCT game per pilot position and colour")
    out.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory() as temporary, (out / "games.jsonl").open("w", buffering=1) as output:
        trace_path = Path(temporary) / "trace.jsonl"
        with patch.dict(os.environ, HEX_DIAGNOSTICS_TRACE=str(trace_path)):
            for index, game in enumerate(adaptive_games, 1):
                trace_path.unlink(missing_ok=True)
                colour = Colour[game["colour"]]
                result = play(samples[game["game_id"]], TracedDisagreementAgent, UCTAgent,
                              colour, tuple(game["seeds"]))
                if result["end"] != "WIN" or result["warnings"]:
                    raise RuntimeError(result)
                turns = [json.loads(line) for line in trace_path.read_text().splitlines()]
                for row, ns in zip(turns, result["moves_ns"]["contender"], strict=True):
                    row["engine_ms"] = ns / 1e6
                output.write(json.dumps({
                    "game_id": game["game_id"], "colour": colour.name, "seeds": game["seeds"],
                    "original_winner": game["winner"], "winner": result["winner"], "turns": turns,
                }) + "\n")
                print(f"{index}/{len(adaptive_games)} games traced", flush=True)
    with (out / "order_replays.jsonl").open("w", buffering=1) as output:
        index = 0
        for line in (out / "games.jsonl").read_text().splitlines():
            game = json.loads(line)
            for row in game["turns"]:
                replay_challengers(row, Colour[game["colour"]], reverse=bool(index % 2))
                if "replays" in row:
                    output.write(json.dumps({
                        "game_id": game["game_id"], "colour": game["colour"], "turn": row["turn"],
                        "replays": row["replays"],
                    }) + "\n")
                    index += 1
    print(f"{index} matched order replays complete", flush=True)


if __name__ == "__main__":
    # The engine's subprocess imports the agent under its fully qualified module name.
    from experiments.pilot_diagnostics import collect as run_diagnostics

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, default=CACHE / "pilot")
    parser.add_argument("--positions", type=Path, default=CACHE / "positions.json")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run_diagnostics(args.pilot, args.positions, args.out)
