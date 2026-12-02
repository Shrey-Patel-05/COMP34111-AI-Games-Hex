"""Collect completed search depths from the agent processes during the experiment."""

import json
import os
from pathlib import Path

from agents.Baselines.FastWeightedHybridAgent import FastWeightedHybridAgent
from agents.Baselines.HybridRankingAgent import HybridRankingAgent
from agents.Baselines.QSlotHybridAgent import QSlotHybridAgent
from agents.Baselines.WeightedHybridAgent import WeightedHybridAgent


class SearchTelemetry:
    def make_move(self, turn, board, opp_move):
        self.last_search = None
        self.shortlisted = 0
        self.depth_three = 0
        self.shortlist = []
        self.root_scores = {2: {}, 3: {}}
        move = super().make_move(turn, board, opp_move)
        search = self.last_search
        shallow = search["shallow"] if search is not None else 0
        if shallow != len(self.root_scores[2]) or not self.root_scores[2].keys() <= set(self.shortlist):
            raise RuntimeError("Logged depth-two scores do not match completed root searches")
        directory = Path(os.environ["HEX_LEAF_TRACE_DIR"])
        with (directory / f"{self.colour.name}.jsonl").open("a") as output:
            row = {"turn": turn, "searched": search is not None, "shortlisted": self.shortlisted,
                   "depth_two": shallow,
                   "depth_three": self.depth_three, "board": board.to_protocol_string(),
                   "played": move.x * board.size + move.y, "shortlist": self.shortlist,
                   "depth_two_scores": self.root_scores[2], "depth_three_scores": self.root_scores[3],
                   "q_slot": getattr(self, "q_slot", None)}
            output.write(json.dumps(row) + "\n")
        return move

    def _root_candidates(self, position, candidates, scores, two_scores):
        shortlist, fallback = super()._root_candidates(position, candidates, scores, two_scores)
        self.shortlisted = len(shortlist)
        self.shortlist = shortlist
        return shortlist, fallback

    def _search_root_candidate(self, position, cell, depth, alpha, beta):
        score = super()._search_root_candidate(position, cell, depth, alpha, beta)
        self.root_scores[depth][cell] = score
        if depth == 3:
            self.depth_three += 1
        return score


class TracedHybridAgent(SearchTelemetry, HybridRankingAgent):
    pass


class TracedWeightedHybridAgent(SearchTelemetry, WeightedHybridAgent):
    def __init__(self, colour):
        super().__init__(colour, weight=float(os.environ["HEX_LEAF_WEIGHT"]),
                         mobility=os.environ["HEX_LEAF_MOBILITY"] == "1")


class TracedFastWeightedHybridAgent(SearchTelemetry, FastWeightedHybridAgent):
    def __init__(self, colour):
        super().__init__(colour, weight=float(os.environ["HEX_LEAF_WEIGHT"]),
                         mobility=os.environ["HEX_LEAF_MOBILITY"] == "1")


class TracedQSlotHybridAgent(SearchTelemetry, QSlotHybridAgent):
    def __init__(self, colour):
        super().__init__(colour, weight=float(os.environ["HEX_LEAF_WEIGHT"]),
                         mobility=os.environ["HEX_LEAF_MOBILITY"] == "1")
