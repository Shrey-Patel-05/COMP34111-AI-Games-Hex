"""Use the HexZero policy to offer one candidate to Model E's alpha-beta search."""

from time import perf_counter

import numpy as np
import torch

from agents.Baselines.SearchArchitectureAgent import CurrentSlotBridgeResistanceAgent
from agents.Baselines.strategic_features import STONES
from agents.HexZero.HexZeroAgent import DEFAULT_WEIGHTS, HexZeroAgent, _load_model_from_checkpoint
from src.Colour import Colour


def encode_stones(cells, colour):
    """Encode from the chosen player's perspective, including HexZero's edge planes."""
    size = cells.shape[0]
    side = STONES[colour]
    cells = cells.T if colour == Colour.BLUE else cells
    out = np.zeros((3, size + 2, size + 2), dtype=np.float32)
    out[0, (0, -1), 1:-1] = 1
    out[1, 1:-1, (0, -1)] = 1
    out[0, 1:-1, 1:-1] = cells == side
    out[1, 1:-1, 1:-1] = cells == 3 - side
    out[2, 1:-1, 1:-1] = 1
    return out


def encode_position(position, colour):
    cells = np.array([STONES[stone] for stone in position.cells], dtype=np.uint8)
    return encode_stones(cells.reshape(position.size, position.size), colour)


class HexZeroPolicySlotAgent(CurrentSlotBridgeResistanceAgent):
    """Give one of the network's top six legal moves the last existing root slot."""

    POLICY_RESERVE = .022

    def __init__(self, colour):
        super().__init__(colour)
        torch.set_num_threads(1)
        self.policy_model = self._load_policy_model()

    def _load_policy_model(self):
        return HexZeroAgent(self.colour, shared_model=_load_model_from_checkpoint(DEFAULT_WEIGHTS))

    @torch.inference_mode()
    def _policy_logits(self, features):
        self.policy_model._states_np[0] = features
        logits, _ = self.policy_model._eval_leaves(1)
        return logits[0]

    def make_move(self, turn, board, opp_move):
        self.policy_candidate = None
        self.policy_searched = False
        return super().make_move(turn, board, opp_move)

    def _offer_root_slot(self, position, shortlist, candidates, survives=None):
        deadline = self.deadline - self.MOVE_TIME_SECONDS * (1 - self.TACTICAL_FRACTION)
        if (position.size != 11 or len(shortlist) < 2 or len(shortlist) == len(candidates)
                or perf_counter() >= deadline - self.POLICY_RESERVE):
            return shortlist
        scores = self._policy_logits(encode_position(position, self.colour)).reshape(11, 11)
        if self.colour == Colour.BLUE:
            scores = scores.T
        ranked = sorted(candidates, key=lambda cell: scores.flat[cell], reverse=True)
        for cell in ranked[:6]:
            if perf_counter() >= deadline:
                break
            if cell not in shortlist and (survives is None or survives(cell)):
                self.policy_candidate = cell
                return [*shortlist[:-1], cell]
        return shortlist

    def _search_root_candidate(self, position, cell, depth, alpha, beta):
        score = super()._search_root_candidate(position, cell, depth, alpha, beta)
        if depth == 2 and cell == self.policy_candidate:
            self.policy_searched = True
        return score
