"""Experimental hybrid agents that change only the proposed extra root move."""

import json
import os
from pathlib import Path
from time import perf_counter

from agents.CNNAgent.SearchAgent import CNN11ReplayAgent
from experiments.azalea_benchmark.leaf_agents import TracedQSlotHybridAgent
from src.Board import Board
from src.Colour import Colour
from src.Move import Move


class WarmCNN11ReplayAgent(CNN11ReplayAgent):
    """Warm the CPU backend before the benchmark starts measuring moves."""

    def __init__(self, colour):
        import torch

        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        if not torch.backends.nnpack.is_available():
            torch.backends.nnpack.set_flags(False)
        super().__init__(colour)

        board = Board(11)
        board.set_tile_colour(5, 5, Colour.RED)
        board.set_tile_colour(4, 4, Colour.BLUE)
        board.set_tile_colour(4, 5, Colour.RED)
        board.set_tile_colour(5, 4, Colour.BLUE)
        if colour == Colour.BLUE:
            board.set_tile_colour(3, 5, Colour.RED)
            self.make_move(6, board, Move(3, 5))
        else:
            self.make_move(5, board, Move(5, 4))


class CNNSlotHybridAgent(TracedQSlotHybridAgent):
    def __init__(self, colour):
        super().__init__(colour)
        import torch
        from agents.CNNAgent.CNNAgent import HexCNN, afterstates

        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        if not torch.backends.nnpack.is_available():
            torch.backends.nnpack.set_flags(False)
        self.model = HexCNN()
        state = torch.load(CNN11ReplayAgent.checkpoint, map_location="cpu", weights_only=True)
        self.model.load_state_dict(state)
        self.model.eval()
        self.encode = afterstates
        self.inference_mode = torch.inference_mode
        with self.inference_mode():
            self.model(torch.zeros(112, 2, 11, 11))

    def _slot_values(self, cells, size, side, actions, deadline):
        if not actions or perf_counter() >= deadline:
            return {}
        with self.inference_mode():
            values = self.model(self.encode(cells, size, side, actions)).tolist()
        return dict(zip(actions, values, strict=True))


class RefitQSlotHybridAgent(TracedQSlotHybridAgent):
    def __init__(self, colour):
        super().__init__(colour)
        checkpoint = json.loads(Path(os.environ["HEX_GAP_LINEAR_WEIGHTS"]).read_text())
        self.slot_weights = tuple(checkpoint["weights_by_size"]["11"])

    def _slot_weights(self, size):
        return self.slot_weights if size == 11 else super()._slot_weights(size)
