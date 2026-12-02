"""Time-bounded use of Azalea's pretrained CPU policy and upstream MCTS."""

import os
import sys
from time import perf_counter

from agents.Baselines.HybridRankingAgent import HybridRankingAgent
from src.AgentBase import AgentBase
from src.Colour import Colour
from src.Move import Move
from .prepare import CHECKPOINT, CHECKPOINT_SHA256, SOURCE, digest


class WideningOnlyAgent(HybridRankingAgent):
    """Keep the hybrid's tactical screening and search and omit learned ordering."""

    def _learned_order(self, position, shortlist):
        return shortlist


class PretrainedAzaleaAgent(AgentBase):
    MOVE_TIME_SECONDS = HybridRankingAgent.MOVE_TIME_SECONDS
    # Small batches let the upstream search stop between complete MCTS batches.
    MAX_BATCH_SIZE = 4

    def __init__(self, colour):
        super().__init__(colour)
        if not CHECKPOINT.is_file():
            raise FileNotFoundError("Run python -m experiments.azalea_benchmark.prepare first")
        if digest(CHECKPOINT) != CHECKPOINT_SHA256:
            raise ValueError("Azalea checkpoint did not match its pinned SHA-256")
        sys.path.insert(0, str(SOURCE.resolve()))

        import numpy as np
        import torch
        from azalea import mcts
        from azalea.game.hex import HexGame
        from azalea.policy import Policy

        self.np = np
        self.torch = torch
        self.mcts = mcts
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        self.policy = Policy()
        state = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
        self.policy.load_state_dict(state["policy"])
        self.policy.net.eval()
        self.policy.seed(int(os.environ.get("HEX_SEED") or 0))
        self.game = HexGame(self.policy.board_size)
        self.policy.reset()
        self.batch_size = min(self.MAX_BATCH_SIZE, self.policy.search_batch_size)
        self.previous_board = None

        # Compile Azalea's game operations and warm the network before the clock starts.
        with torch.inference_mode():
            self._batch()
            start = perf_counter()
            self._batch()
            self.batch_seconds = perf_counter() - start
        self.initial_batch_seconds = self.batch_seconds
        self.policy.tree.reset()

    def _batch(self):
        self.mcts.sample_paths(
            self.policy.tree, self.game, self.policy.net, 0, self.batch_size,
            self.policy.exploration_coef, 0.0, self.policy.exploration_noise_alpha, self.policy.rng,
        )

    def _advance(self, cell):
        self.policy.execute_action(cell, self.game.state.legal_moves)
        # Use the same JIT signature as Azalea's in-search moves.
        self.game.step(self.np.int32(cell))

    def _sync_position(self, board, opp_move):
        # Both boards use row-major coordinates with Red connecting rows.
        colours = {None: 0, Colour.RED: 1, Colour.BLUE: 2}
        cells = self.np.array([[colours[tile.colour] for tile in row] for row in board.tiles],
                              dtype=self.np.int32)
        side = colours[self.colour]
        if self.previous_board is not None and opp_move is not None:
            expected = self.previous_board.copy()
            expected[opp_move.x, opp_move.y] = 3 - side
            if self.np.array_equal(expected, cells):
                self._advance(opp_move.x * board.size + opp_move.y + 1)
                return
        self.game.impl.board[:] = cells
        self.game.impl.color = side
        self.game.impl.winner = 0
        self.policy.tree.reset()

    def _search_position(self, turn, board, opp_move):
        if turn <= 2 or board.size != self.policy.board_size:
            raise ValueError("Azalea benchmark requires 11×11 positions after the pie rule")
        deadline = perf_counter() + self.MOVE_TIME_SECONDS
        self._sync_position(board, opp_move)
        with self.torch.inference_mode():
            tree = self.policy.tree
            if not tree.root.is_evaluated():
                self.mcts.evaluate_root(tree, self.game, self.policy.net, self.policy.rng)
            while perf_counter() + max(.005, 1.2 * self.batch_seconds) < deadline:
                start = perf_counter()
                self._batch()
                self.batch_seconds = max(.9 * self.batch_seconds, perf_counter() - start)
        stats = tree.root.move_stats
        return self.game.state.legal_moves, stats

    def rank_position(self, turn, board, top, seed):
        """Search the supplied position from a fresh tree and report ranked moves."""
        self.policy.seed(seed)
        self.batch_seconds = self.initial_batch_seconds
        cells, stats = self._search_position(turn, board, None)
        ranking = stats.num_visits if stats.num_visits.any() else stats.prior_prob
        indices = self.np.argsort(-ranking, kind="stable")[:top]
        return [{"cell": int(cells[i]) - 1, "visits": int(stats.num_visits[i]),
                 "prior": float(stats.prior_prob[i])} for i in indices if ranking[i] > 0]

    def make_move(self, turn, board, opp_move):
        cells, stats = self._search_position(turn, board, opp_move)
        ranking = stats.num_visits if stats.num_visits.any() else stats.prior_prob
        cell = int(cells[int(self.np.argmax(ranking))])
        self._advance(cell)
        self.previous_board = self.game.state.board
        return Move(*divmod(cell - 1, board.size))
