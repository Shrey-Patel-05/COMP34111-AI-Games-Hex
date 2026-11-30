from math import inf
import unittest
from unittest.mock import patch

from agents.Baselines.HybridRankingAgent import HybridRankingAgent
from agents.Baselines.position import Position
from src.Board import Board
from src.Colour import Colour
from src.Move import Move


class TestHybridRanking(unittest.TestCase):
    def test_widens_to_c1_when_the_shortlist_allows_a_fork(self):
        rows = (
            "000000000R0", "00000000BR0", "0RB0000BR00", "0RBB00BR000",
            "0RRB0BR0000", "RBRRBR00000", "RB0BRB00000", "RB0RB000000",
            "RBRB0000000", "RBRRRRRRRRB", "RBBBBBBBBB0",
        )
        board = Board.from_string("\n".join(" ".join(row) for row in rows), 11)
        agent = HybridRankingAgent(Colour.BLUE)
        agent.MOVE_TIME_SECONDS = 1.0
        self.assertEqual(agent.make_move(59, board, Move(2, 1)), Move(0, 2))

    def test_defends_at_a6_instead_of_allowing_the_b5_fork(self):
        rows = (
            "0000000000R", "0000000000R", "00000000R0B", "0000000BBBR",
            "00BBBBBR000", "00000R00000", "00000000000", "00000000000",
            "R0000000000", "R0000000000", "R0000000000",
        )
        board = Board.from_string("\n".join(" ".join(row) for row in rows), 11)
        agent = HybridRankingAgent(Colour.RED)
        agent.MOVE_TIME_SECONDS = 1.0
        self.assertEqual(agent.make_move(20, board, Move(3, 7)), Move(5, 0))

    def test_learned_order_breaks_equal_search_scores(self):
        agent = HybridRankingAgent(Colour.RED)
        agent.deadline = inf
        position = Position(Board(11))
        candidates = position.legal_moves()
        with (
            patch.object(agent, "_shortlist", return_value=[0, 60]),
            patch.object(agent, "_search_move", return_value=0),
        ):
            self.assertEqual(agent._choose_move(position, candidates, dict.fromkeys(candidates, 0)), 60)
