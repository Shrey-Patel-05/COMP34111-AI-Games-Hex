import random
import unittest
from unittest.mock import patch

from agents.QLearningAgent.QLearningAgent import (
    BLUE, RED, ContinuationQLearningAgent, OpeningQLearningAgent, afterstate, features,
)
from agents.QLearningAgent import train_q_learning
from src.Board import Board
from src.Colour import Colour
from src.Move import Move


class TestQLearning(unittest.TestCase):
    def test_experimental_agent_plays_saved_openings(self):
        agent = OpeningQLearningAgent(Colour.RED)
        self.assertEqual(agent.make_move(1, Board(5), None), Move(4, 3))
        self.assertEqual(agent.make_move(1, Board(11), None), Move(10, 8))

    def test_continuation_weights_apply_only_to_the_trained_size(self):
        agent = ContinuationQLearningAgent(Colour.BLUE)
        baseline = OpeningQLearningAgent(Colour.BLUE)
        self.assertEqual(agent.weights, baseline.weights)
        self.assertNotEqual(agent.weights_by_size[11], baseline.weights)
        with patch("agents.QLearningAgent.QLearningAgent.greedy", return_value=(0, (), 0)) as greedy:
            for size, weights in ((5, baseline.weights), (11, agent.weights_by_size[11])):
                agent.make_move(2, Board(size), Move(1, 1))
                self.assertEqual(greedy.call_args.args[-1], weights)

    def test_afterstate_handles_swap_and_restores_cells(self):
        cells = [0, RED, 0, 0]
        self.assertEqual(afterstate(cells, 2, BLUE, -1), features([0, 0, BLUE, 0], 2, BLUE))
        self.assertEqual(afterstate(cells, 2, RED, 3)[-1], 1.0)
        self.assertEqual(cells, [0, RED, 0, 0])

    def test_bootstrap_and_terminal_targets(self):
        def scripted_greedy(cells, *args):
            return sum(cell != 0 for cell in cells), (1.0,), 0.25

        for side, expected in ((RED, [0.125, 1.0]), (BLUE, [-1.0])):
            with self.subTest(side=side):
                with patch.object(train_q_learning, "greedy", side_effect=scripted_greedy):
                    with patch.object(train_q_learning, "update") as update:
                        won, _, swapped = train_q_learning.play(
                            2, side, list(train_q_learning.INITIAL), "heuristic", random.Random(42),
                            alpha=0.1, gamma=0.5,
                        )
                self.assertEqual(won, side == RED)
                self.assertFalse(swapped)
                self.assertEqual([call.args[2] for call in update.call_args_list], expected)

    def test_forced_opening_and_swap_branches(self):
        weights = tuple(list(train_q_learning.INITIAL))
        for force_swap in (False, True):
            with self.subTest(force_swap=force_swap):
                decisions = []

                def scripted_greedy(cells, size, side, actions, model):
                    decisions.append((side, model is weights, -1 in actions))
                    return sum(cell != 0 for cell in cells), (1.0,), 0.25

                with patch.object(train_q_learning, "greedy", side_effect=scripted_greedy):
                    won, _, swapped = train_q_learning.play(
                        2, RED, weights, "heuristic", random.Random(42),
                        opening=0, force_swap=force_swap,
                    )
                self.assertEqual(swapped, force_swap)
                self.assertTrue(won)
                expected = [(BLUE, False, False), (RED, True, False)]
                if force_swap:
                    expected.insert(0, (RED, True, False))
                self.assertEqual(decisions, expected)
