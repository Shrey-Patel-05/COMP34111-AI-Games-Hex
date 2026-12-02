from importlib.util import find_spec
from itertools import product
from random import Random
import unittest

from agents.Baselines.position import Position
from agents.Baselines.two_distance import board_potential
from src.Board import Board
from src.Colour import Colour


@unittest.skipUnless(find_spec("numba"), "requires the Azalea benchmark environment")
class TestFastTwoDistance(unittest.TestCase):
    def test_matches_reference_potentials_and_mobility(self):
        from agents.Baselines.fast_two_distance import fast_board_potentials

        rng = Random(7)
        for size in (2, 11):
            position = Position(Board(size))
            if size == 2:
                boards = product((None, *Colour), repeat=size * size)
            else:
                boards = (rng.choices((None, *Colour), weights=(empties, 1, 1), k=size * size)
                          for empties in (1, 2, 5, 10) for _ in range(25))
            for cells in boards:
                position.cells[:] = cells
                moves = position.legal_moves()
                expected = tuple(board_potential(position, side, moves, 2 * size) for side in Colour)
                self.assertEqual(fast_board_potentials(position), expected, cells)
