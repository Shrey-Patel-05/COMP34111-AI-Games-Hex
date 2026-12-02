from io import StringIO
import logging
import unittest

from agents.Baselines.DisagreementAgent import average_ranks
from agents.Baselines.two_distance import edge_distances
from experiments.fusekipedia import normalise_moves, replay
from experiments.hex_experiment import paired_summary
from src.AgentBase import AgentBase
from src.Colour import Colour
from src.Game import Game, logger
from src.Move import Move
from src.Player import Player


class RecordedPrefixAgent(AgentBase):
    def __init__(self, colour, prefix, cutoff, calls):
        super().__init__(colour)
        self.prefix, self.cutoff, self.calls = prefix, cutoff, calls

    def make_move(self, turn, board, opp_move):
        if turn <= self.cutoff:
            return self.prefix[turn - 1]
        self.calls.append((turn, self.colour, board.to_protocol_string(), opp_move))
        return Move(-2, -2)  # End the test after capturing the handoff.


class TestHexExperiment(unittest.TestCase):
    def test_resume_matches_scripted_engine_replay(self):
        fixtures = (
            ("1752048", "h1 g8 j7 j6 h7 g7 d8 d3 e5", False, Move(0, 7), Move(7, 6), Colour.BLUE),
            ("1753882", "a7 swap i3 h9 c9 h4 i4 h5 i5", True, Move(6, 0), Move(2, 8), Colour.BLUE),
        )
        level = logger.level
        self.addCleanup(logger.setLevel, level)
        logger.setLevel(logging.CRITICAL)
        for game_id, tokens, swapped, first, next_placement, to_move in fixtures:
            with self.subTest(game_id=game_id):
                prefix = normalise_moves([f"{turn} {token}"
                                          for turn, token in enumerate(tokens.split(), 1)])
                self.assertEqual(prefix[0], first)
                self.assertEqual(prefix[2 if swapped else 1], next_placement)
                self.assertEqual(prefix[1].is_swap(), swapped)
                sample = replay(game_id, prefix)[-1]
                state = sample.starting_position()
                self.assertEqual(state.turns_played, 9)
                self.assertEqual(state.to_move, to_move)

                observed = []
                for starting_position in (None, state):
                    players = [Player(colour.name, RecordedPrefixAgent(
                        colour, prefix, state.turns_played, observed,
                    )) for colour in (Colour.RED, Colour.BLUE)]
                    log = StringIO()
                    result = Game(*players, logDest=log, starting_position=starting_position).run()
                    self.assertEqual(result["win_method"], "BAD_MOVE")
                    if starting_position is not None:
                        self.assertEqual(sum(player.turn for player in players), 1)
                        self.assertTrue(log.getvalue().startswith("RED,"))
                self.assertEqual(observed, [(
                    state.turns_played + 1, to_move, sample.board, state.last_move,
                )] * 2)

    def test_bad_record_is_rejected(self):
        for rows in (["1 a7", "3 a8"], ["1 a7", "2 a12"], ["1 resign", "2 a8"]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                normalise_moves(rows)
        with self.assertRaisesRegex(ValueError, "Occupied cell"):
            replay("malformed", normalise_moves(["1 a7", "2 swap", "3 g1"]))

    def test_two_distance_uses_distinct_neighbours_and_tied_ranks(self):
        graph = {0: {2, 3}, 1: {2}, 2: {0, 1, 3}, 3: {0, 2}, 4: set()}
        self.assertEqual(edge_distances(graph, {0, 1}), {0: 1, 1: 1, 2: 2, 3: 3})
        self.assertEqual(average_ranks({0: 3, 1: 1, 2: 3, 3: 0}), {0: 1.5, 1: 3, 2: 1.5, 3: 4})

    def test_pair_summary_groups_both_colours_by_source_game(self):
        rows = [dict(game_id="record", colour=colour, variant=variant, winner=winner, end="WIN",
                     moves_ns={"contender": [100_000_000]})
                for colour, variant, winner in (
                    ("RED", "adaptive", "contender"), ("RED", "ordinary", "reference"),
                    ("BLUE", "adaptive", "contender"), ("BLUE", "ordinary", "contender"),
                )]
        result = paired_summary(rows, "ordinary")
        self.assertEqual(result["outcomes"], {"both_win": 1, "adaptive_only": 1,
                                             "control_only": 0, "both_lose": 0})
        self.assertEqual(result["source_games"], 1)
        self.assertEqual(result["win_rate_difference"], .5)
