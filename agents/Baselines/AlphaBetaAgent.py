from math import inf
from time import perf_counter

from agents.Baselines.position import Position
from src.AgentBase import AgentBase
from src.Board import Board
from src.Colour import Colour
from src.Move import Move


class SearchTimeout(Exception):
    """The current depth could not be completed within the move budget."""


class AlphaBetaAgent(AgentBase):
    """Full-width iterative-deepening negamax with alpha-beta pruning."""

    MOVE_TIME_SECONDS = 0.20
    BEAM_WIDTH: int | None = None

    def __init__(self, colour: Colour):
        super().__init__(colour)
        self.deadline = 0.0

    def make_move(self, turn: int, board: Board, opp_move: Move | None) -> Move:
        self.deadline = perf_counter() + self.MOVE_TIME_SECONDS
        position = Position(board)
        if position.should_swap(turn, self.colour):
            return Move(-1, -1)
        forced = position.forced_move(self.colour)
        if forced is not None:
            return position.move(forced)

        moves = sorted(position.legal_moves(), key=position.centre_distance)
        scores = position.score_moves(moves, self.colour, self.deadline)
        candidates = sorted(moves, key=lambda cell: scores.get(cell, -inf), reverse=True)
        # The shared opening policy handles the swap opportunity on turn 2.
        # The ordinary placement tree starts once that opportunity is over.
        if turn == 1:
            return position.move(candidates[0])
        return position.move(self._choose_move(position, candidates, scores))

    def _choose_move(self, position: Position, candidates: list[int], scores: dict[int, int]) -> int:
        max_depth = len(candidates)
        candidates = candidates[:self.BEAM_WIDTH]
        best = candidates[0]
        for depth in range(2, max_depth + 1):
            try:
                best = self._search_root(position, candidates, depth)
            except SearchTimeout:
                break
            candidates.remove(best)
            candidates.insert(0, best)
        return best

    def _search_root(self, position: Position, candidates: list[int], depth: int) -> int:
        bound = position.win_score + 1
        best, alpha = candidates[0], -bound
        for cell in candidates:
            score = self._search_move(position, cell, self.colour, depth, alpha, bound)
            if score > alpha:
                best, alpha = cell, score
        return best

    def _search_move(
        self, position: Position, cell: int, colour: Colour, depth: int, alpha: int, beta: int
    ) -> int:
        position.cells[cell] = colour
        try:
            return -self._negamax(position, colour, cell, depth - 1, -beta, -alpha)
        finally:
            position.cells[cell] = None

    def _evaluate_leaf(self, position: Position, colour: Colour) -> int | float:
        return position.evaluate(colour)

    def _ordered_replies(self, position: Position, colour: Colour) -> list[int]:
        moves = position.legal_moves()
        # Prefer nearby contestable cells without evaluating every afterstate.
        moves.sort(key=lambda cell: (
            -sum(position.cells[other] is not None for other in position.neighbours[cell]),
            position.centre_distance(cell),
        ))
        return moves[:self.BEAM_WIDTH]

    def _negamax(
        self, position: Position, previous: Colour, last_cell: int, depth: int, alpha: int, beta: int
    ) -> int:
        if perf_counter() >= self.deadline:
            raise SearchTimeout
        if position.wins_after(last_cell, previous):
            return -position.win_score
        colour = Colour.opposite(previous)
        if depth == 0:
            return self._evaluate_leaf(position, colour)

        wins = position.winning_moves(colour)
        if wins:
            return position.win_score
        threats = position.winning_moves(previous)
        if len(threats) > 1:
            return -position.win_score
        if threats:
            moves = list(threats)
        else:
            moves = self._ordered_replies(position, colour)

        best = -position.win_score
        for cell in moves:
            score = self._search_move(position, cell, colour, depth, alpha, beta)
            best = max(best, score)
            alpha = max(alpha, best)
            if alpha >= beta:
                break
        return best


class BeamAlphaBetaAgent(AlphaBetaAgent):
    """Run the same search with at most five ordered placements per node."""

    BEAM_WIDTH = 5
