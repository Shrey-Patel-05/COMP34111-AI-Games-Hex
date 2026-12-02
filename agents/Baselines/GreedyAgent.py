from agents.Baselines.position import Position
from src.AgentBase import AgentBase
from src.Board import Board
from src.Colour import Colour
from src.Move import Move


class GreedyAgent(AgentBase):
    """Play the placement with the best immediate shortest-path score."""

    def __init__(self, colour: Colour):
        super().__init__(colour)

    def make_move(self, turn: int, board: Board, opp_move: Move | None) -> Move:
        position = Position(board)
        if position.should_swap(turn, self.colour):
            return Move(-1, -1)
        forced = position.forced_move(self.colour)
        if forced is not None:
            return position.move(forced)
        return position.move(position.rank_moves(self.colour)[0])
