from dataclasses import dataclass, field
from math import log, sqrt
from random import Random, getrandbits
from time import perf_counter

from agents.Baselines.position import Position
from src.AgentBase import AgentBase
from src.Board import Board
from src.Colour import Colour
from src.Move import Move


@dataclass(slots=True)
class Node:
    played_by: Colour
    untried: list[int]
    children: dict[int, "Node"] = field(default_factory=dict)
    winner: Colour | None = None
    visits: int = 0
    wins: int = 0


class UCTAgent(AgentBase):
    """Monte Carlo tree search with UCT selection and uniform random playouts."""

    MOVE_TIME_SECONDS = 0.20
    EXPLORATION = sqrt(2)

    def __init__(self, colour: Colour):
        super().__init__(colour)
        self.random = Random(getrandbits(64))

    def make_move(self, turn: int, board: Board, opp_move: Move | None) -> Move:
        deadline = perf_counter() + self.MOVE_TIME_SECONDS
        position = Position(board)
        if position.should_swap(turn, self.colour):
            return Move(-1, -1)
        forced = position.forced_move(self.colour)
        if forced is not None:
            return position.move(forced)
        if turn == 1:
            return position.move(position.rank_moves(self.colour, deadline)[0])

        original = position.cells.copy()
        legal_moves = position.legal_moves()
        fallback = min(legal_moves, key=position.centre_distance)
        self.random.shuffle(legal_moves)
        root = Node(self.opp_colour(), legal_moves)
        while perf_counter() < deadline:
            position.cells[:] = original
            self._simulate(position, root)

        best = max(root.children, key=lambda cell: root.children[cell].visits, default=fallback)
        return position.move(best)

    def _simulate(self, position: Position, root: Node) -> None:
        node = root
        path = [root]
        while node.winner is None:
            colour = Colour.opposite(node.played_by)
            if node.untried:
                cell = node.untried.pop()
                position.cells[cell] = colour
                child = Node(colour, position.legal_moves())
                self.random.shuffle(child.untried)
                if position.wins_after(cell, colour):
                    child.winner = colour
                node.children[cell] = child
                node = child
                path.append(node)
                break

            exploration = self.EXPLORATION * sqrt(log(node.visits))
            cell, node = max(
                node.children.items(),
                key=lambda entry: (
                    entry[1].wins / entry[1].visits + exploration / sqrt(entry[1].visits)
                ),
            )
            position.cells[cell] = colour
            path.append(node)

        winner = node.winner
        if winner is None:
            winner = self._rollout(position, Colour.opposite(node.played_by))
        for visited in path:
            visited.visits += 1
            visited.wins += visited.played_by == winner

    def _rollout(self, position: Position, colour: Colour) -> Colour:
        moves = position.legal_moves()
        self.random.shuffle(moves)
        opponent = Colour.opposite(colour)
        # Filling the board after a win cannot undo the winning connection.
        # A full Hex board has exactly one winner, so check once at the end.
        for cell in moves[::2]:
            position.cells[cell] = colour
        for cell in moves[1::2]:
            position.cells[cell] = opponent
        if position.shortest_path(colour) == 0:
            return colour
        return opponent
