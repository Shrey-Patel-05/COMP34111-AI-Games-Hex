from collections import deque
from functools import lru_cache
from math import inf
from time import perf_counter

from src.Board import Board
from src.Colour import Colour
from src.Move import Move
from src.Tile import Tile


@lru_cache(maxsize=8)
def neighbours(size: int) -> tuple[tuple[int, ...], ...]:
    offsets = tuple(zip(Tile.I_DISPLACEMENTS, Tile.J_DISPLACEMENTS))
    return tuple(
        tuple(
            (row + dr) * size + col + dc
            for dr, dc in offsets
            if 0 <= row + dr < size and 0 <= col + dc < size
        )
        for row in range(size)
        for col in range(size)
    )


class Position:
    """A private, mutable copy of the stones, indexed in row-major order."""

    def __init__(self, board: Board):
        self.size = size = board.size
        self.cells = [tile.colour for row in board.tiles for tile in row]
        self.neighbours = neighbours(size)
        self.edges = {
            Colour.RED: (range(size), range(size * (size - 1), size * size)),
            Colour.BLUE: (range(0, size * size, size), range(size - 1, size * size, size)),
        }
        self.unreachable = len(self.cells) + 1
        self.win_score = self.unreachable * 2

    def move(self, cell: int) -> Move:
        return Move(*divmod(cell, self.size))

    def centre_distance(self, cell: int) -> int:
        row, col = divmod(cell, self.size)
        middle = self.size - 1
        return abs(2 * row - middle) + abs(2 * col - middle)

    def should_swap(self, turn: int, colour: Colour) -> bool:
        if turn != 2 or colour != Colour.BLUE:
            return False
        opening = self.cells.index(Colour.RED)
        return self.centre_distance(opening) <= self.size // 2

    def legal_moves(self) -> list[int]:
        return [cell for cell, stone in enumerate(self.cells) if stone is None]

    def shortest_path(self, colour: Colour) -> int:
        """Use 0–1 BFS to count the empty cells on the cheapest connection."""
        start, goal = self.edges[colour]
        opponent = Colour.opposite(colour)
        distances = [self.unreachable] * len(self.cells)
        queue = deque()

        for cell in start:
            stone = self.cells[cell]
            if stone == colour:
                distances[cell] = 0
                queue.appendleft(cell)
            elif stone is None:
                distances[cell] = 1
                queue.append(cell)

        while queue:
            cell = queue.popleft()
            distance = distances[cell]
            if cell in goal:
                return distance
            for adjacent in self.neighbours[cell]:
                stone = self.cells[adjacent]
                if stone == opponent:
                    continue
                next_distance = distance + (stone is None)
                if next_distance < distances[adjacent]:
                    distances[adjacent] = next_distance
                    if stone is None:
                        queue.append(adjacent)
                    else:
                        queue.appendleft(adjacent)

        return self.unreachable

    def evaluate(self, colour: Colour) -> int:
        ours = self.shortest_path(colour)
        theirs = self.shortest_path(Colour.opposite(colour))
        return theirs - ours

    def wins_after(self, cell: int, colour: Colour) -> bool:
        """Only a chain containing the last placement can be newly complete."""
        start, goal = self.edges[colour]
        seen = {cell}
        stack = [cell]
        touches_start = touches_goal = False
        while stack:
            cell = stack.pop()
            touches_start |= cell in start
            touches_goal |= cell in goal
            if touches_start and touches_goal:
                return True
            for adjacent in self.neighbours[cell]:
                if adjacent not in seen and self.cells[adjacent] == colour:
                    seen.add(adjacent)
                    stack.append(adjacent)
        return False

    def edge_contacts(self, edge: range, colour: Colour) -> set[int]:
        """Empty cells touching an edge or a friendly chain from that edge."""
        stack = [cell for cell in edge if self.cells[cell] == colour]
        seen = set(stack)
        contacts = {cell for cell in edge if self.cells[cell] is None}
        while stack:
            for adjacent in self.neighbours[stack.pop()]:
                if self.cells[adjacent] is None:
                    contacts.add(adjacent)
                elif self.cells[adjacent] == colour and adjacent not in seen:
                    seen.add(adjacent)
                    stack.append(adjacent)
        return contacts

    def winning_moves(self, colour: Colour) -> set[int]:
        start, goal = self.edges[colour]
        return self.edge_contacts(start, colour) & self.edge_contacts(goal, colour)

    def forced_move(self, colour: Colour) -> int | None:
        wins = self.winning_moves(colour)
        if wins:
            return min(wins)
        threats = self.winning_moves(Colour.opposite(colour))
        # With multiple threats, blocking any one still leaves an immediate loss.
        return min(threats, default=None)

    def rank_moves(self, colour: Colour, deadline: float = inf) -> list[int]:
        """Rank placements by the resulting board score, breaking ties centrally."""
        moves = sorted(self.legal_moves(), key=self.centre_distance)
        scores = self.score_moves(moves, colour, deadline)
        return sorted(moves, key=lambda cell: scores.get(cell, -inf), reverse=True)

    def score_moves(self, moves: list[int], colour: Colour, deadline: float = inf) -> dict[int, int]:
        scores = {}
        for cell in moves:
            if perf_counter() >= deadline:
                break
            self.cells[cell] = colour
            try:
                scores[cell] = self.evaluate(colour)
            finally:
                self.cells[cell] = None
        return scores
