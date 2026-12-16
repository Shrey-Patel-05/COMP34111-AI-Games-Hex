from functools import lru_cache
from math import log, sqrt
from random import Random, getrandbits
from time import perf_counter

from agents.Baselines.position import Position, neighbours
from src.AgentBase import AgentBase
from src.Board import Board
from src.Colour import Colour
from src.Move import Move


@lru_cache(maxsize=8)
def bridges(size):
    # For each endpoint, store the far endpoint and the two shared cells
    adjacent = neighbours(size)
    patterns = [[] for _ in adjacent]
    repairs = [[] for _ in adjacent]

    for near, around in enumerate(adjacent):
        for far in {j for i in around for j in adjacent[i]}:
            if far == near or far in around:
                continue

            shared = set(around).intersection(adjacent[far])

            if len(shared) == 2:
                a, b = sorted(shared)
                patterns[near].append((far, a, b))

                if near < far:
                    repairs[a].append((b, near, far))
                    repairs[b].append((a, near, far))

    return patterns, repairs


def save_bridge(position, last, player):
    # If the opponent takes one shared cell, play the other
    cells = position.cells

    for other, a, b in bridges(position.size)[1][last]:
        if cells[other] is None and cells[a] == cells[b] == player:
            return other
    return None


def save_edge(position, last, player):
    # Repair bridge between stone and goal edge.
    n = position.size
    axis = 0 if player == Colour.RED else 1
    edge = divmod(last, n)[axis]

    if edge not in (0, n - 1):
        return None

    for stone in position.neighbours[last]:
        if position.cells[stone] != player or divmod(stone, n)[axis] == edge:
            continue

        for other in position.neighbours[stone]:
            if position.cells[other] is None and divmod(other, n)[axis] == edge:
                return other

    return None


class Node:
    def __init__(self, bridge=False):
        self.visits = 0
        self.wins = 0
        self.children = {}
        self.untried = None
        self.amaf = {}
        self.bridge = bridge

    def estimate(self, cell):
        count, wins = self.amaf.get(cell, (0, 0))
        return (wins + 2) / (count + 4)


class MCTSRAVEAgent(AgentBase):
    MOVE_TIME_SECONDS = 0.2
    EXPLORATION = 0.7
    RAVE_EQUIV = 100.0
    BRIDGE_BIAS = 0.5
    WIDENING = 3.0

    def __init__(self, colour: Colour):
        super().__init__(colour)
        self.random = Random(getrandbits(64))

    def make_move(self, turn: int, board: Board, opp_move: Move | None) -> Move:
        deadline = perf_counter() + self.MOVE_TIME_SECONDS
        position = Position(board)
        forced = position.forced_move(self.colour)

        if forced is not None:
            return position.move(forced)

        if position.should_swap(turn, self.colour):
            return Move()

        root = Node()
        original = position.cells.copy()

        while perf_counter() < deadline:
            position.cells[:] = original
            self._simulate(position, root)

        if not root.children:
            return position.move(min(position.legal_moves(), key=position.centre_distance))

        best = max(root.children, key=lambda c: (
            root.children[c].visits, root.children[c].wins))

        return position.move(best)

    def _score(self, parent, cell, exploration):
        child = parent.children[cell]
        n = child.visits
        value = child.wins / n

        # RAVE
        count, wins = parent.amaf.get(cell, (0, 0))

        if count:
            beta = count / (count + n + count * n / self.RAVE_EQUIV)
            value += beta * (wins / count - value)

        # Progressive bias: a new bridge matters less as evidence accumulates.
        return value + exploration / sqrt(n) + self.BRIDGE_BIAS * child.bridge / (1 + n)

    def _select(self, position, node, player):
        if node.untried is None:
            node.untried = position.legal_moves()

            # Tactical search: only a winning move or a forced block matters.
            stones = len(position.cells) - len(node.untried)

            if node.visits and stones >= position.size - 1:
                forced = position.forced_move(player)
                if forced is not None:
                    node.untried = [forced]

            self.random.shuffle(node.untried)

        # Progressive widening lets RAVE guide short searches.
        if node.untried and len(node.children) < self.WIDENING * sqrt(node.visits + 1):
            # Use RAVE to pick from up to five untried moves.
            if node.amaf:
                moves = self.random.sample(
                    node.untried, min(5, len(node.untried)))
                cell = max(moves, key=node.estimate)
                node.untried.remove(cell)
            else:
                cell = node.untried.pop()
            cells = position.cells
            bridge = any(
                cells[far] == player and cells[a] is None and cells[b] is None
                for far, a, b in bridges(position.size)[0][cell]
            )

            node.children[cell] = Node(bridge=bridge)
            return cell

        exploration = self.EXPLORATION * sqrt(log(node.visits))
        return max(node.children, key=lambda c: self._score(node, c, exploration))

    def _simulate(self, position, root):
        node = root
        player = self.colour
        trace = []
        path = []

        while True:
            cell = self._select(position, node, player)
            path.append((node, player))
            node = node.children[cell]
            trace.append(cell)
            position.cells[cell] = player

            if position.wins_after(cell, player):
                winner = player
                break

            player = Colour.opposite(player)

            if not node.visits:
                winner = self._rollout(position, player, trace)
                break

        root.visits += 1

        for depth, (parent, side) in enumerate(path):
            won = winner == side
            child = parent.children[trace[depth]]
            child.visits += 1
            child.wins += won

            # AMAF only counts moves played by the same side.
            for cell in trace[depth::2]:
                count, wins = parent.amaf.get(cell, (0, 0))
                parent.amaf[cell] = count + 1, wins + won

    def _rollout(self, position, player, trace):
        moves = position.legal_moves()
        self.random.shuffle(moves)

        while moves:
            # Bridge-aware rollout: repair a threatened bridge before random play.
            cell = save_bridge(position, trace[-1], player)

            if cell is None:
                cell = save_edge(position, trace[-1], player)

            if cell is None:
                cell = moves.pop()
                if position.cells[cell] is not None:
                    continue

            position.cells[cell] = player
            trace.append(cell)

            if position.wins_after(cell, player):
                return player
            player = Colour.opposite(player)
