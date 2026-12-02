"""Linear afterstate evaluator for Hex."""

import json
from collections import deque
from functools import lru_cache
from pathlib import Path

from src.AgentBase import AgentBase
from src.Colour import Colour
from src.Move import Move
from src.Tile import Tile


FEATURES = (
    "bias", "connection", "opponent_connection", "bridges",
    "alternative_routes", "win",
)
WEIGHTS_PATH = Path(__file__).with_name("weights.json")
RED, BLUE = 1, -1


@lru_cache(maxsize=None)
def geometry(size):
    neighbors = []
    for x in range(size):
        for y in range(size):
            neighbors.append(tuple(
                (x + dx) * size + y + dy
                for dx, dy in zip(Tile.I_DISPLACEMENTS, Tile.J_DISPLACEMENTS)
                if 0 <= x + dx < size and 0 <= y + dy < size
            ))
    bridges = []
    for a, adjacent in enumerate(neighbors):
        reachable = {b for middle in adjacent for b in neighbors[middle]}
        for b in sorted(reachable.difference(adjacent)):
            if b > a:
                common = sorted(set(adjacent).intersection(neighbors[b]))
                if len(common) == 2:
                    bridges.append((a, b, *common))
    edges = {
        RED: (tuple(range(size)), tuple(range(size * (size - 1), size * size))),
        BLUE: (tuple(range(0, size * size, size)), tuple(range(size - 1, size * size, size))),
    }
    center = (size - 1) / 2
    order = sorted(range(size * size), key=lambda i: (
        (i // size - center) ** 2 + (i % size - center) ** 2, i,
    ))
    return neighbors, bridges, edges, order


def distances(cells, side, neighbors, sources):
    """0–1 BFS. Own stones cost zero, empty cells cost one, enemies block."""
    unreachable = len(cells) + 1
    dist = [unreachable] * len(cells)
    queue = deque()
    for i in sources:
        if cells[i] == side:
            dist[i] = 0
            queue.appendleft(i)
        elif cells[i] == 0:
            dist[i] = 1
            queue.append(i)
    while queue:
        i = queue.popleft()
        for j in neighbors[i]:
            if cells[j] == -side:
                continue
            cost = cells[j] == 0
            candidate = dist[i] + cost
            if candidate < dist[j]:
                dist[j] = candidate
                if cost:
                    queue.append(j)
                else:
                    queue.appendleft(j)
    return dist


def features(cells, size, side):
    neighbors, bridges, edges, _ = geometry(size)
    start, finish = edges[side]
    left = distances(cells, side, neighbors, start)
    own_cost = min(left[i] for i in finish)
    if own_cost == 0:
        # Encode terminal wins separately so their known target does not
        # shift estimates for positions that still have to be played out.
        return (0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
    enemy_start, enemy_finish = edges[-side]
    enemy_dist = distances(cells, -side, neighbors, enemy_start)
    enemy_cost = min(enemy_dist[i] for i in enemy_finish)
    alternatives = 0.0
    useful_bridges = 0.0
    if own_cost <= len(cells):
        right = distances(cells, side, neighbors, finish)
        # Count spare empty cells on minimum-cost or one-step-longer routes.
        corridor = sum(
            1.0 if left[i] + right[i] - 1 == own_cost else 0.5
            for i, cell in enumerate(cells)
            if cell == 0 and left[i] + right[i] - 1 <= own_cost + 1
        )
        alternatives = max(0.0, corridor - own_cost) / len(cells)
        for a, b, c, d in bridges:
            if cells[a] == cells[b] == side and cells[c] == cells[d] == 0:
                # Estimate the route cost if this bridge acts as a connection.
                through = min(left[a] + right[b], left[b] + right[a])
                useful_bridges += max(0.0, min(1.0, (own_cost + 2 - through) / 2))
    scale = size + 1
    return (
        1.0,
        1.0 - min(own_cost, scale) / scale,
        -(1.0 - min(enemy_cost, scale) / scale),
        min(1.0, useful_bridges / size),
        alternatives,
        0.0,
    )


def legal_actions(cells, size, turn):
    actions = [i for i in geometry(size)[3] if cells[i] == 0]
    if turn == 2:
        actions.append(-1)
    return actions


def afterstate(cells, size, side, action):
    if action == -1:
        reflected = [-cells[column * size + row] for row in range(size) for column in range(size)]
        return features(reflected, size, side)
    cells[action] = side
    try:
        return features(cells, size, side)
    finally:
        cells[action] = 0


def score(weights, vector):
    return sum(w * value for w, value in zip(weights, vector))


def greedy(cells, size, side, actions, weights):
    best = None
    for action in actions:
        vector = afterstate(cells, size, side, action)
        value = score(weights, vector)
        if best is None or value > best[2]:
            best = action, vector, value
    return best


class QLearningAgent(AgentBase):
    weights_path = WEIGHTS_PATH

    def __init__(self, colour: Colour):
        super().__init__(colour)
        checkpoint = json.loads(self.weights_path.read_text(encoding="utf-8"))
        if tuple(checkpoint["features"]) != FEATURES or len(checkpoint["weights"]) != len(FEATURES):
            raise ValueError("Checkpoint does not match the Hex feature model")
        self.weights = tuple(checkpoint["weights"])
        self.openings = checkpoint.get("openings", {})
        self.weights_by_size = {
            int(size): tuple(weights) for size, weights in checkpoint.get("weights_by_size", {}).items()
        }

    def make_move(self, turn, board, opp_move):
        if turn == 1 and self.colour == Colour.RED:
            opening = self.openings.get(str(board.size))
            if opening is not None:
                return Move(*opening)

        cells = [
            RED if tile.colour == Colour.RED else BLUE if tile.colour == Colour.BLUE else 0
            for row in board.tiles for tile in row
        ]
        side = RED if self.colour == Colour.RED else BLUE
        weights = self.weights_by_size.get(board.size, self.weights)
        action, _, _ = greedy(cells, board.size, side, legal_actions(cells, board.size, turn), weights)
        return Move() if action == -1 else Move(*divmod(action, board.size))


class OpeningQLearningAgent(QLearningAgent):
    """Continuation weights and size-specific openings from the opening experiment."""

    weights_path = Path(__file__).with_name("opening_weights.json")


class ContinuationQLearningAgent(OpeningQLearningAgent):
    """Opening agent with fine-tuned continuation weights on 11×11."""

    weights_path = Path(__file__).with_name("continuation_weights.json")
