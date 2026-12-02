"""Root move potentials from van Rijswijck's Queenbee thesis, sections 5.1–5.4."""

from collections import deque

from agents.Baselines.position import Position
from src.Colour import Colour


def _empty_graph(position: Position, colour: Colour, moves: list[int]) -> dict[int, set[int]]:
    graph = {cell: {n for n in position.neighbours[cell] if position.cells[n] is None}
             for cell in moves}
    stones = {cell for cell, stone in enumerate(position.cells) if stone == colour}
    while stones:
        stack = [stones.pop()]
        boundary = set()
        while stack:
            for adjacent in position.neighbours[stack.pop()]:
                if adjacent in graph:
                    boundary.add(adjacent)
                elif adjacent in stones:
                    stones.remove(adjacent)
                    stack.append(adjacent)
        # A friendly chain makes all its bordering empty cells neighbours.
        for cell in boundary:
            graph[cell].update(boundary - {cell})
    return graph


def edge_distances(graph: dict[int, set[int]], contacts: set[int]) -> dict[int, int]:
    """A cell is reached when its second distinct neighbour has been reached."""
    distance = dict.fromkeys(contacts, 1)
    seen_once = set()
    queue = deque(contacts)
    while queue:
        cell = queue.popleft()
        for adjacent in graph[cell]:
            if adjacent in distance:
                continue
            if adjacent in seen_once:
                distance[adjacent] = distance[cell] + 1
                queue.append(adjacent)
            else:
                seen_once.add(adjacent)
    return distance


def board_potential(position: Position, colour: Colour, moves: list[int], cap: int) -> tuple[int, int]:
    """Return the capped two-distance potential and the count attaining its finite minimum."""
    graph = _empty_graph(position, colour, moves)
    first, second = (edge_distances(graph, position.edge_contacts(edge, colour))
                     for edge in position.edges[colour])
    best, mobility = float("inf"), 0
    for cell, distance in first.items():
        if cell not in second:
            continue
        potential = distance + second[cell]
        if potential < best:
            best, mobility = potential, 1
        elif potential == best:
            mobility += 1
    return min(best, cap), mobility


def two_distance_scores(position: Position, moves: list[int]) -> dict[int, int]:
    """Higher is better. Sum both colours' two-edge potentials with a finite cap."""
    scores = dict.fromkeys(moves, 0)
    for colour, edges in position.edges.items():
        graph = _empty_graph(position, colour, moves)
        for edge in edges:
            distance = edge_distances(graph, position.edge_contacts(edge, colour))
            for cell in moves:
                scores[cell] -= distance.get(cell, position.unreachable)
    return scores
