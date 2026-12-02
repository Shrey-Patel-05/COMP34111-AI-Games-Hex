"""Compiled form of the two-distance graph and propagation used at search leaves."""

from functools import lru_cache

import numpy as np
from numba import njit

from agents.Baselines.position import neighbours
from src.Colour import Colour


@lru_cache(maxsize=8)
def _geometry(size):
    adjacency = np.full((size * size, 6), -1, dtype=np.int32)
    for cell, adjacent in enumerate(neighbours(size)):
        adjacency[cell, :len(adjacent)] = adjacent
    indices = np.arange(size * size, dtype=np.int32)
    return adjacency, indices // size, indices % size


@njit(cache=True)
def _propagate(graph, contacts):
    size = len(contacts)
    distances = np.zeros(size, dtype=np.int32)
    seen_once = np.zeros(size, dtype=np.bool_)
    queue = np.empty(size, dtype=np.int32)
    tail = 0
    for cell in range(size):
        if contacts[cell]:
            distances[cell] = 1
            queue[tail] = cell
            tail += 1
    head = 0
    while head < tail:
        cell = queue[head]
        head += 1
        for adjacent in range(size):
            if not graph[cell, adjacent] or distances[adjacent] != 0:
                continue
            if seen_once[adjacent]:
                distances[adjacent] = distances[cell] + 1
                queue[tail] = adjacent
                tail += 1
            else:
                seen_once[adjacent] = True
    return distances


@njit(cache=True)
def _potential(stones, adjacency, axis, side, size):
    area = len(stones)
    graph = np.zeros((area, area), dtype=np.bool_)
    first_contacts = np.zeros(area, dtype=np.bool_)
    second_contacts = np.zeros(area, dtype=np.bool_)
    visited = np.zeros(area, dtype=np.bool_)
    stack = np.empty(area, dtype=np.int32)
    boundary = np.empty(area, dtype=np.int32)
    boundary_mark = np.full(area, -1, dtype=np.int32)
    for cell in range(area):
        if stones[cell] == 0:
            first_contacts[cell] |= axis[cell] == 0
            second_contacts[cell] |= axis[cell] == size - 1
            for adjacent in adjacency[cell]:
                if adjacent >= 0 and stones[adjacent] == 0:
                    graph[cell, adjacent] = True
        elif stones[cell] == side and not visited[cell]:
            # A component adds a clique on its bordering empties. Components
            # touching an edge also seed its propagation from those empties.
            visited[cell] = True
            stack[0] = cell
            length, border_count = 1, 0
            touches_first, touches_second = False, False
            while length:
                length -= 1
                stone = stack[length]
                touches_first |= axis[stone] == 0
                touches_second |= axis[stone] == size - 1
                for adjacent in adjacency[stone]:
                    if adjacent < 0:
                        continue
                    if stones[adjacent] == 0 and boundary_mark[adjacent] != cell:
                        boundary_mark[adjacent] = cell
                        boundary[border_count] = adjacent
                        border_count += 1
                    elif stones[adjacent] == side and not visited[adjacent]:
                        visited[adjacent] = True
                        stack[length] = adjacent
                        length += 1
            for i in range(border_count):
                a = boundary[i]
                first_contacts[a] |= touches_first
                second_contacts[a] |= touches_second
                for j in range(i):
                    b = boundary[j]
                    graph[a, b] = True
                    graph[b, a] = True

    first = _propagate(graph, first_contacts)
    second = _propagate(graph, second_contacts)
    cap = 2 * size
    best, mobility = 2 * area + 1, 0
    for cell in range(area):
        if first[cell] and second[cell]:
            potential = first[cell] + second[cell]
            if potential < best:
                best, mobility = potential, 1
            elif potential == best:
                mobility += 1
    return min(best, cap), mobility


@njit(cache=True)
def _both_potentials(stones, adjacency, rows, columns, size):
    return (_potential(stones, adjacency, rows, 1, size),
            _potential(stones, adjacency, columns, 2, size))


_STONE = {None: 0, Colour.RED: 1, Colour.BLUE: 2}


def fast_board_potentials(position):
    """Return the potential and mobility pairs for Red and Blue, in that order."""
    stones = np.fromiter((_STONE[stone] for stone in position.cells), dtype=np.int8,
                         count=len(position.cells))
    return _both_potentials(stones, *_geometry(position.size), position.size)
