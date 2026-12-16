"""Root features for developing routes, bridge patterns, and follow-ups."""

from functools import lru_cache

import numpy as np
from numba import njit

from agents.Baselines.fast_two_distance import _geometry
from agents.QLearningAgent.QLearningAgent import geometry
from src.Colour import Colour


STONES = {None: 0, Colour.RED: 1, Colour.BLUE: 2}


@njit(cache=True)
def path_distances(stones, adjacency, axis, side, edge):
    area = len(stones)
    distances = np.full(area, area + 1, dtype=np.int32)
    queue = np.empty(4 * area + 1, dtype=np.int32)
    head, tail = 0, 0
    # Seed zero-cost edge stones ahead of the one-cost empty edge cells.
    for value in (side, 0):
        for cell in range(area):
            if axis[cell] == edge and stones[cell] == value:
                distances[cell] = int(value == 0)
                queue[tail] = cell
                tail += 1
    while head != tail:
        cell = queue[head]
        head = (head + 1) % len(queue)
        for next_cell in adjacency[cell]:
            if next_cell < 0 or stones[next_cell] == 3 - side:
                continue
            weight = int(stones[next_cell] == 0)
            distance = distances[cell] + weight
            if distance >= distances[next_cell]:
                continue
            distances[next_cell] = distance
            if weight:
                queue[tail] = next_cell
                tail = (tail + 1) % len(queue)
            else:
                head = (head - 1) % len(queue)
                queue[head] = next_cell
    return distances


@njit(cache=True)
def edge_minimum(distances, axis, edge):
    result = len(distances) + 1
    for cell in range(len(distances)):
        if axis[cell] == edge:
            result = min(result, distances[cell])
    return result


def encode(position):
    return np.array([STONES[stone] for stone in position.cells], dtype=np.int8)


@lru_cache(maxsize=16)
def bridge_patterns(size, side):
    neighbours, bridges, _, _ = geometry(size)
    area = size * size
    patterns = list(bridges)
    for edge in (0, size - 1):
        for cell, adjacent in enumerate(neighbours):
            axis = divmod(cell, size)[side - 1]
            if abs(axis - edge) != 1:
                continue
            carriers = [other for other in adjacent if divmod(other, size)[side - 1] == edge]
            if len(carriers) == 2:
                patterns.append((cell, area, *carriers))
    return np.array(patterns, dtype=np.int32).reshape(-1, 4)


@njit(cache=True)
def bridge_changes(stones, side, own_patterns, foe_patterns):
    """Count new friendly two-carrier links and enemy links interrupted."""
    created = np.zeros(len(stones), dtype=np.int32)
    broken = np.zeros(len(stones), dtype=np.int32)
    for a, b, first, second in own_patterns:
        if stones[first] or stones[second]:
            continue
        if stones[a] == 0 and (b == len(stones) or stones[b] == side):
            created[a] += 1
        elif b < len(stones) and stones[a] == side and stones[b] == 0:
            created[b] += 1
    for a, b, first, second in foe_patterns:
        if (stones[a] == 3 - side and (b == len(stones) or stones[b] == 3 - side)
                and stones[first] == 0 and stones[second] == 0):
            broken[first] += 1
            broken[second] += 1
    return created, broken


def bridges_for(stones, size, side):
    return bridge_changes(stones, side, bridge_patterns(size, side), bridge_patterns(size, 3 - side))


@njit(cache=True)
def _circuit(stones, adjacency, axis, size, side):
    """Solve at unit voltage with opponent cells removed from the network."""
    area = len(stones)
    first = path_distances(stones, adjacency, axis, side, 0)
    last = path_distances(stones, adjacency, axis, side, size - 1)
    active = np.flatnonzero((first <= area) & (last <= area))
    index = np.full(area, -1, dtype=np.int32)
    for row, cell in enumerate(active):
        index[cell] = row
    voltage = np.zeros(area, dtype=np.float64)
    sensitivity = np.zeros(area, dtype=np.float64)
    if not len(active):
        return 0.0, sensitivity

    # A graph edge uses the sum of the half-cell resistances of its endpoints.
    resistance = np.where(stones == side, 0.05, 0.5)
    matrix = np.zeros((len(active), len(active)), dtype=np.float64)
    source = np.zeros(len(active), dtype=np.float64)
    for row, cell in enumerate(active):
        for other in adjacency[cell]:
            if other >= 0 and index[other] >= 0:
                conductance = 1.0 / (resistance[cell] + resistance[other])
                matrix[row, row] += conductance
                matrix[row, index[other]] = -conductance
        if axis[cell] == 0:
            source[row] = 1.0 / resistance[cell]
            matrix[row, row] += source[row]
        if axis[cell] == size - 1:
            matrix[row, row] += 1.0 / resistance[cell]
    solution = np.linalg.solve(matrix, source)
    for row, cell in enumerate(active):
        voltage[cell] = solution[row]

    total = 0.0
    for cell in active:
        if axis[cell] == 0:
            current = (1.0 - voltage[cell]) / resistance[cell]
            total += current
            sensitivity[cell] += current * current
        if axis[cell] == size - 1:
            current = voltage[cell] / resistance[cell]
            sensitivity[cell] += current * current
        for other in adjacency[cell]:
            if other >= 0 and index[other] >= 0:
                current = (voltage[cell] - voltage[other]) / (resistance[cell] + resistance[other])
                sensitivity[cell] += current * current
    # The sum of squared incident currents is the local sensitivity of the
    # circuit to a change in a cell's resistance, at fixed edge voltage.
    return total, sensitivity


def circuit_for(stones, size, side):
    adjacency, rows, columns = _geometry(size)
    return _circuit(stones, adjacency, rows if side == 1 else columns, size, side)


def current_for(stones, size, side):
    own_total, own = circuit_for(stones, size, side)
    foe_total, foe = circuit_for(stones, size, 3 - side)
    if own_total > 0:
        own /= own_total ** 2
    if foe_total > 0:
        foe /= foe_total ** 2
    return (own + 0.65 * foe).round(12)


@njit(cache=True)
def _followups(stones, moves, adjacency, rows, columns, size, side):
    own_axis = rows if side == 1 else columns
    foe_axis = columns if side == 1 else rows
    result = np.empty((len(moves), 4), dtype=np.int32)
    for index, cell in enumerate(moves):
        stones[cell] = side
        for mark, axis, offset in ((side, own_axis, 0), (3 - side, foe_axis, 2)):
            start = path_distances(stones, adjacency, axis, mark, 0)
            goal = path_distances(stones, adjacency, axis, mark, size - 1)
            cost = edge_minimum(start, axis, size - 1)
            count = 0
            for other in range(len(stones)):
                if stones[other] == 0 and start[other] + goal[other] - 1 == cost:
                    count += 1
            result[index, offset] = cost - int(count > 0)
            result[index, offset + 1] = count
        stones[cell] = 0
    return result


def followups_for(stones, moves, size, side):
    return _followups(stones, np.asarray(moves, dtype=np.int32), *_geometry(size), size, side)
