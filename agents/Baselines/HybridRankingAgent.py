from time import perf_counter

from agents.Baselines.AlphaBetaAgent import SearchTimeout
from agents.Baselines.CombinedRankingAgent import CombinedRankingAgent
from agents.Baselines.position import Position
from agents.QLearningAgent.QLearningAgent import (
    BLUE, RED, ContinuationQLearningAgent, afterstate, score,
)
from src.Colour import Colour


class HybridRankingAgent(CombinedRankingAgent):
    """Screen root tactics, widen after a forced loss and order with learned values."""

    TACTICAL_FRACTION = 0.45

    def __init__(self, colour: Colour):
        super().__init__(colour)
        self.learned = ContinuationQLearningAgent(colour)

    def _root_candidates(
        self, position: Position, candidates: list[int], scores: dict[int, int],
        two_scores: dict[int, int],
    ) -> tuple[list[int], int]:
        opponent = Colour.opposite(self.colour)
        if position.shortest_path(opponent) <= 2:
            shortlist = self._shortlist(candidates, scores, two_scores)
            shortlist = self._screen_forks(position, opponent, shortlist, candidates)
        else:
            shortlist = self._quiet_shortlist(position, candidates, scores, two_scores)
            shortlist = self._offer_root_slot(position, shortlist, candidates)
        shortlist = self._learned_order(position, shortlist)
        return shortlist, shortlist[0]

    def _quiet_shortlist(self, position, candidates, scores, two_scores):
        return self._shortlist(candidates, scores, two_scores)

    def _screen_forks(
        self, position: Position, opponent: Colour, shortlist: list[int], candidates: list[int],
    ) -> list[int]:
        deadline = self.deadline - self.MOVE_TIME_SECONDS * (1 - self.TACTICAL_FRACTION)
        safe = []
        try:
            # Our stone can remove an enemy reply or finish cell, but it cannot
            # create an enemy connection. Compute the possible forks once.
            forks = {}
            for reply in candidates:
                if perf_counter() >= deadline:
                    raise SearchTimeout
                position.cells[reply] = opponent
                try:
                    wins = position.winning_moves(opponent)
                    if len(wins) >= 2:
                        forks[reply] = wins
                finally:
                    position.cells[reply] = None
            if not forks:
                return self._offer_root_slot(position, shortlist, candidates)

            def survives(cell: int) -> bool:
                if perf_counter() >= deadline:
                    raise SearchTimeout
                position.cells[cell] = self.colour
                try:
                    for reply, wins in forks.items():
                        if reply == cell or len(wins) - (cell in wins) < 2:
                            continue
                        position.cells[reply] = opponent
                        try:
                            if not position.winning_moves(self.colour):
                                return False
                        finally:
                            position.cells[reply] = None
                    return True
                finally:
                    position.cells[cell] = None

            for cell in shortlist:
                if survives(cell):
                    safe.append(cell)
            if safe:
                return self._offer_root_slot(position, safe, candidates, survives)

            tactical_cells = set(forks).union(*forks.values())
            remaining = [cell for cell in candidates if cell not in shortlist]
            remaining.sort(key=lambda cell: cell not in tactical_cells)
            for cell in remaining:
                if survives(cell):
                    safe.append(cell)
                    if len(safe) == len(shortlist):
                        break
            if safe:
                return self._offer_root_slot(position, safe, candidates, survives)
        except SearchTimeout:
            pass
        return safe or shortlist

    def _offer_root_slot(self, position, shortlist, candidates, survives=None):
        return shortlist

    def _learned_order(self, position: Position, shortlist: list[int]) -> list[int]:
        if len(shortlist) < 2:
            return shortlist
        colour_values = {Colour.RED: RED, Colour.BLUE: BLUE, None: 0}
        cells = [colour_values[stone] for stone in position.cells]
        side = colour_values[self.colour]
        weights = self.learned.weights_by_size.get(position.size, self.learned.weights)
        priority = {}
        shallow_deadline = self.deadline - self.MOVE_TIME_SECONDS * (1 - self.SHALLOW_FRACTION)
        for cell in shortlist:
            if perf_counter() >= shallow_deadline:
                break
            priority[cell] = score(weights, afterstate(cells, position.size, side, cell))
        return sorted(shortlist, key=lambda cell: (cell in priority, priority.get(cell, 0.0)), reverse=True)
