from time import perf_counter

from agents.Baselines.AlphaBetaAgent import SearchTimeout
from agents.Baselines.FastWeightedHybridAgent import FastWeightedHybridAgent
from agents.QLearningAgent.QLearningAgent import BLUE, RED, afterstate, legal_actions, score
from src.Colour import Colour


class QSlotHybridAgent(FastWeightedHybridAgent):
    """Reserve one root slot for the best eligible learned move outside the shortlist."""

    def make_move(self, turn, board, opp_move):
        self.q_slot = None
        return super().make_move(turn, board, opp_move)

    def _offer_root_slot(self, position, shortlist, candidates, survives=None):
        if len(shortlist) < 2:
            # Preserve the only known defence in narrow tactical positions.
            return shortlist
        side = RED if self.colour == Colour.RED else BLUE
        colours = {None: 0, Colour.RED: RED, Colour.BLUE: BLUE}
        cells = [colours[stone] for stone in position.cells]
        outside = set(candidates).difference(shortlist)
        deadline = self.deadline - self.MOVE_TIME_SECONDS * (1 - self.SHALLOW_FRACTION)
        if survives is not None:
            deadline = min(deadline, self.deadline - self.MOVE_TIME_SECONDS * (1 - self.TACTICAL_FRACTION))

        actions = [cell for cell in legal_actions(cells, position.size, turn=3) if cell in outside]
        values = self._slot_values(cells, position.size, side, actions, deadline)
        for candidate in sorted(values, key=values.__getitem__, reverse=True):
            if perf_counter() >= deadline:
                break
            try:
                if survives is not None and not survives(candidate):
                    continue
            except SearchTimeout:
                break
            self.q_slot = {"cell": candidate, "replaced": shortlist[-1], "value": values[candidate]}
            return [*shortlist[:-1], candidate]
        return shortlist

    def _slot_weights(self, size):
        return self.learned.weights_by_size.get(size, self.learned.weights)

    def _slot_values(self, cells, size, side, actions, deadline):
        weights = self._slot_weights(size)
        values = {}
        for candidate in actions:
            if perf_counter() >= deadline:
                return {}
            values[candidate] = score(weights, afterstate(cells, size, side, candidate))
        return values
