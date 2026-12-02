from agents.Baselines.HybridRankingAgent import HybridRankingAgent
from agents.Baselines.position import Position
from agents.Baselines.two_distance import board_potential
from src.Colour import Colour


LEAF_WEIGHTS = (0.0, 0.25, 0.5, 1.0)


class WeightedHybridAgent(HybridRankingAgent):
    """Evaluate both the cheapest connection and the two-distance at search leaves."""

    def __init__(self, colour: Colour, weight: float = 0.5, mobility: bool = False):
        super().__init__(colour)
        if weight not in LEAF_WEIGHTS:
            raise ValueError(f"Two-distance weight must be one of {LEAF_WEIGHTS}")
        self.weight = weight
        self.mobility = mobility

    def _evaluate_leaf(self, position: Position, colour: Colour) -> int | float:
        ordinary = position.evaluate(colour)
        if not self.weight and not self.mobility:
            return ordinary

        (ours, our_mobility), (theirs, their_mobility) = self._leaf_potentials(position, colour)
        primary = ordinary + self.weight * (theirs - ours)
        limit = position.win_score - 1
        primary = min(limit, max(-limit, primary))
        if not self.mobility:
            return primary

        # Primary scores are quarter-point multiples. The bounded secondary
        # term can decide a tie without reversing any primary comparison.
        return primary + (our_mobility - their_mobility) / (16 * len(position.cells))

    def _leaf_potentials(self, position: Position, colour: Colour):
        moves = position.legal_moves()
        cap = 2 * position.size
        return (board_potential(position, colour, moves, cap),
                board_potential(position, Colour.opposite(colour), moves, cap))

    def _extension_score(self, score: int | float) -> int | float:
        # Keep the original gap in primary score units, even with mobility.
        return round(4 * score) / 4 if self.mobility else score
