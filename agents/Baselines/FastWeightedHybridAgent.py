from agents.Baselines.WeightedHybridAgent import WeightedHybridAgent
from agents.Baselines.position import Position
from src.Board import Board
from src.Colour import Colour


class FastWeightedHybridAgent(WeightedHybridAgent):
    """Use the frozen weighted score with compiled two-distance propagation."""

    def __init__(self, colour: Colour, weight: float = 1.0, mobility: bool = True):
        super().__init__(colour, weight, mobility)
        from agents.Baselines.fast_two_distance import fast_board_potentials

        self.board_potentials = fast_board_potentials
        # Compile/load the kernel as part of the process startup budget.
        self.board_potentials(Position(Board(11)))

    def _leaf_potentials(self, position: Position, colour: Colour):
        red, blue = self.board_potentials(position)
        return (red, blue) if colour == Colour.RED else (blue, red)
