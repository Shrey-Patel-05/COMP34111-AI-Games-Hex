from src.AgentBase import AgentBase
from src.Board import Board
from src.Colour import Colour
from src.Move import Move


class HumanAgent(AgentBase):
    """Read moves from a terminal when Hex runs with --debug."""

    def __init__(self, colour: Colour):
        super().__init__(colour)

    def make_move(self, turn: int, board: Board, opp_move: Move | None) -> Move:
        print(board.print_board(), end="")
        can_swap = turn == 2 and self.colour == Colour.BLUE
        options = "row column or swap" if can_swap else "row column"
        prompt = f"Turn {turn}, {self.colour.name.title()} ({options}): "

        while True:
            entry = input(prompt).strip().lower()
            if entry == "swap":
                if can_swap:
                    return Move(-1, -1)
                print("Only Blue can swap, on turn 2.")
                continue

            try:
                row, column = map(int, entry.split())
            except ValueError:
                print("Enter two integers separated by a space, such as 5 5.")
                continue

            if not (0 <= row < board.size and 0 <= column < board.size):
                print(f"Row and column must be between 0 and {board.size - 1}.")
            elif board.tiles[row][column].colour is not None:
                print("That tile is occupied.")
            else:
                return Move(row, column)
