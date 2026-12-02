from src.Board import Board
from src.Move import Move


class LegacySwapProtocol:
    """Translate for external binaries that implement swap by changing sides."""

    def __init__(self):
        self.swapped = False

    def command(self, turn: int, board: Board, opp_move: Move | None) -> str:
        if opp_move is None:
            prefix = "START;"
        elif opp_move.is_swap():
            self.swapped = True
            prefix = "SWAP;"
        else:
            x, y = opp_move.x, opp_move.y
            if self.swapped:
                x, y = y, x
            prefix = f"CHANGE;{x},{y}"

        board_string = board.to_protocol_string()
        if self.swapped:
            rows = board_string.split(",")
            swap_colours = str.maketrans("RB", "BR")
            board_string = ",".join("".join(column).translate(swap_colours) for column in zip(*rows))
        return f"{prefix};{board_string};{turn};"

    def move(self, x: int, y: int) -> Move:
        move = Move(y, x) if self.swapped else Move(x, y)
        if move.is_swap():
            self.swapped = True
        return move
