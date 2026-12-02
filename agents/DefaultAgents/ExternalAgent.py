from subprocess import PIPE, Popen

from src.AgentBase import AgentBase
from src.Board import Board
from src.Colour import Colour
from src.Move import Move
from src.LegacySwapProtocol import LegacySwapProtocol
from copy import deepcopy


class ExternalAgent(AgentBase):
    """
    The class inherits from AgentBase, which is an abstract class.
    The AgentBase contains the colour property which you can use to get the agent's colour.
    You must implement the make_move method to make the agent functional.
    You CANNOT modify the AgentBase class, otherwise your agent might not function.
    """

    def __deepcopy__(self, memo):
        """
        Excludes the subprocess from deepcopy
        """
        cls = self.__class__
        result = cls.__new__(cls)
        memo[id(self)] = result
        result.__dict__ = {
            k: deepcopy(v, memo)
            for k, v in self.__dict__.items()
            if k != "agent_process"
        }
        result.agent_process = None
        return result

    def __init__(self, colour: Colour):
        super().__init__(colour)
        self.protocol = LegacySwapProtocol()
        # spawn a process that calls a compiled java NaiveAgent.class file and passes two arguments:
        # - "R" or "B" to tell the agent which colour it is
        # - 11, which is the size of the board
        self.agent_process = Popen(
            [
                "java",
                "-cp",
                "agents/DefaultAgents",
                "NaiveAgent",
                colour.to_protocol_char(),
                "11",
            ],
            stdout=PIPE,
            stdin=PIPE,
            text=True,
        )

    def make_move(self, turn: int, board: Board, opp_move: Move | None) -> Move:
        """The game engine will call this method to request a move from the agent.
        If the agent is to make the first move, opp_move will be None.
        If the opponent has made a move, opp_move will contain the opponent's move.
        If the opponent swaps, opp_move is Move(-1, -1).

        Args:
            turn (int): The current turn
            board (Board): The current board state
            opp_move (Move | None): The opponent's last move

        Returns:
            Move: The agent's move
        """
        command = self.protocol.command(turn, board, opp_move)

        # send the command to the agent process and get response
        self.agent_process.stdin.write(command + "\n")
        self.agent_process.stdin.flush()

        response = self.agent_process.stdout.readline().rstrip()
        if not response:
            raise RuntimeError(
                "External agent sent no move (exit code "
                f"{self.agent_process.poll()}): it may have crashed, or "
                "written its move without a newline or without flushing stdout."
            )

        # assuming the response takes the form "x,y" with -1,-1 if the agent wants to make a swap move
        x, y = response.split(",")
        return self.protocol.move(int(x), int(y))
