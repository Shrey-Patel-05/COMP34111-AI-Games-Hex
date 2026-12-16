from dataclasses import dataclass, field
from math import sqrt
from random import Random, getrandbits
from time import perf_counter

from agents.Baselines.position import Position
from agents.HexZero.HexZeroAgent import HexZeroAgent, _FastHexBoard, _find_one_move_connection
from agents.QLearningAgent.QLearningAgent import QLearningAgent
from src.AgentBase import AgentBase
from src.Board import Board
from src.Colour import Colour
from src.Move import Move


@dataclass(slots=True)
class MCTSSelector:
    visits: int = 0
    wins: int = 0
    children: dict[int, "MCTSSelector"] = field(default_factory=dict)
    priors: dict[int, float] | None = None
    amaf: dict[int, tuple[int, int]] = field(default_factory=dict)

    def value(self, cell: int, equiv: float) -> float:
        child = self.children.get(cell)
        count, wins = self.amaf.get(cell, (0, 0))

        if child is None:
            # Start unseen with two wins and two losses.
            return (wins + 2) / (count + 4) if equiv > 0 else 0.5

        n = child.visits
        direct = child.wins / n

        if not count or equiv <= 0:
            return direct

        beta = count / (count + n + count * n / equiv)
        return direct + beta * (wins / count - direct)


class MCTSSelectorAgent(AgentBase):
    # Chooses between HexZero and Q-learning using PUCT with RAVE

    MOVE_TIME_SECONDS = 0.30
    OVERRIDE_MARGIN = 0.05
    C_PUCT = 1.5
    RAVE_EQUIV = 100.0
    MIN_VISITS = 32

    def __init__(self, colour: Colour):
        super().__init__(colour)
        self.random = Random(getrandbits(64))
        self.hexzero = HexZeroAgent(colour, move_time_seconds=0.12)
        self.qlearning = QLearningAgent(colour)

    def make_move(self, turn: int, board: Board, opp_move: Move | None) -> Move:
        deadline = perf_counter() + self.MOVE_TIME_SECONDS
        position = Position(board)
        forced = position.forced_move(self.colour)

        if forced is not None:
            return position.move(forced)

        self.hexzero.colour = self.qlearning.colour = self.colour
        hex_move = self.hexzero.make_move(turn, board, opp_move)
        q_move = self.qlearning.make_move(turn, board, opp_move)

        if hex_move == q_move:
            return hex_move

        return self._evaluate(board, turn, hex_move, q_move, deadline)

    def _evaluate(self, board: Board, turn: int, hex_move: Move, q_move: Move, deadline: float) -> Move:
        hex_root, q_root = MCTSSelector(), MCTSSelector()

        branches = (
            (self._branch(board, turn, hex_move), hex_root),
            (self._branch(board, turn, q_move), q_root),
        )

        # Both use same shuffled rollout order
        order = sorted(
            {cell for state, _ in branches for cell in state.legal_moves()})

        while perf_counter() < deadline:
            self.random.shuffle(order)
            for state, root in branches:
                winner = self._playout(state.copy(), root, order)
                root.visits += 1
                root.wins += winner == self.colour.value

        if hex_root.visits < self.MIN_VISITS:
            return hex_move

        hex_score = hex_root.wins / hex_root.visits
        q_score = q_root.wins / q_root.visits

        return q_move if q_score > hex_score + self.OVERRIDE_MARGIN else hex_move

    def _branch(self, board: Board, turn: int, move: Move) -> _FastHexBoard:
        position = Position(board)
        next_player = self.opp_colour()

        if not move.is_swap():
            position.cells[move.x * board.size + move.y] = self.colour

        # Include likely swap when evaluating Red opening
        if move.is_swap() or (turn == 1 and position.should_swap(2, Colour.BLUE)):
            opening = position.cells.index(Colour.RED)
            row, col = divmod(opening, board.size)
            position.cells[opening] = None
            position.cells[col * board.size + row] = Colour.BLUE
            next_player = Colour.RED

        state = _FastHexBoard(board.size)

        for cell, colour in enumerate(position.cells):
            if colour is not None:
                state.current_player = colour.value
                state.play_unchecked(cell)

        state.current_player = next_player.value
        return state

    def _priors(self, state: _FastHexBoard) -> dict[int, float]:
        player = state.current_player

        for side in (player, 1 - player):
            forced = _find_one_move_connection(state, side)
            if forced is not None:
                return {forced: 1.0}

        weights = {}
        moves = state.legal_moves()

        for cell in moves:
            friendly, enemy = set(), set()

            for other in state._neighbors[cell]:
                stone = state.cells[other]
                if stone:
                    groups = friendly if stone == player + 1 else enemy
                    groups.add(state._uf_find(other))

            # Stones already connected count as one group
            weights[cell] = 1 + 2 * len(friendly) ** 2 + len(enemy) ** 2

        total = sum(weights.values())
        self.random.shuffle(moves)  # Break ties randomly.

        return {cell: weights[cell] / total for cell in moves}

    def _select_reply(self, state: _FastHexBoard, node: MCTSSelector) -> int:
        if node.priors is None:
            node.priors = self._priors(state)

        scale = self.C_PUCT * sqrt(node.visits + 1)
        best = None
        best_score = -1.0

        for cell, prior in node.priors.items():
            child = node.children.get(cell)
            visits = child.visits if child else 0
            score = node.value(cell, self.RAVE_EQUIV) + \
                scale * prior / (1 + visits)
            if score > best_score:
                best, best_score = cell, score

        return best

    def _playout(self, state: _FastHexBoard, node: MCTSSelector, order: list[int]) -> int:
        path = []
        trace = []

        while state.winner == -1:
            cell = self._select_reply(state, node)
            expand = cell not in node.children
            if expand:
                node.children[cell] = MCTSSelector()
            child = node.children[cell]
            path.append((node, child, state.current_player))
            trace.append(cell)
            state.play_unchecked(cell)
            node = child

            if expand:
                break

        for cell in order:
            if state.winner != -1:
                break
            if state.cells[cell]:
                continue
            trace.append(cell)
            state.play_unchecked(cell)

        for depth, (parent, child, player) in enumerate(path):
            won = state.winner == player
            child.visits += 1
            child.wins += won
            # Alternating turns make every second move a same-player reply
            for cell in trace[depth::2]:
                count, wins = parent.amaf.get(cell, (0, 0))
                parent.amaf[cell] = count + 1, wins + won
        return state.winner
