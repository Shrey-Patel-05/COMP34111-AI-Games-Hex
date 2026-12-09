"""Tactical Hex search using the bundled linear agent as a reply model."""

import torch
from time import perf_counter

from agents.Baselines.position import Position
from agents.Baselines.two_distance import two_distance_scores
from agents.CNNAgent.CNNAgent import CNN11LinearAgent, DeepHexCNN, EightLayerHexCNN, afterstates
from agents.QLearningAgent.QLearningAgent import (
    BLUE, RED, QLearningAgent, afterstate, distances, geometry, legal_actions, score,
)
from src.Board import Board
from src.Colour import Colour

WIN = 2.0
LOSS = -2.0


def played(cells, size, side, action):
    result = cells.copy()
    if action == -1:
        opening = cells.index(RED)
        row, col = divmod(opening, size)
        result[opening] = 0
        result[col * size + row] = BLUE
    else:
        result[action] = side
    return result


def winning_moves(cells, size, side):
    neighbors, _, edges, order = geometry(size)
    start, finish = edges[side]
    forward = distances(cells, side, neighbors, start)
    backward = distances(cells, side, neighbors, finish)
    # Each route counts the candidate empty cell once from each end.
    return [i for i in order if cells[i] == 0 and forward[i] + backward[i] == 2]


def ranked(model, cells, size, side, turn):
    actions = legal_actions(cells, size, turn)
    scores = model(afterstates(cells, size, side, actions)).tolist()
    return sorted(zip(actions, scores), key=lambda item: item[1], reverse=True)


def tactical_candidates(model, cells, size, side, turn):
    wins = winning_moves(cells, size, side)
    if wins:
        return wins, []
    threats = set(winning_moves(cells, size, -side))
    candidates = ranked(model, cells, size, side, turn)
    if threats:
        safe = [
            item for item in candidates
            if (item[0] in threats or item[0] == -1)
            and not winning_moves(played(cells, size, side, item[0]), size, -side)
        ]
        if safe:
            candidates = safe
    return [], candidates


def best_response_value(model, cells, size, side, turn):
    wins, responses = tactical_candidates(model, cells, size, side, turn)
    if wins:
        return WIN
    for response, value in responses:
        if not winning_moves(played(cells, size, side, response), size, -side):
            return value
    return LOSS


def diverse_replies(cells, size, side, replies, width, deadline):
    """Keep the leading linear replies and use the last slot for a fork or two-distance."""
    if len(replies) <= width or perf_counter() >= deadline:
        return replies[:width]

    neighbors, _, edges, _ = geometry(size)
    start, finish = edges[side]
    forward = distances(cells, side, neighbors, start)
    if min(forward[cell] for cell in finish) == 2:
        backward = distances(cells, side, neighbors, finish)
        for reply in replies:
            if perf_counter() >= deadline:
                break
            if reply == -1 or forward[reply] + backward[reply] != 3:
                continue
            after = played(cells, size, side, reply)
            if len(winning_moves(after, size, side)) >= 2 and not winning_moves(after, size, -side):
                kept = replies[:width - 1]
                return replies[:width] if reply in kept else [*kept, reply]

    if perf_counter() >= deadline:
        return replies[:width]
    potentials = move_potentials(cells, size)
    kept = replies[:width - 1]
    choice = max((move for move in replies[width - 1:]),
                 key=lambda move: potentials.get(move, float("-inf")))
    return [*kept, choice]


def move_potentials(cells, size):
    position = Position(Board(size))
    colours = {RED: Colour.RED, BLUE: Colour.BLUE, 0: None}
    position.cells[:] = [colours[cell] for cell in cells]
    return two_distance_scores(position, position.legal_moves())


def root_candidates(cells, size, candidates, width, *, use_two_distance=False):
    shortlist = candidates[:width]
    if use_two_distance and len(candidates) > width and width > 1:
        potentials = move_potentials(cells, size)
        shortlist[-1] = max(candidates[width - 1:],
                            key=lambda item: potentials.get(item[0], float("-inf")))
    if not any(action == -1 for action, _ in shortlist):
        for item in candidates:
            if item[0] == -1:
                shortlist[-1] = item
                break
    return shortlist


@torch.inference_mode()
def search(model, weights, cells, size, side, turn, width=6, reply_width=3, *,
           diverse=False, continuation_model=None, root_two_distance=False):
    if width < 1 or reply_width < 1:
        raise ValueError("Search widths must be positive")
    wins, candidates = tactical_candidates(model, cells, size, side, turn)
    if wins:
        return wins[0]

    evaluator = model if continuation_model is None else continuation_model
    best_action = candidates[0][0]
    best_value = float("-inf")
    shortlist = root_candidates(cells, size, candidates, width, use_two_distance=root_two_distance)
    for action, _ in shortlist:
        position = played(cells, size, side, action)
        if winning_moves(position, size, -side):
            # A winning reply anywhere in the legal moves settles the branch.
            continuation = LOSS
        else:
            replies = legal_actions(position, size, turn + 1)
            replies.sort(
                key=lambda reply: score(weights, afterstate(position, size, -side, reply)),
                reverse=True,
            )
            if diverse:
                replies = diverse_replies(
                    position, size, -side, replies, reply_width, perf_counter() + 0.004
                )
            continuation = min(
                best_response_value(evaluator, played(position, size, -side, reply), size, side, turn + 2)
                for reply in replies[:reply_width]
            )
        if continuation > best_value:
            best_action, best_value = action, continuation
    return best_action


class CNN11SearchAgent(CNN11LinearAgent):
    """CNN with immediate tactics and a short search against linear replies."""

    def __init__(self, colour, checkpoint=None):
        super().__init__(colour, checkpoint)
        self.reply_model = QLearningAgent(self.opp_colour())

    def choose_action(self, cells, size, side, turn):
        weights = self.reply_model.weights_by_size.get(size, self.reply_model.weights)
        return search(self.model, weights, cells, size, side, turn)


class CNN11ReplayAgent(CNN11SearchAgent):
    """Search agent with CNN weights updated from tactical replays."""

    checkpoint = CNN11LinearAgent.checkpoint.with_name("weights_11x11_replay.pt")


class CNN11AzaleaAgent(CNN11ReplayAgent):
    """Replay CNN further trained on games against Azalea."""

    checkpoint = CNN11ReplayAgent.checkpoint.with_name("weights_11x11_azalea.pt")


class CNN11Azalea1000Agent(CNN11AzaleaAgent):
    """Azalea-trained CNN with 1,000 additional training games."""

    checkpoint = CNN11AzaleaAgent.checkpoint.with_name("weights_11x11_azalea_1000.pt")


class CNN11DeepAzaleaAgent(CNN11ReplayAgent):
    """Six-convolution replay CNN trained against Azalea."""

    model_type = DeepHexCNN
    checkpoint = CNN11ReplayAgent.checkpoint.with_name("weights_11x11_deep_azalea.pt")


class CNN11EightLayerAzaleaAgent(CNN11ReplayAgent):
    """Eight-convolution replay CNN trained against Azalea."""

    model_type = EightLayerHexCNN
    checkpoint = CNN11ReplayAgent.checkpoint.with_name("weights_11x11_8layer_azalea.pt")


class CNN11DiverseReplyAgent(CNN11ReplayAgent):
    continuation_model = None
    root_two_distance = False

    def choose_action(self, cells, size, side, turn):
        weights = self.reply_model.weights_by_size.get(size, self.reply_model.weights)
        return search(self.model, weights, cells, size, side, turn, diverse=True,
                      continuation_model=self.continuation_model, root_two_distance=self.root_two_distance)


class CNN11AzaleaPolicyAgent(CNN11DiverseReplyAgent):
    checkpoint = CNN11ReplayAgent.checkpoint.with_name("weights_11x11_azalea_policy.pt")


class CNN11AzaleaRootAgent(CNN11AzaleaPolicyAgent):
    """Propose root moves with Azalea supervision and evaluate leaves with replay."""

    def __init__(self, colour, checkpoint=None):
        super().__init__(colour, checkpoint)
        self.continuation_model = CNN11ReplayAgent.load_model(CNN11ReplayAgent.checkpoint)


class CNN11AzaleaHybridRootAgent(CNN11AzaleaRootAgent):
    root_two_distance = True


class CNN11AzaleaExpandedRootAgent(CNN11AzaleaHybridRootAgent):
    checkpoint = CNN11ReplayAgent.checkpoint.with_name("weights_11x11_azalea_expanded.pt")
