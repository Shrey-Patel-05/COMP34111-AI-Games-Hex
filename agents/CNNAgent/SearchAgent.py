"""Tactical Hex search using the bundled linear agent as a reply model."""

import torch

from agents.CNNAgent.CNNAgent import CNN11LinearAgent, afterstates
from agents.QLearningAgent.QLearningAgent import (
    BLUE, RED, QLearningAgent, afterstate, distances, geometry, legal_actions, score,
)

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


@torch.inference_mode()
def search(model, weights, cells, size, side, turn, width=6, reply_width=3):
    if width < 1 or reply_width < 1:
        raise ValueError("Search widths must be positive")
    wins, candidates = tactical_candidates(model, cells, size, side, turn)
    if wins:
        return wins[0]

    best_action = candidates[0][0]
    best_value = float("-inf")
    shortlist = candidates[:width]
    for item in candidates[width:]:
        if item[0] == -1:
            shortlist[-1] = item
            break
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
            continuation = min(
                best_response_value(model, played(position, size, -side, reply), size, side, turn + 2)
                for reply in replies[:reply_width]
            )
        if continuation > best_value:
            best_action, best_value = action, continuation
    return best_action


class CNN11SearchAgent(CNN11LinearAgent):
    """CNN with immediate tactics and a short search against linear replies."""

    def __init__(self, colour):
        super().__init__(colour)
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
