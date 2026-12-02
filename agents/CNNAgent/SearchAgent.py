"""Tactical Hex search using the bundled linear agent as a reply model."""

import torch

from agents.CNNAgent.CNNAgent import CNN11LinearAgent, afterstates
from agents.QLearningAgent.QLearningAgent import (
    BLUE, RED, QLearningAgent, distances, geometry, greedy, legal_actions,
)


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


@torch.inference_mode()
def search(model, weights, cells, size, side, turn, width=6):
    wins, candidates = tactical_candidates(model, cells, size, side, turn)
    if wins:
        return wins[0]

    best_action = candidates[0][0]
    best_value = float("-inf")
    shortlist = candidates[:width]
    shortlist.extend(item for item in candidates[width:] if item[0] == -1)
    for action, value in shortlist:
        position = played(cells, size, side, action)
        if winning_moves(position, size, -side):
            continuation = -2.0
        else:
            replies = legal_actions(position, size, turn + 1)
            reply, _, _ = greedy(position, size, -side, replies, weights)
            position = played(position, size, -side, reply)
            wins, responses = tactical_candidates(model, position, size, side, turn + 2)
            if wins:
                continuation = 2.0
            else:
                response, continuation = responses[0]
                if winning_moves(played(position, size, side, response), size, -side):
                    continuation = -2.0
        score = continuation + 0.05 * value
        if score > best_value:
            best_action, best_value = action, score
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
