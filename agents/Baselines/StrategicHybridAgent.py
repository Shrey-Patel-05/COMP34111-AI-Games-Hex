"""Fixed-width root ranking ablations for the mobility hybrid."""

from time import perf_counter

from agents.Baselines.DisagreementAgent import average_ranks
from agents.Baselines.FastWeightedHybridAgent import FastWeightedHybridAgent
from agents.Baselines.position import Position
from agents.Baselines.strategic_features import bridges_for, current_for, encode, followups_for
from src.Board import Board
from src.Colour import Colour


SIGNALS = ('bridges', 'bridge-slot', 'current', 'followup', 'current-bridges')


def strategic_scores(signal, stones, moves, size, side):
    if signal == 'followup':
        followups = followups_for(stones, moves, size, side)
        # Cheapest friendly continuation first, then its redundancy, with a
        # defensive preference for restricting the opponent's best reply.
        return {cell: (-int(own), int(count), int(foe), -int(replies))
                for cell, (own, count, foe, replies) in zip(moves, followups, strict=True)}
    if signal in ('bridges', 'bridge-slot', 'current-bridges'):
        created, broken = bridges_for(stones, size, side)
        bridges = {cell: int(2 * created[cell] + broken[cell]) for cell in moves}
        if signal != 'current-bridges':
            return bridges
    current = current_for(stones, size, side)
    current_scores = {cell: current[cell] for cell in moves}
    if signal == 'current':
        return current_scores
    bridge_ranks, current_ranks = average_ranks(bridges), average_ranks(current_scores)
    return {cell: -(bridge_ranks[cell] + current_ranks[cell]) for cell in moves}


def rank_candidates(moves, base, strategic):
    shortest, two_distance = base
    added = average_ranks(strategic) if strategic is not None else dict.fromkeys(moves, 0)
    return sorted(moves, key=lambda cell: shortest[cell] + two_distance[cell] + added[cell])


def bridge_slot(baseline, ranked, bridge_scores):
    """Allow one bridge candidate to displace only the last quiet root move."""
    for cell in ranked[:len(baseline)]:
        if cell not in baseline and bridge_scores[cell] > bridge_scores[baseline[-1]]:
            return [*baseline[:-1], cell]
    return baseline


class StrategicHybridAgent(FastWeightedHybridAgent):
    SIGNAL = 'current-bridges'

    def __init__(self, colour: Colour):
        super().__init__(colour)
        size = 11
        stones = encode(Position(Board(size)))
        strategic_scores(self.SIGNAL, stones, list(range(size * size)), size, 1)

    def _quiet_shortlist(self, position, candidates, scores, two_scores):
        baseline = super()._quiet_shortlist(position, candidates, scores, two_scores)
        deadline = self.deadline - (1 - self.TACTICAL_FRACTION) * self.MOVE_TIME_SECONDS
        if len(baseline) == len(candidates) or perf_counter() >= deadline - .005:
            return baseline
        features = strategic_scores(self.SIGNAL, encode(position), candidates, position.size,
                                    1 if self.colour == Colour.RED else 2)
        if perf_counter() >= deadline:
            return baseline
        base = average_ranks(scores), average_ranks(two_scores)
        ranked = rank_candidates(candidates, base, features)
        if self.SIGNAL == 'bridge-slot':
            return bridge_slot(baseline, ranked, features)
        return ranked[:len(baseline)]


class BridgeHybridAgent(StrategicHybridAgent):
    SIGNAL = 'bridges'


class BridgeSlotHybridAgent(StrategicHybridAgent):
    SIGNAL = 'bridge-slot'


class CurrentHybridAgent(StrategicHybridAgent):
    SIGNAL = 'current'


class FollowupHybridAgent(StrategicHybridAgent):
    SIGNAL = 'followup'
