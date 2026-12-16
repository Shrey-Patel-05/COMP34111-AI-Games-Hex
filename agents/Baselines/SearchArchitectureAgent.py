"""Independent current, bridge-ordering and resistance tie-break variants."""

from time import perf_counter

from agents.Baselines.DisagreementAgent import average_ranks
from agents.Baselines.StrategicHybridAgent import CurrentHybridAgent, bridge_slot, rank_candidates, strategic_scores
from agents.Baselines.strategic_features import STONES, bridges_for, circuit_for, encode


class CurrentBridgeSlotAgent(CurrentHybridAgent):
    """Use current to set the root prefix and admit at most one bridge pick."""

    def _quiet_shortlist(self, position, candidates, scores, two_scores):
        baseline = super()._quiet_shortlist(position, candidates, scores, two_scores)
        deadline = self.deadline - (1 - self.TACTICAL_FRACTION) * self.MOVE_TIME_SECONDS
        if len(baseline) == len(candidates) or perf_counter() >= deadline - .001:
            return baseline
        signals = strategic_scores('bridges', encode(position), candidates, position.size, STONES[self.colour])
        ranked = rank_candidates(candidates, (average_ranks(scores), average_ranks(two_scores)), signals)
        return bridge_slot(baseline, ranked, signals) if perf_counter() < deadline else baseline


class BridgeReplyOrdering:
    """Promote bridge creation and interference in the ordinary interior move list."""

    def _ordered_replies(self, position, colour):
        if perf_counter() >= self.deadline - .001:
            return super()._ordered_replies(position, colour)
        moves = position.legal_moves()
        created, broken = bridges_for(encode(position), position.size, STONES[colour])
        moves.sort(key=lambda cell: (
            -int(2 * created[cell] + broken[cell]),
            -sum(position.cells[other] is not None for other in position.neighbours[cell]),
            position.centre_distance(cell),
        ))
        return moves[:self.BEAM_WIDTH]


class CurrentBridgeOrderingAgent(BridgeReplyOrdering, CurrentHybridAgent):
    pass


class ResistanceTieBreak:
    """Compare at most two primary-score ties after their strongest searched replies."""

    RESERVE_SECONDS = .003

    def _choose_move(self, position, candidates, scores):
        self._root_replies = {}
        self._active_replies = None
        self._check_deep_ties = False
        self.resistance_attempted = False
        self.resistance_changed = False
        return super()._choose_move(position, candidates, scores)

    def _search_root_candidate(self, position, cell, depth, alpha, beta):
        if depth != 2:
            return super()._search_root_candidate(position, cell, depth, alpha, beta)
        self._active_replies = []
        try:
            score = super()._search_root_candidate(position, cell, depth, alpha, beta)
            self._root_replies[cell] = sorted(self._active_replies, reverse=True)[:2]
            return score
        finally:
            self._active_replies = None

    def _search_move(self, position, cell, colour, depth, alpha, beta):
        score = super()._search_move(position, cell, colour, depth, alpha, beta)
        if depth == 1 and self._active_replies is not None:
            self._active_replies.append((score, cell))
        return score

    def _extension_deadline(self, position, shallow_scores):
        pairs = [self._extension_score(score) for cell, score in shallow_scores.items()
                 if self._root_replies[cell] and abs(score) < position.win_score]
        self._check_deep_ties = len(pairs) > 1 and pairs.count(max(pairs)) > 1
        return self.deadline - self.RESERVE_SECONDS if self._check_deep_ties else self.deadline

    def _extension_alpha(self, score, position):
        if self._check_deep_ties and abs(score) < position.win_score:
            # Mobility contributes less than 1/16. This window puts a cut
            # below the whole quarter-point primary bucket of the incumbent.
            return self._extension_score(score) - .125
        return score

    def _final_root_choice(self, position, incumbent, shallow_scores, exact_deep_scores):
        if not self._check_deep_ties:
            return incumbent
        scores = exact_deep_scores or shallow_scores
        incumbent_score = scores[incumbent]
        if abs(incumbent_score) >= position.win_score or not self._root_replies[incumbent]:
            return incumbent
        matching = [cell for cell, score in scores.items() if cell != incumbent and self._root_replies[cell]
                    and self._extension_score(score) == self._extension_score(incumbent_score)]
        if not matching or perf_counter() >= self.deadline - .001:
            return incumbent
        self.resistance_attempted = True
        challenger = max(matching, key=scores.__getitem__)
        incumbent_value = self._resistance_value(position, incumbent)
        challenger_value = self._resistance_value(position, challenger)
        if perf_counter() < self.deadline and challenger_value > incumbent_value + .01:
            self.resistance_changed = True
            return challenger
        return incumbent

    def _resistance_value(self, position, cell):
        stones = encode(position)
        side = STONES[self.colour]
        stones[cell] = side
        worst = 1.0
        for _, reply in self._root_replies[cell]:
            if perf_counter() >= self.deadline - .0004:
                # Use NaN so either incomplete comparison keeps the incumbent.
                return float('nan')
            stones[reply] = 3 - side
            own = circuit_for(stones, position.size, side)[0]
            foe = circuit_for(stones, position.size, 3 - side)[0]
            worst = min(worst, (own - foe) / max(own + foe, 1e-9))
            stones[reply] = 0
        return worst


class CurrentBridgeResistanceAgent(ResistanceTieBreak, CurrentBridgeOrderingAgent):
    pass


class CurrentSlotBridgeResistanceAgent(ResistanceTieBreak, BridgeReplyOrdering, CurrentBridgeSlotAgent):
    pass
