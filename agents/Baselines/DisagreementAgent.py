from itertools import groupby
from time import perf_counter

from agents.Baselines.AlphaBetaAgent import AlphaBetaAgent, SearchTimeout
from agents.Baselines.position import Position
from agents.Baselines.two_distance import two_distance_scores


def average_ranks(scores: dict[int, int]) -> dict[int, float]:
    ranks = {}
    start = 1
    for _, group in groupby(sorted(scores, key=scores.__getitem__, reverse=True), scores.__getitem__):
        cells = list(group)
        rank = start + (len(cells) - 1) / 2
        ranks.update(dict.fromkeys(cells, rank))
        start += len(cells)
    return ranks


class DisagreementAgent(AlphaBetaAgent):
    """Extend plausible root lines where shortest path and two-distance disagree."""

    CANDIDATES_PER_RANKING = 4
    SHALLOW_FRACTION = 0.65
    MAX_SHALLOW_GAP = 2
    USE_DISAGREEMENT = True

    def _shortlist(self, candidates: list[int], scores: dict[int, int],
                   two_scores: dict[int, int]) -> list[int]:
        second_order = sorted(candidates, key=two_scores.__getitem__, reverse=True)
        width = self.CANDIDATES_PER_RANKING
        return list(dict.fromkeys(candidates[:width] + second_order[:width]))

    def _root_candidates(
        self, position: Position, candidates: list[int], scores: dict[int, int],
        two_scores: dict[int, int],
    ) -> tuple[list[int], int]:
        return self._shortlist(candidates, scores, two_scores), candidates[0]

    def _extension_score(self, score: int | float) -> int | float:
        return score

    def _search_root_candidate(self, position, cell, depth, alpha, beta):
        return self._search_move(position, cell, self.colour, depth, alpha, beta)

    def _extension_deadline(self, position, shallow_scores):
        return self.deadline

    def _extension_alpha(self, score, position):
        return score

    def _final_root_choice(self, position, incumbent, shallow_scores, exact_deep_scores):
        return incumbent

    def _choose_move(self, position: Position, candidates: list[int], scores: dict[int, int]) -> int:
        self.last_search = {"shallow": 0, "eligible": 0, "extended": 0, "changed": False}
        fallback = candidates[0]
        if len(scores) != len(candidates) or len(candidates) < 2 or perf_counter() >= self.deadline:
            return fallback

        two_scores = two_distance_scores(position, candidates)
        shortlist, fallback = self._root_candidates(position, candidates, scores, two_scores)
        bound = position.win_score + 1
        shallow_scores = {}
        deadline = self.deadline
        try:
            self.deadline -= self.MOVE_TIME_SECONDS * (1 - self.SHALLOW_FRACTION)
            for cell in shortlist:
                shallow_scores[cell] = self._search_root_candidate(position, cell, 2, -bound, bound)
        except SearchTimeout:
            pass
        finally:
            self.deadline = deadline

        incumbent = max(shallow_scores, key=shallow_scores.__getitem__, default=fallback)
        self.last_search["shallow"] = len(shallow_scores)
        if len(shallow_scores) < 2 or len(candidates) < 3:
            return incumbent
        best_shallow = self._extension_score(shallow_scores[incumbent])
        contenders = [cell for cell, score in shallow_scores.items()
                      if cell != incumbent and best_shallow - self._extension_score(score) <= self.MAX_SHALLOW_GAP]
        self.last_search["eligible"] = len(contenders)
        if self.USE_DISAGREEMENT:
            first_ranks, second_ranks = average_ranks(scores), average_ranks(two_scores)
            contenders.sort(key=lambda cell: (
                abs(first_ranks[cell] - second_ranks[cell]), shallow_scores[cell],
            ), reverse=True)
        else:
            contenders.sort(key=shallow_scores.__getitem__, reverse=True)

        exact_deep_scores = {}
        if contenders:
            self.deadline = self._extension_deadline(position, shallow_scores)
            try:
                best_deep = self._search_root_candidate(position, incumbent, 3, -bound, bound)
                exact_deep_scores[incumbent] = best_deep
                for cell in contenders:
                    alpha = self._extension_alpha(best_deep, position)
                    score = self._search_root_candidate(position, cell, 3, alpha, bound)
                    if score > alpha:
                        exact_deep_scores[cell] = score
                    self.last_search["extended"] += 1
                    if score > best_deep:
                        incumbent, best_deep = cell, score
                        self.last_search["changed"] = True
            except SearchTimeout:
                pass
            finally:
                self.deadline = deadline
        return self._final_root_choice(position, incumbent, shallow_scores, exact_deep_scores)


class CloseScoreAgent(DisagreementAgent):
    """Use the same extension budget with shallow score as the priority."""

    USE_DISAGREEMENT = False
