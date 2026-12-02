from agents.Baselines.DisagreementAgent import DisagreementAgent, average_ranks


class CombinedRankingAgent(DisagreementAgent):
    """Fuse shortest-path and move-badness ranks for the adaptive root search."""

    def _shortlist(self, candidates: list[int], scores: dict[int, int],
                   two_scores: dict[int, int]) -> list[int]:
        width = len(super()._shortlist(candidates, scores, two_scores))
        path_ranks = average_ranks(scores)
        # Move badness is max(two_scores) - two_scores[cell]. Lower is better.
        badness_ranks = average_ranks(two_scores)
        # Both rankings use the same candidate pool. Minimizing their rank sum
        # is equivalent to maximizing an equally weighted normalized rank score.
        return sorted(candidates, key=lambda cell: path_ranks[cell] + badness_ranks[cell])[:width]
