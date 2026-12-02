"""Run independent Azalea searches on logged hybrid positions outside the game clock."""

from collections import Counter

from src.Board import Board
from src.Colour import Colour
from .agent import PretrainedAzaleaAgent


def classify_move(trace, cell):
    if cell == trace["played"]:
        return "played"
    if not trace["shortlist"]:
        return "no_shortlist"
    if cell not in trace["shortlist"]:
        return "omitted"
    if str(cell) not in trace["depth_two_scores"]:
        return "unresolved"
    return "searched_and_rejected"


class AzaleaAudit:
    def __init__(self, top):
        self.top = top
        self.agent = None
        self.rankings = {}

    def add_rankings(self, result, seats, seeds):
        for side, name, seed in zip(Colour, seats, seeds, strict=True):
            for trace in result["search"][name]:
                if not trace["searched"]:
                    continue
                if self.agent is None:
                    self.agent = PretrainedAzaleaAgent(side)
                key = (trace["board"], side, seed)
                if key not in self.rankings:
                    board = Board.from_string("\n".join(" ".join(row) for row in trace["board"].split(",")))
                    self.agent.colour = side
                    self.rankings[key] = self.agent.rank_position(trace["turn"], board, self.top, seed)
                trace["azalea_ranked"] = [{**rank, "status": classify_move(trace, rank["cell"])}
                                          for rank in self.rankings[key]]


def summarize_audit(rows):
    agents = sorted({agent for row in rows for agent in row["search"]})
    return {agent: _audit_counts([trace for row in rows for trace in row["search"].get(agent, [])
                                  if trace.get("azalea_ranked")]) for agent in agents}


def _audit_counts(traces):
    return {"positions": len(traces),
            "top_one": Counter(t["azalea_ranked"][0]["status"] for t in traces),
            "all_ranked": Counter(r["status"] for t in traces for r in t["azalea_ranked"])}
