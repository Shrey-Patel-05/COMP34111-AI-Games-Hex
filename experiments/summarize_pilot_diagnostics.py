"""Aggregate pilot traces for the diagnostics report."""

from collections import Counter
import argparse
import json
from pathlib import Path
from statistics import mean, median, quantiles


def by_stage(rows, stage):
    ranges = {"early": (8, 19), "middle": (20, 39), "late": (40, 120), "all": (8, 120)}
    low, high = ranges[stage]
    return [row for row in rows if low <= row["stones"] <= high]


def shallow_scores(row):
    return {item["cell"]: item["score"] for item in row["searches"]
            if item["depth"] == 2 and item["score"] is not None}


def rankings(row):
    candidates = row["candidates"]
    second = sorted(candidates, key=lambda cell: row["second_scores"][str(cell)], reverse=True)
    return candidates[:4], second[:4]


def leader_ties(scores):
    best = max(scores.values())
    return {cell for cell, value in scores.items() if value == best}


def sum_ms(rows, depth):
    return mean(sum(item["elapsed_ms"] for item in row["searches"] if item["depth"] == depth)
                for row in rows)


def summarize(rows):
    ranked = [row for row in rows if "second_scores" in row]
    ranks = [rankings(row) for row in ranked]
    sizes = [len(set(first) | set(second)) for first, second in ranks]
    analysed = [(row, shallow_scores(row)) for row in ranked]
    compared = [(row, scores) for row, scores in analysed if len(scores) >= 2]
    gap_lists = [
        [max(scores.values()) - score for cell, score in scores.items()
         if cell != max(scores, key=scores.__getitem__)]
        for row, scores in compared
    ]
    search_eligible = [(row, gaps) for (row, _), gaps in zip(compared, gap_lists, strict=True)
                       if len(row["candidates"]) >= 3 and any(gap <= 2 for gap in gaps)]
    gap_hist = Counter(min(4, gap) for gaps in gap_lists for gap in gaps)
    separated = Counter(
        "terminal" if abs(max(scores.values())) == 244 or abs(score) == 244 else "ordinary"
        for _, scores in compared for cell, score in scores.items() if cell != max(scores, key=scores.__getitem__)
    )
    ordinary_gaps = [max(scores.values()) - score for _, scores in compared for cell, score in scores.items()
                     if cell != max(scores, key=scores.__getitem__) and abs(max(scores.values())) < 244
                     and abs(score) < 244]
    deep = [[item for item in row["searches"] if item["depth"] == 3] for row in rows]
    deep_done = [[item for item in searches if item["score"] is not None] for searches in deep]
    pairs = [row for row in rows if "replays" in row]
    results = [tuple(row["replays"][name] for name in ("disagreement", "close_score")) for row in pairs]
    difference = [(a, b) for a, b in results if a["order"] != b["order"]]
    same = [(a, b) for a, b in results if a["order"] == b["order"]]

    def order_comparison(pairs):
        return {
            "n": len(pairs),
            "attempt_set_diff": sum(set(a["attempted"]) != set(b["attempted"]) for a, b in pairs),
            "attempt_sequence_diff": sum(a["attempted"] != b["attempted"] for a, b in pairs),
            "completed_set_diff": sum(set(a["completed"]) != set(b["completed"]) for a, b in pairs),
            "chosen_diff": sum(a["picked"] != b["picked"] for a, b in pairs),
            "both_full": sum(a["completed"] == a["order"] and b["completed"] == b["order"] for a, b in pairs),
            "first_choice_diff": sum(a["order"][0] != b["order"][0] for a, b in pairs),
        }

    return {
        "n": len(rows), "n_games": len({(row["game_id"], row["colour"]) for row in rows}),
        "ranked": len(ranked),
        "bypass": len(rows) - sum("candidates" in row for row in rows),
        "shortlist_mean": mean(sizes), "shortlist_hist": Counter(sizes),
        "top4_overlap_mean": mean(len(set(first) & set(second)) for first, second in ranks),
        "top1_diff": sum(first[0] != second[0] for first, second in ranks),
        "disjoint_best_ties": sum(leader_ties(row["first_scores"]).isdisjoint(leader_ties(row["second_scores"]))
                                  for row in ranked),
        "picked_second_only": sum(row["picked"] in second and row["picked"] not in first
                                  for row, (first, second) in zip(ranked, ranks, strict=True)),
        "shallow_at_least_1": sum(bool(scores) for _, scores in analysed),
        "shallow_full": sum(len(scores) == size for (_, scores), size in zip(analysed, sizes, strict=True)),
        "compared": len(compared),
        "gap_hist": gap_hist,
        "terminal_gap_pairs": separated["terminal"],
        "ordinary_gap_median": median(ordinary_gaps),
        "ordinary_gap_p90": quantiles(ordinary_gaps, n=10, method="inclusive")[8],
        "threshold_means": {threshold: mean(sum(gap <= threshold for gap in gaps) for gaps in gap_lists)
                            for threshold in (1, 2, 3)},
        "eligible_turns": len(search_eligible),
        "eligible_challengers": sum(sum(gap <= 2 for gap in gaps) for _, gaps in search_eligible),
        "leader_completed": sum(bool(done) for done in deep_done),
        "challengers_attempted": sum(max(0, len(items) - 1) for items in deep),
        "challengers_completed": sum(max(0, len(done) - 1) for done in deep_done),
        "one_challenger_completed": sum(len(done) >= 2 for done in deep_done),
        "changed": sum(row["picked"] != max(scores, key=scores.__getitem__) for row, scores in compared),
        "think_mean_ms": mean(row["think_ms"] for row in rows),
        "think_p95_ms": quantiles([row["think_ms"] for row in rows], n=20, method="inclusive")[18],
        "engine_mean_ms": mean(row["engine_ms"] for row in rows),
        "ranked_think_mean_ms": mean(row["think_ms"] for row in ranked),
        "ranked_before_second_mean_ms": mean(row["first_ms"] for row in ranked),
        "ranked_second_mean_ms": mean(row["second_ms"] for row in ranked),
        "ranked_shallow_mean_ms": sum_ms(ranked, 2),
        "ranked_deep_mean_ms": sum_ms(ranked, 3),
        "paired": order_comparison(results),
        "paired_different_order": order_comparison(difference),
        "paired_same_order": order_comparison(same),
        "remaining_ms_median": median(
            [item for item in row["searches"] if item["depth"] == 3][1]["remaining_ms"] for row in pairs
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    source = parser.parse_args().source
    games = [json.loads(line) for line in (source / "games.jsonl").read_text().splitlines()]
    pairs = [json.loads(line) for line in (source / "order_replays.jsonl").read_text().splitlines()]
    replays = {(row["game_id"], row["colour"], row["turn"]): row["replays"] for row in pairs}
    rows = []
    for game in games:
        for row in game["turns"]:
            board = row["board"]
            row.update(stones=board.count("R") + board.count("B"),
                       game_id=game["game_id"], colour=game["colour"])
            key = (row["game_id"], row["colour"], row["turn"])
            deep = [item for item in row["searches"] if item["depth"] == 3]
            expected_replay = len(deep) >= 2 and deep[1]["remaining_ms"] > 0
            if expected_replay != (key in replays):
                raise ValueError(f"Missing or unexpected challenger replay for {key}")
            if key in replays:
                row["replays"] = replays[key]
            rows.append(row)
    if len(replays) != len(pairs) or len(replays) != sum("replays" in row for row in rows):
        raise ValueError("Duplicate replay or replay without a matching turn")
    report = {
        "games": len(games),
        "wins": sum(game["winner"] == "contender" for game in games),
        "original_wins": sum(game["original_winner"] == "contender" for game in games),
        "original_same_result": sum(game["original_winner"] == game["winner"] for game in games),
        "results": {stage: summarize(by_stage(rows, stage)) for stage in ("early", "middle", "late", "all")},
    }
    (source / "summary.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
