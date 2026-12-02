"""Compare omitted Hex moves with the whole shortlist using deeper, fixed-work searches."""

import argparse
from collections import Counter, defaultdict
import fcntl
from importlib.metadata import version
import json
from pathlib import Path
import platform
from random import Random
from statistics import mean

from agents.Baselines.position import Position
from experiments.azalea_benchmark.agent import PretrainedAzaleaAgent
from experiments.azalea_benchmark.cnn_gap_audit import FROZEN, HYBRID, OUTPUT, SlotProbe
from experiments.azalea_benchmark.prepare import CHECKPOINT, REVISION, SOURCE, digest
from experiments.azalea_benchmark.weighted_experiment import record_plan, save_json
from experiments.hex_experiment import CACHE, percentile, positive
from src.Board import Board
from src.Colour import Colour


DEPTHS = (2, 3, 4)
MARGIN = 0.10


class FixedWorkAzalea(PretrainedAzaleaAgent):
    def __init__(self):
        import torch

        if not torch.backends.nnpack.is_available():
            torch.backends.nnpack.set_flags(False)
        super().__init__(Colour.RED)

    def search_batches(self, batches):
        with self.torch.inference_mode():
            self.mcts.sample_paths(
                self.policy.tree, self.game, self.policy.net, (batches - 1) * self.batch_size,
                self.batch_size, self.policy.exploration_coef, 0.0,
                self.policy.exploration_noise_alpha, self.policy.rng,
            )
        return self.policy.tree.root

    def root_visits(self, board, side, batches):
        self.colour = side
        self._sync_position(board, None)
        root = self.search_batches(batches)
        cells = self.game.state.legal_moves
        return {int(cell) - 1: int(visits) for cell, visits in zip(cells, root.move_stats.num_visits, strict=True)}

    def forced_value(self, board, side, cell, batches):
        self.colour = side
        self._sync_position(board, None)
        self.game.step(self.np.int32(cell + 1))
        if self.game.state.result:
            return 1.0
        root = self.search_batches(batches)
        # The forced move passed control to the opponent. Return the mover's value.
        return -float(root.total_value / root.num_visits)


def load_board(rows):
    return Board.from_string("\n".join(" ".join(row) for row in rows), len(rows))


def held_out_positions(paths):
    for path in paths:
        for game in json.loads(path.read_text()):
            side = Colour(game["seats"].index(HYBRID))
            for trace in game["search"][HYBRID]:
                if trace.get("azalea_ranked"):
                    yield game, side, trace


def compare_turn(teacher, probe, game, side, trace, root_batches, forced_batches):
    key = f"{game['key']}:{trace['turn']}"
    rows = trace["board"].split(",")
    board = load_board(rows)
    position = Position(board)
    shortlist = trace["shortlist"]
    old_top = trace["azalea_ranked"][0]
    eligible = probe.eligible(position, shortlist, position.legal_moves())
    result = {"key": key, "board_id": game["game_id"], "phase": game["phase"],
              "turn": trace["turn"], "colour": side.name, "played": trace["played"],
              "shortlist": shortlist, "old_azalea_top": old_top, "eligible_moves": len(eligible)}
    if not eligible:
        return result

    rotated = load_board([row[::-1] for row in reversed(rows)])
    last_cell = len(position.cells) - 1
    starts = [teacher.root_visits(board, side, root_batches),
              {last_cell - cell: visits for cell, visits in teacher.root_visits(rotated, side, root_batches).items()}]
    for visits in starts:
        assert set(visits) == set(position.legal_moves())
    leaders = [sorted(visits, key=visits.__getitem__, reverse=True) for visits in starts]
    total_visits = [sum(visits.values()) for visits in starts]
    result["deep_azalea"] = [{"top": ordered[0], "top_visits": visits[ordered[0]],
                               "root_visits": total, "top_shortlisted": ordered[0] in shortlist}
                              for ordered, visits, total in zip(leaders, starts, total_visits, strict=True)]
    candidates = defaultdict(list)
    if old_top["cell"] in eligible:
        candidates[old_top["cell"]].append("original_azalea")
    deep_pool = {cell for ordered, visits, total in zip(leaders, starts, total_visits, strict=True)
                 for cell in ordered[:5] if cell in eligible and visits[cell] >= 0.05 * total}
    if deep_pool:
        deep = max(deep_pool, key=lambda cell: (sum(v[cell] / total for v, total in
                                                   zip(starts, total_visits, strict=True)), -cell))
        candidates[deep].append("deeper_azalea")

    shallow = {cell: probe.depth_two(position, cell) for cell in shortlist}
    for cell, score in trace["depth_two_scores"].items():
        if shallow[int(cell)] != score:
            raise ValueError(f"Recomputed depth-two score differs from match trace at {key}, cell {cell}")
    best_shortlist = max(shallow[cell] for cell in shortlist)
    # Fail-low scores only need to establish that the candidate cannot improve the incumbent.
    bound = position.win_score + 1
    best, best_outside = best_shortlist, None
    for cell in eligible:
        value = probe._search_root_candidate(position, cell, 2, best, bound)
        if value > best:
            best, best_outside = value, cell
            shallow[cell] = value
    result["full_root_depth_two_improvement"] = best - best_shortlist
    if best_outside is not None:
        candidates[best_outside].append("full_root_depth_two")

    if not candidates:
        return result
    cells = list(dict.fromkeys([*shortlist, trace["played"], *candidates]))
    values = {cell: [teacher.forced_value(board, side, cell, forced_batches),
                     teacher.forced_value(rotated, side, last_cell - cell, forced_batches)]
              for cell in cells}
    reference = [max(values[cell][index] for cell in shortlist) for index in range(2)]
    deltas = {cell: [value - best for value, best in zip(values[cell], reference, strict=True)]
              for cell in candidates}
    for cell in candidates.keys() - shallow.keys():
        shallow[cell] = probe.depth_two(position, cell)
    scores = {2: {cell: shallow[cell] for cell in cells}}
    if any(min(delta) >= MARGIN for delta in deltas.values()):
        for depth in DEPTHS[1:]:
            scores[depth] = {cell: probe._search_root_candidate(position, cell, depth, -bound, bound)
                             for cell in cells}
    result["shortlist_reference"] = reference
    result["azalea_afterstate_values"] = values
    result["hybrid_scores"] = scores
    result["candidates"] = [
        {"cell": cell, "sources": sources, "deep_root_visits": [visits[cell] for visits in starts],
         "azalea_deltas": deltas[cell],
         "hybrid_deltas": {depth: scores[depth][cell] - max(scores[depth][base] for base in shortlist)
                           for depth in scores},
         "eligible_for_depth_three": probe._extension_score(best_shortlist) -
         probe._extension_score(shallow[cell]) <= probe.MAX_SHALLOW_GAP}
        for cell, sources in candidates.items()
    ]
    return result


def paths_for(args):
    return [args.labels / f"held-out-{index}-of-{args.label_shards}.json"
            for index in range(1, args.label_shards + 1)]


def run(args, turns):
    board_ids = list(dict.fromkeys(game["game_id"] for game, _, _ in turns))
    selected = set(board_ids[args.shard::args.shards])
    frozen = json.loads(FROZEN.read_text())["selected_for_final"]
    args.out.mkdir(parents=True, exist_ok=True)
    sources = [*paths_for(args), FROZEN, CHECKPOINT, Path(__file__),
               Path("experiments/azalea_benchmark/agent.py"), Path("experiments/azalea_benchmark/cnn_gap_audit.py"),
               *sorted(Path("agents/Baselines").glob("*.py")),
               *sorted(Path("src").glob("*.py")),
               *sorted((SOURCE / "azalea").rglob("*.py"))]
    plan = {"boards": board_ids, "shards": args.shards,
            "azalea_revision": REVISION, "root_batches": args.root_batches,
            "forced_batches": args.forced_batches, "board_orientations_degrees": [0, 180], "margin": MARGIN,
            "hybrid": frozen, "sha256": {str(path): digest(path) for path in sources},
            "runtime": {"system": platform.system(), "architecture": platform.machine(),
                        "python": platform.python_version(),
                        **{name: version(name) for name in ("torch", "numba", "numpy")}}}
    scheduled = [turn for turn in turns if turn[0]["game_id"] in selected]
    worker = f"worker-{args.shard + 1}"
    path = args.out / f"{worker}.jsonl"
    with (args.out / f"{worker}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        record_plan(args.out / f"{worker}-plan.json", plan)
        done = {json.loads(line)["key"] for line in path.read_text().splitlines()} if path.exists() else set()
        teacher = FixedWorkAzalea()
        probes = {side: SlotProbe(side, frozen["weight"], frozen["mobility"]) for side in Colour}
        with path.open("a", buffering=1) as output:
            for game, side, trace in scheduled:
                if f"{game['key']}:{trace['turn']}" in done:
                    continue
                result = compare_turn(teacher, probes[side], game, side, trace, args.root_batches, args.forced_batches)
                output.write(json.dumps(result) + "\n")
                done.add(result["key"])
                if len(done) % 10 == 0 or len(done) == len(scheduled):
                    print(f"Worker {args.shard + 1}: {len(done)}/{len(scheduled)} positions", flush=True)


def summarize(args, turns):
    plans = [json.loads((args.out / f"worker-{index}-plan.json").read_text())
             for index in range(1, args.shards + 1)]
    if any(plan != plans[0] for plan in plans):
        raise ValueError("The audit workers used different settings or inputs")
    rows = [json.loads(line) for index in range(1, args.shards + 1)
            for line in (args.out / f"worker-{index}.jsonl").read_text().splitlines()]
    expected = {f"{game['key']}:{trace['turn']}" for game, _, trace in turns}
    if len(rows) != len(expected) or {row["key"] for row in rows} != expected:
        raise ValueError("The audit rows do not match the held-out trace keys")
    confirm = [row for row in rows if "candidates" in row]
    board_counts = defaultdict(list)
    strong = []
    for row in rows:
        robust = [candidate for candidate in row.get("candidates", [])
                  if min(candidate["azalea_deltas"]) >= MARGIN]
        board_counts[row["board_id"]].append(bool(robust))
        if robust:
            strong.append((row, robust))

    rng = Random(0)
    blocks = [(sum(values), len(values)) for values in board_counts.values()]
    draws = [sum(wins for wins, _ in sampled) / sum(total for _, total in sampled)
             for sampled in (rng.choices(blocks, k=len(blocks)) for _ in range(4000))]
    recognition = {}
    for depth in DEPTHS:
        deltas = [max(candidate["hybrid_deltas"][str(depth)] for candidate in robust) for _, robust in strong]
        recognition[depth] = dict(Counter("better" if delta > 0 else "worse" if delta < 0 else "tied"
                                          for delta in deltas))

    old = [candidate for row in confirm for candidate in row["candidates"]
           if "original_azalea" in candidate["sources"]]
    shortlist_miss = [row for row in confirm if all(
        max(row["azalea_afterstate_values"][str(cell)][idx] for cell in row["shortlist"])
        - row["azalea_afterstate_values"][str(row["played"])][idx] >= MARGIN for idx in range(2))]
    report = {"positions": len(rows), "starting_boards": len(blocks),
              "positions_with_eligible_outside_moves": sum(bool(row["eligible_moves"]) for row in rows),
              "confirmed_positions": len(confirm),
              "tested_outside_moves": sum(len(row["candidates"]) for row in confirm),
              "tested_candidates_by_source": Counter(source for row in confirm for candidate in row["candidates"]
                                                     for source in candidate["sources"]),
              "original_azalea_omissions": sum(row["old_azalea_top"]["status"] == "omitted" for row in rows),
              "original_azalea_tested": len(old),
              "original_azalea_robust": sum(min(candidate["azalea_deltas"]) >= MARGIN for candidate in old),
              "robust_positions": len(strong), "robust_positions_by_phase": Counter(row["phase"] for row, _ in strong),
              "starting_boards_with_robust_gaps": sum(any(values) for values in board_counts.values()),
              "robust_position_rate_bootstrap_95": [percentile(draws, .025), percentile(draws, .975)],
              "margin_sensitivity": {margin: sum(any(min(candidate["azalea_deltas"]) >= margin
                                                     for candidate in row["candidates"])
                                              for row in confirm) for margin in (0.0, 0.05, 0.10, 0.20)},
              "hybrid_recognition": recognition,
              "robust_positions_eligible_for_hybrid_depth_three": sum(any(
                  candidate["eligible_for_depth_three"] for candidate in robust) for _, robust in strong),
              "better_shortlisted_move_than_played_at_same_margin": len(shortlist_miss)}
    save_json(args.out / "turns.json", rows)
    save_json(args.out / "plan.json", plans[0])
    save_json(args.out / "summary.json", report)
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, default=OUTPUT)
    parser.add_argument("--label-shards", type=positive, default=4)
    parser.add_argument("--out", type=Path, default=CACHE / "deep-gap-audit")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=positive, default=1)
    parser.add_argument("--root-batches", type=positive, default=96)
    parser.add_argument("--forced-batches", type=positive, default=48)
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards:
        parser.error("audit shard must be in [0, shards)")
    turns = list(held_out_positions(paths_for(args)))
    if args.summarize:
        summarize(args, turns)
    else:
        run(args, turns)


if __name__ == "__main__":
    main()
