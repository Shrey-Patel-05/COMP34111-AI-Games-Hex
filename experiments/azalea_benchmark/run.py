"""Benchmark the hybrid, its ablation, and pure Q-learning on held-out Hex boards."""

import argparse
from collections import Counter
from contextlib import ExitStack
import fcntl
from importlib.metadata import version
from io import StringIO
import json
import logging
import os
from pathlib import Path
import platform
from random import Random
from statistics import mean
from time import perf_counter

from agents.Baselines.HybridRankingAgent import HybridRankingAgent
from agents.QLearningAgent.QLearningAgent import ContinuationQLearningAgent
from experiments.fusekipedia import PHASES
from experiments.hex_experiment import CACHE, load_samples, percentile, positive
from src.AgentProxy import AgentProxy
from src.Colour import Colour
from src.Game import Game, logger
from src.Player import Player
from .agent import PretrainedAzaleaAgent, WideningOnlyAgent
from .prepare import CHECKPOINT, REVISION, SOURCE, digest


AGENTS = {
    "hybrid": HybridRankingAgent,
    "q-learning": ContinuationQLearningAgent,
    "azalea": PretrainedAzaleaAgent,
    "widening-only": WideningOnlyAgent,
}
MATCHUPS = (
    ("hybrid", "azalea"), ("hybrid", "q-learning"),
    ("q-learning", "azalea"), ("widening-only", "azalea"),
)
MOVE_LIMIT = 0.25


class BenchmarkProxy(AgentProxy):
    """Apply a per-move deadline and account for CPU time in the agent process."""

    def __init__(self, *args, move_limit=None, **kwargs):
        self.move_limit = MOVE_LIMIT if move_limit is None else move_limit
        self.move_deadline = None
        self.moves_wall_ns = []
        self.moves_cpu_ns = []
        self.played_moves = []
        super().__init__(*args, **kwargs)

    def _read_message(self, deadline):
        if self.move_deadline is None:
            return super()._read_message(deadline)
        message = super()._read_message(min(deadline, self.move_deadline))
        return message if perf_counter() <= self.move_deadline else None

    def _cpu_ns(self):
        tasks = Path(f"/proc/{self.process.pid}/task")
        return sum(int(path.read_text().split()[0]) for path in tasks.glob("*/schedstat"))

    def make_move(self, turn, board, opp_move):
        before_cpu, before_wall = self._cpu_ns(), self.used_s
        self.move_deadline = perf_counter() + self.move_limit
        try:
            move = super().make_move(turn, board, opp_move)
            if move is not None:
                self.played_moves.append({"turn": turn, "cell": move.x * board.size + move.y})
            return move
        finally:
            self.move_deadline = None
            self.moves_wall_ns.append(round((self.used_s - before_wall) * 1e9))
            self.moves_cpu_ns.append(self._cpu_ns() - before_cpu)


def play(sample, seats, seeds, *, agents=AGENTS, move_limit=None):
    with ExitStack() as stack:
        proxies = {}
        for colour, agent_name, seed in zip(Colour, seats, seeds, strict=True):
            agent = agents[agent_name]
            spec = agent if isinstance(agent, str) else f"{agent.__module__} {agent.__name__}"
            proxy = BenchmarkProxy(spec, colour, seed=seed, move_limit=move_limit)
            stack.callback(proxy.close)
            proxies[agent_name] = proxy
        log = StringIO()
        game = Game(*(Player(name, proxies[name]) for name in seats), logDest=log,
                    starting_position=sample.starting_position())
        outcome = game.run()
    warnings = [line for line in log.getvalue().splitlines() if line.startswith("# WARNING")]
    end = outcome["win_method"]
    if end not in ("WIN", "TIMEOUT") or warnings:
        raise RuntimeError(f"{sample.game_id} {seats}: {log.getvalue()}")
    return {"winner": outcome["winner"], "end": end,
            "moves_wall_ns": {name: proxy.moves_wall_ns for name, proxy in proxies.items()},
            "moves_cpu_ns": {name: proxy.moves_cpu_ns for name, proxy in proxies.items()},
            "played_moves": {name: proxy.played_moves for name, proxy in proxies.items()},
            "startup_seconds": {name: proxy.startup_s for name, proxy in proxies.items()}}


def summarize(rows):
    summary = {}
    for pairing in MATCHUPS:
        name = "/".join(pairing)
        games = [row for row in rows if row["matchup"] == name]
        wins = Counter(row["winner"] for row in games)
        score = {agent: {"wins": wins[agent], "win_rate": wins[agent] / len(games),
                         "wins_by_colour": {colour.name: sum(
                             row["winner"] == agent and row["seats"][colour.value] == agent
                             for row in games) for colour in Colour}}
                 for agent in pairing}
        for agent in pairing:
            for clock in ("wall", "cpu"):
                moves = [ns / 1e6 for row in games for ns in row[f"moves_{clock}_ns"][agent]]
                score[agent][f"{clock}_ms"] = {
                    "mean": mean(moves), "p95": percentile(moves, .95),
                    "mean_per_game": sum(moves) / len(games),
                }
            score[agent]["timeouts"] = sum(row["end"] == "TIMEOUT" and row["winner"] != agent
                                          for row in games)
        summary[name] = {"games": len(games), "end_reasons": Counter(row["end"] for row in games),
                         "agents": score}

    # Compare like-for-like games with the same rival, board, colour, and seeds.
    versus_azalea = {}
    for row in rows:
        if row["matchup"].endswith("/azalea"):
            azalea_colour = row["seats"].index("azalea")
            versus_azalea.setdefault((row["game_id"], azalea_colour), {})[row["matchup"]] = (
                row["winner"] != "azalea"
            )
    effects = {}
    for control in ("widening-only", "q-learning"):
        by_board = {}
        for (board, _), pair in versus_azalea.items():
            by_board.setdefault(board, []).append(int(pair["hybrid/azalea"]) - int(pair[f"{control}/azalea"]))
        differences = [mean(pair) for pair in by_board.values()]
        rng = Random(0)
        draws = [mean(rng.choices(differences, k=len(differences))) for _ in range(4000)]
        effects[control] = {"win_rate_difference": mean(differences),
                            "bootstrap_95": [percentile(draws, .025), percentile(draws, .975)]}
    return {"matchups": summary, "hybrid_win_rate_difference_against_azalea": effects}


def run(args):
    logger.setLevel(logging.WARNING)
    if platform.system() != "Linux":
        raise RuntimeError("Run the benchmark inside the Linux coursework container")
    cpu = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {cpu})
    os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                      NUMBA_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="")

    if not CHECKPOINT.is_file():
        raise FileNotFoundError("Run python -m experiments.azalea_benchmark.prepare first")
    held_out = load_samples(args.positions, "final", None)
    selected = [[s for s in held_out if s.phase == phase][:args.boards_per_phase] for phase in PHASES]
    if any(len(group) < args.boards_per_phase for group in selected):
        raise ValueError(f"Fewer than {args.boards_per_phase} held-out boards in a starting phase")
    samples = [sample for group in zip(*selected, strict=True) for sample in group]

    sources = [path for folder in ("src", "agents/Baselines", "experiments/azalea_benchmark",
                                    str(SOURCE / "azalea"))
               for path in sorted(Path(folder).rglob("*.py"))]
    weights = ContinuationQLearningAgent.weights_path.relative_to(Path.cwd())
    sources.extend([weights, weights.with_name("QLearningAgent.py"), Path("experiments/fusekipedia.py"),
                    Path("experiments/hex_experiment.py")])
    plan = {
        "split": "final", "positions_sha256": digest(args.positions),
        "boards": [sample.game_id for sample in samples], "seed": args.seed,
        "matchups": [list(pairing) for pairing in MATCHUPS],
        "azalea_revision": REVISION, "azalea_checkpoint_sha256": digest(CHECKPOINT),
        "source_checksums": {str(path): digest(path) for path in sources},
        "search_seconds": PretrainedAzaleaAgent.MOVE_TIME_SECONDS,
        "per_move_wall_limit_seconds": MOVE_LIMIT,
        "game_wall_limit_seconds_per_agent": Game.MAXIMUM_TIME / 1e9,
        "azalea_max_batch_size": PretrainedAzaleaAgent.MAX_BATCH_SIZE,
        "runtime": {"cpu": cpu, "architecture": platform.machine(), "python": platform.python_version(),
                    **{package: version(package) for package in ("numpy", "torch", "numba", "llvmlite")}},
    }

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / ".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_games(args.out, plan, samples)


def run_games(out, plan, samples):
    plan_path = out / "plan.json"
    if plan_path.exists() and json.loads(plan_path.read_text()) != plan:
        raise ValueError("This output directory belongs to a different run")
    plan_path.write_text(json.dumps(plan, indent=2) + "\n")

    path = out / "games.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    completed = {row["key"] for row in rows}
    rng = Random(plan["seed"])
    total = len(samples) * len(MATCHUPS) * 2
    with path.open("a", buffering=1) as output:
        for sample in samples:
            # Same actual-colour seeds for all matchups on this starting board.
            seeds = tuple(rng.getrandbits(31) for _ in Colour)
            schedule = [(pair, seats) for pair in MATCHUPS for seats in (pair, pair[::-1])]
            rng.shuffle(schedule)
            for pair, seats in schedule:
                matchup = "/".join(pair)
                key = f"{sample.game_id}/{matchup}/{seats[0]}-red"
                if key in completed:
                    continue
                row = {"key": key, "game_id": sample.game_id, "phase": sample.phase,
                       "matchup": matchup, "seats": seats, "seeds": seeds, **play(sample, seats, seeds)}
                output.write(json.dumps(row) + "\n")
                rows.append(row)
                print(f"{len(rows)}/{total} {key} {row['winner']} {row['end']}", flush=True)
    (out / "summary.json").write_text(json.dumps(summarize(rows), indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--positions", type=Path, default=CACHE / "positions.json")
    parser.add_argument("--boards-per-phase", type=positive, default=8)
    parser.add_argument("--seed", type=int, default=34111)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args())
