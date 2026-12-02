"""Prepare positions and run paired coursework-engine continuations in Docker."""

import argparse
from collections import Counter
from contextlib import ExitStack
from dataclasses import asdict
from hashlib import sha256
from io import StringIO
import json
import logging
from pathlib import Path
from random import Random
from statistics import mean, median
from tempfile import NamedTemporaryFile
from time import perf_counter
from urllib.request import urlopen

from agents.Baselines.AlphaBetaAgent import AlphaBetaAgent, BeamAlphaBetaAgent
from agents.Baselines.DisagreementAgent import CloseScoreAgent, DisagreementAgent
from agents.Baselines.position import Position
from agents.Baselines.two_distance import two_distance_scores
from agents.Baselines.UCTAgent import UCTAgent
from experiments.fusekipedia import DATASET_SHA256, DATASET_URL, Sample, select_samples
from src.AgentProxy import AgentLoadError, AgentProxy
from src.Colour import Colour
from src.Game import Game, logger
from src.Player import Player


CACHE = Path(".cache/hex-experiment")
OPPONENTS = {"uct": UCTAgent, "beam": BeamAlphaBetaAgent}


def download_snapshot(database: Path) -> None:
    database.parent.mkdir(parents=True, exist_ok=True)
    with urlopen(DATASET_URL, timeout=45) as response:
        data = response.read()
    if sha256(data).hexdigest() != DATASET_SHA256:
        raise ValueError("Downloaded Fusekipedia snapshot did not match its pinned checksum")
    with NamedTemporaryFile(dir=database.parent, delete_on_close=False) as temporary:
        temporary.write(data)
        temporary.close()
        Path(temporary.name).replace(database)


def prepare(args: argparse.Namespace) -> None:
    if not args.database.exists():
        download_snapshot(args.database)
    manifest = select_samples(args.database, args.seed, args.pilot_per_phase, args.final_per_phase)
    manifest["splits"] = {split: [asdict(sample) for sample in samples]
                          for split, samples in manifest["splits"].items()}
    args.positions.parent.mkdir(parents=True, exist_ok=True)
    args.positions.write_text(json.dumps(manifest, indent=2) + "\n")
    counts = {split: len(samples) for split, samples in manifest["splits"].items()}
    print(f"Saved {counts} to {args.positions}. Rejected games: {len(manifest['rejected_games'])}.")


def load_samples(path: Path, split: str, limit: int | None) -> list[Sample]:
    manifest = json.loads(path.read_text())
    if manifest["dataset_sha256"] != DATASET_SHA256:
        raise ValueError("Position manifest was not derived from the pinned Fusekipedia snapshot")
    return [Sample(**row) for row in manifest["splits"][split][:limit]]


def profile(args: argparse.Namespace) -> None:
    rows = []
    for sample in load_samples(args.positions, "pilot", args.limit):
        state = sample.starting_position()
        position = Position(state.board)
        moves = sorted(position.legal_moves(), key=position.centre_distance)
        start = perf_counter()
        first = position.score_moves(moves, state.to_move)
        middle = perf_counter()
        second = two_distance_scores(position, moves)
        second_ms = (perf_counter() - middle) * 1_000
        first_best, second_best = max(first.values()), max(second.values())
        first_top = {cell for cell in moves if first[cell] == first_best}
        second_top = {cell for cell in moves if second[cell] == second_best}
        agent = DisagreementAgent(state.to_move)
        agent.make_move(state.turns_played + 1, state.board, state.last_move)
        rows.append({"game_id": sample.game_id, "phase": sample.phase,
                     "shortest_path_ms": (middle - start) * 1_000,
                     "two_distance_ms": second_ms, "leaders_disjoint": first_top.isdisjoint(second_top),
                     "search": getattr(agent, "last_search", None)})
    for phase in ("early", "middle", "late"):
        group = [row for row in rows if row["phase"] == phase]
        if group:
            timings = {key: round(median(row[key] for row in group), 3)
                       for key in ("shortest_path_ms", "two_distance_ms")}
            print(f"{phase} n={len(group)} {timings}, disjoint leaders "
                  f"{sum(row['leaders_disjoint'] for row in group)}, completed extensions on "
                  f"{sum(bool(row['search'] and row['search']['extended']) for row in group)}")
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(rows, indent=2) + "\n")


def play(sample: Sample | None, contender, opponent, contender_colour: Colour, seeds: tuple[int, int]) -> dict:
    state = sample.starting_position() if sample is not None else None
    log = StringIO()
    clocks = {"contender": 0, "reference": 0}
    moves = {name: [] for name in clocks}
    with ExitStack() as stack:
        players = {}
        for name, agent, colour, seed in (
            ("contender", contender, contender_colour, seeds[0]),
            ("reference", opponent, Colour.opposite(contender_colour), seeds[1]),
        ):
            try:
                proxy = AgentProxy(f"{agent.__module__} {agent.__name__}", colour, seed=seed)
            except AgentLoadError as error:
                winner = "reference" if name == "contender" else "contender"
                return {"winner": winner, "end": "FAILED_LOAD", "error": str(error), "moves_ns": moves}
            stack.callback(proxy.close)
            players[colour] = Player(name, proxy)
        game = Game(players[Colour.RED], players[Colour.BLUE], logDest=log, starting_position=state)
        outcome = game.run()
    if outcome is None:
        raise RuntimeError("The coursework engine did not return a result")
    for line in log.getvalue().splitlines():
        turn, separator, placement = line.partition(",")
        if separator and turn.isdecimal():
            name = placement.split(",", 1)[0]
            cumulative = placement.rsplit(",", 1)[1]
            elapsed = int(cumulative)
            moves[name].append(elapsed - clocks[name])
            clocks[name] = elapsed
    return {"winner": outcome["winner"], "end": outcome["win_method"], "moves_ns": moves,
            "total_ns": {player.name: player.move_time for player in players.values()},
            "swapped": game.has_swapped,
            "warnings": [line for line in log.getvalue().splitlines() if line.startswith("# WARNING")],
            "error": getattr(game, "crash_traceback", None)}


def percentile(values: list, quantile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = (len(ordered) - 1) * quantile
    lower = int(index)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (index - lower) * (ordered[upper] - ordered[lower])


def paired_summary(rows: list[dict], control: str) -> dict:
    pairs = {}
    for row in rows:
        pairs.setdefault((row["game_id"], row["colour"]), {})[row["variant"]] = row
    counts = Counter(dict.fromkeys(("both_win", "adaptive_only", "control_only", "both_lose"), 0))
    changes = {}
    for (game_id, _), pair in pairs.items():
        adaptive_win = pair["adaptive"]["winner"] == "contender"
        control_win = pair[control]["winner"] == "contender"
        category = {(True, True): "both_win", (True, False): "adaptive_only",
                    (False, True): "control_only", (False, False): "both_lose"}
        counts[category[adaptive_win, control_win]] += 1
        changes.setdefault(game_id, []).append(int(adaptive_win) - int(control_win))

    differences = [mean(group) for group in changes.values()]
    rng = Random(0)
    draws = [mean(rng.choices(differences, k=len(differences))) for _ in range(4_000)]
    variants = {}
    for variant in (control, "adaptive"):
        games = [row for row in rows if row["variant"] == variant]
        times = [ns / 1e6 for game in games for ns in game["moves_ns"]["contender"]]
        variants[variant] = {"wins": sum(game["winner"] == "contender" for game in games),
                             "win_rate": mean(game["winner"] == "contender" for game in games),
                             "mean_move_ms": mean(times) if times else None,
                             "p95_move_ms": percentile(times, .95),
                             "end_reasons": dict(Counter(game["end"] for game in games)),
                             "games_with_rule_warnings": sum(bool(game.get("warnings")) for game in games)}
    return {"source_games": len(differences), "pairs": len(pairs), "outcomes": counts,
            "win_rate_difference": mean(differences),
            "bootstrap_95": [percentile(draws, .025), percentile(draws, .975)], "variants": variants}


def run(args: argparse.Namespace) -> None:
    logger.setLevel(logging.WARNING)
    samples = load_samples(args.positions, args.split, args.limit)
    if args.split == "final" and args.limit is not None:
        raise ValueError("Use the full held-out split for a final run")
    opponents = args.opponent or (["uct"] if args.split == "pilot" else ["uct", "beam"])
    control = CloseScoreAgent if args.control == "close" else AlphaBetaAgent
    variant_agents = {args.control: control, "adaptive": DisagreementAgent}
    plan = {"split": args.split, "opponents": opponents, "control": args.control,
            "positions_sha256": sha256(args.positions.read_bytes()).hexdigest(),
            "source_file_checksums": {str(path): sha256(path.read_bytes()).hexdigest()
                                      for root in ("agents/Baselines", "experiments", "src")
                                      for path in sorted(Path(root).glob("*.py"))},
            "game_ids": [sample.game_id for sample in samples], "seed": args.seed,
            "budget_seconds": control.MOVE_TIME_SECONDS}
    args.out.mkdir(parents=True, exist_ok=True)
    plan_path = args.out / "plan.json"
    if plan_path.exists() and json.loads(plan_path.read_text()) != plan:
        raise ValueError("The output directory belongs to a different run")
    plan_path.write_text(json.dumps(plan, indent=2) + "\n")
    records_path = args.out / "games.jsonl"
    records = [json.loads(line) for line in records_path.read_text().splitlines()] if records_path.exists() else []
    completed = {row["key"] for row in records}
    rng = Random(args.seed)
    total = 4 * len(samples) * len(opponents)
    with records_path.open("a", buffering=1) as output:
        for index, sample in enumerate(samples):
            for opponent in opponents:
                for colour in (Colour.RED, Colour.BLUE):
                    seeds = (rng.getrandbits(31), rng.getrandbits(31))
                    order = list(variant_agents)
                    if (index + colour.value) % 2:
                        order.reverse()
                    for variant in order:
                        key = f"{sample.game_id}/{opponent}/{colour.name}/{variant}"
                        if key in completed:
                            continue
                        result = play(sample, variant_agents[variant], OPPONENTS[opponent], colour, seeds)
                        row = {"key": key, "game_id": sample.game_id, "phase": sample.phase,
                               "opponent": opponent, "colour": colour.name, "variant": variant,
                               "seeds": seeds, **result}
                        output.write(json.dumps(row) + "\n")
                        records.append(row)
            print(f"{len(records)}/{total} games complete ({sample.game_id}, {sample.phase})", flush=True)

    summary = {}
    for opponent in opponents:
        rows = [row for row in records if row["opponent"] == opponent]
        summary[opponent] = paired_summary(rows, args.control)
        summary[opponent]["by_colour"] = {colour.name: paired_summary(
            [row for row in rows if row["colour"] == colour.name], args.control,
        ) for colour in (Colour.RED, Colour.BLUE)}
        summary[opponent]["by_phase"] = {phase: paired_summary(
            [row for row in rows if row["phase"] == phase], args.control,
        ) for phase in sorted({row["phase"] for row in rows})}
        print(f"{opponent}: {summary[opponent]['outcomes']}")
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare_parser = commands.add_parser("prepare", help="download and sample the pinned snapshot")
    profile_parser = commands.add_parser("profile", help="profile the rankings on pilot positions")
    run_parser = commands.add_parser("run", help="play paired continuations")
    for command in (prepare_parser, profile_parser, run_parser):
        command.add_argument("--positions", type=Path, default=CACHE / "positions.json")
    prepare_parser.add_argument("--database", type=Path, default=CACHE / "fusekipedia.sqlite3")
    prepare_parser.add_argument("--seed", type=int, default=2026)
    prepare_parser.add_argument("--pilot-per-phase", type=positive, default=8)
    prepare_parser.add_argument("--final-per-phase", type=positive, default=20)
    profile_parser.add_argument("--limit", type=positive)
    profile_parser.add_argument("--out", type=Path)
    run_parser.add_argument("--split", choices=("pilot", "final"), default="pilot")
    run_parser.add_argument("--opponent", choices=OPPONENTS, action="append")
    run_parser.add_argument("--control", choices=("ordinary", "close"), default="ordinary")
    run_parser.add_argument("--seed", type=int, default=34111)
    run_parser.add_argument("--limit", type=positive, help="run fewer pilot positions for a smoke test")
    run_parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    {"prepare": prepare, "profile": profile, "run": run}[args.command](args)


if __name__ == "__main__":
    main()
