"""Run staged HexZero strength experiments from the repository root."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from agents.HexZero.HexZeroAgent import (
    DEFAULT_SWAP_BOOK, DEFAULT_WEIGHTS, HexZeroAgent, _SwapBook, _load_model_from_checkpoint,
    board_to_fast_hex,
)
from agents.HexZero.hexzero_jepa import (
    HORIZONS, SIZE, SWAP, RecordingTree, opening_options, play, split_games, train,
)
from src.Board import Board
from src.Colour import Colour


SOURCE = Path(".venv/hexzero-jepa-300")
TEACHER_RUN = Path(".venv/hexzero-jepa-strength")


def save_json(path, data):
    pending = path.with_suffix(".tmp.json")
    pending.write_text(json.dumps(data, indent=2))
    pending.replace(path)


@torch.inference_mode()
def fit_value_scale(model, data, indices):
    estimates = []
    for offset in range(0, len(indices), 32):
        states = torch.from_numpy(data["states"][indices[offset:offset + 32]]).float()
        estimates.extend(model(states)[1].flatten().numpy())
    estimates = np.asarray(estimates, dtype=np.float64)
    outcomes = data["values"][indices]
    energy = np.dot(estimates, estimates)
    scale = float(np.clip(np.dot(estimates, outcomes) / energy, 0, 1)) if energy else 1.0
    return dict(scale=scale, raw_mse=float(np.mean((estimates - outcomes) ** 2)),
                scaled_mse=float(np.mean((scale * estimates - outcomes) ** 2)))


class MeasuredTree(RecordingTree):
    def __init__(self):
        super().__init__()
        self.root_visits = []

    def select_move(self, temperature, rng):
        self.root_visits.append(self.root.visits)
        return super().select_move(temperature, rng)


class MeasuredAgent(HexZeroAgent):
    def __init__(self, *args, scale=1.0, value_model=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.scale = scale
        self._tree = MeasuredTree()
        self.value_agent = (HexZeroAgent(self.colour, shared_model=value_model)
                            if value_model is not None else None)

    def _eval_leaves(self, n_leaves):
        logits, values = super()._eval_leaves(n_leaves)
        if self.value_agent is not None:
            self.value_agent._states_tensor[:n_leaves].copy_(self._states_tensor[:n_leaves])
            _, values = self.value_agent._eval_leaves(n_leaves)
        return logits, values * self.scale


def match(output, label, models, openings, *, scales=None, value_models=None, sims=80, seconds=None,
          seed=73411):
    path = output / f"{label}.json"
    games = json.loads(path.read_text()) if path.exists() else []
    completed = {(row["pair"], row["red"]) for row in games}
    scales = scales or {}
    value_models = value_models or {}
    first, second = models
    for pair, opening in enumerate(openings):
        for sides in ((first, second), (second, first)):
            if (pair, sides[0]) in completed:
                continue
            agents = []

            def factory(*args, **kwargs):
                name = sides[len(agents)]
                if isinstance(sims, dict):
                    kwargs["sims"] = sims[name]
                agent = MeasuredAgent(*args, scale=scales.get(name, 1.0),
                                      value_model=value_models.get(name), **kwargs)
                agents.append(agent)
                return agent

            winner, _, elapsed = play(
                tuple(models[name] for name in sides), seed + 2 * pair,
                max(sims.values()) if isinstance(sims, dict) else sims,
                seconds=seconds, opening=opening, agent_factory=factory,
            )
            row = dict(pair=pair, opening=opening, red=sides[0], blue=sides[1],
                       winner=sides[winner], move_seconds=elapsed,
                       root_visits=[agent._tree.root_visits for agent in agents])
            games.append(row)
            save_json(path, games)
            print(f"{label} {len(games)}/{len(openings) * 2}: {row['winner']} won", flush=True)
    return games


def diagnostic(output, pairs):
    model = _load_model_from_checkpoint(SOURCE / "jepa.pt")
    original = _load_model_from_checkpoint(DEFAULT_WEIGHTS)
    with np.load(SOURCE / "self_play.npz") as archive:
        data = dict(archive)
    _, validation = split_games(data, 30, 4281)
    fit = fit_value_scale(model, data, validation)
    save_json(output / "value_scale.json", fit)
    print(f"Value scale: {fit}", flush=True)
    previous = json.loads((SOURCE / "results.json").read_text())
    openings = list(dict.fromkeys(row["opening"] for row in previous))[:pairs]
    if len(openings) < pairs:
        raise ValueError("Diagnostic requires one previous opening per pair")
    # Compare scaled and raw JEPA against the same original model on each opening.
    scale = {"scaled": fit["scale"]}
    raw = match(output, "raw_vs_original_80", {"raw": model, "original": original}, openings)
    scaled = match(output, "scaled_vs_original_80", {"scaled": model, "original": original},
                   openings, scales=scale)
    report = dict(raw=dict(Counter(g["winner"] for g in raw)),
                  scaled=dict(Counter(g["winner"] for g in scaled)))
    save_json(output / "diagnostic_summary.json", report)
    print(report, flush=True)


def head_swap(output, pairs):
    report = json.loads((output / "diagnostic_summary.json").read_text())
    if report["scaled"].get("scaled", 0) > report["raw"].get("raw", 0):
        print("Value scaling improved the screen. Head swap skipped.", flush=True)
        return
    tuned = _load_model_from_checkpoint(SOURCE / "jepa.pt")
    original = _load_model_from_checkpoint(DEFAULT_WEIGHTS)
    results = {}
    for label, policy, value in (("jepa_policy", tuned, original),
                                 ("jepa_value", original, tuned)):
        games = match(output, f"{label}_swap", {label: policy, "original": original},
                      evaluation_openings()[:pairs], value_models={label: value})
        results[label] = float(np.mean(scored_pairs(games, label)))
    save_json(output / "head_swap_summary.json", results)
    print(results, flush=True)


class TeacherTree(RecordingTree):
    def select_move(self, temperature, rng):
        self.searched_root = self.root
        return super().select_move(temperature, rng)


def fast_board_from_state(state, side):
    board = Board(SIZE)
    for plane in (0, 1):
        colour = Colour((side + plane) % 2)
        for row, col in np.argwhere(state[plane, 1:-1, 1:-1]):
            if side:
                row, col = col, row
            board.set_tile_colour(int(row), int(col), colour)
    return board_to_fast_hex(board, Colour(side))[0]


def canonical_move(index, player):
    return (index % SIZE) * SIZE + index // SIZE if player else index


def searched_paths(root, horizon):
    paths = [(root, ())]
    for _ in range(horizon):
        paths = [
            (child, path + (child.move,))
            for node, path in paths for child in node.children or () if child.visits
        ]
        paths.sort(key=lambda item: item[0].visits, reverse=True)
        paths = paths[:12]
    distinct = {}
    for _, path in paths:
        distinct.setdefault(path[:2], path)
    paths = list(distinct.values())
    if len(paths) < 2:
        return paths
    first, *others = paths
    reply = next((path for path in others if path[0] == first[0]), others[0])
    return [first, reply]


def search_targets(agent, data, index):
    state = data["states"][index]
    board = fast_board_from_state(state, int(data["sides"][index]))
    assert board.winner == -1
    reconstructed = state.copy()
    board.encode_canonical_into(reconstructed)
    if not np.array_equal(state, reconstructed):
        raise ValueError(f"Canonical board reconstruction failed at {index}")
    agent._reset_search()
    agent._search_with_deadline(board, temperature=0.0, deadline=float("inf"))
    root = agent._tree.searched_root
    counts = np.zeros(SWAP, dtype=np.float32)
    visited = [child for child in root.children or () if child.visits]
    for child in visited:
        counts[canonical_move(child.move, board.current_player)] = child.visits
    if not counts.any():
        raise ValueError(f"Teacher search produced no visits at {index}")
    contenders = [child for child in visited if child.visits >= 5]
    contenders.sort(key=lambda child: -child.value_sum / child.visits, reverse=True)
    ranking = np.full(2, -1, dtype=np.int64)
    if len(contenders) >= 2:
        good, bad = contenders[0], contenders[-1]
        if -good.value_sum / good.visits + bad.value_sum / bad.visits >= 0.20:
            ranking[:] = [canonical_move(child.move, board.current_player) for child in (good, bad)]
    value = np.float32(0.5 * data["values"][index] + 0.5 * root.value_sum / root.visits)
    result = dict(policies=counts / counts.sum(), values=value, rank_moves=ranking)
    for horizon in HORIZONS:
        actions = np.full((2, horizon), -1, dtype=np.int64)
        states = np.zeros((2, *state.shape), dtype=np.uint8)
        for lane, path in enumerate(searched_paths(root, horizon)):
            future = board.copy()
            for move in path:
                future.play_unchecked(move)
            actions[lane] = [canonical_move(move, board.current_player) for move in path]
            states[lane] = state
            future.encode_canonical_into(states[lane])
        result[f"branch_actions_{horizon}"] = actions
        result[f"branch_states_{horizon}"] = states
    return result


def select_positions(data, training, count, seed):
    stones = data["states"][:, :2, 1:-1, 1:-1].sum(axis=(1, 2, 3))
    rng = np.random.default_rng(seed)
    # Overrepresent the middlegame without spending searches on book moves.
    eligible = training[(stones[training] >= 6) & (stones[training] <= 55)]
    weight = np.where((stones[eligible] >= 15) & (stones[eligible] < 35), 2.0, 1.0)
    return np.sort(rng.choice(eligible, size=min(count, len(eligible)), replace=False,
                              p=weight / weight.sum()))


@torch.inference_mode()
def disagreement_positions(data, candidates, original, count):
    fine_tuned = _load_model_from_checkpoint(SOURCE / "jepa.pt")
    priority = []
    for offset in range(0, len(candidates), 64):
        batch = candidates[offset:offset + 64]
        states = torch.from_numpy(data["states"][batch]).float()
        base_logits, base_value = original(states)
        tuned_logits, tuned_value = fine_tuned(states)
        disagrees = base_logits.argmax(1) != tuned_logits.argmax(1)
        # Prefer disputed moves and evaluations in less clearly decided positions.
        score = disagrees.float() + (base_value - tuned_value).abs().flatten()
        score += 0.5 * (1 - base_value.abs().flatten())
        priority.extend(score.numpy())
    return candidates[np.argsort(-np.asarray(priority), kind="stable")[:count]]


def relabel(output, data, selected, original=None, sims=None):
    chunks = output / "teacher"
    chunks.mkdir(exist_ok=True)
    if original is not None:
        agent = HexZeroAgent(Colour.RED, shared_model=original, sims=sims, move_time_seconds=None,
                             early_stop=False)
        agent._tree = TeacherTree()
    for offset in range(0, len(selected), 25):
        chunk = selected[offset:offset + 25]
        path = chunks / f"{offset:05d}.npz"
        if not path.exists():
            if original is None:
                raise FileNotFoundError(path)
            targets = [search_targets(agent, data, int(index)) for index in chunk]
            staging = path.with_suffix(".tmp.npz")
            np.savez_compressed(staging, indices=chunk, **{
                key: np.asarray([target[key] for target in targets]) for key in targets[0]
            })
            staging.replace(path)
            print(f"Re-searched {offset + len(chunk)}/{len(selected)}", flush=True)
        with np.load(path) as saved:
            if not np.array_equal(saved["indices"], chunk):
                raise ValueError(f"Mismatched position selection in {path}")
            for key in saved.files:
                if key == "indices":
                    continue
                values = saved[key]
                if key not in data:
                    fill = -1 if "actions" in key or key == "rank_moves" else 0
                    data[key] = np.full((len(data["states"]), *values.shape[1:]), fill, dtype=values.dtype)
                data[key][chunk] = values


def training_arguments(output, epochs, device="cpu"):
    return SimpleNamespace(output=output, seed=18563, epochs=epochs, batch=32, lr=3e-5,
                           aux_weight=0.25, save_epochs=(1, 2, 4, 6), device=device)


def load_positions():
    with np.load(SOURCE / "self_play.npz") as archive:
        return dict(archive)


def bench(output, device, steps):
    data = load_positions()
    train_ids, validation = split_games(data, 30, 4281)
    folder = output / ("bench_cpu" if device == "cpu" else "bench_directml")
    folder.mkdir(exist_ok=True)
    if (folder / "benchmark.json").exists():
        print((folder / "benchmark.json").read_text(), flush=True)
        return
    if (folder / "jepa_progress.pt").exists():
        raise ValueError("Use a fresh benchmark directory for an interrupted timing run")
    start = perf_counter()
    train(DEFAULT_WEIGHTS, data, training_arguments(folder, 1, device), jepa=True,
          training=train_ids[64:64 + steps * 32], validation=validation[:32])
    elapsed = perf_counter() - start
    result = dict(device=str(device), steps=steps, seconds=elapsed)
    save_json(folder / "benchmark.json", result)
    print(result, flush=True)


def evaluation_openings():
    previous = json.loads((SOURCE / "results.json").read_text())
    return list(dict.fromkeys(row["opening"] for row in previous))


def scored_pairs(games, candidate):
    by_pair = {}
    for row in games:
        by_pair.setdefault(row["pair"], []).append(row["winner"] == candidate)
    if not by_pair or any(len(pair) != 2 for pair in by_pair.values()):
        raise ValueError("Each opening needs two games")
    return np.asarray([np.mean(pair) for pair in by_pair.values()])


def ranked_placements(agent, board, colour):
    fast, transposed = board_to_fast_hex(board, colour)
    fast.encode_canonical_into(agent._states_np[0])
    logits, _ = agent._eval_leaves(1)
    ranked = sorted(fast.legal_moves(),
                    key=lambda move: -logits[0, canonical_move(move, fast.current_player)])
    return [canonical_move(move, transposed) for move in ranked]


def final_openings(original, count, exclude, *, fourth_moves=False):
    book = _SwapBook.load(DEFAULT_SWAP_BOOK)
    prefixes = []
    forbidden = set(exclude) | {SWAP - 1 - int(move) for move in exclude}
    agent = HexZeroAgent(Colour.RED, shared_model=original)
    for opening, swaps in opening_options():
        if opening in forbidden:
            continue
        row, col = divmod(opening, SIZE)
        board = Board(SIZE)
        board.set_tile_colour(row, col, Colour.RED)
        if swaps:
            board.swap_opening()
        else:
            reply = book.get_ply2_reply(row, col)
            if reply is None or reply == (row, col):
                continue
            board.set_tile_colour(*reply, Colour.BLUE)
        thirds = ranked_placements(agent, board, Colour.RED)[:6]
        if fourth_moves:
            choices = []
            for third in thirds:
                row, col = divmod(third, SIZE)
                board.set_tile_colour(row, col, Colour.RED)
                choices.extend((opening, None, third, fourth)
                               for fourth in ranked_placements(agent, board, Colour.BLUE)[:6])
                board.set_tile_colour(row, col, None)
            np.random.default_rng(99401 + opening).shuffle(choices)
            prefixes.append(choices)
        else:
            prefixes.append([(opening, None, third) for third in thirds])
    # Use as many distinct first moves as possible before adding alternate third moves.
    schedule = [group[lane] for lane in range(36 if fourth_moves else 6) for group in prefixes]
    if len(schedule) < count:
        raise ValueError(f"Only {len(schedule)} unused opening prefixes available")
    return schedule[:count]


def prepare_teacher(output, points, teacher_sims, pairs):
    data = load_positions()
    training, validation = split_games(data, 30, 4281)
    original = _load_model_from_checkpoint(DEFAULT_WEIGHTS)
    openings = evaluation_openings()[:pairs]
    teacher_games = match(output, "teacher_check", {"teacher": original, "original": original},
                          openings, sims={"teacher": teacher_sims, "original": 80})
    teacher_win_rate = float(np.mean(scored_pairs(teacher_games, "teacher")))
    save_json(output / "teacher_check_summary.json", {"win_rate": teacher_win_rate})
    if teacher_win_rate <= 0.5:
        print(f"Teacher gate did not pass: {teacher_win_rate:.1%}", flush=True)
        return False
    selection_path = output / "teacher_selection.json"
    if selection_path.exists():
        selection = json.loads(selection_path.read_text())
        if selection["sims"] != teacher_sims or selection["points"] != points:
            raise ValueError("Teacher resume settings must match the recorded run")
        selected = np.asarray(selection["indices"])
    else:
        count_disputed = points // 3
        diverse = select_positions(data, training, points - count_disputed, 18563)
        candidates = select_positions(data, np.setdiff1d(training, diverse), 2 * count_disputed, 18564)
        disagreement = disagreement_positions(data, candidates, original, count_disputed)
        selected = np.sort(np.r_[diverse, disagreement])
        save_json(selection_path, dict(sims=teacher_sims, points=points, indices=selected.tolist()))
    relabel(output, data, selected, original, teacher_sims)
    save_json(output / "teacher_ready.json", {"sims": teacher_sims, "indices": selected.tolist()})
    return True


def train_candidates(output, device):
    data = load_positions()
    _, validation = split_games(data, 30, 4281)
    selected = np.asarray(json.loads((output / "teacher_ready.json").read_text())["indices"])
    relabel(output, data, selected)
    args = training_arguments(output, 6, device)
    picked = {}
    for name in ("policy_value", "jepa"):
        if not (output / f"{name}.pt").exists():
            train(DEFAULT_WEIGHTS, data, args, jepa=name == "jepa", training=selected,
                  validation=validation)
        history = json.loads((output / f"{name}_metrics.json").read_text())
        eligible = [row for row in history if row["epoch"] in args.save_epochs]
        chosen = min(eligible, key=lambda row: row["validation"][1])
        picked[name] = chosen
    save_json(output / "selected_checkpoints.json", picked)


def train_reversed_horizons(output, device):
    data = load_positions()
    _, validation = split_games(data, 30, 4281)
    teacher = json.loads((TEACHER_RUN / "teacher_ready.json").read_text())
    selected = np.asarray(teacher["indices"])
    relabel(TEACHER_RUN, data, selected)
    args = training_arguments(output, 6, device)
    args.horizons = tuple(reversed(HORIZONS))
    save_json(output / "training_settings.json", dict(
        local_horizon=args.horizons[0], global_horizon=args.horizons[1],
        teacher_visits=teacher["sims"], training_positions=len(selected),
        validation_positions=len(validation), epochs=args.epochs, device=str(device),
    ))
    print(f"Reversed JEPA horizons {args.horizons} on {len(selected)} training positions", flush=True)
    train(DEFAULT_WEIGHTS, data, args, jepa=True, training=selected, validation=validation)
    history = json.loads((output / "jepa_metrics.json").read_text())
    chosen = min((row for row in history if row["epoch"] in args.save_epochs),
                 key=lambda row: row["validation"][1])
    save_json(output / "selected_checkpoints.json", {"jepa": chosen})


def screen_reversed_horizons(output, pairs):
    chosen = json.loads((output / "selected_checkpoints.json").read_text())["jepa"]
    candidate = _load_model_from_checkpoint(output / f"jepa_epoch{chosen['epoch']}.pt")
    original = _load_model_from_checkpoint(DEFAULT_WEIGHTS)
    openings = evaluation_openings()[:pairs]
    games = match(output, "screen_jepa_vs_original", {"jepa": candidate, "original": original},
                  openings, seconds=0.20)
    previous = json.loads((TEACHER_RUN / "screen_jepa_vs_original.json").read_text())
    previous = [row for row in previous if row["pair"] < pairs]
    paired_delta = scored_pairs(games, "jepa") - scored_pairs(previous, "jepa")
    summary = dict(selected_epoch=chosen["epoch"], games=len(games),
                   wins=sum(row["winner"] == "jepa" for row in games),
                   previous_wins=sum(row["winner"] == "jepa" for row in previous),
                   improved_pairs=int(np.sum(paired_delta > 0)),
                   tied_pairs=int(np.sum(paired_delta == 0)),
                   declined_pairs=int(np.sum(paired_delta < 0)))
    save_json(output / "screen_summary.json", summary)
    print(summary, flush=True)


def held_out_openings():
    data = load_positions()
    exclude = set(data["actions"][np.r_[0, np.unique(data["game_ends"])[:-1] + 1]])
    exclude.update(evaluation_openings())
    return exclude


def evaluate_candidates(output, pairs, final_pairs):
    picked = json.loads((output / "selected_checkpoints.json").read_text())
    original = _load_model_from_checkpoint(DEFAULT_WEIGHTS)
    models = {"original": original}
    for name, checkpoint in picked.items():
        models[name] = _load_model_from_checkpoint(output / f"{name}_epoch{checkpoint['epoch']}.pt")
    openings = evaluation_openings()[:pairs]
    screened = {}
    for left, right in (("jepa", "original"), ("policy_value", "original"), ("jepa", "policy_value")):
        games = match(output, f"screen_{left}_vs_{right}", {left: models[left], right: models[right]},
                      openings, seconds=0.20)
        screened[f"{left}_vs_{right}"] = float(np.mean(scored_pairs(games, left)))
    save_json(output / "screen_summary.json", screened)
    if screened["jepa_vs_original"] <= 0.5 or screened["jepa_vs_policy_value"] <= 0.5:
        print(f"JEPA screen did not pass: {screened}", flush=True)
        return
    prefixes = final_openings(original, final_pairs, held_out_openings())
    games = match(output, "final_jepa_vs_original", {"jepa": models["jepa"], "original": original},
                  prefixes, seconds=0.20, seed=99401)
    final = summarize_final(games, prefixes)
    save_json(output / "final_summary.json", final)
    print(final, flush=True)


def summarize_final(games, prefixes):
    by_opening = {}
    for prefix, score in zip(prefixes, scored_pairs(games, "jepa")):
        by_opening.setdefault(prefix[0], []).append(float(score))
    clusters = list(by_opening.values())
    rng = np.random.default_rng(99401)
    draws = rng.integers(len(clusters), size=(10000, len(clusters)))
    wins = np.array([sum(cluster) for cluster in clusters])
    counts = np.array([len(cluster) for cluster in clusters])
    rates = wins[draws].sum(1) / counts[draws].sum(1)
    return dict(wins=sum(g["winner"] == "jepa" for g in games), games=len(games),
                win_rate=float(wins.sum() / counts.sum()), opening_groups=len(clusters),
                clustered_95_percent_ci=np.quantile(rates, [0.025, 0.975]).tolist())


def head_to_head(output, checkpoint, pairs):
    manifest_path = output / "match_settings.json"
    inputs = dict(
        jepa_path=str(checkpoint.resolve()), original_path=str(DEFAULT_WEIGHTS.resolve()),
        jepa_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        original_sha256=hashlib.sha256(DEFAULT_WEIGHTS.read_bytes()).hexdigest(),
        pairs=pairs, sims=80, seconds=0.20, seed=63341,
    )
    original = _load_model_from_checkpoint(DEFAULT_WEIGHTS)
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        prefixes = manifest.pop("openings")
        if manifest != inputs:
            raise ValueError("Resume requires the same checkpoints and match settings")
    else:
        prefixes = final_openings(original, pairs, held_out_openings(), fourth_moves=True)
        np.random.default_rng(inputs["seed"]).shuffle(prefixes)
        save_json(manifest_path, dict(inputs, openings=prefixes))
    model = _load_model_from_checkpoint(checkpoint)
    print(f"{2 * pairs} games across {len(set(p[0] for p in prefixes))} first-move groups", flush=True)
    games = match(output, "results", {"jepa": model, "original": original}, prefixes,
                  sims=inputs["sims"], seconds=inputs["seconds"], seed=inputs["seed"])
    final = summarize_final(games, prefixes)
    save_json(output / "summary.json", final)
    print(final, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pairs", type=int, default=12)
    parser.add_argument("--stage", choices=("diagnostic", "head-swap", "benchmark", "teacher", "train",
                                           "train-reversed", "screen-reversed", "evaluate",
                                           "head-to-head", "pipeline"), default="diagnostic")
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--directml", action="store_true")
    parser.add_argument("--points", type=int, default=2500)
    parser.add_argument("--teacher-sims", type=int, default=256)
    parser.add_argument("--final-pairs", type=int, default=100)
    parser.add_argument("--benchmark-steps", type=int, default=12)
    args = parser.parse_args()
    if not 1 <= args.pairs <= 12 or min(args.points, args.teacher_sims, args.final_pairs,
                                       args.benchmark_steps) < 1:
        parser.error("pairs must be between 1 and 12 and other workloads must be positive")
    if args.stage == "head-to-head" and args.candidate is None:
        parser.error("head-to-head requires --candidate")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    device = "cpu"
    if args.directml:
        import torch_directml
        if not torch_directml.is_available():
            raise RuntimeError("DirectML did not find a usable adapter")
        print(f"DirectML adapter: {torch_directml.device_name(0)}", flush=True)
        device = torch_directml.device()
    if args.stage == "diagnostic":
        diagnostic(args.output, args.pairs)
    elif args.stage == "head-swap":
        head_swap(args.output, args.pairs)
    elif args.stage == "benchmark":
        bench(args.output, device, args.benchmark_steps)
    elif args.stage == "teacher":
        prepare_teacher(args.output, args.points, args.teacher_sims, args.pairs)
    elif args.stage == "train":
        train_candidates(args.output, device)
    elif args.stage == "train-reversed":
        train_reversed_horizons(args.output, device)
    elif args.stage == "screen-reversed":
        screen_reversed_horizons(args.output, args.pairs)
    elif args.stage == "evaluate":
        evaluate_candidates(args.output, args.pairs, args.final_pairs)
    elif args.stage == "head-to-head":
        head_to_head(args.output, args.candidate, args.final_pairs)
    else:
        if prepare_teacher(args.output, args.points, args.teacher_sims, args.pairs):
            train_candidates(args.output, device)
            evaluate_candidates(args.output, args.pairs, args.final_pairs)


if __name__ == "__main__":
    main()
