"""Run a controlled HexZero self-play fine-tuning pilot from the repository root."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from agents.HexZero.HexZeroAgent import (
    DEFAULT_SWAP_BOOK, DEFAULT_WEIGHTS, HexZeroAgent, _load_model_from_checkpoint, _MCTSTree,
    board_to_fast_hex,
)
from agents.HexZero.model import interior_masked_mean_max
from src.Board import Board
from src.Colour import Colour
from src.Move import Move


SIZE = 11
SWAP = SIZE * SIZE
HORIZONS = (2, 6)


class RecordingTree(_MCTSTree):
    visits = ()

    def select_move(self, temperature, rng):
        self.visits = tuple(
            (child.move, child.visits) for child in self.root.children or ()
        )
        return super().select_move(temperature, rng)


def play(models, seed, sims, *, collect=False, seconds=None, opening=None,
         agent_factory=HexZeroAgent):
    agents = [
        agent_factory(
            colour, shared_model=model, seed=seed + colour.value, sims=sims,
            move_time_seconds=seconds, early_stop=seconds is not None,
            opening_temp_plies=12 if collect else 0,
            opening_temperature=0.8,
        )
        for colour, model in zip(Colour, models)
    ]
    if collect:
        for agent in agents:
            agent._tree = RecordingTree(c_puct=1.5, fpu_reduction=0.25)

    board = Board(SIZE)
    opponent_move = None
    records = []
    times = [0.0, 0.0]
    for ply in range(SWAP + 1):
        side = ply % 2
        colour = Colour(side)
        agent = agents[side]
        if collect:
            agent._tree.visits = ()
        start = perf_counter()
        prefix = opening if isinstance(opening, (tuple, list)) else (opening,)
        forced = prefix[ply] if ply < len(prefix) else None
        move = (Move(*divmod(forced, SIZE)) if forced is not None
                else agent.make_move(ply + 1, board, opponent_move))
        times[side] += perf_counter() - start
        action = SWAP if move.is_swap() else move.x * SIZE + move.y
        if collect:
            fast_board, _ = board_to_fast_hex(board, colour)
            state = agent._states_np[0].copy()
            fast_board.encode_canonical_into(state)
            policy = np.zeros(SWAP, dtype=np.float32)
            for index, visits in agent._tree.visits:
                row, col = divmod(index, SIZE)
                canonical = col * SIZE + row if fast_board.current_player else index
                policy[canonical] = visits
            if not policy.any() and action != SWAP:
                policy[move.y * SIZE + move.x if side else action] = 1
            if policy.any():
                policy /= policy.sum()
            records.append((state, policy, action, side))
        if move.is_swap():
            if ply != 1:
                raise ValueError(f"Illegal swap at ply {ply}")
            board.swap_opening()
        else:
            if not (0 <= move.x < SIZE and 0 <= move.y < SIZE):
                raise ValueError(f"Out-of-bounds move {move}")
            if board.tiles[move.x][move.y].colour is not None:
                raise ValueError(f"Occupied move {move}")
            board.set_tile_colour(move.x, move.y, colour)
            if board.has_ended(colour):
                return side, records, times
        opponent_move = move
    raise RuntimeError("Hex game ended without a winner")


def opening_options():
    entries = json.loads(DEFAULT_SWAP_BOOK.read_text())["moves"]
    ranked = sorted((abs(row["value_p0"]), int(move), row["value_p0"] > 0)
                    for move, row in entries.items())
    # Keep one representative of each 180-degree rotational pair.
    return [(move, swap) for _, move, swap in ranked if move <= SWAP - 1 - move]


def opening_schedule(args):
    if not args.diverse_openings:
        return [None] * args.games, [None] * args.pairs
    options = opening_options()
    groups = [[move for move, swap in options if swap == choice] for choice in (False, True)]
    evaluation = [groups[i % 2][i // 2] for i in range(args.pairs)]
    collection = [[move for move in moves if move not in evaluation][:16] for moves in groups]
    rng = np.random.default_rng(args.seed)
    openings = [int(rng.choice(collection[i % 2])) for i in range(args.games)]
    return openings, evaluation


def collect_data(model, args, openings=None):
    states, policies, values, actions, sides, game_ends = [], [], [], [], [], []
    game_dir = args.output / "games"
    game_dir.mkdir(exist_ok=True)
    for game in range(args.games):
        path = game_dir / f"{game:04d}.npz"
        if path.exists():
            with np.load(path) as saved:
                game_states, game_policies, game_values, game_actions, game_sides = (
                    saved[key] for key in ("states", "policies", "values", "actions", "sides")
                )
        else:
            opening = None if openings is None else openings[game]
            winner, records, _ = play(
                (model, model), args.seed + game * 2, args.collect_sims,
                collect=True, opening=opening,
            )
            game_states, game_policies, game_actions, game_sides = map(np.asarray, zip(*records))
            game_states = game_states.astype(np.uint8)
            game_values = np.where(game_sides == winner, 1.0, -1.0).astype(np.float32)
            temporary = path.with_suffix(".tmp.npz")
            np.savez_compressed(temporary, states=game_states, policies=game_policies,
                                values=game_values, actions=game_actions, sides=game_sides)
            temporary.replace(path)
            if (game + 1) % 10 == 0 or game + 1 == args.games:
                print(f"Self-play {game + 1}/{args.games}", flush=True)
        states.extend(game_states)
        policies.extend(game_policies)
        values.extend(game_values)
        actions.extend(game_actions)
        sides.extend(game_sides)
        game_ends.extend([len(states) - 1] * len(game_states))
    return {
        "states": np.asarray(states, dtype=np.uint8),
        "policies": np.asarray(policies),
        "values": np.asarray(values, dtype=np.float32),
        "actions": np.asarray(actions),
        "sides": np.asarray(sides),
        "game_ends": np.asarray(game_ends),
    }


def split_games(data, count, seed):
    ends = np.unique(data["game_ends"])
    held_out = np.random.default_rng(seed).choice(ends, count, replace=False)
    validation = np.isin(data["game_ends"], held_out)
    return np.flatnonzero(~validation), np.flatnonzero(validation)


class Predictors(nn.Module):
    def __init__(self, channels, horizons=HORIZONS):
        super().__init__()
        self.horizons = horizons
        local_horizon, global_horizon = horizons
        self.local = nn.Sequential(
            nn.Conv2d(channels + local_horizon, 64, 3, padding=1), nn.ReLU(),
            nn.Conv2d(64, channels, 1),
        )
        self.global_conv = nn.Sequential(
            nn.Conv2d(channels + global_horizon, 64, 3, padding=1), nn.ReLU(),
        )
        self.global_head = nn.Linear(128, channels * 2)


def action_planes(data, indices, horizon):
    step_indices = np.minimum(
        indices[:, None] + np.arange(horizon), data["game_ends"][indices, None],
    )
    actions = data["actions"][step_indices]
    transposed = (actions % SIZE) * SIZE + actions // SIZE
    actions = np.where(
        (data["sides"][indices, None] == 1) & (actions != SWAP),
        transposed, actions,
    )
    return encode_actions(actions, horizon)


def encode_actions(actions, horizon):
    planes = F.one_hot(torch.from_numpy(actions), SWAP + 1).float()
    # A swap occupies no cell, so use a full plane as its distinct token.
    return (planes[..., :SWAP] + planes[..., SWAP:]).reshape(-1, horizon, SIZE, SIZE)


def watch_features(model):
    features = {}
    model.blocks[len(model.blocks) // 2 - 1].register_forward_hook(
        lambda _module, _inputs, out: features.update(local=out[:, :, 1:-1, 1:-1])
    )
    model.trunk_bn.register_forward_hook(
        lambda _module, _inputs, out: features.update(global_map=out.relu())
    )
    return features


def latent_loss(predictors, online, target, target_features, data, indices):
    losses = []
    for horizon in predictors.horizons:
        active = indices + horizon <= data["game_ends"][indices]
        members = np.flatnonzero(active)
        boards = data["states"][indices[active] + horizon]
        moves = action_planes(data, indices[active], horizon)
        if f"branch_actions_{horizon}" in data:
            branches = data[f"branch_actions_{horizon}"][indices]
            examples, lanes = np.where(branches[:, :, 0] >= 0)
            # Prefer searched alternatives, using the played trajectory when search
            # did not produce a continuation of this length.
            fallback = ~np.isin(members, examples)
            boards = np.concatenate((boards[fallback], data[f"branch_states_{horizon}"][indices[examples], lanes]))
            moves = torch.cat((moves[fallback], encode_actions(branches[examples, lanes], horizon)))
            members = np.concatenate((members[fallback], examples))
        if not len(members):
            continue
        device = next(target.parameters()).device
        future = torch.from_numpy(boards).to(device=device, dtype=torch.float32)
        moves = moves.to(device)
        members = torch.from_numpy(members).to(device)
        with torch.no_grad():
            target(future)
        if horizon == predictors.horizons[0]:
            pred = predictors.local(torch.cat((online["local"].index_select(0, members), moves), dim=1))
            expected = target_features["local"]
        else:
            global_map = online["global_map"].index_select(0, members)[:, :, 1:-1, 1:-1]
            mask = future[:, 2:3, 1:-1, 1:-1]
            hidden = predictors.global_conv(torch.cat((global_map, moves), dim=1))
            pred = predictors.global_head(interior_masked_mean_max(hidden, mask))
            expected = interior_masked_mean_max(target_features["global_map"], future[:, 2:3])
        losses.append(1 - F.cosine_similarity(pred, expected, dim=1).mean())
    return sum(losses) / len(losses) if losses else 0.0


def supervised_losses(model, data, indices, *, ranking=False):
    device = next(model.parameters()).device
    x = torch.from_numpy(data["states"][indices]).to(device=device, dtype=torch.float32)
    policy = torch.from_numpy(data["policies"][indices]).to(device)
    value = torch.from_numpy(data["values"][indices]).to(device)
    logits, estimates = model(x)
    policy_sum = -(policy * logits.log_softmax(dim=1)).sum()
    if ranking and "rank_moves" in data:
        moves = data["rank_moves"][indices]
        valid = moves[:, 0] >= 0
        if valid.any():
            members = torch.from_numpy(np.flatnonzero(valid)).to(device)
            pairs = torch.from_numpy(moves[valid]).to(device)
            scores = logits.index_select(0, members).gather(1, pairs)
            policy_sum = policy_sum + 0.1 * F.softplus(scores[:, 1] - scores[:, 0]).sum()
    return policy_sum, policy.sum(), F.mse_loss(estimates[:, 0], value, reduction="sum")


@torch.no_grad()
def validate(model, data, indices, batch):
    totals = np.zeros(3)
    for offset in range(0, len(indices), batch):
        totals += [float(part) for part in supervised_losses(model, data, indices[offset:offset + batch])]
    return [float(totals[0] / max(1, totals[1])), float(totals[2] / len(indices))]


def atomic_save(payload, path):
    temporary = path.with_suffix(".tmp.pt")
    torch.save(payload, temporary)
    temporary.replace(path)


def train(initial_path, data, args, *, jepa, training=None, validation=None):
    torch.manual_seed(args.seed)
    device = torch.device(getattr(args, "device", "cpu"))
    model = _load_model_from_checkpoint(initial_path).to(device)
    # Keep pretrained batch-normalization statistics fixed for a small, correlated dataset.
    parameters = list(model.parameters())
    if jepa:
        target = deepcopy(model).requires_grad_(False)
        online_features = watch_features(model)
        target_features = watch_features(target)
        predictors = Predictors(model.config.channels, getattr(args, "horizons", HORIZONS)).to(device)
        parameters.extend(predictors.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, foreach=False if device.type != "cpu" else None)
    rng = np.random.default_rng(args.seed)
    name = "jepa" if jepa else "policy_value"
    progress_path = args.output / f"{name}_progress.pt"
    history = []
    if training is None:
        training = np.arange(len(data["states"]))
    if progress_path.exists():
        progress = torch.load(progress_path, map_location="cpu", weights_only=False)
        model.load_state_dict(progress["model_state_dict"])
        optimizer.load_state_dict(progress["optimizer"])
        rng.bit_generator.state = progress["rng"]
        history = progress["history"]
        if jepa:
            target.load_state_dict(progress["target"])
            predictors.load_state_dict(progress["predictors"])
    for epoch in range(len(history), args.epochs):
        totals = []
        order = rng.permutation(training)
        for offset in range(0, len(order), args.batch):
            indices = order[offset:offset + args.batch]
            policy_sum, policy_count, value_sum = supervised_losses(model, data, indices, ranking=True)
            loss_policy = policy_sum / policy_count.clamp_min(1)
            loss_value = value_sum / len(indices)
            auxiliary = 0.0
            if jepa:
                auxiliary = latent_loss(predictors, online_features, target, target_features, data, indices)
            optimizer.zero_grad(set_to_none=True)
            (loss_policy + loss_value + args.aux_weight * auxiliary).backward()
            optimizer.step()
            if jepa:
                with torch.no_grad():
                    if device.type == "cpu":
                        torch._foreach_lerp_(list(target.parameters()), list(model.parameters()), 0.01)
                    else:
                        for target_param, param in zip(target.parameters(), model.parameters()):
                            target_param.lerp_(param, 0.01)
            totals.append((float(loss_policy.detach()), float(loss_value.detach()),
                           float(auxiliary.detach()) if isinstance(auxiliary, torch.Tensor) else auxiliary))
        metrics = dict(epoch=epoch + 1, training=np.mean(totals, axis=0).tolist())
        if validation is not None and len(validation):
            metrics["validation"] = validate(model, data, validation, args.batch)
        history.append(metrics)
        progress = dict(history=history, optimizer=optimizer.state_dict(),
                        model_state_dict=model.state_dict(), rng=rng.bit_generator.state)
        if jepa:
            progress.update(target=target.state_dict(), predictors=predictors.state_dict())
        atomic_save(progress, progress_path)
        if epoch + 1 in getattr(args, "save_epochs", ()):
            atomic_save({"model_config": model.config.to_dict(), "model_state_dict": model.state_dict()},
                        args.output / f"{name}_epoch{epoch + 1}.pt")
        (args.output / f"{name}_metrics.json").write_text(json.dumps(history, indent=2))
        print(f"{name} {metrics}", flush=True)
    atomic_save(
        {"model_config": model.config.to_dict(), "model_state_dict": model.state_dict()},
        args.output / f"{name}.pt",
    )


def evaluate(models, args, openings=None):
    path = args.output / "results.json"
    results = json.loads(path.read_text()) if path.exists() else []
    completed = {(row["budget"], row["seed"], row["red"], row["blue"]) for row in results}
    openings = [None] * args.pairs if openings is None else openings
    for budget, sims, seconds in (
        ("fixed_simulations", args.eval_sims, None),
        ("standard_move_budget", 80, 0.20),
    ):
        for first, second in (("jepa", "original"), ("policy_value", "original"),
                              ("jepa", "policy_value")):
            for pair, opening in enumerate(openings):
                seed = args.seed + 10000 + pair * 2
                for sides in ((first, second), (second, first)):
                    if (budget, seed, *sides) in completed:
                        continue
                    winner, _, seconds_used = play(
                        tuple(models[name] for name in sides), seed, sims, seconds=seconds,
                        opening=opening,
                    )
                    result = dict(budget=budget, matchup=[first, second], red=sides[0],
                                  blue=sides[1], seed=seed, winner=sides[winner],
                                  move_seconds=seconds_used, opening=opening)
                    results.append(result)
                    print(result, flush=True)
                    temporary = path.with_suffix(".tmp.json")
                    temporary.write_text(json.dumps(results, indent=2))
                    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--games", type=int, default=24)
    parser.add_argument("--validation-games", type=int, default=0)
    parser.add_argument("--diverse-openings", action="store_true")
    parser.add_argument("--collect-sims", type=int, default=24)
    parser.add_argument("--eval-sims", type=int, default=40)
    parser.add_argument("--pairs", type=int, default=6)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--seed", type=int, default=4281)
    parser.add_argument("--lr", type=float, default=0.00003)
    parser.add_argument("--aux-weight", type=float, default=0.25)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if min(args.games, args.collect_sims, args.eval_sims, args.pairs, args.epochs, args.batch) < 1:
        parser.error("games, simulation budgets, pairs, epochs and batch must be positive")
    if not 0 <= args.validation_games < args.games:
        parser.error("validation-games must be nonnegative and leave at least one training game")
    if args.diverse_openings:
        options = opening_options()
        counts = [sum(swap == choice for _, swap in options) for choice in (False, True)]
        if any(count <= needed for count, needed in zip(counts, ((args.pairs + 1) // 2, args.pairs // 2))):
            parser.error("too many evaluation openings to reserve separate collection openings")
    args.output.mkdir(parents=True, exist_ok=args.resume)
    settings_path = args.output / "settings.json"
    settings = {key: str(value) if isinstance(value, Path) else value
                for key, value in vars(args).items() if key not in ("resume", "output")}
    if settings_path.exists() and json.loads(settings_path.read_text()) != settings:
        parser.error("resume settings must match the existing run")
    settings_path.write_text(json.dumps(settings, indent=2))
    collection_openings, evaluation_openings = opening_schedule(args)
    torch.set_num_threads(4)
    original = _load_model_from_checkpoint(args.checkpoint)
    data_path = args.output / "self_play.npz"
    if data_path.exists():
        with np.load(data_path) as archive:
            data = dict(archive)
    else:
        data = collect_data(original, args, collection_openings)
        temporary = data_path.with_suffix(".tmp.npz")
        np.savez_compressed(temporary, **data)
        temporary.replace(data_path)
    training, validation = split_games(data, args.validation_games, args.seed)
    print(f"Training positions: {len(training)}. Validation positions: {len(validation)}.", flush=True)
    models = {"original": original}
    for jepa, name in ((False, "policy_value"), (True, "jepa")):
        path = args.output / f"{name}.pt"
        if not path.exists():
            train(args.checkpoint, data, args, jepa=jepa, training=training, validation=validation)
        models[name] = _load_model_from_checkpoint(path)
    evaluate(models, args, evaluation_openings)


if __name__ == "__main__":
    main()
