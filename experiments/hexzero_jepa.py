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
    DEFAULT_WEIGHTS, HexZeroAgent, _load_model_from_checkpoint, _MCTSTree,
    board_to_fast_hex,
)
from agents.HexZero.model import interior_masked_mean_max
from src.Board import Board
from src.Colour import Colour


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


def play(models, seed, sims, *, collect=False, seconds=None):
    agents = [
        HexZeroAgent(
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
        move = agent.make_move(ply + 1, board, opponent_move)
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


def collect_data(model, args):
    states, policies, values, actions, sides, game_ends = [], [], [], [], [], []
    for game in range(args.games):
        winner, records, _ = play(
            (model, model), args.seed + game * 2, args.collect_sims, collect=True,
        )
        for state, policy, action, side in records:
            states.append(state)
            policies.append(policy)
            values.append(1.0 if side == winner else -1.0)
            actions.append(action)
            sides.append(side)
        game_ends.extend([len(states) - 1] * len(records))
        print(f"Self-play {game + 1}/{args.games}, {len(records)} plies", flush=True)
    return {
        "states": np.asarray(states, dtype=np.uint8),
        "policies": np.asarray(policies),
        "values": np.asarray(values, dtype=np.float32),
        "actions": np.asarray(actions),
        "sides": np.asarray(sides),
        "game_ends": np.asarray(game_ends),
    }


class Predictors(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.local = nn.Sequential(
            nn.Conv2d(channels + HORIZONS[0], 64, 3, padding=1), nn.ReLU(),
            nn.Conv2d(64, channels, 1),
        )
        self.global_conv = nn.Sequential(
            nn.Conv2d(channels + HORIZONS[1], 64, 3, padding=1), nn.ReLU(),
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
    for horizon in HORIZONS:
        active = indices + horizon <= data["game_ends"][indices]
        if not active.any():
            continue
        future = torch.from_numpy(data["states"][indices[active] + horizon]).float()
        moves = action_planes(data, indices[active], horizon)
        with torch.no_grad():
            target(future)
        if horizon == HORIZONS[0]:
            pred = predictors.local(torch.cat((online["local"][active], moves), dim=1))
            expected = target_features["local"]
        else:
            global_map = online["global_map"][active, :, 1:-1, 1:-1]
            mask = future[:, 2:3, 1:-1, 1:-1]
            hidden = predictors.global_conv(torch.cat((global_map, moves), dim=1))
            pred = predictors.global_head(interior_masked_mean_max(hidden, mask))
            expected = interior_masked_mean_max(target_features["global_map"], future[:, 2:3])
        losses.append(1 - F.cosine_similarity(pred, expected, dim=1).mean())
    return sum(losses) / len(losses) if losses else 0.0


def train(initial_path, data, args, *, jepa):
    torch.manual_seed(args.seed)
    model = _load_model_from_checkpoint(initial_path)
    # Keep pretrained batch-normalization statistics fixed for a small, correlated dataset.
    parameters = list(model.parameters())
    if jepa:
        target = deepcopy(model).requires_grad_(False)
        online_features = watch_features(model)
        target_features = watch_features(target)
        predictors = Predictors(model.config.channels)
        parameters.extend(predictors.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=args.lr)
    rng = np.random.default_rng(args.seed)
    for epoch in range(args.epochs):
        totals = []
        order = rng.permutation(len(data["states"]))
        for offset in range(0, len(order), args.batch):
            indices = order[offset:offset + args.batch]
            x = torch.from_numpy(data["states"][indices]).float()
            policy = torch.from_numpy(data["policies"][indices])
            value = torch.from_numpy(data["values"][indices])
            logits, estimates = model(x)
            loss_policy = -(policy * logits.log_softmax(dim=1)).sum() / policy.sum().clamp_min(1)
            loss_value = F.mse_loss(estimates[:, 0], value)
            auxiliary = 0.0
            if jepa:
                auxiliary = latent_loss(predictors, online_features, target, target_features, data, indices)
            optimizer.zero_grad(set_to_none=True)
            (loss_policy + loss_value + args.aux_weight * auxiliary).backward()
            optimizer.step()
            if jepa:
                with torch.no_grad():
                    torch._foreach_lerp_(list(target.parameters()), list(model.parameters()), 0.01)
            totals.append((float(loss_policy.detach()), float(loss_value.detach()),
                           float(auxiliary.detach()) if isinstance(auxiliary, torch.Tensor) else auxiliary))
        name = "jepa" if jepa else "policy_value"
        print(f"{name} epoch {epoch + 1}: policy/value/latent {np.mean(totals, axis=0)}", flush=True)
    torch.save(
        {"model_config": model.config.to_dict(), "model_state_dict": model.state_dict()},
        args.output / f"{name}.pt",
    )


def evaluate(models, args):
    results = []
    for budget, sims, seconds in (
        ("fixed_simulations", args.eval_sims, None),
        ("standard_move_budget", 80, 0.20),
    ):
        for first, second in (("jepa", "original"), ("policy_value", "original"),
                              ("jepa", "policy_value")):
            for pair in range(args.pairs):
                seed = args.seed + 10000 + pair * 2
                for sides in ((first, second), (second, first)):
                    winner, _, seconds_used = play(
                        tuple(models[name] for name in sides), seed, sims, seconds=seconds,
                    )
                    result = dict(budget=budget, matchup=[first, second], red=sides[0],
                                  blue=sides[1], seed=seed, winner=sides[winner],
                                  move_seconds=seconds_used)
                    results.append(result)
                    print(result, flush=True)
                    (args.output / "results.json").write_text(json.dumps(results, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--games", type=int, default=24)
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
    args.output.mkdir(parents=True, exist_ok=args.resume)
    torch.set_num_threads(4)
    original = _load_model_from_checkpoint(args.checkpoint)
    data_path = args.output / "self_play.npz"
    if data_path.exists():
        with np.load(data_path) as archive:
            data = dict(archive)
    else:
        data = collect_data(original, args)
        np.savez_compressed(data_path, **data)
    models = {"original": original}
    for jepa, name in ((False, "policy_value"), (True, "jepa")):
        path = args.output / f"{name}.pt"
        if not path.exists():
            train(args.checkpoint, data, args, jepa=jepa)
        models[name] = _load_model_from_checkpoint(path)
    evaluate(models, args)


if __name__ == "__main__":
    main()
