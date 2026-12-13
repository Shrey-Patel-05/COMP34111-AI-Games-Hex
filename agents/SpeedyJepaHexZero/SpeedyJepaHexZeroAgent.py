"""Standalone HexZero Agent (AlphaZero 11x11 Hex) with C++17 MCTS + Pure-Python fallback.

Self-contained coursework agent (everything inside this folder):
  - Uses KataGo-style Pre-Activation Global-Pooling SE-ResNet (`model.py`)
  - Fused Conv-BN + channels_last CPU inference, with automatic instant-load x86-64 oneDNN
    mixed-precision INT8 acceleration (4.9x-6.3x faster in Docker, <1s build, ~0 Elo loss)
  - Loads local compiled `hexzero_cpp` C++17 extension (built via `build.sh` with `-march=x86-64-v3`)
    for ~66x faster MCTS & <5 us tactical detection, with transparent pure-Python fallback
  - Adaptive MCTS simulation budget (policy confidence + value certainty + surprise-drop guard)
  - Predictive wave deadline + last-wave shrinking + time-aware uncatchable-leader early stop
    + 5-minute game-clock safety guard
  - Instant tactical short-circuits: 1-move win, 1-move block (preserving subtree),
    2-move forced double-threat fork, and winning-position 2-bridge save-bridge reply
  - O(1) SwapBook & multi-ply OpeningBook lookup (Turn 1-2 swap/opening, free Turn 3
    post-swap reply, and canonical 180-deg symmetric deep opening lines)
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
from pathlib import Path
import sysconfig
from time import perf_counter
from typing import Any

import numpy as np
import torch

from agents.SpeedyJepaHexZero.model import (
    HexZeroNet,
    ModelConfig,
    build_fast_cpu_model,
    build_int8_cpu_model,
    file_sha256_prefix,
)
from src.AgentBase import AgentBase
from src.Board import Board
from src.Colour import Colour
from src.Move import Move

_AGENT_DIR = Path(__file__).resolve().parent
DEFAULT_WEIGHTS = _AGENT_DIR / "jepa_epoch4.pt"
DEFAULT_SWAP_BOOK = _AGENT_DIR / "swap_book_11x11.json"
DEFAULT_OPENING_BOOK = _AGENT_DIR / "opening_book_11x11.json"
DEFAULT_INT8_CALIB = _AGENT_DIR / "int8_calib_11x11.json"


def _load_local_cpp_ext() -> Any | None:
    """Load `hexzero_cpp<EXT_SUFFIX>` co-located in this agent folder, if compiled."""
    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    candidates = [_AGENT_DIR / f"hexzero_cpp{ext_suffix}"]
    candidates.extend(sorted(_AGENT_DIR.glob("hexzero_cpp*.so")))
    seen: set[Path] = set()
    for path in candidates:
        if path in seen or not path.is_file():
            continue
        seen.add(path)
        try:
            # Must use exact PyInit symbol name ("hexzero_cpp") for pybind11 module init.
            spec = importlib.util.spec_from_file_location("hexzero_cpp", path)
            if spec is not None and spec.loader is not None:
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                return mod
        except Exception:
            continue
    return None


_CPP_EXT: Any | None = _load_local_cpp_ext()

_HEX_DR_DC: tuple[tuple[int, int], ...] = (
    (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0),
)
_CYC_DR_DC: tuple[tuple[int, int], ...] = (
    (-1, 0), (-1, 1), (0, 1), (1, 0), (1, -1), (0, -1),
)

_GEOMETRY_CACHE: dict[
    int,
    tuple[tuple[tuple[int, ...], ...], tuple[int, ...], int, int, int, int],
] = {}


def _get_geometry(
    n: int,
) -> tuple[tuple[tuple[int, ...], ...], tuple[int, ...], int, int, int, int]:
    geom = _GEOMETRY_CACHE.get(n)
    if geom is not None:
        return geom
    n2 = n * n
    neighbors: list[tuple[int, ...]] = []
    transpose_idx: list[int] = [0] * n2
    for r in range(n):
        row_off = r * n
        for c in range(n):
            idx = row_off + c
            transpose_idx[idx] = c * n + r
            nbrs = []
            for dr, dc in _HEX_DR_DC:
                nr = r + dr
                nc = c + dc
                if 0 <= nr < n and 0 <= nc < n:
                    nbrs.append(nr * n + nc)
            neighbors.append(tuple(nbrs))
    geom = (tuple(neighbors), tuple(transpose_idx), n2, n2 + 1, n2 + 2, n2 + 3)
    _GEOMETRY_CACHE[n] = geom
    return geom


class _FastHexBoard:
    """Pure-Python Union-Find Hex board fallback matching `cpp/hex_board.hpp` bit-for-bit."""

    __slots__ = (
        "n", "n2", "cells", "parent", "rank", "ply", "current_player", "winner",
        "_neighbors", "_v_top", "_v_bot", "_v_left", "_v_right",
    )

    def __init__(self, n: int = 11, *, _empty: bool = False) -> None:
        self.n = n
        n2 = n * n
        self.n2 = n2
        neighbors, _, v_top, v_bot, v_left, v_right = _get_geometry(n)
        self._neighbors = neighbors
        self._v_top = v_top
        self._v_bot = v_bot
        self._v_left = v_left
        self._v_right = v_right
        if not _empty:
            self.cells = bytearray(n2)
            self.parent = list(range(n2 + 4))
            self.rank = [0] * (n2 + 4)
            self.ply = 0
            self.current_player = 0
            self.winner = -1

    def copy(self) -> "_FastHexBoard":
        b = _FastHexBoard(self.n, _empty=True)
        b.cells = bytearray(self.cells)
        b.parent = self.parent.copy()
        b.rank = self.rank.copy()
        b.ply = self.ply
        b.current_player = self.current_player
        b.winner = self.winner
        return b

    def _uf_find(self, x: int) -> int:
        parent = self.parent
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _uf_unite(self, a: int, b: int) -> None:
        parent = self.parent
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        while parent[b] != b:
            parent[b] = parent[parent[b]]
            b = parent[b]
        if a == b:
            return
        rank = self.rank
        ra = rank[a]
        rb = rank[b]
        if ra < rb:
            parent[a] = b
        elif ra > rb:
            parent[b] = a
        else:
            parent[b] = a
            rank[a] = ra + 1

    def is_legal(self, idx: int) -> bool:
        return self.winner == -1 and 0 <= idx < self.n2 and self.cells[idx] == 0

    def is_legal_rc(self, r: int, c: int) -> bool:
        return (
            self.winner == -1
            and 0 <= r < self.n
            and 0 <= c < self.n
            and self.cells[r * self.n + c] == 0
        )

    def legal_moves(self) -> list[int]:
        if self.winner != -1:
            return []
        cells = self.cells
        return [i for i in range(self.n2) if cells[i] == 0]

    def play_unchecked(self, idx: int) -> None:
        n = self.n
        r = idx // n
        c = idx - r * n
        cp = self.current_player
        stone = cp + 1
        cells = self.cells
        cells[idx] = stone

        if cp == 0:
            if r == 0:
                self._uf_unite(idx, self._v_top)
            if r == n - 1:
                self._uf_unite(idx, self._v_bot)
        else:
            if c == 0:
                self._uf_unite(idx, self._v_left)
            if c == n - 1:
                self._uf_unite(idx, self._v_right)

        for nidx in self._neighbors[idx]:
            if cells[nidx] == stone:
                self._uf_unite(idx, nidx)

        if cp == 0:
            if self._uf_find(self._v_top) == self._uf_find(self._v_bot):
                self.winner = 0
        else:
            if self._uf_find(self._v_left) == self._uf_find(self._v_right):
                self.winner = 1

        self.ply += 1
        self.current_player = cp ^ 1

    def encode_canonical_into(self, out_3d: np.ndarray) -> None:
        n = self.n
        arr = np.frombuffer(self.cells, dtype=np.uint8).reshape(n, n)
        if self.current_player == 0:
            out_3d[0, 1:-1, 1:-1] = arr == 1
            out_3d[1, 1:-1, 1:-1] = arr == 2
        else:
            arr_t = arr.T
            out_3d[0, 1:-1, 1:-1] = arr_t == 2
            out_3d[1, 1:-1, 1:-1] = arr_t == 1

    def find_one_move_connection(self, player: int) -> int:
        if self.winner != -1:
            return -1
        n = self.n
        stone = player + 1
        cells = self.cells
        if cells.count(stone) < n - 1:
            return -1
        rt_a = self._uf_find(self._v_top if player == 0 else self._v_left)
        rt_b = self._uf_find(self._v_bot if player == 0 else self._v_right)
        n_minus_1 = n - 1
        neighbors = self._neighbors
        for idx in range(self.n2):
            if cells[idx] != 0:
                continue
            r = idx // n
            c = idx - r * n
            ta = (r == 0) if player == 0 else (c == 0)
            tb = (r == n_minus_1) if player == 0 else (c == n_minus_1)
            for nidx in neighbors[idx]:
                if cells[nidx] == stone:
                    rt = self._uf_find(nidx)
                    if rt == rt_a:
                        ta = True
                    if rt == rt_b:
                        tb = True
            if ta and tb:
                return idx
        return -1

    def find_two_move_win(self, player: int) -> int:
        if self.winner != -1:
            return -1
        n = self.n
        stone = player + 1
        cells = self.cells
        if cells.count(stone) < n - 2:
            return -1
        rt_a = self._uf_find(self._v_top if player == 0 else self._v_left)
        rt_b = self._uf_find(self._v_bot if player == 0 else self._v_right)
        n_minus_1 = n - 1
        neighbors = self._neighbors
        a_cells: list[int] = []
        b_cells: list[int] = []
        for idx in range(self.n2):
            if cells[idx] != 0:
                continue
            r = idx // n
            c = idx - r * n
            ta = (r == 0) if player == 0 else (c == 0)
            tb = (r == n_minus_1) if player == 0 else (c == n_minus_1)
            for nidx in neighbors[idx]:
                if cells[nidx] == stone:
                    rt = self._uf_find(nidx)
                    if rt == rt_a:
                        ta = True
                    if rt == rt_b:
                        tb = True
            if ta and tb:
                return idx
            if ta:
                a_cells.append(idx)
            if tb:
                b_cells.append(idx)
        if not a_cells or not b_cells:
            return -1

        def _test(m: int, opp_cells: list[int], expands_a: bool) -> bool:
            if len(opp_cells) < 2:
                return False
            probe = self.copy()
            probe.current_player = player
            probe.play_unchecked(m)
            if probe.winner == player:
                return True
            target_rt = probe._uf_find(
                (probe._v_top if player == 0 else probe._v_left)
                if expands_a
                else (probe._v_bot if player == 0 else probe._v_right)
            )
            threats = 0
            pcells = probe.cells
            for e in opp_cells:
                if e == m or pcells[e] != 0:
                    continue
                for nidx in neighbors[e]:
                    if pcells[nidx] == stone and probe._uf_find(nidx) == target_rt:
                        threats += 1
                        if threats >= 2:
                            return True
                        break
            return False

        for m in a_cells:
            if _test(m, b_cells, True):
                return m
        for m in b_cells:
            if _test(m, a_cells, False):
                return m
        return -1

    def find_bridge_save(self, opp_move: int, player: int) -> int:
        if self.winner != -1 or opp_move < 0 or opp_move >= self.n2:
            return -1
        n = self.n
        stone = player + 1
        cells = self.cells
        r = opp_move // n
        c = opp_move - r * n
        save_mv = -1

        def _rec(cand: int) -> bool:
            nonlocal save_mv
            if cand < 0 or cand >= self.n2 or cells[cand] != 0:
                return True
            if save_mv == -1:
                save_mv = cand
                return True
            if save_mv != cand:
                save_mv = -2
                return False
            return True

        for k in range(6):
            dr1, dc1 = _CYC_DR_DC[k]
            dr2, dc2 = _CYC_DR_DC[(k + 2) % 6]
            r1, c1 = r + dr1, c + dc1
            r2, c2 = r + dr2, c + dc2
            if not (0 <= r1 < n and 0 <= c1 < n and 0 <= r2 < n and 0 <= c2 < n):
                continue
            i1 = r1 * n + c1
            i2 = r2 * n + c2
            if cells[i1] != stone or cells[i2] != stone:
                continue
            if self._uf_find(i1) == self._uf_find(i2):
                continue
            drm, dcm = _CYC_DR_DC[(k + 1) % 6]
            rm, cm = r + drm, c + dcm
            if 0 <= rm < n and 0 <= cm < n and cells[rm * n + cm] == 0:
                if not _rec(rm * n + cm):
                    return -1

        if player == 0 and n >= 2:
            if r == 0:
                rt = self._uf_find(self._v_top)
                if c + 1 < n and cells[n + c] == stone and self._uf_find(n + c) != rt:
                    if not _rec(c + 1):
                        return -1
                if c - 1 >= 0 and cells[n + c - 1] == stone and self._uf_find(n + c - 1) != rt:
                    if not _rec(c - 1):
                        return -1
            if r == n - 1:
                rt = self._uf_find(self._v_bot)
                base = (n - 2) * n
                if c - 1 >= 0 and cells[base + c] == stone and self._uf_find(base + c) != rt:
                    if not _rec((n - 1) * n + c - 1):
                        return -1
                if c + 1 < n and cells[base + c + 1] == stone and self._uf_find(base + c + 1) != rt:
                    if not _rec((n - 1) * n + c + 1):
                        return -1
        elif player == 1 and n >= 2:
            if c == 0:
                rt = self._uf_find(self._v_left)
                if r + 1 < n and cells[r * n + 1] == stone and self._uf_find(r * n + 1) != rt:
                    if not _rec((r + 1) * n):
                        return -1
                if r - 1 >= 0 and cells[(r - 1) * n + 1] == stone and self._uf_find((r - 1) * n + 1) != rt:
                    if not _rec((r - 1) * n):
                        return -1
            if c == n - 1:
                rt = self._uf_find(self._v_right)
                if r - 1 >= 0 and cells[r * n + n - 2] == stone and self._uf_find(r * n + n - 2) != rt:
                    if not _rec((r - 1) * n + n - 1):
                        return -1
                if r + 1 < n and cells[(r + 1) * n + n - 2] == stone and self._uf_find((r + 1) * n + n - 2) != rt:
                    if not _rec((r + 1) * n + n - 1):
                        return -1

        return save_mv if save_mv >= 0 else -1


class _MCTSNode:
    """Compact pure-Python MCTS node using Convention A (value from node's player-to-move)."""

    __slots__ = (
        "move", "prior", "value_sum", "visits", "virtual_loss",
        "parent", "children", "is_terminal", "terminal_val",
    )

    def __init__(self, move: int = -1, prior: float = 0.0, parent: "_MCTSNode | None" = None) -> None:
        self.move = move
        self.prior = prior
        self.value_sum = 0.0
        self.visits = 0
        self.virtual_loss = 0
        self.parent = parent
        self.children: list[_MCTSNode] | None = None
        self.is_terminal = False
        self.terminal_val = 0.0


class _RootStatsPy:
    __slots__ = (
        "root_visits", "root_value", "top1_visits", "top2_visits",
        "top1_prior", "top2_prior", "top1_move", "is_expanded",
    )

    def __init__(self) -> None:
        self.root_visits = 0
        self.root_value = 0.0
        self.top1_visits = 0
        self.top2_visits = 0
        self.top1_prior = 0.0
        self.top2_prior = 0.0
        self.top1_move = -1
        self.is_expanded = False


class _MCTSTree:
    """Pure-Python batched PUCT MCTS fallback with FPU, virtual loss, and O(1) subtree reuse."""

    def __init__(self, c_puct: float = 1.5, fpu_reduction: float = 0.25) -> None:
        self.c_puct = c_puct
        self.fpu_reduction = fpu_reduction
        self.root = _MCTSNode()

    def reset(self) -> None:
        self.root = _MCTSNode()

    def advance_root(self, real_move: int) -> bool:
        children = self.root.children
        if children:
            for ch in children:
                if ch.move == real_move:
                    if ch.children is not None and ch.visits > 0:
                        ch.parent = None
                        ch.virtual_loss = 0
                        self.root = ch
                        return True
                    break
        self.root = _MCTSNode()
        return False

    def root_stats(self) -> _RootStatsPy:
        s = _RootStatsPy()
        r = self.root
        s.root_visits = r.visits
        s.root_value = (r.value_sum / r.visits) if r.visits > 0 else 0.0
        s.is_expanded = r.children is not None
        if not r.children:
            return s
        top1_v_prior = -1.0
        for i, ch in enumerate(r.children):
            if ch.visits > s.top1_visits or (ch.visits == s.top1_visits and ch.prior > top1_v_prior):
                if i > 0:
                    s.top2_visits = s.top1_visits
                s.top1_visits = ch.visits
                top1_v_prior = ch.prior
                s.top1_move = ch.move
            elif ch.visits > s.top2_visits:
                s.top2_visits = ch.visits
            if ch.prior >= s.top1_prior:
                s.top2_prior = s.top1_prior
                s.top1_prior = ch.prior
            elif ch.prior > s.top2_prior:
                s.top2_prior = ch.prior
        return s

    def select_leaf(
        self, root_board: _FastHexBoard
    ) -> tuple[_MCTSNode | None, _FastHexBoard | None, bool]:
        board = root_board.copy()
        cur = self.root
        path: list[_MCTSNode] = [cur]
        c_puct = self.c_puct
        fpu_red = self.fpu_reduction
        sqrt = math.sqrt

        while cur.children is not None and not cur.is_terminal and len(cur.children) > 0:
            pv = (cur.value_sum / cur.visits) if cur.visits > 0 else 0.0
            fpu = pv - fpu_red
            if fpu < -1.0:
                fpu = -1.0
            pn = cur.visits + cur.virtual_loss
            if pn < 1:
                pn = 1
            c_sqrt_n = c_puct * sqrt(pn)

            best_ch = cur.children[0]
            best_score = -1e30
            for ch in cur.children:
                n_eff = ch.visits + ch.virtual_loss
                if n_eff == 0:
                    q = fpu
                else:
                    q = (-ch.value_sum - ch.virtual_loss) / n_eff
                score = q + c_sqrt_n * ch.prior / (1.0 + n_eff)
                if score > best_score:
                    best_score = score
                    best_ch = ch

            cur = best_ch
            path.append(cur)
            board.play_unchecked(cur.move)

        if cur.is_terminal or board.winner != -1:
            tv = 1.0 if board.winner == board.current_player else -1.0
            cur.is_terminal = True
            cur.terminal_val = tv
            v = tv
            node: _MCTSNode | None = cur
            while node is not None:
                node.visits += 1
                node.value_sum += v
                v = -v
                node = node.parent
            return cur, None, True

        if cur.virtual_loss > 0:
            return None, None, False

        for node in path:
            node.virtual_loss += 1
        return cur, board, False

    def expand_and_backup(
        self,
        leaf: _MCTSNode,
        leaf_board: _FastHexBoard,
        canon_logits: np.ndarray,
        v_leaf: float,
    ) -> None:
        if leaf.children is None and leaf_board.winner == -1:
            n = leaf_board.n
            n2 = leaf_board.n2
            cells = leaf_board.cells
            cp = leaf_board.current_player
            _, transpose_idx, _, _, _, _ = _get_geometry(n)

            legal: list[int] = []
            logits: list[float] = []
            max_lg = -1e30
            if cp == 0:
                for m in range(n2):
                    if cells[m] == 0:
                        lg = float(canon_logits[m])
                        legal.append(m)
                        logits.append(lg)
                        if lg > max_lg:
                            max_lg = lg
            else:
                for m in range(n2):
                    if cells[m] == 0:
                        lg = float(canon_logits[transpose_idx[m]])
                        legal.append(m)
                        logits.append(lg)
                        if lg > max_lg:
                            max_lg = lg

            num_legal = len(legal)
            if num_legal > 0:
                exp = math.exp
                probs = [exp(lg - max_lg) for lg in logits]
                s = sum(probs)
                if s > 0.0 and math.isfinite(s):
                    inv_s = 1.0 / s
                    leaf.children = [
                        _MCTSNode(legal[i], probs[i] * inv_s, leaf) for i in range(num_legal)
                    ]
                else:
                    inv_s = 1.0 / num_legal
                    leaf.children = [_MCTSNode(m, inv_s, leaf) for m in legal]
            else:
                leaf.children = []

        v = float(v_leaf)
        node: _MCTSNode | None = leaf
        while node is not None:
            if node.virtual_loss > 0:
                node.virtual_loss -= 1
            node.visits += 1
            node.value_sum += v
            v = -v
            node = node.parent

    def select_move(self, temperature: float, rng: np.random.Generator) -> int:
        children = self.root.children
        if not children:
            return -1

        if temperature <= 1e-3 or self.root.visits <= 1:
            best_v = -1
            best_p = -1.0
            best_moves: list[int] = []
            for ch in children:
                v = ch.visits
                p = ch.prior
                if v > best_v or (v == best_v and p > best_p + 1e-7):
                    best_v = v
                    best_p = p
                    best_moves = [ch.move]
                elif v == best_v and abs(p - best_p) <= 1e-7:
                    best_moves.append(ch.move)
            if len(best_moves) == 1:
                return best_moves[0]
            return best_moves[int(rng.integers(0, len(best_moves)))]

        inv_t = 1.0 / float(temperature)
        weights = [
            float(ch.visits) if abs(temperature - 1.0) < 1e-4 else (float(ch.visits) ** inv_t if ch.visits > 0 else 0.0)
            for ch in children
        ]
        total = sum(weights)
        if total <= 0.0:
            return children[int(rng.integers(0, len(children)))].move
        r = float(rng.random()) * total
        acc = 0.0
        for ch, w in zip(children, weights):
            acc += w
            if r <= acc:
                return ch.move
        return children[-1].move


class _SwapBook:
    """Instant O(1) runtime lookup table for compiled 11x11 Hex swap rule."""

    def __init__(self, data: dict[str, Any]) -> None:
        self.board_size: int = int(data["board_size"])
        self.entries: dict[int, dict[str, Any]] = {int(k): v for k, v in data["moves"].items()}
        self._sorted_fair: list[tuple[float, int]] = sorted(
            (abs(float(e["value_p0"])), idx) for idx, e in self.entries.items()
        )

    @classmethod
    def load(cls, path: str | Path) -> "_SwapBook":
        with open(path, "r", encoding="utf-8") as fh:
            return cls(json.load(fh))

    def value_p0(self, r: int, c: int) -> float:
        return float(self.entries[r * self.board_size + c]["value_p0"])

    def should_swap(self, r: int, c: int, threshold: float = 0.0) -> bool:
        return self.value_p0(r, c) > threshold

    def choose_opening(
        self, top_k: int = 5, rng: np.random.Generator | None = None
    ) -> tuple[int, int]:
        k = max(1, min(top_k, len(self._sorted_fair)))
        candidates = [idx for _, idx in self._sorted_fair[:k]]
        if k == 1:
            chosen = candidates[0]
        else:
            gen = rng if rng is not None else np.random.default_rng()
            chosen = candidates[int(gen.integers(0, k))]
        return chosen // self.board_size, chosen % self.board_size

    def get_ply2_reply(self, r: int, c: int) -> tuple[int, int] | None:
        entry = self.entries.get(r * self.board_size + c)
        if entry is None:
            return None
        reply = entry.get("ply2_reply")
        if reply is None:
            return None
        return int(reply[0]), int(reply[1])


class _OpeningBook:
    """Instant O(1) multi-ply canonical opening book with 180-degree rotational symmetry."""

    def __init__(self, data: dict[str, Any]) -> None:
        self.board_size: int = int(data["board_size"])
        self.n2: int = self.board_size * self.board_size
        self.weights_sha256: str | None = data.get("weights_sha256") or None
        raw_entries = data.get("entries", {})
        self.entries: dict[str, tuple[int, float]] = {}
        max_ply = 0
        for key, val in raw_entries.items():
            mv = int(val[0])
            rv = float(val[1]) if len(val) > 1 else 0.0
            k_str = str(key)
            self.entries[k_str] = (mv, rv)
            parts = k_str.split(":", 1)
            if len(parts) == 2 and "|" in parts[1]:
                r_str, b_str = parts[1].split("|", 1)
                ply = (r_str.count(",") + 1 if r_str else 0) + (
                    b_str.count(",") + 1 if b_str else 0
                )
                if ply > max_ply:
                    max_ply = ply
        self.max_ply: int = int(data.get("max_ply", max_ply))

    @classmethod
    def load_matching(
        cls,
        path: str | Path | None,
        weights_sha256: str | None,
        board_size: int | None = None,
    ) -> "_OpeningBook | None":
        if path is None:
            return None
        p = Path(path)
        if not p.is_file():
            return None
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if board_size is not None and int(data.get("board_size", -1)) != board_size:
                return None
            expected_sha = data.get("weights_sha256")
            if expected_sha and weights_sha256 != expected_sha:
                return None
            raw_entries = data.get("entries")
            if not isinstance(raw_entries, dict) or not raw_entries:
                return None
            return cls(data)
        except Exception:
            return None

    def lookup(self, hb: Any, use_cpp: bool = True) -> tuple[int, float] | None:
        """Look up canonical board `hb` (and its 180-deg rotation); return `(move_idx, root_value)`."""
        ply = int(hb.ply)
        if int(hb.n) != self.board_size or ply < 1 or ply > self.max_ply:
            return None
        if use_cpp:
            flat = hb.cells_2d().reshape(-1)
            red = np.flatnonzero(flat == 1).tolist()
            blue = np.flatnonzero(flat == 2).tolist()
        else:
            cells = hb.cells
            red = [i for i in range(self.n2) if cells[i] == 1]
            blue = [i for i in range(self.n2) if cells[i] == 2]
        cp = int(hb.current_player)
        k0 = f"{cp}:{','.join(map(str, red))}|{','.join(map(str, blue))}"
        hit = self.entries.get(k0)
        if hit is not None:
            return hit
        m = self.n2 - 1
        red_rot = [m - i for i in reversed(red)]
        blue_rot = [m - i for i in reversed(blue)]
        k1 = f"{cp}:{','.join(map(str, red_rot))}|{','.join(map(str, blue_rot))}"
        hit = self.entries.get(k1)
        if hit is not None:
            return m - hit[0], hit[1]
        return None


def _load_model_from_checkpoint(path: str | Path, device: str = "cpu") -> HexZeroNet:
    dev = torch.device(device)
    ckpt = torch.load(path, map_location=dev, weights_only=False)
    mcfg = ModelConfig.from_dict(ckpt.get("model_config", {}))
    model = HexZeroNet(mcfg).to(dev)
    state = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state, strict=True)
    model.eval()
    try:
        setattr(model, "_hexzero_weights_sha256", file_sha256_prefix(path))
    except OSError:
        pass
    return model


def _load_matching_int8_qparams(
    calib_path: str | Path | None,
    weights_sha256: str | None,
    board_size: int,
    num_blocks: int,
) -> dict[str, list[float | int]] | None:
    if calib_path is None:
        return None
    p = Path(calib_path)
    if not p.is_file():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        if int(data.get("board_size", -1)) != board_size:
            return None
        expected_sha = data.get("weights_sha256")
        if expected_sha and weights_sha256 != expected_sha:
            return None
        qparams = data.get("qparams")
        if not isinstance(qparams, dict) or len(qparams) != 3 * num_blocks:
            return None
        return qparams
    except Exception:
        return None


def _extract_canonical_stones(
    board: Board, colour_to_move: Colour
) -> tuple[list[tuple[int, int]], list[tuple[int, int]], bool]:
    n = board.size
    red_stones: list[tuple[int, int]] = []
    blue_stones: list[tuple[int, int]] = []
    tiles = board.tiles
    for r in range(n):
        row = tiles[r]
        for c in range(n):
            col = row[c].colour
            if col == Colour.RED:
                red_stones.append((r, c))
            elif col == Colour.BLUE:
                blue_stones.append((r, c))

    n_red = len(red_stones)
    n_blue = len(blue_stones)
    swapped = (n_blue > n_red) or (
        n_blue == n_red and n_blue > 0 and colour_to_move == Colour.BLUE
    )

    if not swapped:
        v_red = red_stones
        v_blue = blue_stones
    else:
        v_red = [(c, r) for (r, c) in blue_stones]
        v_blue = [(c, r) for (r, c) in red_stones]

    if not (len(v_red) == len(v_blue) or len(v_red) == len(v_blue) + 1):
        raise ValueError(
            f"Unexpected stone counts after parity normalization: v_red={len(v_red)}, v_blue={len(v_blue)}"
        )
    return v_red, v_blue, swapped


def board_to_fast_hex(
    board: Board, colour_to_move: Colour, *, use_cpp: bool | None = None
) -> tuple[Any, bool]:
    """Convert `src.Board.Board` to canonical Red-first C++ `HexBoard` or `_FastHexBoard`."""
    n = board.size
    v_red, v_blue, swapped = _extract_canonical_stones(board, colour_to_move)
    want_cpp = (_CPP_EXT is not None) if use_cpp is None else (use_cpp and _CPP_EXT is not None)
    if want_cpp:
        hb = _CPP_EXT.HexBoard(n)
        for i in range(len(v_red)):
            hb.play(v_red[i][0], v_red[i][1])
            if i < len(v_blue):
                hb.play(v_blue[i][0], v_blue[i][1])
        return hb, swapped

    hb_py = _FastHexBoard(n)
    for i in range(len(v_red)):
        r0, c0 = v_red[i]
        hb_py.play_unchecked(r0 * n + c0)
        if i < len(v_blue):
            r1, c1 = v_blue[i]
            hb_py.play_unchecked(r1 * n + c1)
    return hb_py, swapped


class SpeedyJepaHexZeroAgent(AgentBase):
    """Standalone SpeedyJepaHexZero agent (`AgentBase` compliant) using C++17 MCTS + oneDNN INT8."""

    def __init__(
        self,
        colour: Colour,
        weights_path: str | Path = DEFAULT_WEIGHTS,
        swap_book_path: str | Path | None = DEFAULT_SWAP_BOOK,
        sims: int = 240,
        move_time_seconds: float | None = 1.2,
        leaves_per_tree: int = 4,
        opening_top_k: int = 5,
        opening_temp_plies: int = 0,
        opening_temperature: float = 0.35,
        device: str = "cpu",
        seed: int | None = None,
        shared_model: Any | None = None,
        shared_book: _SwapBook | None = None,
        early_stop: bool = True,
        fast_cpu_infer: bool = True,
        board_size: int = 11,
        adaptive_search: bool = True,
        tactical_bridge_save: bool = True,
        game_time_budget_seconds: float = 270.0,
        int8_calib_path: str | Path | None = DEFAULT_INT8_CALIB,
        use_int8: bool | None = None,
        opening_book_path: str | Path | None = DEFAULT_OPENING_BOOK,
        shared_opening_book: _OpeningBook | None = None,
    ) -> None:
        super().__init__(colour)
        if device == "cpu" and shared_model is None:
            torch.set_num_threads(min(4, os.cpu_count() or 4))
            try:
                torch.set_num_interop_threads(1)
            except RuntimeError:
                pass

        self.sims = max(1, int(sims))
        self.move_time_seconds = move_time_seconds
        self.leaves_per_tree = max(1, int(leaves_per_tree))
        self.opening_top_k = opening_top_k
        self.opening_temp_plies = opening_temp_plies
        self.opening_temperature = opening_temperature
        self.early_stop = early_stop
        self.fast_cpu_infer = fast_cpu_infer
        self.adaptive_search = adaptive_search
        self.tactical_bridge_save = tactical_bridge_save
        self.game_time_budget_seconds = float(game_time_budget_seconds)
        self.int8_calib_path = int8_calib_path
        self.use_int8 = use_int8
        self._device = torch.device(device)
        self._use_cpp = _CPP_EXT is not None

        if shared_model is not None:
            self.model = shared_model
        else:
            self.model = _load_model_from_checkpoint(weights_path, device=device)

        if shared_book is not None:
            self.book: _SwapBook | None = shared_book
        elif swap_book_path is not None and Path(swap_book_path).exists():
            self.book = _SwapBook.load(swap_book_path)
        else:
            self.book = None

        weights_sha = getattr(self.model, "_hexzero_weights_sha256", None)
        if shared_opening_book is not None:
            self.opening_book: _OpeningBook | None = shared_opening_book
        else:
            self.opening_book = _OpeningBook.load_matching(
                opening_book_path, weights_sha256=weights_sha, board_size=board_size
            )

        self._rng_seed = int(seed) if seed is not None else int(np.random.randint(0, 2**31 - 1))
        self.rng = np.random.default_rng(self._rng_seed)

        self._board_size = 0
        self._pool: Any = None
        self._tree = _MCTSTree(c_puct=1.5, fpu_reduction=0.25)
        self._last_cells: Any = None
        self._infer_model: Any = self.model
        self._use_channels_last = False
        self._use_int8 = False
        self._states_tensor: torch.Tensor = torch.empty(0)
        self._states_np: np.ndarray = np.empty(0)
        self._x_cl: torch.Tensor | None = None
        self._infer_buf: torch.Tensor | None = None
        self._ema_eval1_s: float = 0.005
        self._ema_wave_s: float = 0.015
        self._last_root_value: float | None = None
        self._game_move_time_s: float = 0.0
        self._setup_board_size(board_size)

    def _setup_board_size(self, board_size: int) -> None:
        self._board_size = board_size
        self._last_cells = None
        self._last_root_value = None

        max_batch = max(16, self.leaves_per_tree)
        padded = board_size + 2

        if self._use_cpp:
            assert _CPP_EXT is not None
            mcfg = _CPP_EXT.MCTSConfig()
            mcfg.c_puct = 1.5
            mcfg.fpu_reduction = 0.25
            mcfg.dirichlet_eps = 0.0
            self._pool = _CPP_EXT.BatchedSearchPool(
                board_size=board_size,
                num_trees=1,
                mcts_config=mcfg,
                leaves_per_tree=self.leaves_per_tree,
                seed=self._rng_seed,
            )
            self._states_tensor = torch.empty(
                (max_batch, 3, padded, padded), dtype=torch.uint8
            )
            self._states_np = self._states_tensor.numpy()
        else:
            self._tree.reset()
            self._states_tensor = torch.zeros((max_batch, 3, padded, padded), dtype=torch.float32)
            self._states_tensor[:, 0, 0, 1:-1] = 1.0
            self._states_tensor[:, 0, -1, 1:-1] = 1.0
            self._states_tensor[:, 1, 1:-1, 0] = 1.0
            self._states_tensor[:, 1, 1:-1, -1] = 1.0
            self._states_tensor[:, 2, 1:-1, 1:-1] = 1.0
            self._states_np = self._states_tensor.numpy()

        self._use_channels_last = False
        self._use_int8 = False
        self._x_cl = None
        self._infer_buf = None
        self._infer_model = self.model

        if (
            self.fast_cpu_infer
            and self._device.type == "cpu"
            and isinstance(self.model, HexZeroNet)
        ):
            cache = getattr(self.model, "_hexzero_fast_cpu_cache", None)
            if cache is None:
                cache = {}
                setattr(self.model, "_hexzero_fast_cpu_cache", cache)

            supported_engines = list(torch.backends.quantized.supported_engines)
            weights_sha = getattr(self.model, "_hexzero_weights_sha256", None)
            qparams = _load_matching_int8_qparams(
                self.int8_calib_path,
                weights_sha256=weights_sha,
                board_size=board_size,
                num_blocks=len(self.model.blocks),
            )
            int8_engine: str | None = None
            if qparams is not None:
                if self.use_int8 is None and "onednn" in supported_engines:
                    int8_engine = "onednn"
                elif self.use_int8 is True:
                    if "onednn" in supported_engines:
                        int8_engine = "onednn"
                    else:
                        non_none = [e for e in supported_engines if e != "none"]
                        int8_engine = non_none[0] if non_none else None

            if int8_engine is not None and qparams is not None:
                key_i8 = (board_size, self.leaves_per_tree, "int8", int8_engine)
                fast_mod = cache.get(key_i8)
                if fast_mod is None:
                    try:
                        fast_mod = build_int8_cpu_model(
                            self.model,
                            qparams=qparams,
                            board_size=board_size,
                            leaves_per_tree=self.leaves_per_tree,
                            engine=int8_engine,
                            warmup=True,
                        )
                        cache[key_i8] = fast_mod
                    except Exception:
                        fast_mod = None
                if fast_mod is not None:
                    self._infer_model = fast_mod
                    self._use_int8 = True
                    self._infer_buf = torch.empty(
                        (max_batch, 3, padded, padded), dtype=torch.float32
                    )

            if not self._use_int8:
                key = (board_size, self.leaves_per_tree, "fp32")
                fast_mod = cache.get(key)
                if fast_mod is None:
                    fast_mod = build_fast_cpu_model(
                        self.model,
                        board_size=board_size,
                        leaves_per_tree=self.leaves_per_tree,
                        use_jit=False,
                        warmup=True,
                    )
                    cache[key] = fast_mod
                self._infer_model = fast_mod
                self._use_channels_last = True
                self._x_cl = torch.empty(
                    (max_batch, 3, padded, padded), dtype=torch.float32
                ).to(memory_format=torch.channels_last)
                self._infer_buf = self._x_cl

        self._calibrate_wave_latency()

    def _calibrate_wave_latency(self) -> None:
        lpt = self.leaves_per_tree
        if self._use_cpp:
            assert _CPP_EXT is not None
            enc = _CPP_EXT.HexBoard(self._board_size).encode_canonical()
            self._states_np[:lpt] = enc
        else:
            hb = _FastHexBoard(self._board_size)
            for i in range(lpt):
                hb.encode_canonical_into(self._states_np[i])

        t0 = perf_counter()
        self._eval_leaves(1)
        t1 = perf_counter()
        self._eval_leaves(1)
        t2 = perf_counter()
        self._ema_eval1_s = max(1e-4, min(t1 - t0, t2 - t1))

        if lpt > 1:
            t0 = perf_counter()
            self._eval_leaves(lpt)
            t1 = perf_counter()
            self._eval_leaves(lpt)
            t2 = perf_counter()
            self._ema_wave_s = max(self._ema_eval1_s, min(t1 - t0, t2 - t1))
        else:
            self._ema_wave_s = self._ema_eval1_s

    def _reset_search(self) -> None:
        self._last_cells = None
        if self._use_cpp and self._pool is not None:
            assert _CPP_EXT is not None
            self._pool.set_position(0, _CPP_EXT.HexBoard(self._board_size), sims=0, reset_tree=True)
        else:
            self._tree.reset()

    @torch.inference_mode()
    def _eval_leaves(self, n_leaves: int) -> tuple[np.ndarray, np.ndarray]:
        if self._infer_buf is not None:
            buf = self._infer_buf[:n_leaves]
            buf.copy_(self._states_tensor[:n_leaves])
            p_logits, values = self._infer_model(buf)
        else:
            x = self._states_tensor[:n_leaves].to(self._device, dtype=torch.float32)
            p_logits, values = self._infer_model(x, return_aux=False)
        return (
            np.ascontiguousarray(p_logits.detach().cpu().numpy(), dtype=np.float32),
            np.ascontiguousarray(values.squeeze(-1).detach().cpu().numpy(), dtype=np.float32),
        )

    def _update_latency_ema(self, n_leaves: int, elapsed_s: float) -> None:
        alpha = 0.25
        if n_leaves == 1:
            self._ema_eval1_s = (1.0 - alpha) * self._ema_eval1_s + alpha * elapsed_s
            if self.leaves_per_tree == 1:
                self._ema_wave_s = self._ema_eval1_s
        elif n_leaves == self.leaves_per_tree:
            self._ema_wave_s = (1.0 - alpha) * self._ema_wave_s + alpha * elapsed_s

    def _choose_adaptive_sims(self, stats: Any, max_sims: int, greedy: bool) -> int:
        if not self.adaptive_search or not greedy or max_sims <= 1:
            return max_sims
        v_root = float(stats.root_value)
        v_abs = abs(v_root)
        p1 = float(stats.top1_prior)
        margin = p1 - float(stats.top2_prior)

        surprise_drop = (
            self._last_root_value is not None
            and v_root < (self._last_root_value - 0.30)
        )
        if surprise_drop:
            return max_sims

        lpt = self.leaves_per_tree
        one_wave = 1 + lpt
        two_waves = 1 + 2 * lpt

        if p1 >= 0.85 and v_root > -0.50:
            return 1
        if v_abs >= 0.95:
            return min(max_sims, one_wave if p1 >= 0.35 else two_waves)
        if v_abs >= 0.88:
            return min(max_sims, two_waves if p1 >= 0.45 else max(two_waves, 1 + 4 * lpt))
        if p1 >= 0.65 and margin >= 0.45:
            return min(max_sims, 1 + 3 * lpt)
        return max_sims

    def _compute_move_deadline(self, start: float) -> float:
        cap = self.move_time_seconds
        rem_game = self.game_time_budget_seconds - self._game_move_time_s
        if rem_game <= 25.0:
            emergency_cap = max(0.015, rem_game / 20.0)
            cap = emergency_cap if cap is None else min(cap, emergency_cap)
        return (start + cap) if cap is not None else float("inf")

    def _sync_tree_cpp(self, hb: Any, target_sims: int) -> bool:
        cells = hb.cells_2d()
        reused = False
        if self._last_cells is not None and self._last_cells.shape == cells.shape:
            diff = np.argwhere(cells != self._last_cells)
            if len(diff) == 1:
                r, c = int(diff[0, 0]), int(diff[0, 1])
                if self._last_cells[r, c] == 0:
                    reused = self._pool.advance_position(0, r * hb.n + c, sims=target_sims)
        if not reused:
            self._pool.set_position(0, hb, sims=target_sims, add_dirichlet=False, reset_tree=True)
        return reused

    def _advance_cache_cpp(self, hb: Any, mv: int) -> None:
        if mv >= 0 and hb.is_legal(mv):
            self._pool.advance_position(0, mv, sims=0)
            b_after = hb.copy()
            b_after.play_move(mv)
            self._last_cells = b_after.cells_2d()
        else:
            self._reset_search()

    def _sync_tree_py(self, hb: _FastHexBoard) -> bool:
        reused = False
        if self._last_cells is not None and len(self._last_cells) == hb.n2:
            prev = self._last_cells
            cur = hb.cells
            diff_idx = -1
            diff_count = 0
            for i in range(hb.n2):
                if cur[i] != prev[i]:
                    diff_count += 1
                    diff_idx = i
                    if diff_count > 1:
                        break
            if diff_count == 1 and prev[diff_idx] == 0:
                reused = self._tree.advance_root(diff_idx)
        if not reused:
            self._tree.reset()
        return reused

    def _advance_cache_py(self, hb: _FastHexBoard, mv: int) -> None:
        if mv >= 0 and hb.is_legal(mv):
            self._tree.advance_root(mv)
            b_after = hb.copy()
            b_after.play_unchecked(mv)
            self._last_cells = b_after.cells
        else:
            self._reset_search()

    def _search_cpp(self, hb: Any, temperature: float, deadline: float) -> tuple[int, int]:
        n = hb.n
        pool = self._pool
        greedy = temperature <= 1e-3
        max_sims = self.sims
        lpt = self.leaves_per_tree
        has_deadline = deadline < float("inf")

        self._sync_tree_cpp(hb, target_sims=max_sims)

        if not pool.is_root_expanded(0):
            n_leaves = pool.collect_leaves(self._states_np[:1])
            if n_leaves > 0:
                t_eval = perf_counter()
                p_np, v_np = self._eval_leaves(n_leaves)
                self._update_latency_ema(n_leaves, perf_counter() - t_eval)
                pool.apply_evals_and_backup(p_np, v_np)

        stats = pool.root_stats(0)
        target_sims = self._choose_adaptive_sims(stats, max_sims=max_sims, greedy=greedy)
        pool.set_target_sims(0, target_sims)

        while not pool.all_done():
            stats = pool.root_stats(0)
            rv = int(stats.root_visits)
            rem_by_sims = max(0, target_sims - rv)
            if rem_by_sims <= 0:
                break

            sec_per_sim = max(1e-5, self._ema_wave_s / float(lpt))
            if has_deadline:
                rem_s = deadline - perf_counter()
                if rem_s <= 0.0:
                    break
                rem_possible = min(rem_by_sims, max(0, int(rem_s / sec_per_sim)))
            else:
                rem_s = float("inf")
                rem_possible = rem_by_sims

            if self.early_stop and greedy and rv >= 4:
                if int(stats.top1_visits) > int(stats.top2_visits) + rem_possible:
                    break

            if has_deadline and rem_s < self._ema_wave_s * 0.95:
                if rem_s < self._ema_eval1_s * 0.90:
                    break
                fit_leaves = max(1, min(lpt, int(rem_s / sec_per_sim)))
                wave_cap = min(fit_leaves, rem_by_sims)
            else:
                wave_cap = min(lpt, rem_by_sims)

            n_leaves = pool.collect_leaves(self._states_np[:wave_cap])
            if n_leaves == 0:
                break

            t_eval = perf_counter()
            p_np, v_np = self._eval_leaves(n_leaves)
            self._update_latency_ema(n_leaves, perf_counter() - t_eval)
            pool.apply_evals_and_backup(p_np, v_np)

            if self.adaptive_search and greedy and target_sims > 1 + 4 * lpt:
                post = pool.root_stats(0)
                if (
                    int(post.root_visits) >= 1 + 2 * lpt
                    and abs(float(post.root_value)) >= 0.95
                    and int(post.top1_visits) >= int(post.top2_visits) + 4
                ):
                    target_sims = min(target_sims, max(int(post.root_visits), 1 + 4 * lpt))
                    pool.set_target_sims(0, target_sims)

        final_stats = pool.root_stats(0)
        self._last_root_value = float(final_stats.root_value) if final_stats.root_visits > 0 else None
        use_tau = temperature if int(final_stats.root_visits) > 1 else 0.0
        mv = int(pool.best_move(0, temperature=use_tau))
        if mv < 0 or not hb.is_legal(mv):
            mv = hb.legal_moves()[0]
        self._advance_cache_cpp(hb, mv)
        return mv // n, mv % n

    def _search_py(self, hb: _FastHexBoard, temperature: float, deadline: float) -> tuple[int, int]:
        n = hb.n
        tree = self._tree
        greedy = temperature <= 1e-3
        max_sims = self.sims
        max_guard = max(max_sims, 32) * 2
        lpt = self.leaves_per_tree
        states_np = self._states_np
        has_deadline = deadline < float("inf")

        self._sync_tree_py(hb)

        if tree.root.children is None and hb.winner == -1:
            leaf, leaf_board, is_term = tree.select_leaf(hb)
            if not is_term and leaf is not None and leaf_board is not None:
                leaf_board.encode_canonical_into(states_np[0])
                t_eval = perf_counter()
                p_np, v_np = self._eval_leaves(1)
                self._update_latency_ema(1, perf_counter() - t_eval)
                tree.expand_and_backup(leaf, leaf_board, p_np[0], float(v_np[0]))

        stats = tree.root_stats()
        target_sims = self._choose_adaptive_sims(stats, max_sims=max_sims, greedy=greedy)

        while hb.winner == -1 and (tree.root.visits < target_sims or tree.root.children is None):
            stats = tree.root_stats()
            rv = stats.root_visits
            rem_by_sims = max(0, target_sims - rv)
            if rem_by_sims <= 0:
                break

            sec_per_sim = max(1e-5, self._ema_wave_s / float(lpt))
            if has_deadline:
                rem_s = deadline - perf_counter()
                if rem_s <= 0.0:
                    break
                rem_possible = min(rem_by_sims, max(0, int(rem_s / sec_per_sim)))
            else:
                rem_s = float("inf")
                rem_possible = rem_by_sims

            if self.early_stop and greedy and rv >= 4:
                if stats.top1_visits > stats.top2_visits + rem_possible:
                    break

            if has_deadline and rem_s < self._ema_wave_s * 0.95:
                if rem_s < self._ema_eval1_s * 0.90:
                    break
                fit_leaves = max(1, min(lpt, int(rem_s / sec_per_sim)))
                wave_cap = min(fit_leaves, rem_by_sims)
            else:
                wave_cap = min(lpt, rem_by_sims)

            pending: list[tuple[_MCTSNode, _FastHexBoard]] = []
            term_guard = 0
            while len(pending) < wave_cap and term_guard < max_guard:
                if tree.root.children is not None and tree.root.visits >= target_sims:
                    break
                leaf, leaf_board, is_term = tree.select_leaf(hb)
                if is_term:
                    term_guard += 1
                    continue
                if leaf is None or leaf_board is None:
                    break
                leaf_board.encode_canonical_into(states_np[len(pending)])
                pending.append((leaf, leaf_board))

            n_leaves = len(pending)
            if n_leaves == 0:
                break

            t_eval = perf_counter()
            p_np, v_np = self._eval_leaves(n_leaves)
            self._update_latency_ema(n_leaves, perf_counter() - t_eval)
            for i, (leaf, leaf_board) in enumerate(pending):
                tree.expand_and_backup(leaf, leaf_board, p_np[i], float(v_np[i]))

            if self.adaptive_search and greedy and target_sims > 1 + 4 * lpt:
                post = tree.root_stats()
                if (
                    post.root_visits >= 1 + 2 * lpt
                    and abs(post.root_value) >= 0.95
                    and post.top1_visits >= post.top2_visits + 4
                ):
                    target_sims = min(target_sims, max(post.root_visits, 1 + 4 * lpt))

        final_stats = tree.root_stats()
        self._last_root_value = float(final_stats.root_value) if final_stats.root_visits > 0 else None
        mv = tree.select_move(temperature if final_stats.root_visits > 1 else 0.0, self.rng)
        if mv < 0 or not hb.is_legal(mv):
            mv = hb.legal_moves()[0]
        self._advance_cache_py(hb, mv)
        return mv // n, mv % n

    def make_move(self, turn: int, board: Board, opp_move: Move | None) -> Move:
        start = perf_counter()
        if turn <= 2:
            self._game_move_time_s = 0.0
            self._last_root_value = None
        deadline = self._compute_move_deadline(start)

        if board.size != self._board_size:
            self._setup_board_size(board.size)

        hb, swapped = board_to_fast_hex(board, self.colour, use_cpp=self._use_cpp)

        def _finish(move: Move) -> Move:
            self._game_move_time_s += perf_counter() - start
            return move

        # 1. Instant O(1) SwapBook & multi-ply OpeningBook lookup
        if self.book is not None and self.book.board_size == board.size:
            if turn == 1 and not swapped and hb.ply == 0:
                r, c = self.book.choose_opening(top_k=self.opening_top_k, rng=self.rng)
                self._reset_search()
                self._last_root_value = self.book.value_p0(r, c)
                return _finish(Move(r, c))
            if hb.ply == 1 and ((turn == 2 and not swapped) or (turn == 3 and swapped)):
                if self._use_cpp:
                    nz = np.argwhere(hb.cells_2d() != 0)
                    r0, c0 = (int(nz[0, 0]), int(nz[0, 1])) if len(nz) == 1 else (-1, -1)
                else:
                    stone_idx = next((i for i in range(hb.n2) if hb.cells[i] != 0), -1)
                    r0, c0 = (stone_idx // hb.n, stone_idx % hb.n) if stone_idx >= 0 else (-1, -1)
                if r0 >= 0:
                    if turn == 2 and not swapped and self.book.should_swap(r0, c0):
                        self._reset_search()
                        self._last_root_value = self.book.value_p0(r0, c0)
                        return _finish(Move(-1, -1))
                    reply = self.book.get_ply2_reply(r0, c0)
                    if reply is not None and hb.is_legal_rc(reply[0], reply[1]):
                        self._reset_search()
                        self._last_root_value = -self.book.value_p0(r0, c0)
                        vr, vc = reply[0], reply[1]
                        return _finish(Move(vc, vr) if swapped else Move(vr, vc))

        if self.opening_book is not None and self.opening_book.board_size == board.size:
            book_hit = self.opening_book.lookup(hb, use_cpp=self._use_cpp)
            if book_hit is not None:
                mv, root_val = book_hit
                if hb.is_legal(mv):
                    self._reset_search()
                    self._last_root_value = float(root_val)
                    vr, vc = mv // hb.n, mv % hb.n
                    return _finish(Move(vc, vr) if swapped else Move(vr, vc))

        # 2. Instant <0.02 ms Union-Find tactical checks (zero NN calls)
        cp = int(hb.current_player)
        win_mv = int(hb.find_one_move_connection(cp))
        if win_mv >= 0:
            vr, vc = win_mv // hb.n, win_mv % hb.n
            self._reset_search()
            self._last_root_value = 1.0
            return _finish(Move(vc, vr) if swapped else Move(vr, vc))

        blk_mv = int(hb.find_one_move_connection(cp ^ 1))
        if blk_mv >= 0:
            if self._use_cpp:
                self._sync_tree_cpp(hb, target_sims=0)
                self._advance_cache_cpp(hb, blk_mv)
            else:
                self._sync_tree_py(hb)
                self._advance_cache_py(hb, blk_mv)
            vr, vc = blk_mv // hb.n, blk_mv % hb.n
            return _finish(Move(vc, vr) if swapped else Move(vr, vc))

        fork_mv = int(hb.find_two_move_win(cp))
        if fork_mv >= 0:
            if self._use_cpp:
                self._sync_tree_cpp(hb, target_sims=0)
                self._advance_cache_cpp(hb, fork_mv)
            else:
                self._sync_tree_py(hb)
                self._advance_cache_py(hb, fork_mv)
            self._last_root_value = 1.0
            vr, vc = fork_mv // hb.n, fork_mv % hb.n
            return _finish(Move(vc, vr) if swapped else Move(vr, vc))

        if (
            self.tactical_bridge_save
            and self._last_root_value is not None
            and self._last_root_value >= 0.95
            and opp_move is not None
            and not opp_move.is_swap()
        ):
            opp_vr, opp_vc = (opp_move.y, opp_move.x) if swapped else (opp_move.x, opp_move.y)
            if 0 <= opp_vr < hb.n and 0 <= opp_vc < hb.n:
                opp_vidx = opp_vr * hb.n + opp_vc
                if int(hb.find_two_move_win(cp ^ 1)) < 0:
                    save_mv = int(hb.find_bridge_save(opp_vidx, cp))
                    if save_mv >= 0 and hb.is_legal(save_mv):
                        if self._use_cpp:
                            self._sync_tree_cpp(hb, target_sims=0)
                            self._advance_cache_cpp(hb, save_mv)
                        else:
                            self._sync_tree_py(hb)
                            self._advance_cache_py(hb, save_mv)
                        vr, vc = save_mv // hb.n, save_mv % hb.n
                        return _finish(Move(vc, vr) if swapped else Move(vr, vc))

        # 3. Adaptive batched PUCT MCTS search
        tau = self.opening_temperature if turn <= self.opening_temp_plies else 0.0
        if self._use_cpp:
            vr, vc = self._search_cpp(hb, temperature=tau, deadline=deadline)
        else:
            vr, vc = self._search_py(hb, temperature=tau, deadline=deadline)
        return _finish(Move(vc, vr) if swapped else Move(vr, vc))


# Convenience aliases so `SpeedyJepaHexZeroAgent`, `SpeedyHexZeroAgent`, or `HexZeroAgent` work.
SpeedyHexZeroAgent = SpeedyJepaHexZeroAgent
HexZeroAgent = SpeedyJepaHexZeroAgent
