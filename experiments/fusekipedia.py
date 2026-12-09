"""Read the pinned Fusekipedia snapshot and select legal 11×11 continuations."""

from dataclasses import dataclass
from hashlib import sha256
from itertools import groupby
from pathlib import Path
from random import Random
import re
import sqlite3

from src.Board import Board
from src.Colour import Colour
from src.Game import StartingPosition
from src.Move import Move


SIZE = 11
DATASET_REVISION = "566436e92e49ecab47ef6597f7fc0c2cd90846b7"
DATASET_SHA256 = "3b3a15462b46df7bd562fe1a0480ccac0202a0f5d938d0e72f2e8b45fcf4d073"
DATASET_URL = (
    f"https://raw.githubusercontent.com/adrzystek/Hex-Fusekipedia/{DATASET_REVISION}/"
    "hex_fusekipedia_db.sqlite3"
)
PHASES = {"early": range(8, 20), "middle": range(20, 40), "late": range(40, SIZE * SIZE)}


@dataclass(frozen=True)
class Sample:
    game_id: str
    phase: str
    stones: int
    turns_played: int
    board: str
    to_move: str
    has_swapped: bool
    last_move: tuple[int, int]

    def starting_position(self) -> StartingPosition:
        board = Board.from_string("\n".join(" ".join(row) for row in self.board.split(",")), SIZE)
        return StartingPosition(
            board, self.turns_played, Colour.from_char(self.to_move), self.has_swapped,
            Move(*self.last_move),
        )


def normalise_moves(records: list[str]) -> list[Move]:
    """Parse Fusekipedia moves in the engine's row and column coordinates."""
    moves = []
    for turn, record in enumerate(records, 1):
        number, token = record.split()
        if int(number) != turn:
            raise ValueError(f"Expected turn {turn}, found {record}")
        if token in ("end", "resign"):
            if turn != len(records):
                raise ValueError(f"Unexpected moves after {record}")
            break
        if token == "swap" and turn == 2:
            moves.append(Move(-1, -1))
            continue
        if not re.fullmatch(r"[a-k](?:[1-9]|1[01])", token):
            raise ValueError(f"Invalid 11×11 move: {record}")
        row, col = int(token[1:]) - 1, ord(token[0]) - ord("a")
        moves.append(Move(row, col))
    return moves


def replay(game_id: str, moves: list[Move]) -> list[Sample]:
    board = Board(SIZE)
    colour = Colour.RED
    swapped = False
    stones = 0
    samples = []
    for turn, move in enumerate(moves, 1):
        if move.is_swap() and turn == 2:
            board.swap_opening()
            colour = Colour.opposite(colour)
            swapped = True
            continue
        if not (0 <= move.x < SIZE and 0 <= move.y < SIZE):
            raise ValueError(f"Invalid placement at turn {turn}")
        if board.tiles[move.x][move.y].colour is not None:
            raise ValueError(f"Occupied cell at turn {turn}")
        board.set_tile_colour(move.x, move.y, colour)
        if board.has_ended(colour):
            if turn != len(moves):
                raise ValueError(f"Further placements after a win at turn {turn}")
            break
        stones += 1
        colour = Colour.opposite(colour)
        for phase, counts in PHASES.items():
            if stones in counts:
                samples.append(Sample(
                    game_id, phase, stones, turn, board.to_protocol_string(),
                    colour.to_protocol_char(), swapped, (move.x, move.y),
                ))
                break
    return samples


def select_samples(
    database: Path, seed: int, pilot_per_phase: int | dict[str, int],
    final_per_phase: int | dict[str, int], *, exclude: tuple[Sample, ...] = (),
) -> dict:
    digest = sha256(database.read_bytes()).hexdigest()
    if digest != DATASET_SHA256:
        raise ValueError(f"Unexpected Fusekipedia snapshot SHA-256: {digest}")
    by_phase = {phase: {} for phase in PHASES}
    rejected = {}
    with sqlite3.connect(f"{database.resolve().as_uri()}?mode=ro", uri=True) as connection:
        rows = connection.execute("""
            SELECT t1.game_id, t1.move FROM t1 JOIN t2 USING (game_id)
            WHERE t2.size = ?
            ORDER BY CAST(t1.game_id AS INTEGER), t1.game_id, CAST(t1.move AS INTEGER)
        """, (SIZE,))
        for game_id, record in groupby(rows, key=lambda row: row[0]):
            try:
                samples = replay(game_id, normalise_moves([move for _, move in record]))
            except ValueError as error:
                rejected[game_id] = str(error)
                continue
            for sample in samples:
                by_phase[sample.phase].setdefault(game_id, []).append(sample)

    random = Random(seed)
    used_games = {sample.game_id for sample in exclude}
    used_positions = {(min(sample.board, sample.board[::-1]), sample.to_move) for sample in exclude}
    splits = {}
    for split, counts in (("pilot", pilot_per_phase), ("final", final_per_phase)):
        selected = {}
        # Assign scarce late positions before early positions.
        for phase in sorted(PHASES, key=lambda phase: len(by_phase[phase])):
            count = counts if isinstance(counts, int) else counts[phase]
            games = list(by_phase[phase])
            random.shuffle(games)
            selected[phase] = []
            for game_id in games:
                if len(selected[phase]) == count:
                    break
                if game_id in used_games:
                    continue
                positions = by_phase[phase][game_id]
                random.shuffle(positions)
                for sample in positions:
                    key = (min(sample.board, sample.board[::-1]), sample.to_move)
                    if key not in used_positions:
                        used_positions.add(key)
                        used_games.add(game_id)
                        selected[phase].append(sample)
                        break
            if len(selected[phase]) != count:
                raise ValueError(f"Insufficient {phase} positions for the {split} split")
        splits[split] = [
            selected[phase][index]
            for index in range(max(map(len, selected.values())))
            for phase in PHASES if index < len(selected[phase])
        ]
    return {"dataset_revision": DATASET_REVISION, "dataset_sha256": digest, "seed": seed,
            "rejected_games": rejected, "splits": splits}
