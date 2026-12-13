"""Epoch 4 JEPA agents configured for the original paired benchmark."""

import os

import torch

from agents.HexZero.HexZeroAgent import HexZeroAgent, _load_model_from_checkpoint
from agents.SpeedyHexZero.SpeedyHexZeroAgent import _load_model_from_checkpoint as load_speedy_model
from agents.SpeedyHexZero.SpeedyHexZeroJEPAAgent import JEPA_WEIGHTS, SpeedyHexZeroJEPAAgent


SEARCH_SECONDS = 0.20


def load_model(loader):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    return loader(JEPA_WEIGHTS)


class RegularJEPA(HexZeroAgent):
    def __init__(self, colour):
        super().__init__(
            colour,
            shared_model=load_model(_load_model_from_checkpoint),
            seed=int(os.environ["HEX_SEED"]),
            move_time_seconds=SEARCH_SECONDS,
        )


class SpeedyJEPA(SpeedyHexZeroJEPAAgent):
    def __init__(self, colour):
        super().__init__(
            colour,
            shared_model=load_model(load_speedy_model),
            seed=int(os.environ["HEX_SEED"]),
            move_time_seconds=SEARCH_SECONDS,
        )
        if not self._use_cpp:
            raise RuntimeError("The benchmark requires Speedy's C++ search backend")
