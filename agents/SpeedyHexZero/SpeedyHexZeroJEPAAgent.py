"""SpeedyHexZero with the epoch 4 JEPA checkpoint and its own INT8 calibration."""

from pathlib import Path

from agents.SpeedyHexZero.SpeedyHexZeroAgent import SpeedyHexZeroAgent
from src.Colour import Colour


JEPA_WEIGHTS = Path(__file__).resolve().parents[1] / "HexZero" / "jepa_epoch4.pt"
JEPA_INT8_CALIB = Path(__file__).resolve().with_name("int8_calib_jepa_epoch4_11x11.json")


class SpeedyHexZeroJEPAAgent(SpeedyHexZeroAgent):
    def __init__(
        self,
        colour: Colour,
        weights_path: str | Path = JEPA_WEIGHTS,
        *,
        int8_calib_path: str | Path | None = JEPA_INT8_CALIB,
        **kwargs,
    ) -> None:
        super().__init__(
            colour, weights_path=weights_path, int8_calib_path=int8_calib_path, **kwargs
        )
