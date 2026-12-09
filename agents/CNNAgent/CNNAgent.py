"""Learn Hex position features from two stone planes."""

from collections import OrderedDict
from pathlib import Path

import torch
from torch import nn

from agents.QLearningAgent.QLearningAgent import BLUE, RED, legal_actions
from src.AgentBase import AgentBase
from src.Colour import Colour
from src.Move import Move


CHECKPOINT = Path(__file__).with_name("weights.pt")


class HexCNN(nn.Sequential):
    def __init__(self):
        super().__init__(
            nn.Conv2d(2, 16, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 16, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 16, 3, padding=2, dilation=2),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((2, 2)),
            nn.Flatten(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Tanh(),
            nn.Flatten(0),
        )


class DeepHexCNN(HexCNN):
    """Add three convolutions before pooling while preserving the replay weights."""

    extra_convolutions = 3

    def __init__(self):
        super().__init__()
        layers = OrderedDict()
        for name, layer in self.named_children():
            if isinstance(layer, nn.AdaptiveAvgPool2d):
                for index in range(1, self.extra_convolutions + 1):
                    convolution = nn.Conv2d(16, 16, 3, padding=1)
                    nn.init.dirac_(convolution.weight)
                    nn.init.zeros_(convolution.bias)
                    layers[f"extra_conv_{index}"] = convolution
                    layers[f"extra_relu_{index}"] = nn.ReLU()
            layers[name] = layer
        self._modules.clear()
        for name, layer in layers.items():
            self.add_module(name, layer)

    def load_replay_weights(self, weights):
        replay = HexCNN()
        replay.load_state_dict(weights)
        self.load_state_dict({**self.state_dict(), **replay.state_dict()})


class EightLayerHexCNN(DeepHexCNN):
    extra_convolutions = 5


def afterstates(cells, size, side, actions):
    """Encode candidate boards with the mover always connecting top to bottom."""
    boards = torch.tensor(cells, dtype=torch.int8).repeat(len(actions), 1)
    for batch_index, action in enumerate(actions):
        if action == -1:
            # Only Red's opening stone exists when swap is legal.
            row, column = divmod(cells.index(RED), size)
            boards[batch_index, row * size + column] = 0
            boards[batch_index, column * size + row] = BLUE
        else:
            boards[batch_index, action] = side
    boards = boards.reshape(-1, size, size)
    if side == BLUE:
        boards = boards.transpose(1, 2)
    return torch.stack((boards == side, boards == -side), dim=1).float()


class CNNAgent(AgentBase):
    checkpoint = CHECKPOINT
    model_type = HexCNN

    def __init__(self, colour: Colour, checkpoint=None):
        super().__init__(colour)
        self.model = self.load_model(self.checkpoint if checkpoint is None else checkpoint)

    @classmethod
    def load_model(cls, checkpoint):
        model = cls.model_type()
        weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if isinstance(model, DeepHexCNN) and "extra_conv_1.weight" not in weights:
            model.load_replay_weights(weights)
        else:
            model.load_state_dict(weights)
        return model.eval()

    @torch.inference_mode()
    def make_move(self, turn, board, opp_move):
        cells = [
            RED if tile.colour == Colour.RED else BLUE if tile.colour == Colour.BLUE else 0
            for row in board.tiles for tile in row
        ]
        side = RED if self.colour == Colour.RED else BLUE
        action = self.choose_action(cells, board.size, side, turn)
        return Move() if action == -1 else Move(*divmod(action, board.size))

    def choose_action(self, cells, size, side, turn):
        actions = legal_actions(cells, size, turn)
        scores = self.model(afterstates(cells, size, side, actions))
        return actions[scores.argmax().item()]


class CNN11Agent(CNNAgent):
    """CNN agent fine-tuned on 11×11 boards."""

    checkpoint = CHECKPOINT.with_name("weights_11x11.pt")


class CNN11LinearAgent(CNNAgent):
    """CNN agent fine-tuned against the frozen linear Q-learning agent."""

    checkpoint = CHECKPOINT.with_name("weights_11x11_linear.pt")
