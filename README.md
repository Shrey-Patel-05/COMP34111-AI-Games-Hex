# COMP34111 AI and Games: Hex

This repository holds the Hex game engine for the COMP34111 group project. We
play and mark every bot inside the Docker image built from this `Dockerfile`,
so make sure your bot works inside the container.

How the engine works, the rules for marked games and how bots are marked:
[docs/GAME.md](docs/GAME.md).

## The environment

- Ubuntu 24.04, x86-64 (also the architecture of the marking machine).
- Python 3.12 with PyTorch 2.15 (CPU only), NumPy, pandas, SciPy and
  scikit-learn. The exact versions are in `/etc/hex-pip-freeze.txt` in the
  image.
- Java 21 (JDK) and g++.
- There is **no GPU** available in marked games.

## Build the image

```bash
docker build -t hex .
```

The build takes a while. **On an Apple Silicon Mac**, build an x86-64 image, or
your compiled code will not run on the marking machine:

```bash
docker build --platform linux/amd64 -t hex .
```

If your bot has compiled parts (C, C++, Go, Rust, Java, Python extension
modules), also build the build image, which adds the compilers and tools we
use to rebuild your code (see docs/GAME.md):

```bash
docker build --target build -t hex-build .
```

If you would like to use a different language or toolchain, speak to the course staff. 
We will try to help, but cannot guarantee we are able to accommodate all requests. 
See [GAME.md](docs/GAME.md) for more detail.

## Run the container

Linux, macOS or WSL (bash):

```bash
docker run -it --cpuset-cpus=0-7 --memory=16g --name hex -v "$(pwd)":/home/hex hex bash
```

Windows PowerShell:

```powershell
docker run -it --cpuset-cpus=0-7 --memory=16g --name hex -v "${PWD}:/home/hex" hex bash
```

Windows Command Prompt (cmd.exe):

```bat
docker run -it --cpuset-cpus=0-7 --memory=16g --name hex -v "%cd%:/home/hex" hex bash
```

`--cpuset-cpus=0-7` gives the container 8 virtual CPU cores. This is how many your bot will get during marking. 
If your computer has fewer than 8 CPUs, leave the option out. 16 GB is for both bots of a game together (8 GB
each).

The container starts in `/home/hex`, which is this repository. Changes there
are also changes on your computer. Type `exit` to stop the container. To start
it again, use `docker start -i hex`. To remove it, use `docker rm hex`.

## Play a game

```bash
python3 Hex.py
```

By default, two `agents/DefaultAgents/NaiveAgent.py` agents play each other.
To choose the agents, give the module and class name of each player:

```bash
python3 Hex.py -p1 "agents.Group007.MyAgent MyAgent" -p2 "agents.DefaultAgents.NaiveAgent NaiveAgent"
```

`python3 Hex.py --help` shows all options.

## Check your submission

```bash
python3 check_submission.py Group007      # checks agents/Group007/
```

## Approximate Q-learning example

The experimental Q-learning agent scores every legal move with a linear
model. It uses edge-to-edge connection costs, bridges weighted by their
estimated contribution to a connecting route, spare cells along nearly
cheapest routes, and a completed-connection feature. Swap is evaluated on
the board with the opening stone reflected and recoloured Blue. Equal scores
favour cells nearer the centre, then row order.

```bash
python3 Hex.py -p1 "agents.QLearningAgent.QLearningAgent QLearningAgent" --seed 42 -l
python3 train_q_learning.py --extra-eval-size 11 --stats docs/q-learning-stats.json
```

To play Red against the Q-learning agent in your terminal, run this from the
repository root:

```bash
python Hex.py --debug -p1 "agents.DefaultAgents.HumanAgent HumanAgent" -p1Name You -p2 "agents.QLearningAgent.QLearningAgent QLearningAgent" -p2Name "Q-learning"
```

Enter a zero-based row and column separated by a space, such as `5 5` on
the default 11×11 board. Red connects top to bottom, and Blue connects left
to right. To start as Blue, exchange the two agent specifications and
their names. As Blue, you can enter `swap` on turn 2 to claim the opening
stone at its reflected coordinates. Both players keep their colours.
`--debug` gives the human player access to the terminal and disables the
move time limit.

The training runner alternates starting sides and trains against a random
policy and a fixed heuristic with seeded tie-breaking. It starts from the
heuristic weights and decays exploration from 30% to 3%. Evaluation freezes
each model, disables exploration, and compares it against the same opponent
policies with seeds held out from training. Decision timings measure move
selection in the runner and exclude engine IPC and logging.

The default run trains on 5×5 boards and saves the model next to the agent.
The optional 11×11 evaluation measures transfer to the standard board size.
Use `--weights` to save a trial checkpoint elsewhere. The benchmark report
records configuration, side-specific wins, swaps, and decision times.
[Benchmark results](docs/q-learning-stats.json)

To test openings against the heuristic's swap and placement replies:

```bash
python3 train_hex_opening.py docs/q-learning-heuristic-heavy-stats.json docs/q-learning-opening-stats.json --model agents/QLearningAgent/opening_weights.json
python3 Hex.py -p1 "agents.QLearningAgent.QLearningAgent OpeningQLearningAgent" --seed 42 -l
```

The experiment sweeps 5×5 openings, retrains continuation play if no opening
wins at least half its games in both branches, and tests a shortlist on
11×11. Its report includes the chosen openings, weights, and fresh-seed results.

## CNN Q-learning agent

The CNN learns directly from two board planes containing friendly and
opposing stones. It scores each legal move's resulting board in one batch.
Training alternates colours against random and heuristic opponents. The
target is the discounted best next-move score after the opponent's reply,
or +1 for a win and −1 for a loss. A separate target network is refreshed
every 10 games.

With CPU PyTorch installed, train and play from the repository root:

```bash
python3 train_hex_cnn.py
python3 Hex.py -p1 "agents.CNNAgent.CNNAgent CNNAgent" --seed 42
```

The default run trains on 5×5, evaluates on 5×5 and 11×11 with held-out
seeds, and writes the checkpoint and evaluation report. Use `--checkpoint`
and `--stats` to save an experimental run elsewhere.

Play the 11×11 fine-tuned checkpoint with:

```bash
python3 Hex.py -p1 "agents.CNNAgent.CNNAgent CNN11Agent" --seed 43
```

To reproduce the fine-tuning run, start from the 5×5 checkpoint:

```bash
python3 train_hex_cnn.py --size 11 --episodes 600 --seed 43 --alpha 0.0003 --eval-games-per-side 16 --init-checkpoint agents/CNNAgent/weights.pt --checkpoint agents/CNNAgent/weights_11x11.pt --stats docs/cnn-q-learning-11x11-stats.json
```

Use `--opponent linear-q` to train against the frozen linear Q-learning
checkpoint with its usual move ordering. The checkpoint trained this way
is available as `CNN11LinearAgent`:

```bash
python3 train_hex_cnn.py --size 11 --episodes 400 --seed 44 --alpha 0.0003 --eval-games-per-side 16 --opponent linear-q --init-checkpoint agents/CNNAgent/weights.pt --checkpoint agents/CNNAgent/weights_11x11_linear.pt --stats docs/cnn-q-learning-vs-linear-stats.json
python3 Hex.py -p1 "agents.CNNAgent.CNNAgent CNN11LinearAgent" -p2 "agents.QLearningAgent.QLearningAgent QLearningAgent" --seed 44
```

`CNN11SearchAgent` checks immediate wins and blocks, then evaluates up to
six candidate moves against the linear model's top three replies. It picks
the move with the best worst-case continuation. `CNN11ReplayAgent`
uses the same search with weights updated on replayed positions and
alternative continuations. Reproduce the training and opening benchmark with
`python3 train_hex_replay.py`.

```bash
python3 Hex.py -p1 "agents.CNNAgent.SearchAgent CNN11ReplayAgent" -p2 "agents.QLearningAgent.QLearningAgent QLearningAgent" --seed 45
```

`CNN11AzaleaAgent` uses the same search with a checkpoint fine-tuned on
continuations played against Azalea. To reproduce the training run, prepare
the pinned Azalea runtime and Fusekipedia positions as described in the
[Azalea benchmark guide](experiments/azalea_benchmark/README.md), then run
`python3 train_hex_azalea.py --workers 3` from the repo root.

`CNN11DeepAzaleaAgent` adds three 16-channel convolutions before pooling.
Training starts from the replay checkpoint with the new convolutions initialized
to pass through their inputs. The trainer saves a separate checkpoint and
evaluates the starting and trained weights on the same held-out continuations.
After preparing the Azalea runtime and positions, run the following with that
runtime's Python.

```bash
python train_hex_azalea.py --deep --games 96 --workers 3
python Hex.py -p1 "agents.CNNAgent.SearchAgent CNN11DeepAzaleaAgent" -p2 "agents.CNNAgent.SearchAgent CNN11ReplayAgent" --seed 47
```

`CNN11EightLayerAzaleaAgent` starts from the replay checkpoint and adds five
convolutions for eight total. The following run trains on 200 Azalea games
and tests the trained checkpoint on 50 held-out boards, playing both colours.

```bash
python train_hex_azalea.py --eight-layers --games 200 --test-games 100 --skip-before --workers 8
python Hex.py -p1 "agents.CNNAgent.SearchAgent CNN11EightLayerAzaleaAgent" -p2 "agents.CNNAgent.SearchAgent CNN11ReplayAgent" --seed 47
```

## Run the tests

```bash
python3 -m unittest discover
```
