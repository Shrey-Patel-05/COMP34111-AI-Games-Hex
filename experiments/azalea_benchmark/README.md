# Azalea continuation benchmark

The experiment uses 24 held-out 11×11 Fusekipedia positions by default, with eight starting boards per phase. Each matchup plays both colours on each board for 192 games total. The seed for a board and colour is shared across matchups.

| Matchup | What it measures |
| --- | --- |
| Hybrid vs Azalea | Head-to-head performance against the pretrained neural MCTS agent |
| Hybrid vs Q-learning | The hybrid against the standalone continuation checkpoint |
| Q-learning vs Azalea | Standalone Q-learning against the same external opponent |
| Widening-only vs Azalea | The hybrid's search with the learned ordering removed, for a paired comparison against Azalea |

Azalea uses its published `hex11-20180712-3362.policy.pth` weights and upstream neural network, Hex simulator and MCTS. The runner checks the checkpoint's SHA-256 before loading it. The compatibility edits update the Numba import and tensor flattening for modern PyTorch. The adapter uses small MCTS batches to check the clock between batches and reuses the search tree between turns. [Azalea upstream](https://github.com/jseppanen/azalea/tree/aea0e6f76f2d76e2c527163c88268c5a6e7dfd8b)

The engine and both agents share one pinned logical CPU. Torch and numerical libraries use one thread. Hybrid, widening-only and Azalea target 200 ms of search per move. Each agent gets the same hard 250 ms deadline for its entire move reply, plus the coursework engine's five-minute game clock. Standalone Q-learning returns after scoring the available placements. CPU and wall timings exclude process startup and Azalea's JIT warm-up. A missed deadline is a recorded forfeit.

## Run in the coursework container

From the repository root, with the coursework container `hex` running and mounting this checkout, prepare a separate runtime once.

```sh
docker exec hex python3 -m venv .cache/hex-experiment/azalea-runtime/venv
docker exec hex sh -ec '
  azalea_python=.cache/hex-experiment/azalea-runtime/venv/bin/python
  coursework_site=$(python3 -c "import sysconfig; print(sysconfig.get_path(\"purelib\"))")
  azalea_site=$($azalea_python -c "import sysconfig; print(sysconfig.get_path(\"purelib\"))")
  printf "%s\n" "$coursework_site" > "$azalea_site/coursework.pth"
'
docker exec hex .cache/hex-experiment/azalea-runtime/venv/bin/python -m pip install \
  -r experiments/azalea_benchmark/requirements.txt
docker exec hex python3 -m experiments.azalea_benchmark.prepare
docker exec hex sh -c 'test -f .cache/hex-experiment/positions.json || python3 -m experiments.hex_experiment prepare'
```

Run a 24-game smoke test with one board per phase, then use a separate directory for the default 192-game run.

```sh
docker exec hex .cache/hex-experiment/azalea-runtime/venv/bin/python \
  -m experiments.azalea_benchmark.run --boards-per-phase 1 \
  --out .cache/hex-experiment/azalea-smoke
docker exec hex .cache/hex-experiment/azalea-runtime/venv/bin/python \
  -m experiments.azalea_benchmark.run --out .cache/hex-experiment/azalea-benchmark
```

`plan.json` records the board IDs, checksums, runtime and time limits. `games.jsonl` records wins, forfeits, start-up times and per-move CPU and wall times. `summary.json` reports results by pairing and colour, mean and 95th-percentile move times, average compute per game and paired win-rate differences versus Azalea. The 95% intervals resample whole starting boards. Rerun with the same inputs and output directory to resume completed games.

## Weighted and compiled mobility evaluators

The weighted experiment selects a two-distance weight and checks the mobility tiebreak on development boards before running held-out matches. It writes the selected settings to `frozen.json`. The compiled experiment reuses that configuration to compare the Numba evaluator against Azalea and the Python evaluator.

```sh
docker exec hex .cache/hex-experiment/azalea-runtime/venv/bin/python \
  -m experiments.azalea_benchmark.weighted_experiment \
  --out .cache/hex-experiment/weighted-hybrid
docker exec hex .cache/hex-experiment/azalea-runtime/venv/bin/python \
  -m experiments.azalea_benchmark.fast_experiment \
  --out .cache/hex-experiment/fast-weighted-hybrid
```

For a single game, `agents.Baselines.FastWeightedHybridAgent FastWeightedHybridAgent` selects the compiled agent with weight 1.0 and mobility enabled. Run it with the same environment so Numba is available.

## Q candidate and same-board Azalea audit

Run the one-slot variant against the compiled hybrid using the frozen settings from `weighted_experiment`. The runner plays both colours on nine development boards and 24 held-out boards. On the development games it runs a fresh Azalea search from each logged hybrid search position, using the same side to move and a separate 200 ms budget after the game.

```sh
docker exec hex .cache/hex-experiment/azalea-runtime/venv/bin/python \
  -m experiments.azalea_benchmark.q_slot_experiment \
  --frozen .cache/hex-experiment/weighted-hybrid/frozen.json \
  --out .cache/hex-experiment/q-slot
```

The benchmark records actual moves in `played_moves`. The hybrid search log records the board, shortlist, completed root scores, and any inserted Q candidate. Development records include `azalea_ranked` with each suggested move's visits, prior and status relative to the hybrid search. Depth-three scores can include alpha-beta bounds. Cell indices are zero-based and use row-major order. The final games use the same telemetry, and the separate Azalea audit runs on the development games.

## CNN and deeper-search audits

Run the following from the repository root inside the prepared Linux coursework environment, using its Azalea Python environment. The CNN matchup uses the selected `frozen.json`. The ranking audit also reads the development traces produced by `q_slot_experiment`.

```sh
azalea_python=.cache/hex-experiment/azalea-runtime/venv/bin/python
$azalea_python -m experiments.azalea_benchmark.cnn_replay_benchmark
$azalea_python -m experiments.azalea_benchmark.cnn_gap_audit label
$azalea_python -m experiments.azalea_benchmark.cnn_gap_audit evaluate --shards 1
$azalea_python -m experiments.azalea_benchmark.cnn_gap_match
$azalea_python -m experiments.azalea_benchmark.cnn_gap_match --summarize
$azalea_python -m experiments.azalea_benchmark.deep_gap_audit --label-shards 1
$azalea_python -m experiments.azalea_benchmark.deep_gap_audit --label-shards 1 --summarize
```

The deeper audit compares omitted candidates to the entire shortlist with fixed Azalea work on the original board and a 180° rotation. In the historical audit of CNN replay search at `c66e773`, 15 of 295 turns had an omitted move at least 0.10 ahead of the best shortlisted move in both orientations. The hybrid's depth-four search preferred an omitted move in four of those turns and tied in two. Use a new output directory after changing agent code or settings. The CNN search policy on this branch uses the later `90f6fe0` revision.
