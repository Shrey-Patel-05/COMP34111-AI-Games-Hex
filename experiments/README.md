# Hex continuation experiment

Run these commands from the repository root on the Mac while the coursework container `hex` is running.

```sh
docker exec hex python3 -m experiments.hex_experiment prepare
docker exec hex python3 -m experiments.hex_experiment profile --out .cache/hex-experiment/profile.json
docker exec hex python3 -m experiments.hex_experiment run --out .cache/hex-experiment/pilot
```

`prepare` pins the Fusekipedia database by commit and SHA-256. It saves 24 pilot and 60 held-out 11×11 positions, balanced across 8–19, 20–39, and 40 or more stones. Each source game contributes at most one position across both splits. `profile` uses the pilot split to measure both root rankings and check whether the adaptive agent completes deeper searches.

The runner starts both agents afresh at each position. The coursework engine applies its five-minute game clock from that point. Ordinary alpha-beta, adaptive alpha-beta, and the reference agents use a 200 ms move cap. The adaptive variant ranks candidates by shortest path and two-distance, searches the union of the top four under each ranking to depth two, and reserves time to compare plausible challengers with the incumbent at depth three. Tied evaluator scores share a rank. The extra ranking counts against the move cap.

Each position gives four games per reference opponent. Ordinary and adaptive each play Red and Blue, with matching seeds within each colour pair. The default pilot uses UCT. Freeze settings after reviewing the pilot, then use both UCT and beam alpha-beta on the held-out positions.

```sh
docker exec hex python3 -m experiments.hex_experiment run --split final --out .cache/hex-experiment/final
```

To compare disagreement against selecting extensions by closeness to the shallow leader, pass `--control close` and use a separate output directory. `--limit 1` provides a four-game pilot smoke test. Rerunning with the same output directory and inputs skips completed games. Use a new directory after changing the code or settings.

Each run saves `plan.json`, `games.jsonl`, and `summary.json`. The summary includes paired outcomes, a 95% interval resampled by source game, completed-move timings, and engine end reasons. Historical moves provide the starting board and turn. The engine determines each continuation result.

## Adaptive pilot diagnostics

```sh
docker exec hex python3 -m experiments.pilot_diagnostics --out .cache/hex-experiment/pilot-diagnostics
docker exec hex python3 -m experiments.summarize_pilot_diagnostics .cache/hex-experiment/pilot-diagnostics
```

The trace reruns the adaptive UCT matchups from the original pilot plan. It records each pre-move board and the scores and outcomes of root searches. After the games finish, it compares disagreement order and close-score order using the same observed leader score and remaining challenger time on each board. The summary groups turns by the current stone count. Use a fresh output directory for each collection. The original game records and held-out boards stay available for the outcome experiment.

## Combined ranking head to head

```sh
docker exec hex python3 -m experiments.ranking_matches --out .cache/hex-experiment/combined-ranking-pilot
```

`CombinedRankingAgent` ranks all legal moves by the mean of their shortest-path and move-badness ranks. Ties within either heuristic receive average ranks. Ties in the combined score preserve shortest-path order. Move badness is the sum of both players’ two-distance potentials minus its minimum over legal cells. The existing two-distance score is the negative of that sum, so it already supplies the move-badness ordering. See [van Rijswijck’s thesis, §5.4](https://www.collectionscanada.gc.ca/obj/s4/f2/dsk1/tape3/PQDD_0013/MQ59892.pdf).

The combined agent takes as many candidates as the original top-four union gives on that board. It shares the 200 ms move cap, depth-two scoring, and depth-three extension rules with `DisagreementAgent`. The head-to-head experiment uses all 24 pilot positions, with both colours against ordinary alpha-beta and both colours against the original adaptive agent. Its summary reports win rates, colour and starting-phase splits, move times, and 95% bootstrap intervals resampled by starting board.

Diagnostic reruns verify the source checksums in the selected pilot plan. Use the source revision that produced the plan when reproducing historical runs.

## Q-learning head to head

```sh
docker exec hex python3 -m experiments.ranking_matches --contender q-learning --out .cache/hex-experiment/q-learning-pilot
```

This selects `ContinuationQLearningAgent` and its shipped 11×11 continuation checkpoint. It plays both colours on each of the 24 pilot boards against ordinary alpha-beta, the adaptive disagreement agent, and the combined-ranking agent. All games use the coursework engine’s game clock. Each search agent uses its own 200 ms move budget. The Q-learning agent scores all legal placements without an internal deadline. The run plan records the checkpoint checksum alongside the game configuration.

## Empty-board round robin

```sh
docker exec hex python3 -m experiments.round_robin --out .cache/hex-experiment/round-robin
```

The round robin starts each game with the engine’s empty 11×11 board and standard pie rule. It uses `UCTAgent`, `AlphaBetaAgent`, `CombinedRankingAgent`, `ContinuationQLearningAgent`, and the built-in random `NaiveAgent`. Each pair plays four games by default, two in each starting-seat assignment, and each agent also plays four games against a fresh copy of itself. The seed follows its assigned agent when the seats reverse. Use `--pairs N` with a fresh output directory for a different number of two-game pairs.

The run records initial seats, actual swaps, outcomes, rule warnings and per-move engine times. The summary pools move times by agent and opponent, excludes start-up, and excludes self-play from overall standings. For self-play, the initial Red seat’s wins give the informative diagonal win rate. See [the marking guide](../docs/GAME.md#how-your-bot-is-marked) for the official opponent pool and scoring formula.

## Hybrid ranking

`HybridRankingAgent` starts with the combined-ranking shortlist. When the opponent can connect in two placements, it checks for replies that create multiple immediate winning threats. It searches verified defensive alternatives outside the shortlist if every original candidate allows a fork. The loaded Q-learning checkpoint orders the remaining candidates. Alpha-beta scores still determine the search result, with Q ranking deciding ties in the depth-two scores. The agent uses the same 200 ms move budget as combined ranking.

```sh
docker exec hex python3 Hex.py \
  -p1 "agents.Baselines.HybridRankingAgent HybridRankingAgent" \
  -p2 "agents.Baselines.CombinedRankingAgent CombinedRankingAgent"
```

The [Azalea benchmark guide](azalea_benchmark/README.md) covers the compiled mobility evaluator, the frozen weight selection, and the one-slot Q-learning experiment.

## CNN reply selection and Azalea move rankings

With the Azalea runtime and the Fusekipedia position cache prepared, run the
following from the repository root with the Azalea runtime's Python.

```sh
python -m experiments.azalea_cnn_moves --workers 8
```

The experiment compares replay, replay with one reply slot reserved for a
fork or a two-distance move, and the same reply search with a CNN trained on
Azalea's move visits. All three agents use the engine's game clock. The run
records move times and pairs both colours on the same fresh source games.
Coverage, per-game results, and the trained checkpoint are written to
`.cache/hex-experiment/azalea-cnn-moves` by default.

With the trained policy checkpoint in `agents/CNNAgent`, run
`python -m experiments.azalea_cnn_moves --split-policy --workers 8` to test
Azalea-trained root ranking with replay continuation evaluation. It plays
both colours against replay and Azalea on the same 25 boards and writes
results to `.cache/hex-experiment/azalea-cnn-split`.

Run `python -m experiments.azalea_cnn_expanded --workers 8` to test reserving
one of six root slots for a two-distance move and extending Azalea
supervision to continuation positions. The run upweights positions where
the split agent omitted Azalea's preferred move and compares the shortlist
change and the expanded checkpoint separately. Each matchup plays both
colours on fresh early- and middle-game boards. Results and the expanded
checkpoint are written to `.cache/hex-experiment/azalea-cnn-expanded`.
Add `--azalea-only` after training to play the three variants against Azalea
on those boards using the saved checkpoint.

For larger training runs, use `python -m experiments.azalea_cnn_scale --workers 8`.
This labels 5,000 distinct positions by default and saves checkpoints every two
epochs. Validation loss selects the checkpoint, and six epochs without an
improvement can stop training early. The final matches compare direct move
selection and replay lookahead using the same selected checkpoint. The cached
labels, checkpoints, validation history, and results are under
`.cache/hex-experiment/azalea-cnn-scale`.
Use `--evaluate-epoch 8` to repeat that match test for the saved epoch-8
checkpoint without relabelling or retraining.
