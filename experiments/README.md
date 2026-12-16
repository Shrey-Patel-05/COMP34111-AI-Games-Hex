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

## Paired model benchmark

The [model runner](run_model_benchmark.py) uses the same held-out position manifest and plays each board in both colour assignments. The default run plays 48 games, with eight boards per phase, comparing SpeedyHexZero JEPA with regular HexZero JEPA. Use `--boards-per-phase 1` for a six-game smoke test.

```sh
docker exec hex python3 -m experiments.run_model_benchmark \
  --out .cache/hex-experiment/jepa-paired
```

Pass `--agent NAME MODULE CLASS` twice for a different matchup.

```sh
docker exec hex python3 -m experiments.run_model_benchmark \
  --agent uct agents.Baselines.UCTAgent UCTAgent \
  --agent naive agents.DefaultAgents.NaiveAgent NaiveAgent \
  --boards-per-phase 1 --move-limit 2 \
  --out .cache/hex-experiment/uct-vs-naive-smoke
```

`--move-limit` sets the hard wall-clock deadline per move in seconds and defaults to 2. The [JEPA wrappers](model_benchmark_agents.py) set their own 200 ms search target. Custom agents receive a colour at construction and manage their own search targets.

The runner writes the plan, per-game records, and summary to `--out`. Reuse the directory to resume with the same plan. Use a fresh directory after changing agents, checkpoints, or settings. Keep the cached position manifest to reproduce the historical board selection.

## Combined ranking

`CombinedRankingAgent` ranks all legal moves by the mean of their shortest-path and move-badness ranks. Ties within either heuristic receive average ranks. Ties in the combined score preserve shortest-path order. Move badness is the sum of both players’ two-distance potentials minus its minimum over legal cells. The existing two-distance score is the negative of that sum, so it already supplies the move-badness ordering. See [van Rijswijck’s thesis, §5.4](https://www.collectionscanada.gc.ca/obj/s4/f2/dsk1/tape3/PQDD_0013/MQ59892.pdf).

The combined agent takes as many candidates as the original top-four union gives on that board. It shares the 200 ms move cap, depth-two scoring, and depth-three extension rules with `DisagreementAgent`.

## Hybrid ranking

`HybridRankingAgent` starts with the combined-ranking shortlist. When the opponent can connect in two placements, it checks for replies that create multiple immediate winning threats. It searches verified defensive alternatives outside the shortlist if every original candidate allows a fork. The loaded Q-learning checkpoint orders the remaining candidates. Alpha-beta scores still determine the search result, with Q ranking deciding ties in the depth-two scores. The agent uses the same 200 ms move budget as combined ranking.

```sh
docker exec hex python3 Hex.py \
  -p1 "agents.Baselines.HybridRankingAgent HybridRankingAgent" \
  -p2 "agents.Baselines.CombinedRankingAgent CombinedRankingAgent"
```

The [Azalea benchmark guide](azalea_benchmark/README.md) covers the compiled mobility evaluator, the frozen weight selection, and the one-slot Q-learning experiment.

## Model E and the HexZero policy slot

| Agent | Class | Search |
| --- | --- | --- |
| Hybrid alpha-beta (Model E) | [`CurrentSlotBridgeResistanceAgent`](../agents/Baselines/SearchArchitectureAgent.py) | Circuit-current root ranking, one bridge candidate slot, bridge-aware reply ordering, and a resistance tie-break |
| Model E with an AlphaZero policy slot | [`HexZeroPolicySlotAgent`](../agents/Baselines/HexZeroTransferAgent.py) | On 11×11, the HexZero policy can replace the last shortlist entry with one eligible candidate from its top six legal moves. Alpha-beta chooses the move. |

Run these agents in a Python environment with NumPy, SciPy, and Numba. The policy-slot agent also uses PyTorch and the bundled [`hex11_100k.pt` checkpoint](../agents/HexZero/hex11_100k.pt). The [Azalea runtime setup](azalea_benchmark/README.md#run-in-the-coursework-container) includes the pinned Numba dependencies for Docker.

```sh
python3 Hex.py \
  -p1 "agents.Baselines.SearchArchitectureAgent CurrentSlotBridgeResistanceAgent" \
  -p2 "agents.Baselines.HexZeroTransferAgent HexZeroPolicySlotAgent"
```
