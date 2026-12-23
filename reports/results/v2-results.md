# V2 Results — Autonomous Cleaning Vehicle

## 1. Overview

Version 2 extends the static V1 environment with three sources of difficulty:

* **Partial observability** — the agent only sees cells within observation radius 1
* **Dynamic obstacles** — two obstacles move with probability 0.2 each step
* **Dynamic dirt** — new dirty cells can spawn with probability 0.05 (capped at 5)

All numerical settings come from `configs/environments/v2_dynamic.yaml` and `configs/default.yaml` (seed = 42).

### V2 configuration (summary)

| Setting | Value |
| ------- | ----- |
| Grid | 10 × 10 |
| Start / charger | (0, 0) |
| Static obstacles | (2,2), (2,3), (3,2) |
| Dynamic obstacles | (4,4), (6,6); move_p = 0.2 |
| Initial dirt | (1,1), (3,3), (5,5) |
| Dirt spawn probability | 0.05 |
| Max dirty cells | 5 |
| Observation mode | partial, radius = 1 |
| Battery | max 50, initial 50, low threshold 5 |
| Max steps / episode | 200 |
| Training episodes (TD agents) | 1000 |
| Evaluation episodes | 100 |

### Termination note (important for metrics)

With dirt spawning enabled, `is_done()` returns true primarily when the **battery is depleted**. An empty dirty set does **not** end the episode. Therefore the reported **completion rate** on V2 means “episode terminated (usually battery empty or max steps)”, not “all dirt permanently cleaned” as in V1.

Net **cleaned cells** can be negative when more dirt spawns than the agent cleans.

---

## 2. Test status

```text
354 passed, 1 skipped
```

(The single skip is the GUI integration test when no display/tkinter is available.)

| Component | Status |
| --------- | ------ |
| V1 suite (regression) | ✅ |
| Dynamic obstacles | ✅ |
| Dynamic dirt spawn | ✅ |
| Partial observations | ✅ |
| Q-Learning on observations | ✅ |
| SARSA on observations | ✅ |
| V2 integration tests | ✅ |

---

## 3. Baseline agents (no learning)

### 3.1 Random agent

```text
V2 - Dynamic & partial observation | Random agent
----------------------------------------
Episodes:              100
Average reward:        -92.39
Average steps:         89.12
Average cleaned cells: -0.93
Completion rate:       99.00%
Average invalid moves: 17.25
```

**Interpretation.** High “completion” mostly reflects early battery depletion. Net cleaned cells are negative: random walking does not keep up with dirt spawn. Useful only as a weak baseline.

### 3.2 Greedy agent

```text
V2 - Dynamic & partial observation | Greedy agent
----------------------------------------
Episodes:              100
Average reward:        -387.00
Average steps:         200.00
Average cleaned cells:  0.91
Completion rate:        0.00%
Average invalid moves: 197.00
```

**Interpretation.** Greedy only reacts to *visible* dirt (radius 1). When nothing is visible it defaults to `UP`, which causes many invalid wall/obstacle collisions. It almost never finishes early and accumulates large negative reward. Shows that a V1-style heuristic is **not** sufficient under partial observability.

---

## 4. Learning agents

Training: 1000 episodes, max 200 steps, ε-greedy with decay to 0.01, α = 0.1, γ = 0.95. Evaluation: ε = 0, 100 episodes.

### 4.1 Q-Learning

```text
Training
  Final epsilon:           0.0100
  Observation Q-table size: 38652
  Last-100 train mean reward: -31.62

Evaluation
----------------------------------------
Episodes:              100
Average reward:       -300.73
Average steps:         176.37
Average cleaned cells:   1.29
Completion rate:        16.00%
Average invalid moves: 149.19
```

### 4.2 SARSA

```text
Training
  Final epsilon:           0.0100
  Observation Q-table size: 35950
  Last-100 train mean reward: -31.82

Evaluation
----------------------------------------
Episodes:              100
Average reward:       -251.43
Average steps:         159.98
Average cleaned cells:   0.66
Completion rate:        29.00%
Average invalid moves: 117.86
```

**Interpretation.** Both tabular TD methods learn *something* (training reward improves relative to pure random late in training; evaluation cleans a small positive net number of cells). Performance remains far below V1 because:

1. Partial observations yield a large, sparse Q-table (~35k–39k entries after 1000 episodes).
2. Dynamic obstacles and dirt make transitions non-stationary from the agent’s point of view.
3. Default 1000 episodes / radius-1 vision are not enough for a near-optimal policy.

SARSA edges Q-Learning slightly on this seed (higher completion, fewer invalid moves, better average reward), consistent with on-policy updates being more stable under changing dynamics, but neither “solves” V2 at V1 quality.

---

## 5. Comparison table (V2)

| Metric | Random | Greedy | Q-Learning | SARSA |
| ------ | -----: | -----: | ---------: | ----: |
| Episodes | 100 | 100 | 100 | 100 |
| Average reward | -92.39 | -387.00 | -300.73 | **-251.43** |
| Average steps | 89.12 | 200.00 | 176.37 | 159.98 |
| Avg cleaned cells | -0.93 | 0.91 | **1.29** | 0.66 |
| Completion rate* | 99% | 0% | 16% | 29% |
| Avg invalid moves | 17.25 | 197.00 | 149.19 | **117.86** |

\*On V2, completion ≈ episode terminated (battery / max steps), not “map fully cleaned”.

---

## 6. V1 vs V2 (same seed, learning agents)

| Metric | V1 Q-Learning | V1 SARSA | V2 Q-Learning | V2 SARSA |
| ------ | ------------: | -------: | ------------: | -------: |
| Average reward | 38.00 | 40.00 | -300.73 | -251.43 |
| Average steps | 12.00 | 10.00 | 176.37 | 159.98 |
| Avg cleaned cells | 3.00 | 3.00 | 1.29 | 0.66 |
| Completion rate | 100% | 100% | 16% | 29% |
| Avg invalid moves | 0.00 | 0.00 | 149.19 | 117.86 |

V1 remains essentially solved by greedy and both TD methods. V2 is intentionally unsolved by the same tabular setup under the default budget.

---

## 7. Reproducibility

From the project root:

```bash
# Baselines (no training)
python -m cleaning_vehicle.experiments.run_experiment --version v2 --model random
python -m cleaning_vehicle.experiments.run_experiment --version v2 --model greedy

# Learning agents (train 1000 episodes, then evaluate)
python -m cleaning_vehicle.experiments.run_experiment --version v2 --model q_learning
python -m cleaning_vehicle.experiments.run_experiment --version v2 --model sarsa
```

All numbers above used `seed: 42` from `configs/default.yaml`.

---

## 8. Conclusions

1. **V2 is substantially harder than V1.** Partial vision alone breaks the greedy heuristic; dynamics add non-stationarity for tabular methods.
2. **Baselines behave as expected:** Random ends episodes quickly with poor cleaning; Greedy wastes steps on invalid moves when dirt is out of sight.
3. **Tabular Q-Learning and SARSA learn weakly** under the default 1000-episode budget; they do not reach V1-level policies.
4. **Metric care:** Do not interpret V2 completion rate as “task success” in the V1 sense.
5. **Next steps for researchers:** increase observation radius, train longer, try eligibility traces / better exploration, or move to function approximation (planned for later versions).

**V2 experimental status: complete under the current configurations; problem remains open for stronger algorithms.**
