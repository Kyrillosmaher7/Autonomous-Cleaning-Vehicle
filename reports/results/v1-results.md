# V1 Results — Autonomous Cleaning Vehicle

## 1. Overview

Version 1 implements a basic autonomous cleaning vehicle in a static grid environment.

### V1 Features

* Static 10×10 grid
* Static obstacles
* Randomly generated dirty cells
* Charging station and battery model
* Four movement actions
* Deterministic environment transitions
* Reward-based cleaning task
* Random Agent
* Greedy Agent
* Q-Learning Agent
* Episode execution and evaluation
* Unit and integration tests

The goal of V1 is to establish a correct and testable Reinforcement Learning environment before introducing more complex dynamics in later versions.

---

# 2. Test Results

The complete V1 test suite was executed after implementing the environment, agents, battery system, episode execution, evaluation, and Q-Learning components.

```text
354 passed, 1 skipped (full suite including V2)
```

### Test status

| Component            | Status |
| -------------------- | ------ |
| State                | ✅      |
| Actions              | ✅      |
| Grid                 | ✅      |
| Environment movement | ✅      |
| Obstacles            | ✅      |
| Boundaries           | ✅      |
| Rewards              | ✅      |
| Battery              | ✅      |
| Charging             | ✅      |
| Base Agent           | ✅      |
| Random Agent         | ✅      |
| Greedy Agent         | ✅      |
| Q-Learning Agent     | ✅      |
| Episode execution    | ✅      |
| Evaluation           | ✅      |
| Experiments          | ✅      |

**Current full suite: 354 passed, 1 skipped.**

---

# 3. Random Agent

The Random Agent selects actions randomly from the available action space.

Measured over 100 evaluation episodes:

```text
Random Agent Baseline
=====================
Episodes:              100
Average reward:        -30.00
Average steps:         25.00
Average cleaned cells: 0.00
Completion rate:       0.00%
Average invalid moves: 5.00
```

### Interpretation

The Random Agent provides a useful baseline for comparison.

Its performance demonstrates that random movement is not an effective strategy for the cleaning task:

* It cleaned no cells on average.
* It received a negative average reward.
* It performed invalid movements.
* It failed to complete the cleaning task.

This establishes a weak baseline that learning-based agents should outperform.

---

# 4. Greedy Agent

The Greedy Agent selects actions that move toward the nearest dirty cell.

Measured over 100 evaluation episodes:

```text
Greedy Agent Baseline
=====================
Episodes:              100
Average reward:        35.00
Average steps:         15.00
Average cleaned cells: 3.00
Completion rate:       100.00%
Average invalid moves: 0.00
```

### Interpretation

The Greedy Agent performs significantly better than the Random Agent.

It:

* Cleans all three dirty cells.
* Completes every evaluated episode.
* Performs no invalid movements.
* Requires fewer steps.
* Achieves a positive average reward.

The Greedy Agent therefore provides a strong deterministic baseline for evaluating Q-Learning.

---

# 5. Q-Learning

Q-Learning was trained for 1000 episodes.

### Training

```text
Q-Learning Training
===================
Episodes:       1000
Final epsilon:  0.0100
Q-table size:   10816
```

The exploration rate was gradually reduced during training until reaching:

```text
epsilon = 0.01
```

This allows the agent to explore during training and increasingly exploit learned Q-values.

---

# 6. Q-Learning Evaluation

After training, the Q-Learning agent was evaluated for 100 episodes with exploration disabled.

```text
Q-Learning Evaluation
=====================
Episodes:              100
Average reward:        40.00
Average steps:         10.00
Average cleaned cells: 3.00
Completion rate:       100.00%
Average invalid moves: 0.00
```

### Interpretation

The trained Q-Learning agent successfully learned a policy capable of completing the V1 cleaning task.

The evaluation shows:

* All dirty cells were cleaned.
* Every evaluation episode was completed.
* No invalid movements were performed.
* The agent required only 10 steps on average.
* The average reward was 40.00.

---

# 7. Algorithm Comparison

The final V1 evaluation results are:

| Agent      | Avg Reward | Avg Steps | Avg Cleaned | Completion | Invalid Moves |
| ---------- | ---------: | --------: | ----------: | ---------: | ------------: |
| Random     |     -30.00 |     25.00 |        0.00 |         0% |          5.00 |
| Greedy     |      35.00 |     15.00 |        3.00 |       100% |          0.00 |
| Q-Learning |  **40.00** | **10.00** |    **3.00** |   **100%** |      **0.00** |

---

# 8. Main Findings

The V1 results demonstrate a clear progression:

```text
Random
  ↓
Greedy
  ↓
Q-Learning
```

### Random Agent

The Random Agent establishes the baseline performance of an uninformed policy.

```text
Completion: 0%
Average reward: -30
```

### Greedy Agent

The Greedy Agent uses knowledge of the current dirty-cell locations to select useful actions.

```text
Completion: 100%
Average reward: 35
```

### Q-Learning Agent

Q-Learning learns a policy from interaction with the environment rather than being explicitly programmed with a cleaning strategy.

```text
Completion: 100%
Average reward: 40
Average steps: 10
```

The trained Q-Learning policy therefore achieved the best measured V1 evaluation performance.

---

# 9. Important Observation

The Greedy Agent and Q-Learning Agent both achieved a 100% completion rate.

However, Q-Learning achieved:

```text
Average reward: 40.00
Average steps: 10.00
```

compared with:

```text
Greedy:
Average reward: 35.00
Average steps: 15.00
```

Therefore, within the current V1 environment and evaluation configuration, the learned policy is more efficient according to the current reward function.

This result should not be interpreted as proof that Q-Learning is universally better than Greedy. It demonstrates that the trained Q-Learning policy performed better under the specific V1 environment, reward structure, starting configuration, and evaluation protocol.

---

# 10. V1 Success Criteria

| Requirement             | Result       |
| ----------------------- | ------------ |
| Grid environment        | ✅ Complete   |
| Static obstacles        | ✅ Complete   |
| Dirty cells             | ✅ Complete   |
| Action space            | ✅ Complete   |
| Movement validation     | ✅ Complete   |
| Boundary handling       | ✅ Complete   |
| Reward system           | ✅ Complete   |
| Battery system          | ✅ Complete   |
| Charging station        | ✅ Complete   |
| Episode execution       | ✅ Complete   |
| Random baseline         | ✅ Complete   |
| Greedy baseline         | ✅ Complete   |
| Q-Learning              | ✅ Complete   |
| Evaluation framework    | ✅ Complete   |
| Automated tests         | ✅ 214 passed |
| Experimental comparison | ✅ Complete   |

---

# 11. Final V1 Status

**V1 is complete.**

The implementation provides a complete baseline Reinforcement Learning environment for an autonomous cleaning vehicle.

The final system supports:

```text
Grid
  ↓
State
  ↓
Action
  ↓
Environment
  ↓
Reward
  ↓
Episode
  ↓
Agent
  ↓
Evaluation
```

The experimental results demonstrate that the Q-Learning agent can learn an effective cleaning policy in the V1 environment.

The project is therefore ready to move beyond the static V1 environment and introduce the additional complexity planned for future versions.

---

## Final V1 Metrics

```text
Tests:                  214 passed

Random Agent
    Reward:             -30.00
    Steps:               25.00
    Completion:           0%

Greedy Agent
    Reward:              35.00
    Steps:               15.00
    Completion:         100%

Q-Learning
    Training Episodes:   1000
    Final Epsilon:       0.01
    Q-table Size:        10816

    Evaluation Reward:    40.00
    Evaluation Steps:    10.00
    Cleaned Cells:         3.00
    Completion:          100%
    Invalid Moves:         0.00
```

**V1 conclusion: The autonomous cleaning vehicle successfully learns and executes a complete cleaning policy in the static environment.**
