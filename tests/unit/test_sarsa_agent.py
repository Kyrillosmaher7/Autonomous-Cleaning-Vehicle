"""Unit tests for the SARSA agent."""

import pytest

from cleaning_vehicle.agents.sarsa import SarsaAgent
from cleaning_vehicle.environment.actions import Action
from cleaning_vehicle.environment.state import State


@pytest.fixture
def state():
    return State(
        position=(2, 2),
        dirty_cells=frozenset({(2, 4)}),
        battery=20,
    )


def test_initial_q_values_are_zero(state):
    agent = SarsaAgent()
    for action in Action:
        assert agent.get_q_value(state, action) == 0.0


def test_sarsa_update_uses_next_action(state):
    agent = SarsaAgent(learning_rate=0.5, discount_factor=0.9, epsilon=0.0)
    next_state = State(
        position=(2, 3),
        dirty_cells=frozenset({(2, 4)}),
        battery=19,
    )
    # Seed a known Q for the next action so the update is deterministic
    agent.q_table[(next_state, Action.RIGHT)] = 10.0

    agent.update(
        state=state,
        action=Action.RIGHT,
        reward=1.0,
        next_state=next_state,
        next_action=Action.RIGHT,
        done=False,
    )

    # Q <- 0 + 0.5 * (1 + 0.9*10 - 0) = 5.0
    assert agent.get_q_value(state, Action.RIGHT) == pytest.approx(5.0)


def test_sarsa_terminal_update_ignores_next_q(state):
    agent = SarsaAgent(learning_rate=1.0, discount_factor=0.9)
    next_state = State(position=(0, 0), dirty_cells=frozenset(), battery=10)

    agent.update(
        state=state,
        action=Action.UP,
        reward=20.0,
        next_state=next_state,
        next_action=Action.UP,
        done=True,
    )

    assert agent.get_q_value(state, Action.UP) == pytest.approx(20.0)


def test_epsilon_decay():
    agent = SarsaAgent(epsilon=1.0, epsilon_decay=0.5, epsilon_min=0.1)
    agent.decay_epsilon()
    assert agent.epsilon == pytest.approx(0.5)
    agent.decay_epsilon()
    assert agent.epsilon == pytest.approx(0.25)
    for _ in range(10):
        agent.decay_epsilon()
    assert agent.epsilon == pytest.approx(0.1)


def test_select_action_greedy_when_epsilon_zero(state):
    agent = SarsaAgent(epsilon=0.0, seed=0)
    agent.q_table[(state, Action.DOWN)] = 5.0
    agent.q_table[(state, Action.UP)] = 1.0
    assert agent.select_action(state) == Action.DOWN


def test_invalid_hyperparameters():
    with pytest.raises(ValueError):
        SarsaAgent(learning_rate=0.0)
    with pytest.raises(ValueError):
        SarsaAgent(discount_factor=1.5)
    with pytest.raises(ValueError):
        SarsaAgent(epsilon=-0.1)
