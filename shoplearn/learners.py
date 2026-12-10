
import numpy as np


def bellman_backup(p_next, reward, mask, v, gamma):
    """Calculate Bellman backup values for all states and actions."""

    future = np.sum(
        p_next * v[np.newaxis, np.newaxis, :],
        axis=2
    ).T

    q = reward + gamma * future
    q[~mask] = -np.inf

    return q


def epsilon_greedy(q, state, epsilon, mask, rng):
    """Choose an action using the epsilon-greedy strategy."""

    legal_actions = np.flatnonzero(mask[state])

    if rng.random() < epsilon:
        return int(rng.choice(legal_actions))

    return int(
        legal_actions[
            np.argmax(q[state, legal_actions])
        ]
    )


def q_update(q, state, action, reward, next_state, alpha, gamma, mask):
    """Update a Q-value using the Q-learning algorithm."""

    best_next = np.max(q[next_state, mask[next_state]])

    target = reward + gamma * best_next

    q[state, action] += alpha * (
        target - q[state, action]
    )
