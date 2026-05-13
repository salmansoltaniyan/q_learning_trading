import numpy as np
from typing import Tuple, Dict, List

class QLearningAgent:
    """
    Standard Q-Learning agent with a dynamic dictionary-based Q-table.
    This helps us avoid initializing a huge numpy array when we don't know 
    the exact number of states upfront.
    """
    def __init__(self, action_space: List[int], lr: float = 0.1, gamma: float = 0.95, epsilon: float = 0.1):
        self.action_space = action_space
        self.lr = lr
        self.gamma = gamma
        self.epsilon = epsilon
        
        # Maps state tuple -> dict of action values
        self.q_table: Dict[Tuple, Dict[int, float]] = {}

    def _get_q(self, state: Tuple) -> Dict[int, float]:
        """Fetch Q-values for a state. Init with tiny random numbers if new."""
        if state not in self.q_table:
            # breaking ties with small noise
            self.q_table[state] = {a: np.random.uniform(-1e-4, 1e-4) for a in self.action_space}
        return self.q_table[state]

    def select_action(self, state: Tuple) -> int:
        """Epsilon-greedy action selection."""
        q_values = self._get_q(state)

        if np.random.rand() < self.epsilon:
            return int(np.random.choice(self.action_space)) # explore
        
        # exploit: find action with max value
        return max(q_values, key=q_values.get) # type: ignore

    def update(self, state: Tuple, action: int, reward: float, next_state: Tuple) -> None:
        """Standard Bellman update."""
        q_values = self._get_q(state)
        next_q_values = self._get_q(next_state)

        best_next_q = max(next_q_values.values())
        td_target = reward + self.gamma * best_next_q
        td_error = td_target - q_values[action]

        # update the table
        q_values[action] += self.lr * td_error
