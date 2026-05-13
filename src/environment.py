import numpy as np
from typing import Tuple

class SimpleTradingEnv:
    """
    A lightweight mock environment for trading.
    State is simply the direction (up=1, down=0) of the last `window_size` ticks.
    """
    def __init__(self, num_steps: int = 1000, window_size: int = 3):
        self.num_steps = num_steps
        self.window_size = window_size
        self.prices = self._generate_prices()
        self.current_step = self.window_size

    def _generate_prices(self) -> np.ndarray:
        # TODO: Replace this random walk with real historical data (e.g., CSV loader)
        changes = np.random.randn(self.num_steps)
        prices = np.cumsum(changes) + 100.0
        return np.maximum(prices, 1.0) # avoid negative prices just in case

    def reset(self) -> Tuple:
        self.current_step = self.window_size
        return self._get_state()

    def _get_state(self) -> Tuple:
        """
        Builds a binary tuple representing the trend over the window.
        E.g. (1, 0, 1) means Up, Down, Up.
        """
        state_list = []
        p = self.prices
        i = self.current_step
        
        for step_back in range(self.window_size, 0, -1):
            move_up = 1 if p[i - step_back + 1] > p[i - step_back] else 0
            state_list.append(move_up)
            
        return tuple(state_list)

    def step(self, action: int) -> Tuple[Tuple, float, bool]:
        """
        Takes a step in the market.
        action 0: hold cash (no PnL)
        action 1: hold asset (PnL = price diff)
        """
        current_price = self.prices[self.current_step]
        self.current_step += 1
        next_price = self.prices[self.current_step]

        # calculate PnL based on position
        reward = (next_price - current_price) if action == 1 else 0.0

        done = self.current_step >= self.num_steps - 1
        
        return self._get_state(), float(reward), done
