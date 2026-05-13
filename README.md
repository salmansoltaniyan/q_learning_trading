# Q-Learning Trading Agent

A lightweight, purely Pythonic implementation of a Q-Learning agent applied to a mocked trading environment. 

This was written to keep things simple and modular, avoiding massive numpy arrays for the Q-Table by using a dynamic dictionary. It allows the agent to handle unknown state-space sizes on the fly.

## Structure
- `src/agent.py`: The Q-Learning logic (Bellman update, epsilon-greedy).
- `src/environment.py`: A simple mock environment that generates a random-walk price series and outputs discrete states (Up/Down trends).
- `main.py`: The training loop.

## Setup
Just make sure you have `numpy` installed.
```bash
pip install -r requirements.txt
python main.py
```
