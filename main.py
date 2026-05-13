from src.environment import SimpleTradingEnv
from src.agent import QLearningAgent

def main():
    print("Starting mock trading environment...")
    env = SimpleTradingEnv(num_steps=1000, window_size=3)
    
    # 0: Cash, 1: Asset
    agent = QLearningAgent(
        action_space=[0, 1], 
        lr=0.05, 
        gamma=0.99,
        epsilon=1.0  # start full random
    )
    
    episodes = 500
    print(f"Training for {episodes} episodes...")
    
    for episode in range(episodes):
        state = env.reset()
        done = False
        total_pnl = 0.0
        
        while not done:
            action = agent.select_action(state)
            next_state, reward, done = env.step(action)
            agent.update(state, action, reward, next_state)
            
            state = next_state
            total_pnl += reward
            
        # gradually decay epsilon but keep a floor of 1%
        agent.epsilon = max(0.01, agent.epsilon * 0.99)
        
        # log progress
        if (episode + 1) % 100 == 0:
            print(f"Ep {episode + 1:03d} | PnL: {total_pnl:+.2f} | Eps: {agent.epsilon:.3f}")

    print("\nTraining done.")
    print(f"Found {len(agent.q_table)} unique states in the Q-table.")

if __name__ == "__main__":
    main()
