import json
import matplotlib.pyplot as plt
import numpy as np

REWARDS_FILE = "episode_rewards.json"

def plot_learning_curve(rewards_file):
    """
    Loads the saved rewards and plots the learning curve.
    """
    try:
        with open(rewards_file, 'r') as f:
            rewards = json.load(f)
    except FileNotFoundError:
        print(f"Error: Could not find {rewards_file}.")
        print("Please re-run the training script (hangman.py) to generate it.")
        return

    print(f"Loaded {len(rewards)} episode rewards.")
    
    # We want to see the trend, not the noisy per-episode score.
    # We'll plot a rolling average (e.g., over 100 episodes).
    rolling_avg = np.convolve(rewards, np.ones(100)/100, mode='valid')
    
    plt.figure(figsize=(12, 6))
    plt.plot(rolling_avg)
    plt.title("DQN Agent Learning Curve (100-Episode Rolling Average)")
    plt.xlabel("Episode")
    plt.ylabel("Average Reward")
    plt.grid(True)
    
    # Save the plot as a file for your report
    plot_file = "learning_curve.png"
    plt.savefig(plot_file)
    print(f"Learning curve plot saved to {plot_file}")
    
    # Show the plot
    plt.show()

if __name__ == "__main__":
    plot_learning_curve(REWARDS_FILE)