import torch
import torch.nn as nn
import numpy as np
import gymnasium as gym
from gymnasium.wrappers import RecordVideo
import os


# q-network definition identical to training
class QNetwork(nn.Module):
    """Q-Network: Takes state as input and outputs Q-values for all actions"""
    def __init__(self, state_dim, action_dim, hidden_dim=64):
        super(QNetwork, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )
    
    def forward(self, x):
        return self.network(x)


# simplified agent for inference
class DQNAgent:

    def __init__(self, state_dim, action_dim, model_path=None):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        self.q_network = QNetwork(state_dim, action_dim).to(self.device)
        
        if model_path:
            self.load(model_path)
    
    def select_action(self, state, training=False):

        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_values = self.q_network(state_tensor)
            return q_values.argmax().item()
    
    def load(self, filepath):

        print(f"Loading model from: {filepath}")
        checkpoint = torch.load(filepath, map_location=self.device)
        self.q_network.load_state_dict(checkpoint['q_network'])
        self.q_network.eval()
        print("Model loaded successfully!")


def record_episodes(agent, n_episodes=5, video_folder="./videos", render_mode="rgb_array"):

    os.makedirs(video_folder, exist_ok=True)
    
    env = gym.make("LunarLander-v2", render_mode=render_mode)
    env = RecordVideo(
        env, 
        video_folder=video_folder,
        episode_trigger=lambda x: True,
        name_prefix="lunar_lander"
    )
    
    episode_rewards = []
    
    print(f"\nRecording {n_episodes} episodes...")
    print("=" * 60)
    
    for episode in range(n_episodes):
        state, _ = env.reset()
        episode_reward = 0
        done = False
        steps = 0
        
        while not done:
            action = agent.select_action(state, training=False)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            episode_reward += reward
            state = next_state
            steps += 1
        
        episode_rewards.append(episode_reward)
        status = "SUCCESS" if episode_reward >= 200 else "FAILED"
        print(f"Episode {episode + 1}/{n_episodes}: "
              f"Reward = {episode_reward:>7.2f} | Steps = {steps:>3} | {status}")
    
    env.close()
    
    print("=" * 60)
    print(f"Recording completed!")
    print(f"Videos saved in: {video_folder}")
    print(f"Mean Reward: {np.mean(episode_rewards):.2f} +/- {np.std(episode_rewards):.2f}")
    print(f"Success Rate: {sum(r >= 200 for r in episode_rewards)}/{n_episodes}")
    
    return episode_rewards


def watch_live(agent, n_episodes=3):
    env = gym.make("LunarLander-v2", render_mode="human")
    
    print(f"\nWatching agent play {n_episodes} episodes live...")
    print("Close the window to continue to next episode")
    print("=" * 60)
    
    for episode in range(n_episodes):
        state, _ = env.reset()
        episode_reward = 0
        done = False
        steps = 0
        
        while not done:
            action = agent.select_action(state, training=False)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            episode_reward += reward
            state = next_state
            steps += 1
        
        status = "SUCCESS" if episode_reward >= 200 else "FAILED"
        print(f"Episode {episode + 1}: Reward = {episode_reward:.2f} | Steps = {steps} | {status}")
    
    env.close()


if __name__ == '__main__':
    print("=" * 60)
    print("DQN LunarLander - Video Recording")
    print("=" * 60)
    
    MODEL_PATH = "dqn_lunar_lander_optimized.pth"
    
    if not os.path.exists(MODEL_PATH):
        print(f"\nError: Model file '{MODEL_PATH}' not found!")
        print("Please train the model first or specify correct path.")
        exit(1)
    
    print("\nInitializing agent...")
    agent = DQNAgent(state_dim=8, action_dim=4, model_path=MODEL_PATH)
    
    # Menu
    print("\n" + "=" * 60)
    print("What would you like to do?")
    print("1. Record videos (5 episodes)")
    print("2. Watch agent live (3 episodes)")
    print("3. Both (watch first, then record)")
    print("=" * 60)
    
    choice = input("Enter choice (1/2/3): ").strip()
    
    if choice == "1":
        record_episodes(agent, n_episodes=5, video_folder="./videos")
        
    elif choice == "2":
        watch_live(agent, n_episodes=3)
        
    elif choice == "3":
        watch_live(agent, n_episodes=3)
        print("\n")
        record_episodes(agent, n_episodes=5, video_folder="./videos")
        
    else:
        print("Invalid choice. Running default: recording 5 episodes...")
        record_episodes(agent, n_episodes=5, video_folder="./videos")
    
    print("\n" + "=" * 60)
    print("Done!")
    print("=" * 60)