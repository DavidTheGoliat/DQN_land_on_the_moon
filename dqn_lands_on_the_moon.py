"""
DQN Training Script for LunarLander-v2
Optimized version with multiprocessing for Windows
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from collections import deque
import random
import multiprocessing as mp
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv
import gymnasium as gym


class QNetwork(nn.Module):
    """Q-Network: takes state as input and outputs Q-values for each action"""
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


class ReplayBuffer:
    """saves experience tuples for experience replay"""
    def __init__(self, capacity=100000):
        self.buffer = deque(maxlen=capacity)
    
    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))
    
    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (np.array(states), np.array(actions), np.array(rewards), 
                np.array(next_states), np.array(dones))
    
    def __len__(self):
        return len(self.buffer)


class DQNAgent:
    """deep Q-learning agent with experience replay and target network"""
    def __init__(self, state_dim, action_dim, lr=1e-3, gamma=0.99, 
                 epsilon_start=1.0, epsilon_end=0.01, epsilon_decay=0.995,
                 buffer_size=100000, batch_size=64, target_update=10):
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_update = target_update
        self.update_counter = 0
        
        # device setup
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
        
        # q-network und target network
        self.q_network = QNetwork(state_dim, action_dim).to(self.device)
        self.target_network = QNetwork(state_dim, action_dim).to(self.device)
        self.target_network.load_state_dict(self.q_network.state_dict())
        
        # optimizer und replay buffer
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=lr)
        self.replay_buffer = ReplayBuffer(buffer_size)
        self.loss_fn = nn.MSELoss()
    
    def select_action(self, state, training=True):
        """Epsilon-greedy action selection"""
        if training and random.random() < self.epsilon:
            return random.randrange(self.action_dim)
        
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_values = self.q_network(state_tensor)
            return q_values.argmax().item()
    
    def select_actions_vectorized(self, states, training=True):
        """epsilon-greedy action selection for vectorized environments"""
        n_envs = len(states)
        actions = []
        
        for i in range(n_envs):
            if training and random.random() < self.epsilon:
                actions.append(random.randrange(self.action_dim))
            else:
                with torch.no_grad():
                    state_tensor = torch.FloatTensor(states[i]).unsqueeze(0).to(self.device)
                    q_values = self.q_network(state_tensor)
                    actions.append(q_values.argmax().item())
        
        return np.array(actions)
    
    def store_transition(self, state, action, reward, next_state, done):
        """savess a transition in the replay buffer"""
        self.replay_buffer.push(state, action, reward, next_state, done)
    
    def update(self):
        """train the Q-network using a batch from replay buffer"""
        if len(self.replay_buffer) < self.batch_size:
            return None
        
        # sample batch
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(self.batch_size)
        
        # to torch tensors
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.LongTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones = torch.FloatTensor(dones).to(self.device)
        
        # current Q-values
        current_q_values = self.q_network(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        
        # Target Q-values
        with torch.no_grad():
            next_q_values = self.target_network(next_states).max(1)[0]
            target_q_values = rewards + (1 - dones) * self.gamma * next_q_values
        
        # loss and backpropagation
        loss = self.loss_fn(current_q_values, target_q_values)
        
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        # target network update
        self.update_counter += 1
        if self.update_counter % self.target_update == 0:
            self.target_network.load_state_dict(self.q_network.state_dict())
        
        # epsilon decay
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)
        
        return loss.item()
    
    def save(self, filepath):
        """saves the model"""
        torch.save({
            'q_network': self.q_network.state_dict(),
            'target_network': self.target_network.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'epsilon': self.epsilon
        }, filepath)
    
    def load(self, filepath):
        """Lädt das Modell"""
        checkpoint = torch.load(filepath)
        self.q_network.load_state_dict(checkpoint['q_network'])
        self.target_network.load_state_dict(checkpoint['target_network'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        self.epsilon = checkpoint['epsilon']


# train function
def train_dqn_vectorized_optimized(env, agent, total_timesteps=1000000, update_freq=4):
    """
    train DQN agent in vectorized environment with optimized updates
    
    Args:
        env: SubprocVecEnv environment
        agent: DQN Agent
        total_timesteps: total number of training timesteps
        update_freq: update frequency (in timesteps)
    """
    n_envs = env.num_envs
    states = env.reset()
    
    episode_rewards = [0.0 for _ in range(n_envs)]
    finished_episode_rewards = []
    
    print(f"Starting training with {n_envs} parallel environments...")
    print(f"Update frequency: every {update_freq} steps")
    print("=" * 70)
    
    for timestep in range(total_timesteps):
        
        actions = agent.select_actions_vectorized(states, training=True)
       
        next_states, rewards, dones, infos = env.step(actions)
        
        for i in range(n_envs):
            agent.store_transition(states[i], actions[i], rewards[i], 
                                 next_states[i], dones[i])
            episode_rewards[i] += rewards[i]
            
            if dones[i]:
                finished_episode_rewards.append(episode_rewards[i])
                episode_rewards[i] = 0.0
        
        if timestep % update_freq == 0:
            loss = agent.update()
        
        states = next_states
        
        # logging
        if (timestep + 1) % 10000 == 0:
            if finished_episode_rewards:
                avg_reward = np.mean(finished_episode_rewards[-100:])
                print(f"Timestep {timestep + 1:>7}/{total_timesteps} | "
                      f"Episodes: {len(finished_episode_rewards):>4} | "
                      f"Avg Reward (last 100): {avg_reward:>7.2f} | "
                      f"Epsilon: {agent.epsilon:.3f}")
    
    print("=" * 70)
    print("Training completed!")
    return finished_episode_rewards


def evaluate_agent(env, agent, n_episodes=10):
    """
    evaluates the trained agent
    
    Args:
        env: evaluation environment
        agent: trained DQN agent
        n_episodes: number of evaluation episodes
    
    Returns:
        mean_reward, std_reward
    """
    episode_rewards = []
    
    print(f"\nEvaluating agent for {n_episodes} episodes...")
    print("-" * 50)
    
    for episode in range(n_episodes):
        state, _ = env.reset()
        episode_reward = 0
        done = False
        
        while not done:
            action = agent.select_action(state, training=False)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            episode_reward += reward
            state = next_state
        
        episode_rewards.append(episode_reward)
        print(f"Episode {episode + 1}/{n_episodes}: Reward = {episode_reward:.2f}")
    
    mean_reward = np.mean(episode_rewards)
    std_reward = np.std(episode_rewards)
    
    return mean_reward, std_reward


if __name__ == '__main__':
    # multiprocessing start method for Windows
    mp.set_start_method('spawn', force=True)
    
    print("=" * 70)
    print("DQN Training for LunarLander-v2 (Optimized)")
    print("=" * 70)
    
    # get CPU cores
    n_cores = mp.cpu_count()
    n_envs = max(4, int(n_cores * 0.75))  # use 75%
    print(f"\nSystem Info:")
    print(f"  CPU Cores available: {n_cores}")
    print(f"  Using {n_envs} parallel environments")
    print(f"  CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
    print()
    
    print("Creating vectorized environment with SubprocVecEnv...")
    env = make_vec_env('LunarLander-v2', 
                       n_envs=n_envs, 
                       vec_env_cls=SubprocVecEnv)
    
    print("Creating DQN Agent...")
    state_dim = 8
    action_dim = 4
    
    agent = DQNAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        lr=5e-4,
        gamma=0.99,
        epsilon_start=1.0,
        epsilon_end=0.01,
        epsilon_decay=0.995,
        buffer_size=100000,
        batch_size=256,  # bigger batch for GPU
        target_update=10
    )
    
    print(f"Q-Network: {agent.q_network}\n")
    
    # train
    rewards = train_dqn_vectorized_optimized(
        env, 
        agent, 
        total_timesteps=1_000_000,
        update_freq=4
    )
    
    # save model
    print("\nSaving model...")
    agent.save("dqn_lunar_lander_optimized.pth")
    print("Model saved as 'dqn_lunar_lander_optimized.pth'")
    
    env.close()
    
    # eval
    print("\n" + "=" * 70)
    print("EVALUATION")
    print("=" * 70)
    
    eval_env = gym.make("LunarLander-v2")
    mean_reward, std_reward = evaluate_agent(eval_env, agent, n_episodes=10)
    
    print("-" * 50)
    print(f"\nEvaluation Results (10 episodes):")
    print(f"Mean Reward: {mean_reward:.2f} +/- {std_reward:.2f}")
    
    if mean_reward >= 200:
        print(" sucess! Agent has solved LunarLander-v2 (>= 200 points)")
    else:
        print(f" fail! Agent not yet solved. Needs {200 - mean_reward:.2f} more points.")
    
    eval_env.close()
    
    print("\n" + "=" * 70)
    print("Training and evaluation completed!")
    print("=" * 70)

    np.save('training_rewards.npy', rewards)
    print("Training rewards saved!")