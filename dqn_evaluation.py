"""
Performance Analysis Script for DQN LunarLander
"""

import torch
import torch.nn as nn
import numpy as np
import gymnasium as gym
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import json
import os
from datetime import datetime


# QNetwork definition, identical to training
class QNetwork(nn.Module):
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
        checkpoint = torch.load(filepath, map_location=self.device)
        self.q_network.load_state_dict(checkpoint['q_network'])
        self.q_network.eval()


def analyze_training_curve(rewards, window=100):
    """
    Args:
        rewards: List of Episode Rewards
        window: Sliding window size for moving average
    
    Returns:
        dictionary with metrics
    """
    rewards = np.array(rewards)
    
    # moving avg
    avg_rewards = []
    for i in range(len(rewards)):
        window_start = max(0, i - window + 1)
        avg_rewards.append(np.mean(rewards[window_start:i+1]))
    avg_rewards = np.array(avg_rewards)
    
    # convergence point
    convergence_episode = None
    for i in range(len(avg_rewards)):
        if avg_rewards[i] >= 200:
            convergence_episode = i + 1
            break
    
    # best perf
    best_episode = np.argmax(rewards)
    best_reward = rewards[best_episode]
    
    # avg last 100
    final_avg = np.mean(rewards[-100:]) if len(rewards) >= 100 else np.mean(rewards)
    final_std = np.std(rewards[-100:]) if len(rewards) >= 100 else np.std(rewards)
    
    # sucess rate
    success_rate_all = np.sum(rewards >= 200) / len(rewards) * 100
    success_rate_final = np.sum(rewards[-100:] >= 200) / min(100, len(rewards)) * 100
    
    # sd of last 100
    stability = np.std(rewards[-100:]) if len(rewards) >= 100 else np.std(rewards)
    
    metrics = {
        'total_episodes': len(rewards),
        'convergence_episode': convergence_episode,
        'best_episode': int(best_episode + 1),
        'best_reward': float(best_reward),
        'final_avg_reward': float(final_avg),
        'final_std_reward': float(final_std),
        'success_rate_all': float(success_rate_all),
        'success_rate_final': float(success_rate_final),
        'stability': float(stability),
        'min_reward': float(np.min(rewards)),
        'max_reward': float(np.max(rewards)),
        'median_reward': float(np.median(rewards)),
    }
    
    return metrics, avg_rewards


def evaluate_agent_detailed(agent, n_episodes=100, render=False):
    """
 
    Args:
        agent: trained agent
        n_episodes: number of eval episodes
        render: visualize
    
    Returns:
        dictionary
    """
    env = gym.make("LunarLander-v2", render_mode="human" if render else None)
    
    episode_rewards = []
    episode_lengths = []
    success_count = 0
    crash_count = 0
    timeout_count = 0
    
    print(f"\nEvaluating agent for {n_episodes} episodes...")
    print("=" * 70)
    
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
        episode_lengths.append(steps)
        
        # category
        if episode_reward >= 200:
            success_count += 1
        elif terminated and episode_reward < 0:
            crash_count += 1
        else:
            timeout_count += 1
        
        if (episode + 1) % 10 == 0:
            print(f"Progress: {episode + 1}/{n_episodes} episodes completed")
    
    env.close()
    
    # compute metrics
    rewards = np.array(episode_rewards)
    lengths = np.array(episode_lengths)
    
    metrics = {
        'n_episodes': n_episodes,
        'mean_reward': float(np.mean(rewards)),
        'std_reward': float(np.std(rewards)),
        'min_reward': float(np.min(rewards)),
        'max_reward': float(np.max(rewards)),
        'median_reward': float(np.median(rewards)),
        'mean_episode_length': float(np.mean(lengths)),
        'std_episode_length': float(np.std(lengths)),
        'success_count': success_count,
        'crash_count': crash_count,
        'timeout_count': timeout_count,
        'success_rate': float(success_count / n_episodes * 100),
        'crash_rate': float(crash_count / n_episodes * 100),
        'percentile_25': float(np.percentile(rewards, 25)),
        'percentile_75': float(np.percentile(rewards, 75)),
    }
    
    print("=" * 70)
    print("Evaluation completed!")
    
    return metrics, episode_rewards, episode_lengths


def plot_comprehensive_analysis(training_rewards, training_avg, eval_rewards, 
                                training_metrics, eval_metrics, save_path="analysis.png"):
    """
    Erstellt umfassende Visualisierung aller Metriken
    """
    fig = plt.figure(figsize=(16, 12))
    gs = GridSpec(3, 3, figure=fig, hspace=0.3, wspace=0.3)
    
    # training curve with moving average
    ax1 = fig.add_subplot(gs[0, :2])
    episodes = np.arange(1, len(training_rewards) + 1)
    ax1.plot(episodes, training_rewards, alpha=0.2, color='blue', label='Episode Reward')
    ax1.plot(episodes, training_avg, color='blue', linewidth=2, label='Avg 100 Episodes')
    ax1.axhline(y=200, color='red', linestyle='--', linewidth=2, label='Success Threshold (200)')
    if training_metrics['convergence_episode']:
        ax1.axvline(x=training_metrics['convergence_episode'], color='green', 
                   linestyle='--', alpha=0.7, label=f"Convergence (Ep {training_metrics['convergence_episode']})")
    ax1.set_xlabel('Episode', fontsize=12)
    ax1.set_ylabel('Reward', fontsize=12)
    ax1.set_title('Training Learning Curve', fontsize=14, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. training stats text box
    ax2 = fig.add_subplot(gs[0, 2])
    ax2.axis('off')
    stats_text = f"""
Training Statistics:

Total Episodes: {training_metrics['total_episodes']}
Convergence: Episode {training_metrics['convergence_episode'] or 'N/A'}

Final Performance:
  Avg: {training_metrics['final_avg_reward']:.2f} ± {training_metrics['final_std_reward']:.2f}
  
Best Episode: {training_metrics['best_episode']}
  Reward: {training_metrics['best_reward']:.2f}

Success Rate:
  Overall: {training_metrics['success_rate_all']:.1f}%
  Final 100: {training_metrics['success_rate_final']:.1f}%

Stability (σ): {training_metrics['stability']:.2f}
    """
    ax2.text(0.05, 0.95, stats_text, transform=ax2.transAxes, 
            fontsize=10, verticalalignment='top', family='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    # 3. reward distribution
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.hist(eval_rewards, bins=30, color='steelblue', alpha=0.7, edgecolor='black')
    ax3.axvline(x=200, color='red', linestyle='--', linewidth=2, label='Success (200)')
    ax3.axvline(x=eval_metrics['mean_reward'], color='green', linestyle='-', 
               linewidth=2, label=f"Mean ({eval_metrics['mean_reward']:.1f})")
    ax3.set_xlabel('Reward', fontsize=12)
    ax3.set_ylabel('Frequency', fontsize=12)
    ax3.set_title('Evaluation Reward Distribution', fontsize=14, fontweight='bold')
    ax3.legend()
    ax3.grid(True, alpha=0.3, axis='y')
    
    # 4. success/crash/timeout chart
    ax4 = fig.add_subplot(gs[1, 1])
    outcomes = ['Success', 'Crash', 'Timeout']
    counts = [eval_metrics['success_count'], eval_metrics['crash_count'], 
              eval_metrics['timeout_count']]
    colors = ['#2ecc71', '#e74c3c', '#f39c12']
    bars = ax4.bar(outcomes, counts, color=colors, edgecolor='black', alpha=0.7)
    
    # value labels
    for bar in bars:
        height = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width()/2., height,
                f'{int(height)}\n({height/sum(counts)*100:.1f}%)',
                ha='center', va='bottom', fontsize=10)
    
    ax4.set_ylabel('Count', fontsize=12)
    ax4.set_title('Episode Outcomes', fontsize=14, fontweight='bold')
    ax4.grid(True, alpha=0.3, axis='y')
    
    # 5. eval stats text box
    ax5 = fig.add_subplot(gs[1, 2])
    ax5.axis('off')
    eval_text = f"""
Evaluation Statistics:
(100 episodes)

Mean Reward:
  {eval_metrics['mean_reward']:.2f} ± {eval_metrics['std_reward']:.2f}

Percentiles:
  25th: {eval_metrics['percentile_25']:.2f}
  50th: {eval_metrics['median_reward']:.2f}
  75th: {eval_metrics['percentile_75']:.2f}

Range:
  Min: {eval_metrics['min_reward']:.2f}
  Max: {eval_metrics['max_reward']:.2f}

Episode Length:
  Avg: {eval_metrics['mean_episode_length']:.1f} steps

Success Rate: {eval_metrics['success_rate']:.1f}%
    """
    ax5.text(0.05, 0.95, eval_text, transform=ax5.transAxes,
            fontsize=10, verticalalignment='top', family='monospace',
            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))
    
    # 6. reward box plots
    ax6 = fig.add_subplot(gs[2, 0])
    training_rewards_arr = np.array(training_rewards)
    early = training_rewards_arr[:len(training_rewards_arr)//3]
    mid = training_rewards_arr[len(training_rewards_arr)//3:2*len(training_rewards_arr)//3]
    late = training_rewards_arr[2*len(training_rewards_arr)//3:]
    
    box_data = [early, mid, late, eval_rewards]
    bp = ax6.boxplot(box_data, tick_labels=['Early\n(1st third)', 'Mid\n(2nd third)', 
                                             'Late\n(3rd third)', 'Eval\n(100 eps)'],
                     patch_artist=True)
    for patch, color in zip(bp['boxes'], ['lightcoral', 'lightsalmon', 'lightgreen', 'lightblue']):
        patch.set_facecolor(color)
    ax6.axhline(y=200, color='red', linestyle='--', linewidth=2, alpha=0.5)
    ax6.set_ylabel('Reward', fontsize=12)
    ax6.set_title('Reward Distribution Over Training Phases', fontsize=14, fontweight='bold')
    ax6.grid(True, alpha=0.3, axis='y')
    
    # 7. cumulative success rate
    ax7 = fig.add_subplot(gs[2, 1])
    training_rewards_arr = np.array(training_rewards)
    cumulative_success = []
    for i in range(1, len(training_rewards_arr) + 1):
        success_rate = np.sum(training_rewards_arr[:i] >= 200) / i * 100
        cumulative_success.append(success_rate)
    ax7.plot(episodes, cumulative_success, color='purple', linewidth=2)
    ax7.axhline(y=50, color='orange', linestyle='--', alpha=0.7, label='50% Success')
    ax7.axhline(y=80, color='green', linestyle='--', alpha=0.7, label='80% Success')
    ax7.set_xlabel('Episode', fontsize=12)
    ax7.set_ylabel('Cumulative Success Rate (%)', fontsize=12)
    ax7.set_title('Learning Progress (Success Rate)', fontsize=14, fontweight='bold')
    ax7.legend()
    ax7.grid(True, alpha=0.3)
    
    # 8. training sd
    ax8 = fig.add_subplot(gs[2, 2])
    training_rewards_arr = np.array(training_rewards)
    rolling_std = []
    window = 50
    for i in range(window, len(training_rewards_arr) + 1):
        rolling_std.append(np.std(training_rewards_arr[i-window:i]))
    ax8.plot(range(window, len(training_rewards_arr) + 1), rolling_std, 
            color='darkred', linewidth=2)
    ax8.set_xlabel('Episode', fontsize=12)
    ax8.set_ylabel('Std Dev (50 ep window)', fontsize=12)
    ax8.set_title('Training Stability', fontsize=14, fontweight='bold')
    ax8.grid(True, alpha=0.3)
    
    plt.suptitle('DQN LunarLander - Comprehensive Performance Analysis', 
                fontsize=16, fontweight='bold', y=0.995)
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\nPlot saved as: {save_path}")
    plt.show()


if __name__ == '__main__':
    print("=" * 80)
    print("DQN LUNARLANDER - PERFORMANCE ANALYSIS")
    print("=" * 80)
    
    print("\n1. Loading training data...")
    
    # 1. load training rewards
    training_file = "training_rewards.npy"
    
    if os.path.exists(training_file):
        training_rewards = np.load(training_file).tolist()
        print(f"   Loaded {len(training_rewards)} training episodes")
    else:
        print(f"   Warning: {training_file} not found!")
        print("   Please save training rewards during training with:")
        print("   np.save('training_rewards.npy', rewards)")
        print("\n   Using dummy data for demonstration...")
        # dummy data for demo
        training_rewards = list(np.random.randn(1000) * 50 + np.linspace(-100, 220, 1000))
    
    # 2. analyze training curve
    print("\n2. Analyzing training curve...")
    training_metrics, training_avg = analyze_training_curve(training_rewards)
    
    # 3. load model
    print("\n3. Loading trained model...")
    MODEL_PATH = "dqn_lunar_lander_optimized.pth"
    
    if not os.path.exists(MODEL_PATH):
        print(f"   Error: Model '{MODEL_PATH}' not found!")
        exit(1)
    
    agent = DQNAgent(state_dim=8, action_dim=4, model_path=MODEL_PATH)
    print(f"   Model loaded successfully")
    
    # 4. eval agent
    print("\n4. Evaluating agent...")
    eval_metrics, eval_rewards, eval_lengths = evaluate_agent_detailed(agent, n_episodes=100)
    
    # 5. create visualizations
    print("\n5. Creating visualizations...")
    plot_comprehensive_analysis(training_rewards, training_avg, eval_rewards,
                               training_metrics, eval_metrics, 
                               save_path="dqn_performance_analysis.png")
    
    # 6. save json metrics
    print("\n6. Saving metrics...")
    all_metrics = {
        'training': training_metrics,
        'evaluation': eval_metrics,
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    }
    
    with open('dqn_metrics.json', 'w') as f:
        json.dump(all_metrics, f, indent=2)
    print("   Metrics saved as: dqn_metrics.json")
    
    print("\n" + "=" * 80)
    print("ANALYSIS COMPLETE!")
    print("=" * 80)
    print("\nGenerated files:")
    print("  • dqn_performance_analysis.png  (comprehensive plots)")
    print("  • dqn_metrics.json              (raw metrics)")