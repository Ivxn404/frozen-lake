import numpy as np
import gymnasium as gym
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.patches as patches

# --- Q-learning Setup ---
env = gym.make("FrozenLake-v1", is_slippery=False, map_name="4x4")

num_episodes = 20000
max_steps = 100
alpha = 0.9
gamma = 0.98
epsilon = 1.0
min_epsilon = 0.01
decay_rate = 0.9997

n_states = env.observation_space.n
n_actions = env.action_space.n
Q = np.zeros((n_states, n_actions))
rewards = []

def choose_action(state, epsilon):
    if np.random.uniform(0, 1) < epsilon:
        return env.action_space.sample()
    else:
        return np.argmax(Q[state, :])

# --- RL Training with Epsilon Decay ---
for episode in range(num_episodes):
    state, _ = env.reset()
    total_reward = 0
    for t in range(max_steps):
        action = choose_action(state, epsilon)
        next_state, reward, done, truncated, info = env.step(action)
        Q[state, action] += alpha * (reward + gamma * np.max(Q[next_state, :]) - Q[state, action])
        state = next_state
        total_reward += reward
        if done or truncated:
            break
    # Decay epsilon each episode
    epsilon = max(min_epsilon, epsilon * decay_rate)
    rewards.append(total_reward)
    if (episode+1) % 1000 == 0:
        print(f"Episode {episode+1}: Avg reward (last 1000): {np.mean(rewards[-1000:]):.2f}")

# --- Reward Per Episode Plot ---
plt.figure(figsize=(10,4))
plt.plot(rewards, color='steelblue', alpha=0.5)
plt.xlabel('Episode')
plt.ylabel('Reward')
plt.title('Reward per Episode')
plt.show()

# --- Moving Average Plot ---
window = 500
moving_avg = np.convolve(rewards, np.ones(window)/window, mode='valid')
plt.figure(figsize=(10,4))
plt.plot(moving_avg, color='crimson')
plt.xlabel('Episode')
plt.ylabel(f'Moving Avg. Reward (window={window})')
plt.title('Moving Average of Rewards')
plt.show()

# --- Q-Table Heatmap ---
plt.figure(figsize=(10,5))
sns.heatmap(Q, annot=True, cmap="YlGnBu", fmt=".2f", cbar=True)
plt.xlabel('Action (0=Left, 1=Down, 2=Right, 3=Up)')
plt.ylabel('State')
plt.title('Q-Table Heatmap')
plt.show()

# --- Explanatory FrozenLake Diagram ---
def plot_frozenlake_policy(Q, desc=None, title="Q-learning Policy Visualization (FrozenLake)", save_path=None):
    # Setup environment description if not provided
    if desc is None:
        desc = ["SFFF", "FHFH", "FFFH", "HFFG"]
    desc = np.asarray([list(row) for row in desc])
    nrow, ncol = desc.shape

    fig, ax = plt.subplots(figsize=(8,8))
    ax.set_title(title, fontsize=16)
    # Draw the grid, labels
    for y in range(nrow):
        for x in range(ncol):
            state = y * ncol + x
            tile = desc[y, x]
            # Tile coloring
            color = {'S': '#87ceeb', 'F': '#ffffff', 'H': '#333333', 'G': '#ffd700'}[tile]
            ax.add_patch(patches.Rectangle((x, nrow-1-y), 1, 1, color=color, ec='black', lw=2))
            # Tile text
            if tile == 'S':
                ax.text(x+0.5, nrow-1-y+0.5, 'Start', ha='center', va='center', fontsize=10, fontweight='bold')
            elif tile == 'G':
                ax.text(x+0.5, nrow-1-y+0.5, 'Goal', ha='center', va='center', fontsize=10, fontweight='bold')
            elif tile == 'H':
                ax.text(x+0.5, nrow-1-y+0.5, 'Hole', ha='center', va='center', fontsize=8, color='white')
    # Draw best-action arrows for each state
    arrowprops = dict(facecolor='red', shrink=0.1, width=2, headwidth=8)
    action_dirs = {0:(-0.4,0), 1:(0,-0.4), 2:(0.4,0), 3:(0,0.4)}
    action_names = {0:'Left', 1:'Down', 2:'Right', 3:'Up'}
    for s in range(n_states):
        y, x = divmod(s, ncol)
        a = np.argmax(Q[s])
        if desc[y, x] in ['H', 'G']:
            continue
        dx, dy = action_dirs[a]
        ax.arrow(x+0.5, nrow-1-y+0.5, dx, dy, color='red', head_width=0.15, head_length=0.15)
        # Annotate Q-value
        q_val = Q[s, a]
        ax.text(x+0.5, nrow-1-y+0.8, f"{action_names[a]}\nQ={q_val:.2f}", ha='center', va='center', fontsize=7, color='purple')
    # Setup gridlines/labels
    ax.set_xticks(np.arange(ncol+1))
    ax.set_yticks(np.arange(nrow+1))
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.set_xlim(0, ncol)
    ax.set_ylim(0, nrow)
    ax.grid(which='major', color='black', linewidth=0.5)
    # Explanatory legend
    legend_patches = [
        patches.Patch(color='#87ceeb', label='Start'),
        patches.Patch(color='#ffd700', label='Goal'),
        patches.Patch(color='#ffffff', label='Frozen'),
        patches.Patch(color='#333333', label='Hole'),
        patches.Patch(color='red', label='Best Action (Policy)')
    ]
    ax.legend(handles=legend_patches, bbox_to_anchor=(1.05, 1.0))
    # Explanatory text
    ax.text(0, -0.7, "Arrows: Greedy Q-learning policy | Annotated: action/Q-value for each state\nBlack = hole (pit), Gold = Goal", fontsize=10, ha='left', va='top')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
    plt.show()

plot_frozenlake_policy(Q)

# --- Greedy Test for Showcase ---
print("\nTesting trained agent (greedy policy):")
successes = 0
for _ in range(20):
    state, _ = env.reset()
    for _ in range(max_steps):
        action = np.argmax(Q[state, :])
        next_state, reward, done, truncated, info = env.step(action)
        state = next_state
        if done or truncated:
            if reward == 1.0:
                successes += 1
            break
print(f"Success rate over 20 test episodes: {successes * 5}%")

# --- For LinkedIn/Showcase Post: Everything is self-explanatory and visual ---
