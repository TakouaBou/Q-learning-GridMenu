import gymnasium as gym
import numpy as np
from collections import defaultdict
import matplotlib.pyplot as plt
from tqdm import tqdm

VIDEO_FOLDER = "test_videos"

# importer env custom
import grid_menu_env  

# ============================
# Agent Q-Learning
# ============================
class GridMenuAgent:
    def __init__(
        self,
        env: gym.Env,
        learning_rate: float = 0.1,
        discount_factor: float = 0.95,
        initial_epsilon: float = 1.0,
        epsilon_decay: float = 0.0005,
        final_epsilon: float = 0.1,
    ):
        self.env = env
        self.q_values = defaultdict(lambda: np.zeros(env.action_space.n))

        self.lr = learning_rate
        self.gamma = discount_factor

        self.epsilon = initial_epsilon
        self.epsilon_decay = epsilon_decay
        self.final_epsilon = final_epsilon

        self.training_error = []
        self.rewards_per_episode = []
        self.init_costs = []
        self.final_costs = []

    def _obs_to_tuple(self, obs: np.ndarray) -> tuple:
        """Convertir observation (ndarray) en tuple immuable pour la Q-table."""
        return tuple(obs.flatten())

    def get_action(self, obs: np.ndarray) -> int:
        state = self._obs_to_tuple(obs)
        if np.random.rand() < self.epsilon:
            return self.env.action_space.sample()
        return int(np.argmax(self.q_values[state])) #!

    def update(self, obs, action, reward, terminated, next_obs):
        state = self._obs_to_tuple(obs)
        next_state = self._obs_to_tuple(next_obs)

        future_q = 0 if terminated else np.max(self.q_values[next_state])
        target = reward + self.gamma * future_q
        td_error = target - self.q_values[state][action]

        self.q_values[state][action] += self.lr * td_error
        self.training_error.append(td_error)

    def decay_epsilon(self):
        self.epsilon = max(self.final_epsilon, self.epsilon - self.epsilon_decay)


# ============================
# Training
# ============================
def train_agent(env_id="GridMenuEnv-v0", n_episodes=2000):
    env = gym.make(env_id)
    env = gym.wrappers.RecordEpisodeStatistics(env, buffer_length=n_episodes)

    agent = GridMenuAgent(env)

    for episode in tqdm(range(n_episodes)):
        obs, info = env.reset()
        init_cost = info["current_cost"]
        done = False
        total_reward = 0

        while not done:
            action = agent.get_action(obs)
            next_obs, reward, terminated, truncated, info = env.step(action)
            agent.update(obs, action, reward, terminated, next_obs)

            obs = next_obs
            total_reward += reward
            done = terminated or truncated

        # log
        agent.rewards_per_episode.append(total_reward)
        agent.init_costs.append(init_cost)
        agent.final_costs.append(info["current_cost"])

        agent.decay_epsilon()

    return env, agent


# ============================
# Test agent
# ============================
def test_agent(agent, env_id="GridMenuEnv-v0", num_episodes=100):
    env = gym.make(env_id, render_mode="rgb_array")
    env = gym.wrappers.RecordEpisodeStatistics(env, buffer_length=num_episodes)
    env = gym.wrappers.RecordVideo(env, video_folder=VIDEO_FOLDER, name_prefix="testing", episode_trigger=lambda ep: ep < 5) 

    old_epsilon = agent.epsilon
    agent.epsilon = 0.0  # exploitation only

    rewards = []
    init_costs = []
    final_costs = []

    for _ in range(num_episodes):
        obs, info = env.reset()
        init_costs.append(info["current_cost"])
        episode_reward = 0
        done = False

        while not done:
            action = agent.get_action(obs)
            obs, reward, terminated, truncated, info = env.step(action)
            episode_reward += reward
            done = terminated or truncated

        rewards.append(episode_reward)
        final_costs.append(info["current_cost"])

    agent.epsilon = old_epsilon
    env.close()

    print(f"Test average reward: {np.mean(rewards):.3f}")
    print(f"Init cost avg: {np.mean(init_costs):.2f}, Final cost avg: {np.mean(final_costs):.2f}")
    return rewards, init_costs, final_costs


# ============================
# Plotting
# ============================
def plot_training(agent):
    rolling = 50

    def moving_avg(x, w):
        return np.convolve(x, np.ones(w), "valid") / w

    fig, axs = plt.subplots(1, 3, figsize=(15, 5))

    # Rewards
    axs[0].set_title("Episode rewards")
    axs[0].plot(moving_avg(agent.rewards_per_episode, rolling))
    axs[0].set_xlabel("Episode")
    axs[0].set_ylabel("Reward")

    # TD Error
    axs[1].set_title("Training Error")
    axs[1].plot(moving_avg(agent.training_error, rolling))
    axs[1].set_xlabel("Step")
    axs[1].set_ylabel("TD Error")

    # Cost improvement
    axs[2].set_title("Init vs Final Cost")
    axs[2].plot(moving_avg(agent.init_costs, rolling), label="Init cost")
    axs[2].plot(moving_avg(agent.final_costs, rolling), label="Final cost")
    axs[2].legend()
    axs[2].set_xlabel("Episode")
    axs[2].set_ylabel("Cost")

    plt.tight_layout()
    plt.show()


# ============================
# Run
# ============================
if __name__ == "__main__":
    env, agent = train_agent(n_episodes=2000)
    plot_training(agent)
    test_agent(agent)
