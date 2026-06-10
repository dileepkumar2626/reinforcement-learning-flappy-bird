import argparse
import os
import random
from pathlib import Path

import flappy_bird_gymnasium  # noqa: F401 - registers FlappyBird-v0 with Gymnasium
import gymnasium as gym
import torch
import torch.nn as nn
import torch.optim as optim
import yaml

from dqn import DQN
from experience_replay import ReplayMemory


RUNS_DIR = Path("runs")
RUNS_DIR.mkdir(exist_ok=True)


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


DEVICE = get_device()


class Agent:
    def __init__(self, param_set: str, config_path: str = "parameters.yaml"):
        self.param_set = param_set
        self.config_path = config_path

        with open(config_path, "r", encoding="utf-8") as file:
            all_params = yaml.safe_load(file)

        if param_set not in all_params:
            available = ", ".join(all_params.keys())
            raise ValueError(f"Unknown parameter set '{param_set}'. Available: {available}")

        params = all_params[param_set]
        self.env_id = params.get("env_id", "FlappyBird-v0")
        self.num_episodes = int(params.get("num_episodes", 5000))
        self.max_steps_per_episode = int(params.get("max_steps_per_episode", 10000))

        self.alpha = float(params["alpha"])
        self.gamma = float(params["gamma"])
        self.hidden_dim = int(params.get("hidden_dim", 256))
        self.epsilon_init = float(params["epsilon_init"])
        self.epsilon_min = float(params["epsilon_min"])
        self.epsilon_decay = float(params["epsilon_decay"])
        self.replay_memory_size = int(params["replay_memory_size"])
        self.mini_batch_size = int(params["mini_batch_size"])
        self.reward_threshold = float(params["reward_threshold"])
        self.network_sync_rate = int(params["network_sync_rate"])

        self.loss_fn = nn.MSELoss()
        self.optimizer = None

        self.log_file = RUNS_DIR / f"{self.param_set}.log"
        self.model_file = RUNS_DIR / f"{self.param_set}.pt"

    def run(self, is_training: bool, render: bool = False):
        env = gym.make(self.env_id, render_mode="human" if render else None)

        num_states = env.observation_space.shape[0]
        num_actions = env.action_space.n
        policy_dqn = DQN(num_states, num_actions, self.hidden_dim).to(DEVICE)

        if is_training:
            memory = ReplayMemory(self.replay_memory_size)
            epsilon = self.epsilon_init
            target_dqn = DQN(num_states, num_actions, self.hidden_dim).to(DEVICE)
            target_dqn.load_state_dict(policy_dqn.state_dict())
            target_dqn.eval()

            self.optimizer = optim.Adam(policy_dqn.parameters(), lr=self.alpha)
            best_reward = float("-inf")
            total_steps = 0
            self.log_file.write_text("", encoding="utf-8")
        else:
            if not self.model_file.exists():
                raise FileNotFoundError(
                    f"Saved model not found at {self.model_file}. Train first with --train."
                )
            policy_dqn.load_state_dict(torch.load(self.model_file, map_location=DEVICE))
            policy_dqn.eval()

        try:
            for episode in range(1, self.num_episodes + 1):
                state, _ = env.reset()
                state = torch.tensor(state, dtype=torch.float32, device=DEVICE)
                episode_reward = 0.0

                for _step in range(self.max_steps_per_episode):
                    if is_training and random.random() < epsilon:
                        action = torch.tensor(
                            env.action_space.sample(), dtype=torch.long, device=DEVICE
                        )
                    else:
                        with torch.no_grad():
                            action = policy_dqn(state.unsqueeze(0)).argmax(dim=1).squeeze()

                    next_state, reward, terminated, truncated, _ = env.step(action.item())
                    done = terminated or truncated
                    episode_reward += float(reward)

                    next_state = torch.tensor(next_state, dtype=torch.float32, device=DEVICE)
                    reward_tensor = torch.tensor(reward, dtype=torch.float32, device=DEVICE)

                    if is_training:
                        memory.append((state, action, next_state, reward_tensor, done))
                        total_steps += 1

                        
                        if len(memory) >= self.mini_batch_size:
                            mini_batch = memory.sample(self.mini_batch_size)
                            self.optimize(mini_batch, policy_dqn, target_dqn)

                        if total_steps % self.network_sync_rate == 0:
                            target_dqn.load_state_dict(policy_dqn.state_dict())

                    state = next_state

                    if done or episode_reward >= self.reward_threshold:
                        break

                if is_training:
                    epsilon = max(epsilon * self.epsilon_decay, self.epsilon_min)
                    print(
                        f"episode={episode}, reward={episode_reward:.2f}, epsilon={epsilon:.4f}"
                    )

                    if episode_reward > best_reward:
                        best_reward = episode_reward
                        log_msg = f"best_reward={best_reward:.2f} for episode={episode}"
                        with open(self.log_file, "a", encoding="utf-8") as file:
                            file.write(log_msg + "\n")
                        torch.save(policy_dqn.state_dict(), self.model_file)
                        print(f"Saved new best model: {log_msg}")
                else:
                    print(f"episode={episode}, reward={episode_reward:.2f}")
        finally:
            env.close()

    def optimize(self, mini_batch, policy_dqn, target_dqn):
        states, actions, next_states, rewards, dones = zip(*mini_batch)

        states = torch.stack(states)
        actions = torch.stack(actions)
        next_states = torch.stack(next_states)
        rewards = torch.stack(rewards)
        dones = torch.tensor(dones, dtype=torch.float32, device=DEVICE)

        with torch.no_grad():
            next_q = target_dqn(next_states).max(dim=1)[0]
            target_q = rewards + (1 - dones) * self.gamma * next_q

        current_q = policy_dqn(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        loss = self.loss_fn(current_q, target_q)

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy_dqn.parameters(), max_norm=10)
        self.optimizer.step()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train or test a DQN Flappy Bird agent.")
    parser.add_argument("hyperparameters", help="Parameter set name from parameters.yaml")
    parser.add_argument("--train", action="store_true", help="Train the agent")
    parser.add_argument("--render", action="store_true", help="Render the environment")
    parser.add_argument(
        "--config", default="parameters.yaml", help="Path to the YAML config file"
    )
    args = parser.parse_args()

    agent = Agent(param_set=args.hyperparameters, config_path=args.config)
    agent.run(is_training=args.train, render=args.render or not args.train)
