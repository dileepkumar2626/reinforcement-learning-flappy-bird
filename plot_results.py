"""Plot best reward progress from the training log."""

import re
from pathlib import Path

import matplotlib.pyplot as plt


LOG_PATH = Path("runs/flappybirdv0.log")
OUTPUT_PATH = Path("runs/reward_curve.png")


def read_log(path: Path):
    episodes = []
    rewards = []
    pattern = re.compile(r"best_reward=([-+]?\d*\.?\d+) for episode=(\d+)")

    for line in path.read_text(encoding="utf-8").splitlines():
        match = pattern.search(line)
        if match:
            rewards.append(float(match.group(1)))
            episodes.append(int(match.group(2)))

    return episodes, rewards


def main():
    if not LOG_PATH.exists():
        raise FileNotFoundError(f"No log file found at {LOG_PATH}")

    episodes, rewards = read_log(LOG_PATH)
    if not episodes:
        raise ValueError("No reward entries found in the log file.")

    plt.figure()
    plt.plot(episodes, rewards, marker="o")
    plt.xlabel("Episode")
    plt.ylabel("Best reward")
    plt.title("DQN Flappy Bird Training Progress")
    plt.grid(True)
    OUTPUT_PATH.parent.mkdir(exist_ok=True)
    plt.savefig(OUTPUT_PATH, bbox_inches="tight")
    print(f"Saved plot to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
