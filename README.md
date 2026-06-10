# Deep Q-Learning Flappy Bird Agent

A Reinforcement Learning project that trains a Deep Q-Network (DQN) agent to play **Flappy Bird** using **PyTorch**, **Gymnasium**, and `flappy-bird-gymnasium`.

The agent uses:

- Deep Q-Network architecture
- Experience replay
- Target network synchronization
- Epsilon-greedy exploration
- Model checkpointing
- Training reward logging
- Human rendering for testing the trained model

## Project Structure

```text
dqn-flappy-bird-agent/
├── agent.py                # Main training/testing file
├── dqn.py                  # Neural network model
├── experience_replay.py    # Replay memory buffer
├── game_flappy_bird.py     # Manual playable Flappy Bird file
├── parameters.yaml         # Hyperparameters/configuration
├── parametrs.yaml          # Compatibility copy of parameters.yaml
├── plot_results.py         # Creates reward curve from log file
├── requirements.txt        # Python dependencies
├── .gitignore              # Files ignored by Git
└── runs/
    ├── flappybirdv0.log    # Training log
    └── flappybirdv0.pt     # Saved trained model checkpoint
```

## Installation

Create and activate a virtual environment:

```bash
python -m venv venv
```

On Windows:

```bash
venv\Scripts\activate
```

On macOS/Linux:

```bash
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Train the Agent

Run:

```bash
python agent.py flappybirdv0 --train
```

This trains the DQN agent using the hyperparameters in `parameters.yaml`.

The best model is saved to:

```text
runs/flappybirdv0.pt
```

The best reward log is saved to:

```text
runs/flappybirdv0.log
```

## Test the Trained Agent

Run:

```bash
python agent.py flappybirdv0
```

This loads the saved model from `runs/flappybirdv0.pt` and opens the game window so you can watch the trained agent play.

You can also explicitly use:

```bash
python agent.py flappybirdv0 --render
```

## Play Manually

To play the game yourself:

```bash
python game_flappy_bird.py
```

Press **SPACE** to flap.

## Plot Training Results

After training, generate a reward curve:

```bash
python plot_results.py
```

The plot is saved as:

```text
runs/reward_curve.png
```

## Current Result

The included training log shows the best reward improved from negative values to approximately:

```text
best_reward=5.999999999999993 for episode=4217
```

This means the agent learned some useful behavior, but it is still a beginner/intermediate RL project rather than a fully optimized Flappy Bird agent.

## Main Hyperparameters

```yaml
alpha: 0.0001
gamma: 0.99
epsilon_init: 1.0
epsilon_min: 0.05
epsilon_decay: 0.9995
replay_memory_size: 100000
mini_batch_size: 32
network_sync_rate: 1000
num_episodes: 5000
```