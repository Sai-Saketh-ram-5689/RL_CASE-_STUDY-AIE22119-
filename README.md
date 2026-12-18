# Reinforcement Learning Case Study: PPO on Missile Command

A course case study that trains a PPO agent with Stable-Baselines3 on a Missile Command game environment
(84 × 84 RGB observations), then analyses the training logs.

**Status: exploratory.** The committed results come from a short training run and do not show a trained agent.

## Contents

```text
training/train_ppo_missile_command.py   PPO training with checkpoint and evaluation callbacks
test_env.py                             smoke test: create the environment, reset and step
analyze_results.py                      plots and summary from the training logs
results/                                checkpoints, TensorBoard logs, evaluation data and plots
TODO.md                                 setup notes
```

## Results

From [`results/training_summary.json`](results/training_summary.json):

| Metric | Value |
| --- | --- |
| Timesteps | 20,480 (about 8.6 minutes) |
| Mean training episode reward (last) | −602 |
| Best evaluation reward (5 episodes) | −42 |

Rewards stayed negative. At about 20,000 timesteps the run is far shorter than Atari-style agents usually train for.

![Mean reward](results/mean_reward.png)

## Setup

The environment code (`gym_missile_command`) was used as a separate package and is not included in this
repository: the folder is a Git submodule pointer without a `.gitmodules` entry, so cloning does not fetch it.
Install that package separately before running:

```bash
pip install stable-baselines3 matplotlib seaborn pandas
pip install -e ./gym_missile_command      # after obtaining the environment package
python test_env.py
python training/train_ppo_missile_command.py
python analyze_results.py
```

## Limitations

- Very short training run; no hyperparameter tuning
- Environment source not included, so the results cannot be reproduced from this repository alone
- `results/` holds several model checkpoints of about 20 MB each
