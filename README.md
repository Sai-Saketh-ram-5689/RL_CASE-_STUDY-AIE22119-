# Reinforcement Learning Case Study: PPO on Missile Command

A course case study that trains a PPO agent with Stable-Baselines3 on a Missile Command game environment
(84 × 84 RGB observations), then analyses the training logs.

**Status: exploratory.** The committed results come from a short training run and do not show a trained agent.

## Contents

```text
training/train_ppo_missile_command.py   PPO training with checkpoint and evaluation callbacks
test_env.py                             smoke test: create the environment, reset and step
analyze_results.py                      plots and summary from the training logs
results/ppo_missile_command/            main run (20,480 timesteps): final, best-evaluation and 20,000-step
                                        checkpoints, evaluations.npz, progress.csv, TensorBoard logs
results/ppo_missile_command_test/       128-timestep smoke run of the training script, with its checkpoints
results/*.png, *.json, *.csv            plots and summaries from analyze_results.py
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

The environment is [`gym_missile_command`](https://github.com/ElieKadoche/missile_command) by Elie Kadoche
(MIT License), included as a Git submodule pinned to the commit used for these runs. Clone with submodules:

```bash
git clone --recurse-submodules https://github.com/Sai-Saketh-ram-5689/RL_CASE-_STUDY-AIE22119-.git
cd RL_CASE-_STUDY-AIE22119-
pip install -r requirements.txt           # includes the environment as an editable package
python test_env.py
python training/train_ppo_missile_command.py
python analyze_results.py
```

## Limitations

- Very short training run; no hyperparameter tuning
- `results/` holds several model checkpoints of about 20 MB each. Each one has different weights, so they are kept

## Credits

The Missile Command environment is [ElieKadoche/missile_command](https://github.com/ElieKadoche/missile_command)
(MIT License). Its code lives in the submodule and keeps its own license.
