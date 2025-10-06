# training/train_ppo_missile_command.py
import os
from functools import partial

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.monitor import Monitor

# Import your env class
from gym_missile_command.environment.missile_command import MissileCommandEnv

# =============== Config ============
LOG_DIR = os.path.join("results", "ppo_missile_command")
CHECKPOINT_FREQ = 20000          # save every n steps
EVAL_FREQ = 20000                # evaluate every n steps
N_EVAL_EPISODES = 5
TOTAL_TIMESTEPS = 20000
        # adjust to your time budget
SEED = 42
# ==================================

def make_env(seed: int = None):
    """
    Factory to create a fresh env instance.
    Wrap with Monitor for episode logging (SB3 reads Monitor info).
    """
    def _init():
        # If your env supports env_context or config dict, pass here
        env = MissileCommandEnv()
        # Gymnasium reset returns (obs, info) — SB3 handles gymnasium envs,
        # but Monitor expects a gym.Env-like interface; Monitor works fine here.
        env = Monitor(env)  # record episode rewards, lengths
        if seed is not None:
            env.reset(seed=seed)
        return env
    return _init

def main():
    os.makedirs(LOG_DIR, exist_ok=True)

    # Create vectorized env (SB3 expects vector envs for PPO)
    venv = DummyVecEnv([make_env(seed=SEED + i) for i in range(1)])  # single env; increase if you want parallel

    # configure SB3 logger to write TensorBoard & csv
    new_logger = configure(LOG_DIR, ["stdout", "csv", "tensorboard"])

    # create model
    model = PPO(
    "CnnPolicy",            
    venv,
    verbose=1,
    learning_rate=2.5e-4,   # ✅ correct argument name
    n_steps=2048,
    batch_size=64,
    n_epochs=10,
    seed=SEED,
    tensorboard_log=LOG_DIR,
)

    model.set_logger(new_logger)

    # Checkpoint callback
    checkpoint_callback = CheckpointCallback(save_freq=CHECKPOINT_FREQ, save_path=LOG_DIR, name_prefix="ppo_missile")

    # Optional: evaluation callback (uses a fresh env for evaluation)
    eval_env = DummyVecEnv([make_env(seed=SEED + 100)])  # separate eval env
    eval_callback = EvalCallback(eval_env, best_model_save_path=LOG_DIR,
                                 log_path=LOG_DIR, eval_freq=EVAL_FREQ, n_eval_episodes=N_EVAL_EPISODES,
                                 deterministic=True, render=False)

    # Start training
    model.learn(total_timesteps=TOTAL_TIMESTEPS, callback=[checkpoint_callback, eval_callback])

    # Final save
    model_path = os.path.join(LOG_DIR, "ppo_missile_final.zip")
    model.save(model_path)
    print(f"Saved final model to: {model_path}")

    # close envs
    venv.close()
    eval_env.close()

if __name__ == "__main__":
    main()
