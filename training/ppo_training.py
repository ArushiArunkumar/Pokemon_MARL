"""
ppo_training.py
----------------
This file will contain code to:
- Create the PPO model
- Train it on CustomPokemonEnv
- Save and load model weights

This is the main "train_agent()" function.
"""

from stable_baselines3 import PPO


def train_ppo(env, total_timesteps=10000, save_path=None):
    """
    Train PPO on the provided environment.

    env: Gym environment
    total_timesteps: how long to train
    save_path: where to save the model

    For now this is a template.
    """
    model = PPO("MlpPolicy", env, verbose=1)
    model.learn(total_timesteps)

    if save_path:
        model.save(save_path)

    return model
