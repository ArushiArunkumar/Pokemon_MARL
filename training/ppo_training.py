"""
ppo_training.py
----------------
PPO training implementation for Pokemon MARL.

Provides functions to:
- Create and configure PPO models
- Train agents on CustomPokemonEnv
- Save and load model checkpoints
- Evaluate training progress
"""

import os
import logging
from typing import Optional, Dict, Any
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

logger = logging.getLogger(__name__)


class TrainingCallback(BaseCallback):
    """
    Callback for monitoring PPO training progress.
    """

    def __init__(self, eval_freq: int = 1000, verbose: int = 1):
        super().__init__(verbose)
        self.eval_freq = eval_freq

    def _on_step(self) -> bool:
        if self.eval_freq > 0 and self.n_calls % self.eval_freq == 0:
            logger.info(f"Training step {self.n_calls}: "
                       ".3f")
        return True


def create_ppo_model(env,
                    policy_kwargs: Optional[Dict[str, Any]] = None,
                    learning_rate: float = 3e-4,
                    n_steps: int = 2048,
                    batch_size: int = 64,
                    n_epochs: int = 10,
                    gamma: float = 0.99,
                    gae_lambda: float = 0.95,
                    clip_range: float = 0.2,
                    verbose: int = 1) -> PPO:
    """
    Create a PPO model with Pokemon-optimized hyperparameters.

    Args:
        env: Gym environment to train on
        policy_kwargs: Neural network architecture kwargs
        learning_rate: Learning rate for PPO
        n_steps: Number of steps per update
        batch_size: Minibatch size
        n_epochs: Number of epochs per update
        gamma: Discount factor
        gae_lambda: GAE lambda parameter
        clip_range: PPO clip range
        verbose: Verbosity level

    Returns:
        Configured PPO model
    """
    # Default policy network architecture
    if policy_kwargs is None:
        policy_kwargs = dict(
            net_arch=dict(
                pi=[256, 256, 128],  # Policy network
                vf=[256, 256, 128]   # Value network
            )
        )

    # Wrap environment for monitoring
    env = Monitor(env)

    # Create vectorized environment (required by SB3)
    env = DummyVecEnv([lambda: env])

    model = PPO(
        policy="MlpPolicy",
        env=env,
        learning_rate=learning_rate,
        n_steps=n_steps,
        batch_size=batch_size,
        n_epochs=n_epochs,
        gamma=gamma,
        gae_lambda=gae_lambda,
        clip_range=clip_range,
        policy_kwargs=policy_kwargs,
        verbose=verbose,
        tensorboard_log=None  # Disable tensorboard logging
    )

    logger.info("Created PPO model with policy network: "
               f"{policy_kwargs['net_arch']}")
    return model


def train_ppo_agent(model: PPO,
                   total_timesteps: int = 100000,
                   save_freq: int = 50000,
                   save_path: Optional[str] = None,
                   eval_freq: int = 10000,
                   reset_num_timesteps: bool = True) -> PPO:
    """
    Train a PPO agent.

    Args:
        model: PPO model to train
        total_timesteps: Total training timesteps
        save_freq: How often to save checkpoints
        save_path: Base path for saving models
        eval_freq: How often to log progress
        reset_num_timesteps: Whether to reset timestep counter

    Returns:
        Trained PPO model
    """
    logger.info(f"Starting PPO training for {total_timesteps} timesteps")

    # Create callback for monitoring
    callback = TrainingCallback(eval_freq=eval_freq)

    # Train the model
    model.learn(
        total_timesteps=total_timesteps,
        callback=callback,
        reset_num_timesteps=reset_num_timesteps,
        tb_log_name=None  # Disable tensorboard logging
    )

    # Save final model
    if save_path:
        final_path = f"{save_path}_final"
        model.save(final_path)
        logger.info(f"Saved final model to {final_path}")

    logger.info("PPO training completed")
    return model


def train_ppo_on_env(env,
                    total_timesteps: int = 100000,
                    save_path: Optional[str] = None,
                    **ppo_kwargs) -> PPO:
    """
    Complete training pipeline: create model and train on environment.

    Args:
        env: Gym environment to train on
        total_timesteps: Total training timesteps
        save_path: Path to save the trained model
        **ppo_kwargs: Additional PPO hyperparameters

    Returns:
        Trained PPO model
    """
    # Create the model
    model = create_ppo_model(env, **ppo_kwargs)

    # Train the model
    trained_model = train_ppo_agent(
        model=model,
        total_timesteps=total_timesteps,
        save_path=save_path
    )

    return trained_model


def load_ppo_model(model_path: str) -> PPO:
    """
    Load a saved PPO model.

    Args:
        model_path: Path to the saved model

    Returns:
        Loaded PPO model
    """
    if not os.path.exists(model_path + ".zip"):
        raise FileNotFoundError(f"Model file not found: {model_path}.zip")

    model = PPO.load(model_path)
    logger.info(f"Loaded PPO model from {model_path}")
    return model


def evaluate_ppo_model(model: PPO, env, n_eval_episodes: int = 10) -> Dict[str, float]:
    """
    Evaluate a trained PPO model.

    Args:
        model: Trained PPO model
        env: Environment to evaluate on
        n_eval_episodes: Number of evaluation episodes

    Returns:
        Dictionary with evaluation metrics
    """
    from stable_baselines3.common.evaluation import evaluate_policy

    logger.info(f"Evaluating PPO model for {n_eval_episodes} episodes")

    # Evaluate the policy
    mean_reward, std_reward = evaluate_policy(
        model, env, n_eval_episodes=n_eval_episodes,
        deterministic=True, return_episode_rewards=False
    )

    results = {
        "mean_reward": mean_reward,
        "std_reward": std_reward,
        "n_episodes": n_eval_episodes
    }

    logger.info(".2f")
    return results
