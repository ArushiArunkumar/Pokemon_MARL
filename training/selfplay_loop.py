"""
selfplay_loop.py
----------------
Self-play training loop for Pokemon MARL.

Implements co-evolutionary training where:
1. Blue agent plays against current Red agent
2. Train Blue agent on collected experience
3. Red agent plays against current Blue agent
4. Train Red agent on collected experience
5. Evaluate agents and update Elo ratings
6. Repeat with improved agents

This creates an arms race where both agents improve together.
"""

import os
import logging
import numpy as np
from typing import Dict, List, Optional, Tuple
from stable_baselines3.common.callbacks import BaseCallback

from env.custom_pokemon_env import CustomPokemonEnv
from agents import BlueAgent, RedAgent
from training.ppo_training import create_ppo_model, train_ppo_agent
from training.evaluate_agents import evaluate_matchup, update_elo_ratings

logger = logging.getLogger(__name__)


class SelfPlayCallback(BaseCallback):
    """Callback to track self-play training progress."""

    def __init__(self, agent_name: str, verbose: int = 1):
        super().__init__(verbose)
        self.agent_name = agent_name

    def _on_step(self) -> bool:
        if self.n_calls % 5000 == 0:
            logger.info(f"{self.agent_name} training step {self.n_calls}")
        return True


def self_play_training(blue_agent: BlueAgent,
                      red_agent: RedAgent,
                      n_iterations: int = 50,
                      battles_per_iteration: int = 1000,
                      training_timesteps: int = 50000,
                      eval_battles: int = 50,
                      save_dir: str = "models",
                      elo_history_file: str = "data/elo_history.csv") -> Dict[str, List[float]]:
    """
    Main self-play training loop.

    Args:
        blue_agent: Blue team agent
        red_agent: Red team agent
        n_iterations: Number of self-play iterations
        battles_per_iteration: Battles per iteration for data collection
        training_timesteps: PPO training timesteps per iteration
        eval_battles: Number of evaluation battles
        save_dir: Directory to save models
        elo_history_file: File to save Elo history

    Returns:
        Dictionary with training metrics
    """

    # Initialize tracking
    metrics = {
        "blue_elo": [],
        "red_elo": [],
        "blue_win_rate": [],
        "red_win_rate": [],
        "iteration": []
    }

    # Initial Elo ratings
    current_elo = {"blue": 1500.0, "red": 1500.0}

    # Ensure save directory exists
    os.makedirs(save_dir, exist_ok=True)

    logger.info(f"Starting self-play training for {n_iterations} iterations")

    for iteration in range(n_iterations):
        logger.info(f"\n=== Iteration {iteration + 1}/{n_iterations} ===")

        # Phase 1: Blue vs Red (train Blue)
        logger.info("Phase 1: Training Blue agent")
        _train_agent_vs_opponent(
            agent=blue_agent,
            opponent=red_agent,
            agent_name="Blue",
            battles_per_iteration=battles_per_iteration,
            training_timesteps=training_timesteps,
            save_dir=save_dir,
            iteration=iteration
        )

        # Phase 2: Red vs Blue (train Red)
        logger.info("Phase 2: Training Red agent")
        _train_agent_vs_opponent(
            agent=red_agent,
            opponent=blue_agent,
            agent_name="Red",
            battles_per_iteration=battles_per_iteration,
            training_timesteps=training_timesteps,
            save_dir=save_dir,
            iteration=iteration
        )

        # Evaluation phase
        logger.info("Evaluation phase")
        eval_results = _evaluate_agents(
            blue_agent, red_agent, eval_battles
        )

        # Update Elo ratings
        old_blue_elo = current_elo["blue"]
        old_red_elo = current_elo["red"]

        current_elo = update_elo_ratings(
            current_elo,
            eval_results["blue_wins"],
            eval_results["red_wins"],
            eval_results["draws"],
            elo_history_file
        )

        # Log progress
        blue_win_rate = eval_results["blue_wins"] / eval_battles
        red_win_rate = eval_results["red_wins"] / eval_battles

        logger.info(f"Results: Blue {eval_results['blue_wins']}W-{eval_results['red_wins']}L-{eval_results['draws']}D "
                   f"({blue_win_rate:.1%} win rate)")
        logger.info(f"Elo: Blue {old_blue_elo:.0f} → {current_elo['blue']:.0f} "
                   f"Red {old_red_elo:.0f} → {current_elo['red']:.0f}")

        # Track metrics
        metrics["iteration"].append(iteration + 1)
        metrics["blue_elo"].append(current_elo["blue"])
        metrics["red_elo"].append(current_elo["red"])
        metrics["blue_win_rate"].append(blue_win_rate)
        metrics["red_win_rate"].append(red_win_rate)

        # Save models periodically
        if (iteration + 1) % 10 == 0:
            blue_agent.save_model(f"{save_dir}/blue_iter_{iteration + 1}")
            red_agent.save_model(f"{save_dir}/red_iter_{iteration + 1}")
            logger.info(f"Saved checkpoint models at iteration {iteration + 1}")

    # Save final models
    blue_agent.save_model(f"{save_dir}/blue_final")
    red_agent.save_model(f"{save_dir}/red_final")
    logger.info("Training completed! Saved final models.")

    return metrics


def _train_agent_vs_opponent(agent, opponent, agent_name: str,
                           battles_per_iteration: int, training_timesteps: int,
                           save_dir: str, iteration: int):
    """Train one agent against a fixed opponent."""

    # Create environment with opponent
    env = CustomPokemonEnv(opponent=opponent, max_turns=200)

    # Create or load PPO model for agent
    if agent.model is None:
        logger.info(f"Creating new PPO model for {agent_name}")
        agent.model = create_ppo_model(env, verbose=0)
    else:
        # Update environment reference
        agent.model.set_env(env.env)

    # Create callback
    callback = SelfPlayCallback(agent_name, verbose=0)

    # Train the agent
    agent.model = train_ppo_agent(
        model=agent.model,
        total_timesteps=training_timesteps,
        save_freq=0,  # Don't save intermediate checkpoints
        eval_freq=0,  # Disable evaluation logging
        reset_num_timesteps=False
    )

    logger.info(f"{agent_name} training completed")


def _evaluate_agents(blue_agent: BlueAgent, red_agent: RedAgent,
                    n_battles: int) -> Dict[str, int]:
    """Evaluate both agents against each other."""

    # Create environments for evaluation
    blue_env = CustomPokemonEnv(opponent=red_agent, max_turns=200, mock=False)
    red_env = CustomPokemonEnv(opponent=blue_agent, max_turns=200, mock=False)

    blue_wins = 0
    red_wins = 0
    draws = 0

    logger.info(f"Evaluating {n_battles} battles...")

    for i in range(n_battles):
        if i % 20 == 0:
            logger.debug(f"Evaluation battle {i + 1}/{n_battles}")

        # Blue vs Red
        blue_env.reset()
        blue_done = False
        blue_reward = 0

        while not blue_done:
            action = blue_agent.choose_action(blue_env.current_battle)
            _, reward, blue_done, _ = blue_env.step(action)
            blue_reward += reward

        # Check winner from blue's perspective
        if blue_env.current_battle.finished:
            if blue_reward > 0:  # Blue won
                blue_wins += 1
            elif blue_reward < 0:  # Red won
                red_wins += 1
            else:  # Draw
                draws += 1

    return {
        "blue_wins": blue_wins,
        "red_wins": red_wins,
        "draws": draws
    }


def run_self_play(n_iterations: int = 20,
                 battles_per_iteration: int = 500,
                 training_timesteps: int = 25000,
                 save_dir: str = "models") -> Dict[str, List[float]]:
    """
    Convenience function to run complete self-play training.

    Args:
        n_iterations: Number of self-play iterations
        battles_per_iteration: Battles per iteration
        training_timesteps: Training timesteps per iteration
        save_dir: Directory to save models

    Returns:
        Training metrics
    """

    # Create agents
    blue_agent = BlueAgent()
    red_agent = RedAgent()

    # Run self-play training
    metrics = self_play_training(
        blue_agent=blue_agent,
        red_agent=red_agent,
        n_iterations=n_iterations,
        battles_per_iteration=battles_per_iteration,
        training_timesteps=training_timesteps,
        save_dir=save_dir
    )

    return metrics
