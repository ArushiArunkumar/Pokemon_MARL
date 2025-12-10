"""
blue_agent.py
--------------
Blue team RL agent for Pokemon MARL.

This agent uses PPO to make decisions in Pokemon battles.
"""

import numpy as np
from typing import List, Optional, Any
import logging

logger = logging.getLogger(__name__)


class BlueAgent:
    """
    PPO-controlled agent for Blue team in Pokemon battles.

    Integrates with stable-baselines3 PPO for decision making.
    """

    def __init__(self, model_path: Optional[str] = None):
        """
        Initialize Blue agent.

        Args:
            model_path: Path to saved PPO model (optional)
        """
        self.model = None
        self.model_path = model_path

        if model_path:
            self.load_model(model_path)

    def set_model(self, model):
        """Set the PPO model for this agent."""
        self.model = model

    def choose_action(self, battle, legal_actions: List[int] = None) -> int:
        """
        Choose an action given the current battle state.

        Args:
            battle: Current poke-env battle object
            legal_actions: List of legal action indices

        Returns:
            Action index (0-9)
        """
        if self.model is None:
            # No model loaded - use random action
            logger.warning("BlueAgent: No model loaded, using random action")
            return self._choose_random_action(legal_actions)

        try:
            # Get observation from battle
            from env.state_encoder import StateEncoder
            encoder = StateEncoder()
            obs = encoder.encode(battle)

            # Get action from model
            action, _ = self.model.predict(obs, deterministic=False)

            # Ensure action is valid
            action = int(action)
            if legal_actions and action not in legal_actions:
                logger.debug(f"Model chose illegal action {action}, using random legal")
                action = self._choose_random_action(legal_actions)

            return action

        except Exception as e:
            logger.exception(f"BlueAgent choose_action error: {e}")
            return self._choose_random_action(legal_actions)

    def _choose_random_action(self, legal_actions: List[int] = None) -> int:
        """Choose a random action, preferring legal ones."""
        if legal_actions:
            return np.random.choice(legal_actions)
        else:
            return np.random.randint(0, 10)  # 0-9 action space

    def load_model(self, model_path: str):
        """Load PPO model from file."""
        try:
            from stable_baselines3 import PPO
            self.model = PPO.load(model_path)
            logger.info(f"BlueAgent loaded model from {model_path}")
        except Exception as e:
            logger.exception(f"Failed to load BlueAgent model: {e}")
            self.model = None

    def save_model(self, model_path: str):
        """Save PPO model to file."""
        if self.model is None:
            logger.warning("BlueAgent: No model to save")
            return

        try:
            self.model.save(model_path)
            logger.info(f"BlueAgent saved model to {model_path}")
        except Exception as e:
            logger.exception(f"Failed to save BlueAgent model: {e}")
