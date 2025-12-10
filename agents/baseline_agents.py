"""
baseline_agents.py
------------------
Contains simple baseline agents for Pokemon battles:

- RandomAgent        → chooses random legal action
- MaxBasePowerAgent  → chooses strongest move
- RuleBasedAgent     → simple heuristics

These help evaluate how good your trained agents are.
"""

import random
import numpy as np
from typing import List
import logging

logger = logging.getLogger(__name__)


class RandomAgent:
    """Chooses random legal action."""

    def choose_action(self, battle, legal_actions: List[int] = None) -> int:
        """
        Choose a random legal action.

        Args:
            battle: Current battle state (unused for random)
            legal_actions: List of legal action indices

        Returns:
            Random action index
        """
        if legal_actions:
            return int(np.random.choice(legal_actions))
        else:
            return random.randint(0, 9)


class MaxBasePowerAgent:
    """Chooses the move with the highest base power."""

    def choose_action(self, battle, legal_actions: List[int] = None) -> int:
        """
        Choose the highest base power move available.

        Args:
            battle: Current battle state
            legal_actions: List of legal action indices

        Returns:
            Action index of strongest move
        """
        try:
            if not battle or not hasattr(battle, 'available_moves'):
                return self._fallback_action(legal_actions)

            # Get available moves with their base power
            move_powers = []
            valid_actions = []

            for i, move in enumerate(battle.available_moves[:4]):  # First 4 moves
                if move and move.current_pp > 0:
                    power = move.base_power or 0
                    move_powers.append((power, i))
                    valid_actions.append(i)

            if not move_powers:
                return self._fallback_action(legal_actions)

            # Choose move with highest power
            move_powers.sort(reverse=True)
            best_action = move_powers[0][1]

            # Ensure it's legal
            if legal_actions and best_action not in legal_actions:
                # Find best legal action
                for power, action in move_powers:
                    if action in legal_actions:
                        best_action = action
                        break
                else:
                    return self._fallback_action(legal_actions)

            return best_action

        except Exception as e:
            logger.debug(f"MaxBasePowerAgent error: {e}")
            return self._fallback_action(legal_actions)

    def _fallback_action(self, legal_actions: List[int] = None) -> int:
        """Fallback to random valid action."""
        if legal_actions:
            return int(np.random.choice(legal_actions))
        else:
            return random.randint(0, 3)  # Move indices only


class RuleBasedAgent:
    """Simple rule-based agent with basic heuristics."""

    def choose_action(self, battle, legal_actions: List[int] = None) -> int:
        """
        Choose action using simple rules:
        1. If can KO opponent, do it
        2. If low HP, switch if possible
        3. Otherwise, use strongest move

        Args:
            battle: Current battle state
            legal_actions: List of legal action indices

        Returns:
            Action index based on rules
        """
        try:
            if not battle or not hasattr(battle, 'available_moves'):
                return RandomAgent().choose_action(battle, legal_actions)

            # Check if we can KO with any move
            if battle.opponent_active_pokemon:
                opp_hp = battle.opponent_active_pokemon.current_hp_fraction
                for i, move in enumerate(battle.available_moves[:4]):
                    if (move and move.current_pp > 0 and
                        i in (legal_actions or list(range(10)))):
                        # Rough KO calculation
                        if move.base_power and move.base_power >= 80 and opp_hp < 0.3:
                            return i

            # Check if our Pokemon is low HP (< 30%)
            if battle.active_pokemon and battle.active_pokemon.current_hp_fraction < 0.3:
                # Try to switch to a healthy Pokemon
                switch_actions = [i for i in (legal_actions or list(range(10)))
                                if i >= 4 and i < 10]  # Switch actions
                if switch_actions:
                    return int(np.random.choice(switch_actions))

            # Default to max base power
            return MaxBasePowerAgent().choose_action(battle, legal_actions)

        except Exception as e:
            logger.debug(f"RuleBasedAgent error: {e}")
            return RandomAgent().choose_action(battle, legal_actions)
