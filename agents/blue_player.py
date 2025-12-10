"""
blue_player.py
--------------
Poke-env Player class for Blue team that integrates with PPO agent.
"""

from typing import Optional, Union
import numpy as np
from poke_env.player import Player

# Import BattleOrder with fallbacks
try:
    from poke_env.player.battle_order import BattleOrder
except ImportError:
    try:
        from poke_env.environment import BattleOrder
    except ImportError:
        try:
            from poke_env import BattleOrder
        except ImportError:
            # Fallback - this should not happen with proper poke-env installation
            import logging
            logger = logging.getLogger(__name__)
            logger.error("Could not import BattleOrder from any location - poke-env may not be properly installed")
            raise ImportError("BattleOrder not found - check poke-env installation")

try:
    from poke_env.environment.singles_env import DefaultBattleOrder, ForfeitBattleOrder
except ImportError:
    try:
        from poke_env.environment import DefaultBattleOrder, ForfeitBattleOrder
    except ImportError:
        # Fallback - define as Any for type hints
        from typing import Any
        DefaultBattleOrder = Any
        ForfeitBattleOrder = Any
from .blue_agent import BlueAgent


class BluePlayer(Player):
    """
    Poke-env Player wrapper for Blue PPO agent.
    """

    def __init__(self, agent: Optional[BlueAgent] = None, **kwargs):
        super().__init__(**kwargs)
        self.agent = agent or BlueAgent()

    def choose_move(self, battle):
        """
        Choose a move by delegating to the PPO agent.
        """
        # Get legal actions for this battle
        legal_actions = self._get_legal_action_indices(battle)

        # Ask agent for action index
        action_idx = self.agent.choose_action(battle, legal_actions)

        # Convert to BattleOrder
        return self._action_index_to_battle_order(action_idx, battle)

    def _get_legal_action_indices(self, battle) -> list:
        """
        Get list of legal action indices for current battle state.
        """
        legal_indices = []

        # Add available moves (indices 0-3)
        for i, move in enumerate(battle.available_moves):
            if i < 4:  # Only first 4 moves
                legal_indices.append(i)

        # Add available switches (indices 4-9)
        for i, switch in enumerate(battle.available_switches):
            if i < 6:  # Only first 6 switches
                legal_indices.append(4 + i)

        return legal_indices if legal_indices else list(range(10))

    def _action_index_to_battle_order(self, action_idx: int, battle):
        """
        Convert action index to BattleOrder.
        """
        if action_idx < 4:
            # Move action
            available_moves = list(battle.available_moves)
            if action_idx < len(available_moves):
                return BattleOrder(available_moves[action_idx])
            else:
                # Fallback to first available move
                return BattleOrder(available_moves[0]) if available_moves else DefaultBattleOrder()
        else:
            # Switch action
            switch_idx = action_idx - 4
            available_switches = list(battle.available_switches)
            if switch_idx < len(available_switches):
                return BattleOrder(available_switches[switch_idx])
            else:
                # Fallback to first available switch
                return BattleOrder(available_switches[0]) if available_switches else DefaultBattleOrder()

    def set_agent(self, agent: BlueAgent):
        """Set the PPO agent."""
        self.agent = agent

    def get_agent(self) -> BlueAgent:
        """Get the PPO agent."""
        return self.agent
