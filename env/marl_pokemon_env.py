"""
marl_pokemon_env.py

Multi-Agent Reinforcement Learning environment for Pokemon battles.

This environment supports true MARL where two PPO agents battle each other
in self-play scenarios. Both agents learn simultaneously through their interactions.
"""

from typing import Any, Dict, List, Optional, Tuple, Union
import gymnasium as gym
import numpy as np
from gymnasium import spaces
import asyncio
import logging
import time
from concurrent.futures import ThreadPoolExecutor
import threading

# Poke-env imports
from poke_env import Player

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

# Local project imports
from env.state_encoder import StateEncoder
from env.reward_shaping import RewardShaper
from agents import BluePlayer, RedPlayer, RandomAgent

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


class MARLPokemonEnv(gym.Env):
    """
    Multi-Agent Pokemon battle environment for self-play training.

    This environment alternates between Blue and Red agents, allowing both
    to learn from battles against each other.
    """

    metadata = {"render.modes": ["human"]}

    def __init__(
        self,
        blue_agent=None,
        red_agent=None,
        battle_format: str = "gen9randombattle",
        max_turns: int = 200,
        mock: bool = False
    ):
        """
        Initialize MARL Pokemon environment.

        Args:
            blue_agent: Blue team agent (PPO agent)
            red_agent: Red team agent (PPO agent)
            battle_format: Pokemon battle format
            max_turns: Maximum turns per battle
            mock: Use mock mode for testing (no poke-env)
        """
        super().__init__()

        # Agents
        self.blue_agent = blue_agent
        self.red_agent = red_agent

        # Battle configuration
        self.battle_format = battle_format
        self.max_turns = max_turns
        self.mock = mock

        # State and reward components
        self.encoder = StateEncoder()
        self.reward_shaper = RewardShaper()

        # Action space: 0-3 moves, 4-9 switches
        self.num_moves = 4
        self.num_switches = 6
        self.action_space = spaces.Discrete(self.num_moves + self.num_switches)

        # Observation space from encoder
        obs_dim = self.encoder.observation_size()
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32)

        # Battle state
        self.current_battle = None
        self.blue_player = None
        self.red_player = None
        self.current_agent = 'blue'  # Alternates between 'blue' and 'red'
        self.turn_count = 0

        # Tracking
        self._last_info: Dict[str, Any] = {}
        self._blue_last_reward = 0.0
        self._red_last_reward = 0.0

        # Threading for async operations
        self.executor = ThreadPoolExecutor(max_workers=2)
        self.battle_lock = threading.Lock()

        # Initialize players
        self._setup_players()

        logger.info(f"MARLPokemonEnv initialized (mock={self.mock}, format={battle_format})")

    def _setup_players(self):
        """Set up Blue and Red players."""
        if not self.mock:
            # Create poke-env players
            self.blue_player = BluePlayer(
                agent=self.blue_agent,
                battle_format=self.battle_format,
                start_listening=False  # We'll manage battles manually
            )
            self.red_player = RedPlayer(
                agent=self.red_agent,
                battle_format=self.battle_format,
                start_listening=False
            )

    def reset(self, *, seed: Optional[int] = None, options: Optional[Dict] = None) -> Tuple[np.ndarray, Dict]:
        """
        Reset environment and start a new battle.

        Returns:
            observation: Current agent's encoded battle state
            info: Additional information
        """
        super().reset(seed=seed)

        self.turn_count = 0
        self.current_agent = 'blue'  # Blue always starts
        self._last_info = {}
        self._blue_last_reward = 0.0
        self._red_last_reward = 0.0

        if self.mock:
            # Mock mode for testing
            obs = np.zeros(self.observation_space.shape, dtype=np.float32)
            return obs, {}

        # Start new battle between Blue and Red
        try:
            logger.info("Starting MARL battle between Blue and Red...")
            battle_result = asyncio.run(self._start_marl_battle())

            if battle_result and hasattr(battle_result, 'battle'):
                self.current_battle = battle_result.battle
                # Get observation from current agent's perspective
                obs = self._get_current_agent_observation()
                logger.info("MARL battle started successfully")
                return obs, {"current_agent": self.current_agent}
            else:
                logger.error("Failed to start MARL battle")
                obs = np.zeros(self.observation_space.shape, dtype=np.float32)
                return obs, {"error": "Failed to start battle"}

        except Exception as e:
            logger.exception(f"Error starting MARL battle: {e}")
            obs = np.zeros(self.observation_space.shape, dtype=np.float32)
            return obs, {"error": str(e)}

    async def _start_marl_battle(self):
        """Start a battle between Blue and Red players."""
        try:
            # Use poke-env's battle_against method
            result = await self.blue_player.battle_against(self.red_player, n_battles=1)
            return result
        except Exception as e:
            logger.exception(f"Error in _start_marl_battle: {e}")
            return None

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """
        Execute one step in the MARL environment.

        Args:
            action: Action for current agent (0-9)

        Returns:
            observation: Next agent's encoded battle state
            reward: Reward for current agent
            terminated: Battle ended
            truncated: Turn limit reached
            info: Additional information
        """
        if self.mock:
            # Mock step for testing
            self.turn_count += 1
            obs = np.zeros(self.observation_space.shape, dtype=np.float32)
            reward = 0.0
            terminated = self.turn_count >= self.max_turns
            truncated = False
            info = {"mock": True, "turn": self.turn_count, "current_agent": self.current_agent}
            self._switch_agents()
            return obs, reward, terminated, truncated, info

        if self.current_battle is None:
            raise RuntimeError("Environment.step called before reset()")

        # Validate action
        legal_actions = self._get_legal_actions()
        if action not in legal_actions:
            logger.debug(f"Illegal action {action} for {self.current_agent}, using random legal")
            action = np.random.choice(legal_actions) if legal_actions else 0

        # Convert action to BattleOrder and execute
        battle_order = self._action_to_battle_order(action)
        self._execute_agent_action(battle_order)

        # Wait for battle to update
        time.sleep(0.1)

        # Check if battle ended
        terminated = self.current_battle.finished
        truncated = self.turn_count >= self.max_turns

        # Compute reward for current agent
        reward = self._compute_agent_reward()

        # Get next observation
        obs = self._get_current_agent_observation()

        # Prepare info
        info = {
            "turn": self.turn_count,
            "current_agent": self.current_agent,
            "battle_finished": terminated,
            "winner": getattr(self.current_battle, 'winner', None),
            "legal_actions": legal_actions
        }

        # Switch to next agent
        self._switch_agents()

        return obs, reward, terminated, truncated, info

    def _get_current_agent_observation(self) -> np.ndarray:
        """Get observation from current agent's perspective."""
        if self.current_battle is None:
            return np.zeros(self.observation_space.shape, dtype=np.float32)

        return self.encoder.encode(self.current_battle)

    def _execute_agent_action(self, battle_order):
        """Execute action for current agent."""
        if self.current_agent == 'blue':
            self.blue_player.set_action(battle_order)
        else:
            self.red_player.set_action(battle_order)

    def _compute_agent_reward(self) -> float:
        """Compute reward for current agent."""
        if self.current_battle is None:
            return 0.0

        reward = self.reward_shaper.compute(self.current_battle)

        # Store reward for tracking
        if self.current_agent == 'blue':
            final_reward = reward - self._blue_last_reward
            self._blue_last_reward = reward
        else:
            final_reward = reward - self._red_last_reward
            self._red_last_reward = reward

        return final_reward

    def _switch_agents(self):
        """Switch to the other agent."""
        self.current_agent = 'red' if self.current_agent == 'blue' else 'blue'
        self.turn_count += 1

    def _get_legal_actions(self) -> List[int]:
        """Get legal actions for current agent."""
        if self.current_battle is None:
            return list(range(self.action_space.n))

        legal_indices = []

        # Available moves (0-3)
        available_moves = self.current_battle.available_moves
        for i in range(min(self.num_moves, len(available_moves))):
            if available_moves[i] and available_moves[i].current_pp > 0:
                legal_indices.append(i)

        # Available switches (4-9)
        available_switches = self.current_battle.available_switches
        for i in range(min(self.num_switches, len(available_switches))):
            if available_switches[i] and not available_switches[i].fainted:
                legal_indices.append(self.num_moves + i)

        return legal_indices if legal_indices else list(range(self.action_space.n))

    def _action_to_battle_order(self, action: int):
        """Convert action index to BattleOrder."""
        if action < self.num_moves:
            # Move action
            available_moves = self.current_battle.available_moves
            if action < len(available_moves) and available_moves[action]:
                return BattleOrder(available_moves[action])
            else:
                # Fallback
                for move in available_moves:
                    if move and move.current_pp > 0:
                        return BattleOrder(move)
        else:
            # Switch action
            switch_idx = action - self.num_moves
            available_switches = self.current_battle.available_switches
            if switch_idx < len(available_switches) and available_switches[switch_idx]:
                return BattleOrder(available_switches[switch_idx])
            else:
                # Fallback
                for switch in available_switches:
                    if switch and not switch.fainted:
                        return BattleOrder(switch)

        # Ultimate fallback
        return BattleOrder(self.current_battle.available_moves[0] if self.current_battle.available_moves else "struggle")

    def render(self, mode="human"):
        """Render the current battle state."""
        if self.mock:
            print(f"[MOCK MARL] Turn {self.turn_count}, Current agent: {self.current_agent}")
            return

        if self.current_battle is None:
            print("No active battle to render.")
            return

        try:
            print(f"=== MARL Battle Render (Turn {self.turn_count}, Agent: {self.current_agent}) ===")
            if hasattr(self.current_battle, "active_pokemon"):
                print("Blue active:", getattr(self.current_battle, "active_pokemon", None))
                print("Red active:", getattr(self.current_battle, "opponent_active_pokemon", None))
            else:
                print(repr(self.current_battle))
        except Exception as e:
            print("Render error:", e)

    def close(self):
        """Clean up resources."""
        if hasattr(self, 'executor'):
            self.executor.shutdown(wait=True)
