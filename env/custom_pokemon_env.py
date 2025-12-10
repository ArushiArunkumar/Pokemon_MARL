"""
custom_pokemon_env.py

Gym wrapper around poke-env battles for MARL Pokemon training.

This implementation provides:
- Gym API (reset, step, render)
- StateEncoder.encode(battle) for observations
- RewardShaper.compute(battle) for rewards
- RL-controlled players that accept external actions
- Multi-agent battle simulation

Usage:
- Create env = CustomPokemonEnv(opponent=SomeAgent())
- env.reset() starts a new battle
- env.step(action) advances the battle
"""

from typing import Any, Dict, List, Optional, Tuple, Union
import gymnasium as gym
import numpy as np
from gymnasium import spaces
import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor
import threading

# Poke-env imports
from poke_env import Player, RandomPlayer, MaxBasePowerPlayer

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

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


class RLPlayer(Player):
    """
    A poke-env Player that can be controlled by an external RL agent.

    This player waits for actions from an external source instead of
    making decisions internally.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.pending_action = None
        self.action_ready = threading.Event()
        self.battle_started = False

    def choose_move(self, battle) -> BattleOrder:
        """
        Called by poke-env when it's this player's turn to act.
        Waits for external action to be set.
        """
        logger.debug(f"{self.player_id} waiting for action...")

        # Wait for action to be set externally
        self.action_ready.wait(timeout=30.0)  # 30 second timeout

        if self.action_ready.is_set():
            action = self.pending_action
            self.pending_action = None
            self.action_ready.clear()
            logger.debug(f"{self.player_id} executing action: {action}")
            return action
        else:
            # Timeout - choose random action
            logger.warning(f"{self.player_id} action timeout - choosing random")
            return self.choose_random_move(battle)

    def set_action(self, action: Union[BattleOrder, int, str]):
        """
        Set the next action for this player.
        Called externally by the RL environment.
        """
        self.pending_action = action
        self.action_ready.set()

    def choose_random_move(self, battle):
        """Fallback random action selection."""
        available_moves = [move for move in battle.available_moves if move]
        available_switches = [switch for switch in battle.available_switches if switch]

        if available_moves and np.random.random() < 0.8:  # 80% chance to move
            return BattleOrder(available_moves[np.random.randint(len(available_moves))])
        elif available_switches:
            return BattleOrder(available_switches[np.random.randint(len(available_switches))])
        else:
            return BattleOrder(available_moves[0] if available_moves else self.choose_default_move(battle))

    def choose_default_move(self, battle):
        """Last resort action."""
        if battle.available_moves:
            return BattleOrder(battle.available_moves[0])
        return BattleOrder("struggle")


class OpponentWrapperPlayer(Player):
    """
    Wrapper to make any agent compatible with poke-env Player interface.
    """

    def __init__(self, agent, **kwargs):
        super().__init__(**kwargs)
        self.agent = agent

    def choose_move(self, battle) -> BattleOrder:
        """
        Get action from the wrapped agent.
        """
        try:
            # Convert battle to action indices that the agent expects
            legal_actions = self._get_legal_action_indices(battle)
            action_idx = self.agent.choose_action(battle, legal_actions=legal_actions)

            # Convert action index back to BattleOrder
            return self._action_index_to_battle_order(action_idx, battle)
        except Exception as e:
            logger.exception(f"Opponent agent error: {e}")
            return self.choose_random_move(battle)

    def _get_legal_action_indices(self, battle):
        """Get legal action indices for current battle state."""
        legal_indices = []

        # Add move indices (0-3)
        available_moves = battle.available_moves
        for i in range(min(4, len(available_moves))):
            if available_moves[i] and available_moves[i].current_pp > 0:
                legal_indices.append(i)

        # Add switch indices (4-9)
        available_switches = battle.available_switches
        for i in range(min(6, len(available_switches))):
            if available_switches[i] and not available_switches[i].fainted:
                legal_indices.append(4 + i)

        return legal_indices if legal_indices else list(range(10))  # fallback

    def _action_index_to_battle_order(self, action_idx: int, battle):
        """Convert action index to BattleOrder."""
        if action_idx < 4:  # Move
            available_moves = battle.available_moves
            if action_idx < len(available_moves) and available_moves[action_idx]:
                return BattleOrder(available_moves[action_idx])
        else:  # Switch
            switch_idx = action_idx - 4
            available_switches = battle.available_switches
            if switch_idx < len(available_switches) and available_switches[switch_idx]:
                return BattleOrder(available_switches[switch_idx])

        # Fallback to random valid action
        return self.choose_random_move(battle)


class CustomPokemonEnv(gym.Env):
    """
    Gym environment wrapper for Pokemon battles using poke-env.

    This environment runs 1 Pokemon battle per episode, where the RL agent
    controls one player and faces an opponent agent.

    Args:
        opponent: Agent that controls the opposing player
        max_turns: Maximum turns before episode terminates
        mock: If True, runs without poke-env (for testing)
        battle_format: Pokemon battle format (default: "gen8randombattle")
    """

    metadata = {"render.modes": ["human"]}

    def __init__(self, opponent: Any, max_turns: int = 200, mock: bool = True,
                 battle_format: str = "gen8randombattle"):
        super().__init__()

        self.encoder = StateEncoder()
        self.reward_shaper = RewardShaper()

        # Action space: 4 moves + 6 switches
        self.num_moves = 4
        self.num_switches = 6
        self.action_space = spaces.Discrete(self.num_moves + self.num_switches)

        # Observation space from StateEncoder
        obs_dim = self.encoder.observation_size()
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32)

        # Episode parameters
        self.max_turns = int(max_turns)
        self.turn_count = 0
        self.mock = bool(mock)

        # Players (initialized after mock is set)
        self.rl_player = RLPlayer(battle_format=battle_format, start_listening=not self.mock)
        self.opponent = opponent
        self.battle_format = battle_format

        # Battle state
        self.current_battle = None
        self._last_info: Dict[str, Any] = {}
        self._last_reward = 0.0
        self._last_done = False

        # Threading for async battle handling
        self.executor = ThreadPoolExecutor(max_workers=1)

        logger.info(f"CustomPokemonEnv initialized (mock={self.mock}, format={battle_format})")

    # -------------------------
    # Gym API: reset, step, render
    # -------------------------
    def reset(self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Reset environment and start a fresh battle.

        Args:
            seed: Random seed for reproducibility
            options: Additional options for reset

        Returns:
            observation: Initial encoded observation
            info: Additional information
        """
        self.turn_count = 0
        self._last_info = {}
        self._last_reward = 0.0
        self._last_done = False

        if self.mock:
            # Mock mode for testing
            obs = np.zeros(self.observation_space.shape, dtype=np.float32)
            return obs, {}

        # Reset battle state
        self.current_battle = None

        # Create opponent player based on opponent type
        if hasattr(self.opponent, 'player'):  # If opponent is already a Player
            opponent_player = self.opponent.player
        elif isinstance(self.opponent, Player):
            opponent_player = self.opponent
        else:
            # Create a wrapper player for the opponent agent
            opponent_player = OpponentWrapperPlayer(self.opponent, battle_format=self.battle_format, start_listening=not self.mock)

        try:
            # Start battle between RL player and opponent
            logger.info("Starting new battle...")
            battle_result = asyncio.run(self._start_battle(opponent_player))

            if battle_result and hasattr(battle_result, 'battle'):
                self.current_battle = battle_result.battle
                obs = self.encoder.encode(self.current_battle)
                logger.info("Battle started successfully")
                return obs, {"battle_started": True}
            else:
                logger.error("Failed to start battle")
                obs = np.zeros(self.observation_space.shape, dtype=np.float32)
                return obs, {"error": "Failed to start battle"}

        except Exception as e:
            logger.exception(f"Error starting battle: {e}")
            obs = np.zeros(self.observation_space.shape, dtype=np.float32)
            return obs, {"error": str(e)}

    async def _start_battle(self, opponent_player):
        """Start a battle asynchronously."""
        try:
            # Use poke-env's battle_against method
            result = await self.rl_player.battle_against(opponent_player, n_battles=1)
            return result
        except Exception as e:
            logger.exception(f"Error in _start_battle: {e}")
            return None

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """
        Execute one step in the environment.

        Args:
            action: Action index (0-9: 0-3 moves, 4-9 switches)

        Returns:
            (obs, reward, terminated, truncated, info)
        """
        if self.mock:
            # Mock step for testing
            self.turn_count += 1
            obs = np.zeros(self.observation_space.shape, dtype=np.float32)
            reward = 0.0
            terminated = False  # Mock battles don't terminate
            truncated = self.turn_count >= self.max_turns
            info = {"mock": True, "turn": self.turn_count}
            return obs, reward, terminated, truncated, info

        if self.current_battle is None:
            raise RuntimeError("Environment.step called before reset() — call reset() to start a battle.")

        # Validate action
        legal_actions = self._get_legal_action_indices(self.current_battle)
        if action not in legal_actions:
            logger.debug(f"Illegal action {action}, using random legal action")
            action = np.random.choice(legal_actions) if legal_actions else 0

        # Convert action to BattleOrder
        battle_order = self._action_index_to_battle_order(action, self.current_battle)

        # Set action for RL player
        self.rl_player.set_action(battle_order)

        # The battle should automatically progress when both players have chosen
        # Wait a bit for battle to update
        import time
        time.sleep(0.1)

        # Check if battle is over
        terminated = self.current_battle.finished  # Battle naturally ended
        truncated = self.turn_count >= self.max_turns  # Hit turn limit

        # Compute reward and observation
        reward = self.reward_shaper.compute(self.current_battle, self._last_reward)
        obs = self.encoder.encode(self.current_battle)

        # Update counters
        self.turn_count += 1
        self._last_reward = reward
        self._last_done = terminated or truncated

        info = {
            "turn": self.turn_count,
            "battle_finished": self.current_battle.finished,
            "winner": getattr(self.current_battle, 'winner', None),
            "terminated": terminated,
            "truncated": truncated
        }

        return obs, reward, terminated, truncated, info

    def render(self, mode="human"):
        """
        Render the current battle state to stdout (or more advanced visualizations later).
        """
        if self.mock:
            print(f"[MOCK] Turn {self.turn_count}")
            return

        if self.current_battle is None:
            print("No active battle to render.")
            return

        # Try to print a useful summary. Exact attributes depend on poke-env Battle API.
        try:
            # Most poke-env Battle objects have string representation and attributes like last_active_pokemon
            print("=== Battle Render ===")
            # If your Battle has .active_pokemon and .opponent_active_pokemon:
            if hasattr(self.current_battle, "active_pokemon"):
                print("Your active:", getattr(self.current_battle, "active_pokemon", None))
                print("Opp active:", getattr(self.current_battle, "opponent_active_pokemon", None))
            else:
                # Fallback to generic repr
                print(repr(self.current_battle))
        except Exception as e:
            print("Render error:", e)

    # -------------------------
    # Helper / adapter methods
    # -------------------------
    def _action_index_to_battle_order(self, action: int, battle):
        """
        Convert action index to poke-env BattleOrder.

        Args:
            action: Action index (0-3: moves, 4-9: switches)
            battle: Current battle state

        Returns:
            BattleOrder for poke-env
        """
        if action < self.num_moves:  # Move action
            available_moves = battle.available_moves
            if action < len(available_moves) and available_moves[action]:
                return BattleOrder(available_moves[action])
            else:
                # Fallback to first available move
                for move in available_moves:
                    if move and move.current_pp > 0:
                        return BattleOrder(move)

        else:  # Switch action
            switch_idx = action - self.num_moves
            available_switches = battle.available_switches
            if switch_idx < len(available_switches) and available_switches[switch_idx]:
                return BattleOrder(available_switches[switch_idx])
            else:
                # Fallback to first available switch
                for switch in available_switches:
                    if switch and not switch.fainted:
                        return BattleOrder(switch)

        # Ultimate fallback
        return BattleOrder(battle.available_moves[0] if battle.available_moves else "struggle")

    def _get_legal_action_indices(self, battle) -> list:
        """
        Return list of legal action indices for the current battle state.

        Returns:
            List of legal action indices (0-9)
        """
        legal_indices = []

        # Check available moves (indices 0-3)
        available_moves = battle.available_moves
        for i in range(min(self.num_moves, len(available_moves))):
            if available_moves[i] and available_moves[i].current_pp > 0:
                legal_indices.append(i)

        # Check available switches (indices 4-9)
        available_switches = battle.available_switches
        for i in range(min(self.num_switches, len(available_switches))):
            if available_switches[i] and not available_switches[i].fainted:
                legal_indices.append(self.num_moves + i)

        # If no legal actions, allow all (fallback)
        return legal_indices if legal_indices else list(range(self.action_space.n))

    def close(self):
        """Clean up resources."""
        if hasattr(self, 'executor'):
            self.executor.shutdown(wait=True)
