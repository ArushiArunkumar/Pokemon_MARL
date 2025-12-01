"""
custom_pokemon_env.py

Gym wrapper around poke-env battles.

This implementation is a robust, practical template:
- Implements Gym API (reset, step, render)
- Uses StateEncoder.encode(battle) to produce observations
- Uses RewardShaper.compute(battle) to compute reward
- Includes action mapping (move indices / switch indices) and an action mask helper
- Contains clearly marked sections where poke-env-specific integration must be added

Usage notes:
- Drop this file into env/ and import as `from env.custom_pokemon_env import CustomPokemonEnv`
- For initial development you can use the "mock mode" (no poke-env) by creating the env with mock=True.
- When you're ready to plug into your poke-env Player/Battle API, fill the two integration methods:
    - _start_new_battle()  -> should create a new battle instance and return it
    - _advance_battle(action_cmd, opponent_cmd) -> should apply actions to the battle and progress the simulation

I intentionally left the poke-env calls as small, easy-to-find TODO blocks so you can adapt to your installed poke-env (0.4.x).
"""

from typing import Any, Dict, List, Optional, Tuple
import gym
import numpy as np
from gym import spaces
import time
import logging

# Local project imports
from env.state_encoder import StateEncoder
from env.reward_shaping import RewardShaper

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


class CustomPokemonEnv(gym.Env):
    """
    Gym environment wrapper that runs 1 Pokémon battle per episode.

    Initialization:
        env = CustomPokemonEnv(opponent=SomeAgent(), max_turns=200, mock=False)

    - opponent: object implementing choose_action(battle) -> an action index or command
    - mock: if True, environment will not require poke-env and will return dummy observations (useful for unit testing)
    """

    metadata = {"render.modes": ["human"]}

    def __init__(self, opponent: Any, max_turns: int = 200, mock: bool = False):
        super().__init__()

        self.encoder = StateEncoder()
        self.reward_shaper = RewardShaper()

        # Action space design:
        # - indices 0..3 => moves 0..3
        # - indices 4..9 => switches 0..5  (switch indices are relative to team slots 0..5)
        # You can change this if you prefer a different mapping.
        self.num_moves = 4
        self.num_switches = 6
        self.action_space = spaces.Discrete(self.num_moves + self.num_switches)

        # Observation space is the vector from StateEncoder
        obs_dim = self.encoder.observation_size()
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32)

        # Opponent is any object with a .choose_action(battle, legal_actions) method (see baseline_agents.py)
        self.opponent = opponent

        self.max_turns = int(max_turns)
        self.turn_count = 0

        # poke-env battle holder (type depends on poke-env)
        self.current_battle = None

        # mock mode (no poke-env) for unit testing
        self.mock = bool(mock)

        # Last info recorded (for debugging / render)
        self._last_info: Dict[str, Any] = {}

        # If you want to use stochastic opponents from a pool, you can update self.opponent on the fly
        # Example: self.opponent = random.choice(opponent_pool)
        logger.info("CustomPokemonEnv initialized (mock=%s)", self.mock)

    # -------------------------
    # Gym API: reset, step, render
    # -------------------------
    def reset(self) -> np.ndarray:
        """
        Reset environment and start a fresh battle.

        Returns:
            obs (np.ndarray): initial encoded observation
        """
        self.turn_count = 0
        self._last_info = {}

        if self.mock:
            # return a zeros vector so training infrastructure can be tested without poke-env
            return np.zeros(self.observation_space.shape, dtype=np.float32)

        # === POKE-ENV INTEGRATION: start a new battle and assign to self.current_battle ===
        # TODO: Replace the following placeholder with the correct poke-env API for starting a battle.
        # Typical approach with poke-env 0.4.x:
        #   - create two Player objects (one for learner, one for opponent)
        #   - call player1.battle_against(player2, n_battles=1) OR use play_against/similar
        #   - to integrate with Gym you will likely want to run the battle step-by-step:
        #       - create the poke-env Battle object (or player) and keep it in self.current_battle
        #       - return encoder.encode(self.current_battle) as initial obs
        #
        # For now we leave a NotImplementedError to remind you to plug this in.
        # Example pseudo-call (NOT guaranteed to exist in your exact version):
        # self.current_battle = poke_env_player.start_battle()
        #
        # After plugging this in, return: obs = self.encoder.encode(self.current_battle)
        #
        # If you're unsure which exact poke-env function to call:
        #  - Inspect `poke_env.player.player.Player` in your venv:
        #      python -c "import inspect, poke_env; import poke_env.player.player as P; print(inspect.getsource(P.Player))"
        raise NotImplementedError(
            "Please implement _start_new_battle() using your installed poke-env version. See file comments for guidance."
        )

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict[str, Any]]:
        """
        Execute one step in the environment.

        The intended semantics:
         - RL agent chooses `action` (int)
         - Convert to an action command (e.g., "move 1" or "switch 2")
         - Query opponent for its action (opponent.choose_action(battle, legal_actions))
         - Apply both actions to the poke-env battle and advance until next decision point
         - Compute reward, done, info, and return encoded observation

        Note: poke-env battle progression may produce multiple internal events per RL step;
        the wrapper should advance the battle until the next decision point for the RL player.
        """
        if self.mock:
            # Simple mock step for unit tests
            self.turn_count += 1
            obs = np.zeros(self.observation_space.shape, dtype=np.float32)
            reward = 0.0
            done = self.turn_count >= self.max_turns
            info = {"mock": True, "turn": self.turn_count}
            return obs, reward, done, info

        if self.current_battle is None:
            raise RuntimeError("Environment.step called before reset() — call reset() to start a battle.")

        # convert action index to a command understood by poke-env / your opponent
        action_cmd = self._action_to_command(action)

        # Determine legal actions for the current battle and agent
        legal_actions = self._get_legal_action_indices(self.current_battle)

        # If chosen action is illegal, handle it (option A: map to a random legal action; option B: penalize)
        if action not in legal_actions:
            logger.debug("Chosen action %s is illegal. Mapping to a random legal action.", action)
            action = int(np.random.choice(list(legal_actions)))
            action_cmd = self._action_to_command(action)

        # Ask opponent for its action. Opponent must implement choose_action(battle, legal_indices) -> int or command
        opponent_action = None
        try:
            opponent_action = self.opponent.choose_action(self.current_battle, legal_actions=self._get_legal_action_indices_for_opponent())
        except Exception as e:
            logger.exception("Opponent choose_action failed: %s", e)
            # fallback to a random legal action for opponent
            opponent_action = int(np.random.choice(list(self._get_legal_action_indices_for_opponent())))

        # === POKE-ENV INTEGRATION: apply actions to the battle and advance simulation ===
        # TODO: Replace the following placeholder with the correct poke-env calls to apply both actions and advance the battle.
        # Typical steps (pseudo-code):
        #   - translate action_cmd/opponent_action -> poke-env move/switch commands
        #   - apply them to the battle (e.g., battle.apply_move(player_id, move_id) or similar)
        #   - advance the battle until the next decision for the RL player OR until battle ends
        #   - update self.current_battle accordingly
        #
        # Example pseudo-call (replace with real API):
        # self._apply_commands_and_advance(action_cmd, opponent_action)
        #
        # After this, compute:
        # obs = self.encoder.encode(self.current_battle)
        # reward = self.reward_shaper.compute(self.current_battle)
        # done = self.current_battle.over or (self.turn_count >= self.max_turns)
        #
        # Return (obs, reward, done, info)
        raise NotImplementedError(
            "Please implement action application and battle advancement using poke-env. See code comments for guidance."
        )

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
    def _action_to_command(self, action: int) -> Dict[str, Any]:
        """
        Convert integer action into a small JSON-like command for your battle driver.

        Returns:
            {'type': 'move', 'move_index': i} or {'type': 'switch', 'switch_index': i}
        """
        if action < self.num_moves:
            return {"type": "move", "move_index": int(action)}
        else:
            return {"type": "switch", "switch_index": int(action - self.num_moves)}

    def _get_legal_action_indices(self, battle) -> set:
        """
        Return a set of legal action indices for the RL-controlled player in the current battle.

        NOTE: The exact way to extract legal moves from the poke-env Battle depends on the version.
        Typical approach:
          - Inspect battle.available_moves or battle.active_pokemon.moves (with remaining PP)
          - For switches, identify team slots with non-fainted mons different from active slot.

        For now, we implement a conservative heuristic:
          - allow moves 0..(num_moves-1)
          - allow switches 0..(num_switches-1)
        Replace with real legal-checking code for better learning.
        """
        # conservative: allow everything (user should replace with real legal mask)
        return set(range(self.action_space.n))

    def _get_legal_action_indices_for_opponent(self) -> set:
        """
        Return legal action indices for the opponent.
        For now, assume opponent has the same action space layout.
        """
        return set(range(self.action_space.n))

    # -------------------------
    # Utility methods for integrating with poke-env
    # -------------------------
    # The following functions are illustrative; implement them using the
    # poke-env API available in your environment (v0.4.x).
    def _start_new_battle(self):
        """
        Replace this with code that uses poke-env Player(s) to create/start a battle,
        and return the battle object that your StateEncoder expects.

        Example sketch (NOT exact code):
            from poke_env.player.player import Player
            from poke_env.player.random_player import RandomPlayer
            my_player = RLPlayer()   # subclass Player that can accept external actions
            opp = RandomPlayer()
            # start a single battle and return the battle object (cast to appropriate type)
            my_player.battle_against(opp, n_battles=1)
            # You will need to capture the Battle object reference and store it in self.current_battle
        """
        raise NotImplementedError("_start_new_battle should be implemented with poke-env.")

    def _apply_commands_and_advance(self, my_cmd: Dict[str, Any], opp_cmd: Dict[str, Any]):
        """
        Apply the actions to the current battle and advance its state.

        The exact implementation depends on how you represent/drive the battle.
        If using a 'controller' Player that listens to external commands, this should:
            - send my_cmd to the player's queue
            - send opp_cmd to opponent's queue
            - advance the battle until next decision point or until battle ends
            - update self.current_battle
        """
        raise NotImplementedError("_apply_commands_and_advance should be implemented with poke-env.")
