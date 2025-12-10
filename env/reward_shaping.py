"""
reward_shaping.py
-----------------
Reward shaping for Pokemon battles.

Implements shaped rewards to accelerate learning:
- Damage dealt/received
- Pokemon fainted
- Win/loss outcomes
- Turn penalties to encourage efficiency
"""

import logging
logger = logging.getLogger(__name__)


class RewardShaper:
    """
    Computes rewards for Pokemon battle states.

    Reward components:
    - Damage: +damage_dealt * scale - damage_received * scale
    - Faints: +faint_reward for enemy faint, -faint_penalty for own faint
    - Win/Loss: Large rewards for battle outcomes
    - Turn penalty: Small penalty per turn to encourage efficiency
    """

    def __init__(self,
                 damage_scale: float = 0.01,
                 faint_reward: float = 2.0,
                 faint_penalty: float = -3.0,
                 win_reward: float = 10.0,
                 loss_penalty: float = -10.0,
                 turn_penalty: float = -0.01):
        self.damage_scale = damage_scale
        self.faint_reward = faint_reward
        self.faint_penalty = faint_penalty
        self.win_reward = win_reward
        self.loss_penalty = loss_penalty
        self.turn_penalty = turn_penalty

        # Track previous state for delta calculations
        self._reset_tracking()

    def _reset_tracking(self):
        """Reset state tracking for new battle."""
        self.prev_own_hp = {}
        self.prev_opp_hp = {}
        self.prev_battle_state = None

    def compute(self, battle, prev_reward: float = 0.0) -> float:
        """
        Compute reward for current battle state.

        Args:
            battle: Current poke-env battle object
            prev_reward: Previous reward (for delta calculation)

        Returns:
            Reward value for this step
        """
        if battle is None:
            return 0.0

        try:
            reward = 0.0

            # Initialize tracking if this is first call
            if self.prev_battle_state is None:
                self._reset_tracking()
                self._update_hp_tracking(battle)
                self.prev_battle_state = battle
                return self.turn_penalty  # Only turn penalty for first step

            # Damage rewards
            reward += self._compute_damage_reward(battle)

            # Faint rewards
            reward += self._compute_faint_reward(battle)

            # Win/loss rewards
            reward += self._compute_outcome_reward(battle)

            # Turn penalty
            reward += self.turn_penalty

            # Update tracking
            self._update_hp_tracking(battle)
            self.prev_battle_state = battle

            return reward

        except Exception as e:
            logger.exception(f"Error computing reward: {e}")
            return 0.0

    def _compute_damage_reward(self, battle) -> float:
        """Compute reward based on HP changes."""
        reward = 0.0

        try:
            # Track own team HP changes
            for mon_name, prev_hp in self.prev_own_hp.items():
                if mon_name in battle.team:
                    mon = battle.team[mon_name]
                    hp_change = mon.current_hp_fraction - prev_hp
                    reward += hp_change * self.damage_scale * 2  # Weight own HP more

            # Track opponent team HP changes
            for mon_name, prev_hp in self.prev_opp_hp.items():
                if mon_name in battle.opponent_team:
                    mon = battle.opponent_team[mon_name]
                    hp_change = prev_hp - mon.current_hp_fraction  # Positive when opponent loses HP
                    reward += hp_change * self.damage_scale

        except Exception as e:
            logger.debug(f"Error in damage reward: {e}")

        return reward

    def _compute_faint_reward(self, battle) -> float:
        """Compute reward for Pokemon fainting."""
        reward = 0.0

        try:
            # Check for opponent Pokemon fainted (reward)
            for mon_name, mon in battle.opponent_team.items():
                prev_fainted = self.prev_opp_hp.get(mon_name + "_fainted", False)
                if mon.fainted and not prev_fainted:
                    reward += self.faint_reward
                    logger.debug(f"Opponent Pokemon fainted: {mon_name}")

            # Check for own Pokemon fainted (penalty)
            for mon_name, mon in battle.team.items():
                prev_fainted = self.prev_own_hp.get(mon_name + "_fainted", False)
                if mon.fainted and not prev_fainted:
                    reward += self.faint_penalty
                    logger.debug(f"Own Pokemon fainted: {mon_name}")

        except Exception as e:
            logger.debug(f"Error in faint reward: {e}")

        return reward

    def _compute_outcome_reward(self, battle) -> float:
        """Compute reward for battle outcomes."""
        if not battle.finished:
            return 0.0

        try:
            if hasattr(battle, 'winner'):
                if battle.winner is None:
                    return 0.0  # Draw
                elif battle.winner == battle.player_id:
                    logger.info("Battle won!")
                    return self.win_reward
                else:
                    logger.info("Battle lost!")
                    return self.loss_penalty
        except Exception as e:
            logger.debug(f"Error in outcome reward: {e}")

        return 0.0

    def _update_hp_tracking(self, battle):
        """Update HP tracking dictionaries."""
        try:
            self.prev_own_hp = {}
            for mon_name, mon in battle.team.items():
                self.prev_own_hp[mon_name] = mon.current_hp_fraction
                self.prev_own_hp[mon_name + "_fainted"] = mon.fainted

            self.prev_opp_hp = {}
            for mon_name, mon in battle.opponent_team.items():
                self.prev_opp_hp[mon_name] = mon.current_hp_fraction
                self.prev_opp_hp[mon_name + "_fainted"] = mon.fainted
        except Exception as e:
            logger.debug(f"Error updating HP tracking: {e}")
