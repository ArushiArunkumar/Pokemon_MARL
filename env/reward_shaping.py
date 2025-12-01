"""
reward_shaping.py
-----------------
This file defines how rewards are computed each turn.

Why do we need custom rewards?
- PPO learns MUCH faster with shaped rewards.
- Pokémon battles are sparse-reward environments (win/loss only).
- Reward shaping helps credit assignment.

We will fill actual logic later.
"""


class RewardShaper:
    def __init__(self):
        # Reward constants — will be used once actual shaping is implemented
        self.damage_scale = 0.1
        self.faint_reward = 1.0
        self.win_reward = 5.0
        self.loss_penalty = -5.0

    def compute(self, battle):
        """
        Compute reward for the current turn.

        For now return 0.0. The full logic will be added later.
        """
        return 0.0
