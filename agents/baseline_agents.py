"""
baseline_agents.py
------------------
Contains simple baseline agents:

- RandomAgent        → chooses random legal action
- MaxBasePowerAgent  → chooses strongest move
- RuleBasedAgent     → (optional) your own heuristics

These help evaluate how good your trained agents are.
"""

import random


class RandomAgent:
    """Chooses random legal action."""

    def choose_action(self, battle):
        # Placeholder: later we will inspect battle.legal_moves.
        return random.randint(0, 9)


class MaxBasePowerAgent:
    """Chooses the move with the highest base power."""

    def choose_action(self, battle):
        # Placeholder for now — real version will inspect battle.active_pokemon
        return random.randint(0, 3)  # move indices only (0–3)
