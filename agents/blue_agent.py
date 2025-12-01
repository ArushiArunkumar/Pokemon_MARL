"""
blue_agent.py
--------------
Will contain the RL-controlled agent (Blue team).

Why separate files for Blue and Red?
- In multi-agent self-play, each agent may evolve differently.
- Storing separately helps for checkpointing and co-evolution.
"""

class BlueAgent:
    def __init__(self):
        self.model = None  # the PPO model will be assigned later
