"""
red_agent.py
-------------
Same as BlueAgent but for Red team.

Keeping two separate classes allows independent loading,
saving, and evaluation of both agents.
"""

class RedAgent:
    def __init__(self):
        self.model = None
