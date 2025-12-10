"""
state_encoder.py
----------------
Encodes a poke-env Battle object into a fixed-length numeric vector.

The design focuses on:
- Stable dimensions (≈ 350 dims)
- Symmetry between self/opponent
- Compact but informative features
- Fully deterministic output
"""

import numpy as np

# Try different import paths for Pokemon and Move classes
try:
    from poke_env.battle.pokemon import Pokemon
    from poke_env.battle.move import Move
except ImportError:
    try:
        from poke_env.environment import Pokemon, Move
    except ImportError:
        # Fallback - define as Any for type hints
        from typing import Any
        Pokemon = Any
        Move = Any


class StateEncoder:
    def __init__(self):
        # Final vector size (calculated by layout)
        self.size = 356

        # Pre-computed type index mapping (Gen 8/9 has 18 types)
        self.type_list = [
            "normal", "fire", "water", "electric", "grass", "ice",
            "fighting", "poison", "ground", "flying", "psychic", "bug",
            "rock", "ghost", "dragon", "dark", "steel", "fairy"
        ]
        self.type_to_idx = {t: i for i, t in enumerate(self.type_list)}

    def observation_size(self):
        return self.size

    # ----------------------------
    # Encoding helper methods
    # ----------------------------

    def encode_type(self, pokemon: Pokemon):
        """Encode a Pokémon's 1 or 2 types as a one-hot vector of length 18."""
        vec = np.zeros(18, dtype=np.float32)
        if pokemon is None or pokemon.types is None:
            return vec

        for t in pokemon.types:
            if t is None:
                continue
            idx = self.type_to_idx.get(t.name.lower(), None)
            if idx is not None:
                vec[idx] = 1.0
        return vec

    def encode_status(self, pokemon: Pokemon):
        """One-hot encode status: none/burn/paralysis/poison/sleep/freeze."""
        mapping = ["none", "brn", "par", "psn", "slp", "frz"]
        vec = np.zeros(len(mapping), dtype=np.float32)

        if pokemon is None or pokemon.status is None:
            vec[0] = 1.0
            return vec

        status = pokemon.status.name.lower()
        if status in ["brn"]:
            vec[1] = 1.0
        elif status in ["par"]:
            vec[2] = 1.0
        elif status in ["psn", "tox"]:
            vec[3] = 1.0
        elif status in ["slp"]:
            vec[4] = 1.0
        elif status in ["frz"]:
            vec[5] = 1.0
        else:
            vec[0] = 1.0

        return vec

    def encode_boosts(self, pokemon: Pokemon):
        """Encode boost levels for: atk, def, spa, spd, spe, accuracy, evasion."""
        stats = ["atk", "def", "spa", "spd", "spe", "accuracy", "evasion"]
        vec = np.zeros(len(stats), dtype=np.float32)

        if pokemon is None or pokemon.boosts is None:
            return vec

        for i, stat in enumerate(stats):
            vec[i] = pokemon.boosts.get(stat, 0) / 6.0  # normalize -6..+6 → -1..+1

        return vec

    def encode_active_moves(self, pokemon: Pokemon):
        """
        Encode 4 moves: power and priority only (2 dims per move).
        Total = 8 dims.
        """
        vec = np.zeros(8, dtype=np.float32)

        if pokemon is None:
            return vec

        moves = list(pokemon.moves.values())
        for i in range(min(4, len(moves))):
            move = moves[i]
            vec[i * 2 + 0] = (move.base_power or 0) / 200.0  # normalize
            vec[i * 2 + 1] = (move.priority or 0) / 3.0      # normalize

        return vec

    def encode_pokemon_active(self, pokemon: Pokemon):
        """Full encoding for active Pokémon = 40 dims."""
        if pokemon is None:
            return np.zeros(40, dtype=np.float32)

        hp = np.array([pokemon.current_hp_fraction], dtype=np.float32)

        return np.concatenate([
            hp,
            self.encode_status(pokemon),
            self.encode_boosts(pokemon),
            self.encode_type(pokemon),
            self.encode_active_moves(pokemon),
        ])

    def encode_pokemon_bench(self, pokemon: Pokemon):
        """Minimal encoding for bench Pokémon = 26 dims."""
        if pokemon is None:
            return np.zeros(26, dtype=np.float32)

        hp = np.array([pokemon.current_hp_fraction], dtype=np.float32)
        fainted = np.array([1.0 if pokemon.fainted else 0.0], dtype=np.float32)

        return np.concatenate([
            hp,
            self.encode_status(pokemon),
            self.encode_type(pokemon),
            fainted,
        ])

    def encode_hazards(self, side):
        """Encode hazards on one side: SR (1), Spikes (3), Toxic Spikes (2)."""
        vec = np.zeros(6, dtype=np.float32)
        if side is None:
            return vec

        vec[0] = 1.0 if side.stealth_rock else 0.0
        vec[1] = side.spikes / 3.0
        vec[2] = side.toxic_spikes / 2.0

        # The remaining dims reserved (for future hazards E.g. sticky web)
        return vec

    # ----------------------------
    # MAIN ENCODE
    # ----------------------------

    def encode(self, battle):
        if battle is None:
            return np.zeros(self.size, dtype=np.float32)

        # ------------------------------
        # 1. Active Pokémon (self + opponent)
        # ------------------------------
        self_active = self.encode_pokemon_active(battle.active_pokemon)
        opp_active = self.encode_pokemon_active(battle.opponent_active_pokemon)

        # ------------------------------
        # 2. Bench Pokémon (self + opponent)
        # Order is fixed to ensure stable encoding.
        # ------------------------------
        self_bench = []
        for mon in battle.team.values():
            if mon is battle.active_pokemon:
                continue
            self_bench.append(self.encode_pokemon_bench(mon))
        # pad to 5
        while len(self_bench) < 5:
            self_bench.append(np.zeros(26, dtype=np.float32))
        self_bench = np.concatenate(self_bench)

        opp_bench = []
        for mon in battle.opponent_team.values():
            if mon is battle.opponent_active_pokemon:
                continue
            opp_bench.append(self.encode_pokemon_bench(mon))
        while len(opp_bench) < 5:
            opp_bench.append(np.zeros(26, dtype=np.float32))
        opp_bench = np.concatenate(opp_bench)

        # ------------------------------
        # 3. Hazards
        # ------------------------------
        self_hazards = self.encode_hazards(battle.side_conditions)
        opp_hazards = self.encode_hazards(battle.opponent_side_conditions)

        # ------------------------------
        # 4. Global: turn, weather, terrain
        # ------------------------------
        turn = np.array([battle.turn / 100.0], dtype=np.float32)

        weather_map = ["none", "sunnyday", "raindance", "sandstorm", "hail"]
        weather_vec = np.zeros(len(weather_map), dtype=np.float32)
        if battle.weather:
            w = battle.weather.name.lower()
            for i, key in enumerate(weather_map):
                if key in w:
                    weather_vec[i] = 1.0

        terrain_map = ["none", "electric", "psychic", "grassy", "misty"]
        terrain_vec = np.zeros(len(terrain_map), dtype=np.float32)
        if battle.fields:
            t = str(battle.fields).lower()
            for i, key in enumerate(terrain_map):
                if key in t:
                    terrain_vec[i] = 1.0

        # ------------------------------
        # FINAL CONCAT
        # ------------------------------
        return np.concatenate([
            self_active,
            opp_active,
            self_bench,
            opp_bench,
            self_hazards,
            opp_hazards,
            turn,
            weather_vec,
            terrain_vec,
        ])
