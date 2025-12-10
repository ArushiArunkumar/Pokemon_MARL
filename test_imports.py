#!/usr/bin/env python3
"""
test_imports.py
---------------
Test script to check poke-env imports and versions.
"""

import sys

def test_import(module_path, class_name):
    """Test importing a class from a module path."""
    try:
        module = __import__(module_path, fromlist=[class_name])
        cls = getattr(module, class_name)
        print(f"✅ {module_path}.{class_name} - SUCCESS")
        return True
    except ImportError as e:
        print(f"❌ {module_path}.{class_name} - FAILED: {e}")
        return False

def main():
    print("Testing poke-env imports...")
    print("=" * 50)

    # Check poke-env version
    try:
        import poke_env
        print(f"poke-env version info: {getattr(poke_env, '__version__', 'unknown')}")
        print(f"Available in poke_env: {dir(poke_env)}")
    except ImportError as e:
        print(f"❌ Cannot import poke_env: {e}")
        return 1

    print("\nTesting BattleOrder imports:")
    test_import("poke_env.player.battle_order", "BattleOrder")
    test_import("poke_env.environment", "BattleOrder")
    test_import("poke_env", "BattleOrder")

    print("\nTesting other battle classes:")
    test_import("poke_env.environment.singles_env", "DefaultBattleOrder")
    test_import("poke_env.environment.singles_env", "ForfeitBattleOrder")
    test_import("poke_env.environment", "DefaultBattleOrder")
    test_import("poke_env.environment", "ForfeitBattleOrder")

    print("\nTesting Pokemon/Move classes:")
    test_import("poke_env.battle.pokemon", "Pokemon")
    test_import("poke_env.battle.move", "Move")
    test_import("poke_env.environment", "Pokemon")
    test_import("poke_env.environment", "Move")

    print("\nTesting Player classes:")
    test_import("poke_env", "Player")
    test_import("poke_env", "RandomPlayer")
    test_import("poke_env", "MaxBasePowerPlayer")

    return 0

if __name__ == "__main__":
    sys.exit(main())
