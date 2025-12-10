#!/usr/bin/env python3
"""
demo.py
-------
Demonstration script for Pokemon MARL.

Shows trained agents battling each other and against baselines.
Includes visualization and commentary.

Usage:
    python demo.py --model-dir models --battles 5
"""

import argparse
import logging
import time
import os

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def main():
    parser = argparse.ArgumentParser(description="Demonstrate Pokemon MARL agents")
    parser.add_argument(
        "--model-dir", type=str, default="models",
        help="Directory containing trained models"
    )
    parser.add_argument(
        "--battles", type=int, default=3,
        help="Number of demonstration battles"
    )
    parser.add_argument(
        "--vs-baseline", action="store_true",
        help="Also demonstrate against baseline agents"
    )
    parser.add_argument(
        "--delay", type=float, default=1.0,
        help="Delay between battle steps (seconds)"
    )

    args = parser.parse_args()

    logger.info("Starting Pokemon MARL demonstration")

    try:
        # Import components
        from agents import BlueAgent, RedAgent, RandomAgent, MaxBasePowerAgent
        from env.custom_pokemon_env import CustomPokemonEnv

        # Load trained agents
        blue_path = os.path.join(args.model_dir, "blue_final")
        red_path = os.path.join(args.model_dir, "red_final")

        if os.path.exists(f"{blue_path}.zip"):
            blue_agent = BlueAgent(model_path=blue_path)
            logger.info("Loaded trained Blue agent")
        else:
            logger.warning("No trained Blue agent found, using untrained")
            blue_agent = BlueAgent()

        if os.path.exists(f"{red_path}.zip"):
            red_agent = RedAgent(model_path=red_path)
            logger.info("Loaded trained Red agent")
        else:
            logger.warning("No trained Red agent found, using untrained")
            red_agent = RedAgent()

        # Demonstration 1: Blue vs Red
        print("\n" + "="*60)
        print("POKEMON MARL DEMONSTRATION")
        print("="*60)
        print("Blue (PPO) vs Red (PPO)")
        print("="*60)

        for battle_num in range(args.battles):
            print(f"\n--- Battle {battle_num + 1} ---")
            run_demo_battle(blue_agent, red_agent, f"Blue_vs_Red_{battle_num}", args.delay)

        # Demonstration 2: vs Baselines
        if args.vs_baseline:
            print(f"\n{'='*60}")
            print("VS BASELINE AGENTS")
            print(f"{'='*60}")

            baselines = [
                ("Random", RandomAgent()),
                ("MaxBasePower", MaxBasePowerAgent())
            ]

            for baseline_name, baseline_agent in baselines:
                print(f"\n--- Blue vs {baseline_name} ---")
                for battle_num in range(args.battles):
                    print(f"\nBattle {battle_num + 1}:")
                    run_demo_battle(blue_agent, baseline_agent,
                                  f"Blue_vs_{baseline_name}_{battle_num}", args.delay)

    except Exception as e:
        logger.exception(f"Demonstration failed: {e}")
        return 1

    return 0

def run_demo_battle(agent_a, agent_b, battle_id: str, delay: float = 1.0):
    """Run a single demonstration battle with commentary."""
    try:
        # Create environment
        env = CustomPokemonEnv(opponent=agent_b, max_turns=50)  # Shorter for demo

        # Start battle
        obs = env.reset()
        done = False
        turn = 0
        total_reward = 0

        print(f"Starting battle: {battle_id}")

        while not done and turn < 20:  # Limit turns for demo
            turn += 1

            # Agent chooses action
            action = agent_a.choose_action(env.current_battle)

            # Execute action
            obs, reward, done, info = env.step(action)
            total_reward += reward

            # Show battle state
            if hasattr(env, 'render'):
                env.render()

            # Commentary
            if turn % 5 == 0 or done:
                status = "finished" if done else "ongoing"
                print(f"Turn {turn}: Reward={reward:.2f}, Total={total_reward:.2f}, Status={status}")

            if delay > 0:
                time.sleep(delay)

        # Final result
        winner = "Unknown"
        if env.current_battle and env.current_battle.finished:
            if hasattr(env.current_battle, 'winner'):
                winner = env.current_battle.winner or "Draw"
            else:
                winner = "Draw" if total_reward == 0 else ("Agent A" if total_reward > 0 else "Opponent")

        print(f"Battle {battle_id} completed: Winner={winner}, Total Reward={total_reward:.2f}")

        env.close()

    except Exception as e:
        logger.exception(f"Error in demo battle {battle_id}: {e}")

if __name__ == "__main__":
    exit(main())
