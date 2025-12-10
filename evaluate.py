#!/usr/bin/env python3
"""
evaluate.py
-----------
Evaluation script for trained Pokemon MARL agents.

Evaluates trained agents against:
- Each other (head-to-head)
- Baseline agents (Random, MaxBasePower)
- Tournament format

Usage:
    python evaluate.py --model-dir models --battles 100
"""

import argparse
import logging
import os
from pathlib import Path

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def main():
    parser = argparse.ArgumentParser(description="Evaluate Pokemon MARL agents")
    parser.add_argument(
        "--model-dir", type=str, default="models",
        help="Directory containing trained models"
    )
    parser.add_argument(
        "--battles", type=int, default=100,
        help="Number of battles per evaluation"
    )
    parser.add_argument(
        "--tournament", action="store_true",
        help="Run full tournament between all agents"
    )
    parser.add_argument(
        "--baselines", action="store_true",
        help="Evaluate against baseline agents"
    )
    parser.add_argument(
        "--output", type=str, default="evaluation_results.txt",
        help="Output file for results"
    )
    parser.add_argument(
        "--verbose", action="store_true",
        help="Enable verbose logging"
    )

    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    logger.info("Starting Pokemon MARL evaluation")

    try:
        # Import evaluation components
        from agents import BlueAgent, RedAgent, RandomAgent, MaxBasePowerAgent
        from training.evaluate_agents import (
            evaluate_matchup,
            run_tournament,
            evaluate_agent_vs_baselines,
            get_latest_elo_ratings
        )

        # Load trained agents
        blue_agent = BlueAgent(model_path=os.path.join(args.model_dir, "blue_final"))
        red_agent = RedAgent(model_path=os.path.join(args.model_dir, "red_final"))

        results = {}

        # Head-to-head evaluation
        logger.info("Running head-to-head evaluation...")
        blue_wins, red_wins, draws = evaluate_matchup(
            blue_agent, red_agent, args.battles
        )
        total_games = blue_wins + red_wins + draws
        results['head_to_head'] = {
            'blue_wins': blue_wins,
            'red_wins': red_wins,
            'draws': draws,
            'blue_win_rate': blue_wins / total_games if total_games > 0 else 0,
            'red_win_rate': red_wins / total_games if total_games > 0 else 0
        }

        # Baseline evaluation
        if args.baselines:
            logger.info("Evaluating against baselines...")

            baseline_agents = {
                'random': RandomAgent(),
                'max_base_power': MaxBasePowerAgent()
            }

            results['blue_vs_baselines'] = evaluate_agent_vs_baselines(
                blue_agent, baseline_agents, args.battles
            )

            results['red_vs_baselines'] = evaluate_agent_vs_baselines(
                red_agent, baseline_agents, args.battles
            )

        # Tournament evaluation
        if args.tournament:
            logger.info("Running tournament...")
            agents = {
                'blue': blue_agent,
                'red': red_agent,
                'random': RandomAgent(),
                'max_base_power': MaxBasePowerAgent()
            }

            results['tournament'] = run_tournament(agents, args.battles)

        # Get current Elo ratings
        try:
            elo_ratings = get_latest_elo_ratings("data/elo_history.csv")
            results['elo_ratings'] = elo_ratings
        except Exception as e:
            logger.warning(f"Could not load Elo ratings: {e}")
            results['elo_ratings'] = {'blue': 1500.0, 'red': 1500.0}

        # Print results
        print("\n" + "="*50)
        print("EVALUATION RESULTS")
        print("="*50)

        print(f"\nHead-to-Head ({total_games} games):")
        print(f"  Blue wins: {blue_wins} ({results['head_to_head']['blue_win_rate']:.1%})")
        print(f"  Red wins: {red_wins} ({results['head_to_head']['red_win_rate']:.1%})")
        print(f"  Draws: {draws}")

        print(f"\nCurrent Elo Ratings:")
        print(".0f")
        print(".0f")

        if args.baselines:
            print(f"\nBaseline Performance:")
            print(f"Blue vs Random: {results['blue_vs_baselines']['random']:.1%}")
            print(f"Blue vs MaxBasePower: {results['blue_vs_baselines']['max_base_power']:.1%}")
            print(f"Red vs Random: {results['red_vs_baselines']['random']:.1%}")
            print(f"Red vs MaxBasePower: {results['red_vs_baselines']['max_base_power']:.1%}")

        if args.tournament:
            print(f"\nTournament Results:")
            for agent_a, opponents in results['tournament'].items():
                for agent_b, win_rate in opponents.items():
                    print(f"  {agent_a} vs {agent_b}: {win_rate:.1%}")

        # Save results to file
        with open(args.output, 'w') as f:
            f.write("Pokemon MARL Evaluation Results\n")
            f.write("================================\n\n")

            f.write(f"Head-to-Head ({total_games} games):\n")
            f.write(f"  Blue: {blue_wins} wins ({results['head_to_head']['blue_win_rate']:.1%})\n")
            f.write(f"  Red: {red_wins} wins ({results['head_to_head']['red_win_rate']:.1%})\n")
            f.write(f"  Draws: {draws}\n\n")

            f.write("Elo Ratings:\n")
            f.write(".0f")
            f.write(".0f")

            if args.baselines:
                f.write("\n\nBaseline Performance:\n")
                for baseline, win_rate in results['blue_vs_baselines'].items():
                    f.write(f"  Blue vs {baseline}: {win_rate:.1%}\n")
                for baseline, win_rate in results['red_vs_baselines'].items():
                    f.write(f"  Red vs {baseline}: {win_rate:.1%}\n")

            if args.tournament:
                f.write("\n\nTournament Results:\n")
                for agent_a, opponents in results['tournament'].items():
                    for agent_b, win_rate in opponents.items():
                        f.write(f"  {agent_a} vs {agent_b}: {win_rate:.1%}\n")

        logger.info(f"Results saved to {args.output}")

    except Exception as e:
        logger.exception(f"Evaluation failed: {e}")
        return 1

    return 0

if __name__ == "__main__":
    exit(main())
