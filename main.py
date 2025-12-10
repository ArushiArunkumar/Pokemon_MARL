#!/usr/bin/env python3
"""
main.py
--------
Main script for Pokemon MARL training.

Provides command-line interface for:
- Training agents with self-play
- Evaluating agents
- Running tournaments
- Loading/saving models
"""

import argparse
import logging
import os
import sys
from typing import Optional

# Add current directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from agents import BlueAgent, RedAgent, RandomAgent, MaxBasePowerAgent, RuleBasedAgent
from env.custom_pokemon_env import CustomPokemonEnv
from training.selfplay_loop import run_self_play
from training.evaluate_agents import (
    evaluate_matchup, run_tournament, evaluate_agent_vs_baselines,
    get_latest_elo_ratings
)
from training.ppo_training import train_ppo_on_env, evaluate_ppo_model

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Pokemon MARL Training System")
    subparsers = parser.add_subparsers(dest='command', help='Available commands')

    # Self-play training command
    train_parser = subparsers.add_parser('train', help='Run self-play training')
    train_parser.add_argument('--iterations', type=int, default=20,
                             help='Number of self-play iterations')
    train_parser.add_argument('--battles-per-iter', type=int, default=500,
                             help='Battles per iteration')
    train_parser.add_argument('--timesteps', type=int, default=25000,
                             help='Training timesteps per iteration')
    train_parser.add_argument('--save-dir', type=str, default='models',
                             help='Directory to save models')
    train_parser.add_argument('--load-blue', type=str, default=None,
                             help='Path to load blue agent model')
    train_parser.add_argument('--load-red', type=str, default=None,
                             help='Path to load red agent model')

    # Evaluate command
    eval_parser = subparsers.add_parser('evaluate', help='Evaluate agents')
    eval_parser.add_argument('--agent1', type=str, required=True,
                            help='First agent (blue/red/random/maxpower/rule)')
    eval_parser.add_argument('--agent2', type=str, required=True,
                            help='Second agent (blue/red/random/maxpower/rule)')
    eval_parser.add_argument('--battles', type=int, default=50,
                            help='Number of evaluation battles')
    eval_parser.add_argument('--model1', type=str, default=None,
                            help='Model path for agent1')
    eval_parser.add_argument('--model2', type=str, default=None,
                            help='Model path for agent2')

    # Tournament command
    tournament_parser = subparsers.add_parser('tournament', help='Run tournament')
    tournament_parser.add_argument('--battles', type=int, default=30,
                                  help='Battles per matchup')
    tournament_parser.add_argument('--blue-model', type=str, default=None,
                                  help='Blue agent model path')
    tournament_parser.add_argument('--red-model', type=str, default=None,
                                  help='Red agent model path')

    # Quick test command
    test_parser = subparsers.add_parser('test', help='Run quick system test')
    test_parser.add_argument('--timesteps', type=int, default=5000,
                            help='Training timesteps for test')

    # Stats command
    stats_parser = subparsers.add_parser('stats', help='Show training statistics')

    args = parser.parse_args()

    if args.command == 'train':
        run_training(args)
    elif args.command == 'evaluate':
        run_evaluation(args)
    elif args.command == 'tournament':
        run_tournament_cmd(args)
    elif args.command == 'test':
        run_test(args)
    elif args.command == 'stats':
        show_stats()
    else:
        parser.print_help()


def run_training(args):
    """Run self-play training."""
    logger.info("Starting Pokemon MARL self-play training")
    logger.info(f"Iterations: {args.iterations}")
    logger.info(f"Battles per iteration: {args.battles_per_iter}")
    logger.info(f"Training timesteps: {args.timesteps}")

    # Create agents
    blue_agent = BlueAgent(model_path=args.load_blue)
    red_agent = RedAgent(model_path=args.load_red)

    # Run training
    try:
        metrics = run_self_play(
            n_iterations=args.iterations,
            battles_per_iteration=args.battles_per_iter,
            training_timesteps=args.timesteps,
            save_dir=args.save_dir
        )

        # Print final results
        final_blue_elo = metrics['blue_elo'][-1]
        final_red_elo = metrics['red_elo'][-1]
        final_blue_winrate = metrics['blue_win_rate'][-1]

        logger.info("Training completed!")
        logger.info(f"Final Blue Elo: {final_blue_elo:.0f}")
        logger.info(f"Final Red Elo: {final_red_elo:.0f}")
        logger.info(f"Final Blue win rate: {final_blue_winrate:.1%}")

    except Exception as e:
        logger.exception(f"Training failed: {e}")
        return 1

    return 0


def run_evaluation(args):
    """Run agent evaluation."""
    logger.info("Evaluating agents")

    # Create agents
    agent1 = create_agent(args.agent1, args.model1)
    agent2 = create_agent(args.agent2, args.model2)

    if agent1 is None or agent2 is None:
        logger.error("Failed to create agents")
        return 1

    # Run evaluation
    try:
        wins1, wins2, draws = evaluate_matchup(agent1, agent2, args.battles)

        win_rate1 = wins1 / (wins1 + wins2 + draws)
        win_rate2 = wins2 / (wins1 + wins2 + draws)

        logger.info("Evaluation results:")
        logger.info(f"{args.agent1} vs {args.agent2}: {wins1}W-{wins2}L-{draws}D")
        logger.info(f"{args.agent1} win rate: {win_rate1:.1%}")
        logger.info(f"{args.agent2} win rate: {win_rate2:.1%}")

    except Exception as e:
        logger.exception(f"Evaluation failed: {e}")
        return 1

    return 0


def run_tournament_cmd(args):
    """Run tournament between agents."""
    logger.info("Running tournament")

    # Create agents
    agents = {
        'blue': BlueAgent(model_path=args.blue_model),
        'red': RedAgent(model_path=args.red_model),
        'random': RandomAgent(),
        'maxpower': MaxBasePowerAgent(),
        'rule': RuleBasedAgent()
    }

    # Run tournament
    try:
        results = run_tournament(agents, args.battles)

        logger.info("Tournament results:")
        for agent_a, opponents in results.items():
            total_winrate = sum(opponents.values()) / len(opponents)
            logger.info(f"{agent_a}: {total_winrate:.1%} average win rate")

    except Exception as e:
        logger.exception(f"Tournament failed: {e}")
        return 1

    return 0


def run_test(args):
    """Run a quick system test."""
    logger.info("Running system test")

    try:
        # Create simple environment with random opponent
        opponent = RandomAgent()
        env = CustomPokemonEnv(opponent=opponent, max_turns=50)

        # Train a simple PPO model
        logger.info(f"Training PPO for {args.timesteps} timesteps")
        model = train_ppo_on_env(env, total_timesteps=args.timesteps)

        # Evaluate the model
        logger.info("Evaluating trained model")
        eval_results = evaluate_ppo_model(model, env, n_eval_episodes=5)

        logger.info("Test completed successfully!")
        logger.info(f"Mean reward: {eval_results['mean_reward']:.2f}")

    except Exception as e:
        logger.exception(f"Test failed: {e}")
        return 1

    return 0


def show_stats():
    """Show training statistics."""
    try:
        # Load latest Elo ratings
        elo_ratings = get_latest_elo_ratings("data/elo_history.csv")

        logger.info("Current Elo Ratings:")
        logger.info(f"Blue: {elo_ratings['blue']:.0f}")
        logger.info(f"Red: {elo_ratings['red']:.0f}")

        # Check for saved models
        models_dir = "models"
        if os.path.exists(models_dir):
            models = [f for f in os.listdir(models_dir) if f.endswith('.zip')]
            logger.info(f"Saved models: {len(models)}")
            for model in sorted(models):
                logger.info(f"  - {model}")
        else:
            logger.info("No saved models found")

    except Exception as e:
        logger.exception(f"Failed to show stats: {e}")
        return 1

    return 0


def create_agent(agent_type: str, model_path: Optional[str] = None):
    """Create an agent instance."""
    if agent_type == 'blue':
        return BlueAgent(model_path=model_path)
    elif agent_type == 'red':
        return RedAgent(model_path=model_path)
    elif agent_type == 'random':
        return RandomAgent()
    elif agent_type == 'maxpower':
        return MaxBasePowerAgent()
    elif agent_type == 'rule':
        return RuleBasedAgent()
    else:
        logger.error(f"Unknown agent type: {agent_type}")
        return None


if __name__ == "__main__":
    sys.exit(main())
