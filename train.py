#!/usr/bin/env python3
"""
train.py
--------
Main training script for Pokemon MARL.

This script runs the complete self-play training pipeline:
1. Initializes Blue and Red agents
2. Runs self-play training loop
3. Saves models and logs progress
4. Evaluates against baselines

Usage:
    python train.py --iterations 50 --battles 500 --timesteps 25000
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
    parser = argparse.ArgumentParser(description="Train Pokemon MARL agents")
    parser.add_argument(
        "--iterations", type=int, default=20,
        help="Number of self-play iterations"
    )
    parser.add_argument(
        "--battles", type=int, default=500,
        help="Battles per iteration"
    )
    parser.add_argument(
        "--timesteps", type=int, default=25000,
        help="Training timesteps per iteration"
    )
    parser.add_argument(
        "--model-dir", type=str, default="models",
        help="Directory to save models"
    )
    parser.add_argument(
        "--log-dir", type=str, default="logs",
        help="Directory for training logs"
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="Resume training from existing models"
    )
    parser.add_argument(
        "--verbose", action="store_true",
        help="Enable verbose logging"
    )

    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    logger.info("Starting Pokemon MARL training")
    logger.info(f"Iterations: {args.iterations}")
    logger.info(f"Battles per iteration: {args.battles}")
    logger.info(f"Timesteps per iteration: {args.timesteps}")

    try:
        # Import training components
        from training.selfplay_loop import run_self_play
        from agents import BlueAgent, RedAgent

        # Create model directories
        Path(args.model_dir).mkdir(exist_ok=True)
        Path(args.log_dir).mkdir(exist_ok=True)

        # Initialize agents
        logger.info("Initializing agents...")
        if args.resume:
            # Try to load existing models
            blue_path = os.path.join(args.model_dir, "blue_final")
            red_path = os.path.join(args.model_dir, "red_final")

            blue_agent = BlueAgent(
                model_path=blue_path if os.path.exists(f"{blue_path}.zip") else None
            )
            red_agent = RedAgent(
                model_path=red_path if os.path.exists(f"{red_path}.zip") else None
            )
            logger.info("Resumed from existing models")
        else:
            blue_agent = BlueAgent()
            red_agent = RedAgent()
            logger.info("Created new agents")

        # Run self-play training
        logger.info("Starting self-play training...")
        metrics = run_self_play(
            n_iterations=args.iterations,
            battles_per_iteration=args.battles,
            training_timesteps=args.timesteps,
            save_dir=args.model_dir
        )

        # Log final results
        logger.info("Training completed!")
        logger.info("Final Elo ratings:")
        logger.info(".0f")
        logger.info(".0f")
        logger.info("Final win rates:")
        logger.info(".1%")
        logger.info(".1%")

        # Save training summary
        summary_path = os.path.join(args.log_dir, "training_summary.txt")
        with open(summary_path, 'w') as f:
            f.write("Pokemon MARL Training Summary\n")
            f.write("==============================\n\n")
            f.write(f"Iterations: {args.iterations}\n")
            f.write(f"Battles per iteration: {args.battles}\n")
            f.write(f"Timesteps per iteration: {args.timesteps}\n\n")
            f.write("Final Results:\n")
            f.write(".0f")
            f.write(".0f")
            f.write(".1%")
            f.write(".1%")

        logger.info(f"Training summary saved to {summary_path}")

    except Exception as e:
        logger.exception(f"Training failed: {e}")
        return 1

    return 0

if __name__ == "__main__":
    exit(main())
