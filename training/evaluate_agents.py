"""
evaluate_agents.py
-------------------
Evaluation system for Pokemon MARL agents.

Provides:
- Head-to-head battle evaluation
- Round-robin tournaments
- Elo rating calculations
- Performance tracking and logging
"""

import os
import csv
import logging
import numpy as np
from typing import Dict, List, Tuple, Any
from concurrent.futures import ThreadPoolExecutor, as_completed

from env.custom_pokemon_env import CustomPokemonEnv

logger = logging.getLogger(__name__)


def evaluate_matchup(agent_a, agent_b, n_battles: int = 100,
                    max_turns: int = 200) -> Tuple[int, int, int]:
    """
    Evaluate two agents against each other.

    Args:
        agent_a: First agent
        agent_b: Second agent
        n_battles: Number of battles to run
        max_turns: Maximum turns per battle

    Returns:
        (agent_a_wins, agent_b_wins, draws)
    """
    logger.info(f"Evaluating matchup: {n_battles} battles")

    # Create environments for both perspectives
    env_a = CustomPokemonEnv(opponent=agent_b, max_turns=max_turns)
    env_b = CustomPokemonEnv(opponent=agent_a, max_turns=max_turns)

    a_wins = 0
    b_wins = 0
    draws = 0

    for i in range(n_battles):
        if (i + 1) % 20 == 0:
            logger.debug(f"Battle {i + 1}/{n_battles}")

        # Agent A goes first in odd battles, Agent B in even
        if i % 2 == 0:
            winner = _run_single_battle(env_a, agent_a, f"A_vs_B_{i}")
            if winner == "A":
                a_wins += 1
            elif winner == "B":
                b_wins += 1
            else:
                draws += 1
        else:
            winner = _run_single_battle(env_b, agent_b, f"B_vs_A_{i}")
            if winner == "B":
                b_wins += 1
            elif winner == "A":
                a_wins += 1
            else:
                draws += 1

    logger.info(f"Results: A {a_wins}W-{b_wins}L-{draws}D "
               f"({a_wins/n_battles:.1%} win rate for A)")

    return a_wins, b_wins, draws


def _run_single_battle(env: CustomPokemonEnv, agent, battle_id: str) -> str:
    """Run a single battle and return winner."""
    try:
        obs = env.reset()
        done = False
        total_reward = 0

        while not done:
            # Get action from agent
            action = agent.choose_action(env.current_battle)

            # Take step
            obs, reward, done, info = env.step(action)
            total_reward += reward

        # Determine winner
        if not env.current_battle.finished:
            return "draw"  # Timeout

        # Check final reward to determine winner
        if total_reward > 0:
            return "A"  # Current agent won
        elif total_reward < 0:
            return "B"  # Opponent won
        else:
            return "draw"

    except Exception as e:
        logger.exception(f"Error in battle {battle_id}: {e}")
        return "error"


def run_tournament(agents: Dict[str, Any], battles_per_matchup: int = 50,
                  max_workers: int = 4) -> Dict[str, Dict[str, float]]:
    """
    Run a round-robin tournament between all agents.

    Args:
        agents: Dictionary of {agent_name: agent_instance}
        battles_per_matchup: Battles per agent pair
        max_workers: Number of parallel workers

    Returns:
        Dictionary of win rates: {agent_a: {agent_b: win_rate}}
    """
    agent_names = list(agents.keys())
    results = {}

    logger.info(f"Running tournament with {len(agent_names)} agents")

    # Initialize results matrix
    for name in agent_names:
        results[name] = {}

    # Run all matchups
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = []

        for i, agent_a_name in enumerate(agent_names):
            for j, agent_b_name in enumerate(agent_names):
                if i != j:  # Don't play against self
                    future = executor.submit(
                        evaluate_matchup,
                        agents[agent_a_name],
                        agents[agent_b_name],
                        battles_per_matchup
                    )
                    futures.append((agent_a_name, agent_b_name, future))

        # Collect results
        for agent_a_name, agent_b_name, future in futures:
            try:
                a_wins, b_wins, draws = future.result()
                total_games = a_wins + b_wins + draws
                win_rate = a_wins / total_games if total_games > 0 else 0.0

                results[agent_a_name][agent_b_name] = win_rate

                logger.info(f"{agent_a_name} vs {agent_b_name}: "
                           f"{a_wins}W-{b_wins}L-{draws}D ({win_rate:.1%})")

            except Exception as e:
                logger.exception(f"Error evaluating {agent_a_name} vs {agent_b_name}: {e}")
                results[agent_a_name][agent_b_name] = 0.5  # Default to 50%

    return results


def update_elo_ratings(current_elo: Dict[str, float],
                      blue_wins: int, red_wins: int, draws: int,
                      history_file: str = "data/elo_history.csv",
                      k_factor: float = 32.0) -> Dict[str, float]:
    """
    Update Elo ratings based on match results.

    Args:
        current_elo: Current Elo ratings {"blue": rating, "red": rating}
        blue_wins: Number of blue wins
        red_wins: Number of red wins
        draws: Number of draws
        history_file: File to log Elo history
        k_factor: Elo K-factor for rating updates

    Returns:
        Updated Elo ratings
    """
    total_games = blue_wins + red_wins + draws

    if total_games == 0:
        return current_elo.copy()

    # Calculate actual scores (0-1)
    blue_score = (blue_wins + 0.5 * draws) / total_games
    red_score = (red_wins + 0.5 * draws) / total_games

    # Calculate expected scores using Elo formula
    blue_rating = current_elo["blue"]
    red_rating = current_elo["red"]

    blue_expected = 1 / (1 + 10 ** ((red_rating - blue_rating) / 400))
    red_expected = 1 / (1 + 10 ** ((blue_rating - red_rating) / 400))

    # Update ratings
    new_blue_rating = blue_rating + k_factor * (blue_score - blue_expected)
    new_red_rating = red_rating + k_factor * (red_score - red_expected)

    updated_elo = {
        "blue": new_blue_rating,
        "red": new_red_rating
    }

    # Log to history file
    _log_elo_history(history_file, updated_elo, blue_wins, red_wins, draws)

    logger.debug(".0f")

    return updated_elo


def _log_elo_history(history_file: str, elo_ratings: Dict[str, float],
                    blue_wins: int, red_wins: int, draws: int):
    """Log Elo ratings to CSV file."""
    try:
        # Ensure directory exists
        os.makedirs(os.path.dirname(history_file), exist_ok=True)

        # Check if file exists to determine if we need headers
        file_exists = os.path.exists(history_file)

        with open(history_file, 'a', newline='') as f:
            writer = csv.writer(f)

            # Write headers if file is new
            if not file_exists:
                writer.writerow(['blue_elo', 'red_elo', 'blue_wins', 'red_wins', 'draws'])

            # Write current ratings
            writer.writerow([
                f"{elo_ratings['blue']:.1f}",
                f"{elo_ratings['red']:.1f}",
                blue_wins,
                red_wins,
                draws
            ])

    except Exception as e:
        logger.exception(f"Error logging Elo history: {e}")


def load_elo_history(history_file: str) -> List[Dict[str, Any]]:
    """Load Elo history from CSV file."""
    if not os.path.exists(history_file):
        return []

    history = []
    try:
        with open(history_file, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                history.append({
                    'blue_elo': float(row['blue_elo']),
                    'red_elo': float(row['red_elo']),
                    'blue_wins': int(row['blue_wins']),
                    'red_wins': int(row['red_wins']),
                    'draws': int(row['draws'])
                })
    except Exception as e:
        logger.exception(f"Error loading Elo history: {e}")

    return history


def get_latest_elo_ratings(history_file: str) -> Dict[str, float]:
    """Get the most recent Elo ratings from history."""
    history = load_elo_history(history_file)

    if not history:
        return {"blue": 1500.0, "red": 1500.0}

    latest = history[-1]
    return {
        "blue": latest['blue_elo'],
        "red": latest['red_elo']
    }


def evaluate_agent_vs_baselines(agent, baseline_agents: Dict[str, Any],
                              n_battles: int = 50) -> Dict[str, float]:
    """
    Evaluate an agent against baseline opponents.

    Args:
        agent: Agent to evaluate
        baseline_agents: Dictionary of {name: baseline_agent}
        n_battles: Battles per baseline

    Returns:
        Dictionary of win rates against each baseline
    """
    results = {}

    for baseline_name, baseline_agent in baseline_agents.items():
        logger.info(f"Evaluating against {baseline_name}")
        agent_wins, baseline_wins, draws = evaluate_matchup(
            agent, baseline_agent, n_battles
        )

        win_rate = agent_wins / (agent_wins + baseline_wins + draws)
        results[baseline_name] = win_rate

        logger.info(f"Win rate vs {baseline_name}: {win_rate:.1%}")

    return results
