# Pokemon MARL

## Multi-Agent Reinforcement Learning for Pokémon Battles

This project trains two Pokémon agents using PPO + self-play, inspired by AlphaZero-style co-evolution. The system creates competitive AI agents that improve by battling each other in Pokemon Showdown battles.

## Features

- **Complete MARL Pipeline**: Environment, agents, training, and evaluation
- **Self-Play Training**: Agents improve through competitive co-evolution
- **Elo Rating System**: Track agent performance over time
- **Multiple Agent Types**: PPO agents, rule-based baselines, random agents
- **Comprehensive Evaluation**: Tournaments and head-to-head matchups
- **Poke-Env Integration**: Real Pokemon battle simulation

## Quick Start

### Installation

```bash
# Install dependencies
pip install -r requirements.txt

# For development/testing with mock battles (no poke-env server needed)
python main.py test
```

### Training

```bash
# Run self-play training (20 iterations)
python main.py train --iterations 20

# Run longer training with more battles per iteration
python main.py train --iterations 50 --battles-per-iter 1000 --timesteps 50000
```

### Evaluation

```bash
# Evaluate trained agents vs baselines
python main.py evaluate --agent1 blue --agent2 random --battles 100

# Run tournament between all agents
python main.py tournament --battles 50
```

## Project Structure

```
├── main.py                 # Main training script with CLI
├── requirements.txt        # Python dependencies
├── env/                    # Environment components
│   ├── custom_pokemon_env.py    # Gym wrapper for poke-env
│   ├── state_encoder.py         # Battle state encoding (356 dims)
│   └── reward_shaping.py        # Reward computation
├── agents/                 # Agent implementations
│   ├── blue_agent.py       # PPO-controlled Blue team
│   ├── red_agent.py        # PPO-controlled Red team
│   └── baseline_agents.py  # Random, MaxPower, Rule-based agents
├── training/               # Training and evaluation
│   ├── ppo_training.py     # PPO training utilities
│   ├── selfplay_loop.py    # Self-play training loop
│   └── evaluate_agents.py  # Evaluation and Elo ratings
└── data/                   # Data and models
    └── elo_history.csv     # Elo rating history
```

## Usage Examples

### Basic Training
```bash
# Train for 10 iterations with default settings
python main.py train --iterations 10
```

### Custom Training
```bash
# Advanced training configuration
python main.py train \
    --iterations 30 \
    --battles-per-iter 800 \
    --timesteps 40000 \
    --save-dir my_models
```

### Loading Saved Models
```bash
# Continue training from saved models
python main.py train \
    --load-blue models/blue_iter_20 \
    --load-red models/red_iter_20 \
    --iterations 10
```

### Agent Evaluation
```bash
# Compare trained agent vs rule-based agent
python main.py evaluate \
    --agent1 blue \
    --agent2 rule \
    --model1 models/blue_final \
    --battles 100
```

### Tournament Mode
```bash
# Run tournament with custom models
python main.py tournament \
    --blue-model models/blue_final \
    --red-model models/red_final \
    --battles 50
```

## Configuration

### Environment Settings
- **Battle Format**: `gen8randombattle` (configurable in CustomPokemonEnv)
- **Max Turns**: 200 (prevents infinite battles)
- **Action Space**: 10 actions (4 moves + 6 switches)
- **Observation Space**: 356-dimensional state vector

### Training Parameters
- **PPO Network**: 256-256-128 units (policy & value)
- **Learning Rate**: 3e-4
- **Batch Size**: 64
- **Epochs**: 10 per update
- **Gamma**: 0.99
- **GAE Lambda**: 0.95

### Reward Structure
- **Damage**: ±0.01 per HP point
- **Faints**: +2.0 for enemy faint, -3.0 for own faint
- **Win/Loss**: ±10.0 for battle outcomes
- **Turn Penalty**: -0.01 per turn

## Results Tracking

The system automatically tracks:
- **Elo Ratings**: Updated after each evaluation
- **Win Rates**: Against opponents and baselines
- **Training Metrics**: Rewards, losses, policy updates

View current statistics:
```bash
python main.py stats
```

## Advanced Usage

### Custom Agent Development
Create new agents by extending the base agent classes:

```python
from agents import BlueAgent

class MyCustomAgent(BlueAgent):
    def choose_action(self, battle, legal_actions=None):
        # Your custom logic here
        return super().choose_action(battle, legal_actions)
```

### Environment Customization
Modify battle parameters in `env/custom_pokemon_env.py`:

```python
env = CustomPokemonEnv(
    opponent=my_agent,
    max_turns=300,
    battle_format="gen8ou"
)
```

## Troubleshooting

### Common Issues

1. **Import Errors**: Ensure all dependencies are installed
   ```bash
   pip install -r requirements.txt
   ```

2. **Poke-Env Connection**: For real battles, ensure Pokemon Showdown server is running

3. **Memory Issues**: Reduce batch size or model complexity for limited RAM

4. **Training Stalls**: Check reward function and action space validity

### Debug Mode
Enable verbose logging:
```bash
export PYTHONPATH=$PYTHONPATH:.
python -c "import logging; logging.basicConfig(level=logging.DEBUG)"
python main.py train --iterations 1
```

## Future Enhancements

- [ ] Curriculum learning (start with simple opponents)
- [ ] Multi-format support (OU, UU, etc.)
- [ ] Neural architecture search
- [ ] Opponent modeling
- [ ] Hierarchical action spaces
- [ ] Team building optimization

## Contributing

1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Ensure code passes linting
5. Submit a pull request

## License

This project is open source. See LICENSE file for details.  
