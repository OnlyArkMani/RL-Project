# Frozen Lake Reinforcement Learning - Assignment 4

## Project Overview

This project implements a Q-Learning algorithm to solve the FrozenLake-v1 environment from Gymnasium. The agent learns to navigate from the start position to the goal while avoiding holes, treating it as a continuous learning problem.

## Author Information

**Author:** Ark Mani 
**Date:** January 2026

## Project Structure

```
Ass4-[Author]-code/
│
├── frozen_lake_agent.py      # Main Q-Learning agent implementation
├── train_agent.py             # Training script for standard environments
├── evaluate_agent.py          # Evaluation and performance measurement
├── requirements.txt           # Python dependencies
├── README.md                  # This file
│
├── models/                    # Saved trained models (created after training)
│   ├── frozen_lake_4x4.pkl
│   └── frozen_lake_8x8.pkl
│
└── results/                   # Training results and plots (created after training)
    └── learning_curves.png
```

## Algorithm Description

### Q-Learning Implementation

The solution uses **Q-Learning with epsilon-greedy exploration**:

- **Q-Learning Update Rule**: Q(s,a) ← Q(s,a) + α[r + γ·max(Q(s',a')) - Q(s,a)]
- **Epsilon-Greedy Policy**: Balances exploration and exploitation
- **Adaptive Learning**: Epsilon decays over time to shift from exploration to exploitation

### Key Features

1. **Continuous Learning**: State resets to start after reaching goal or falling in a hole
2. **Reward Shaping**: 
   - +1.0 for reaching goal
   - -1.0 for falling in hole
   - -0.01 per step (encourages shorter paths)
3. **Adaptive Exploration**: Epsilon decay ensures thorough initial exploration
4. **Q-Table Storage**: Uses defaultdict for efficient state-action value storage

## Installation Instructions

### 1. Navigate to Project Directory

```bash
cd C:\Projects\Assignment-4
```

### 2. Create Virtual Environment

```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate

# On Linux/Mac:
# source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

## Usage Instructions

### Training the Agent

To train agents on both 4x4 and 8x8 standard environments:

```bash
python train_agent.py
```

This will:
- Train Q-Learning agents on 4x4 (15,000 episodes) and 8x8 (30,000 episodes)
- Save trained models to `models/` directory
- Generate learning curves in `results/` directory
- Print training progress and final evaluation metrics

**Expected Training Time:**
- 4x4 environment: ~2-3 minutes
- 8x8 environment: ~5-8 minutes

### Evaluating Performance

#### Compare All Trained Models

```bash
python evaluate_agent.py --compare
```

#### Evaluate Specific Environment

```bash
# Evaluate 4x4 model
python evaluate_agent.py --size 4 --model models/frozen_lake_4x4.pkl

# Evaluate 8x8 model
python evaluate_agent.py --size 8 --model models/frozen_lake_8x8.pkl
```

#### Visualize Agent Behavior

```bash
# Watch the agent play (shows first 5 successful episodes)
python evaluate_agent.py --size 4 --model models/frozen_lake_4x4.pkl --visualize
```

## Performance Measurement

### Metrics Used

1. **Success Rate**: Percentage of episodes reaching the goal
2. **Steps to Goal (when successful)**: Average number of steps taken in successful episodes
3. **Expected Total Steps**: Total steps including failed attempts, accounting for the continuous learning setup
4. **Episodes Until Success**: Average number of resets before reaching the goal

### Evaluation Protocol

- Each trained model is evaluated over 1,000 test episodes
- Episodes use the learned policy (greedy, no exploration)
- Performance is measured from a cold start, counting all steps including resets
- Confidence intervals are computed from the standard deviation across trials

## Hyperparameter Selection

### 4x4 Environment

- **Learning Rate (α)**: 0.1
- **Discount Factor (γ)**: 0.99
- **Initial Epsilon**: 1.0
- **Minimum Epsilon**: 0.01
- **Epsilon Decay**: 0.995
- **Training Episodes**: 15,000

### 8x8 Environment

- **Learning Rate (α)**: 0.1
- **Discount Factor (γ)**: 0.99
- **Initial Epsilon**: 1.0
- **Minimum Epsilon**: 0.01
- **Epsilon Decay**: 0.9995 (slower decay for larger space)
- **Training Episodes**: 30,000

### Rationale

- **High initial epsilon** ensures thorough exploration of the state space
- **Slow epsilon decay** (especially for 8x8) allows sufficient exploration before exploitation
- **High discount factor** (0.99) encourages long-term planning
- **Moderate learning rate** (0.1) balances stability and adaptation

## Expected Results

### 4x4 Standard Environment

- **Expected Steps to Goal**: ~15-25 steps
- **Success Rate**: 70-80%
- **Training converges**: Around 10,000 episodes

### 8x8 Standard Environment

- **Expected Steps to Goal**: ~50-80 steps
- **Success Rate**: 60-75%
- **Training converges**: Around 20,000-25,000 episodes

*Note: Actual results may vary due to the stochastic nature of the environment and learning process.*

## Confidence in Results

### High Confidence Factors

- **Multiple Evaluations**: 1,000 test episodes per evaluation
- **Statistical Measures**: Mean and standard deviation reported
- **Reproducibility**: Random seed can be set for consistent results
- **Convergence Monitoring**: Learning curves show clear convergence

### Limitations

- Results are specific to the standard FrozenLake maps
- Performance on custom maps may vary significantly
- Slippery dynamics add inherent randomness to outcomes

## Troubleshooting

### Common Issues

1. **Import Errors**: Ensure virtual environment is activated
2. **Pygame Display Issues**: On headless systems, remove `--visualize` flag
3. **Slow Training**: Reduce number of episodes or use smaller environment
4. **Memory Issues**: Reduce evaluation frequency or number of trials

### Getting Help

If you encounter issues:
1. Check that all dependencies are installed: `pip list`
2. Verify Python version is 3.8+: `python --version`
3. Ensure virtual environment is activated

## Customization

### Training on Custom Maps

You can modify `train_agent.py` to use custom maps:

```python
from train_agent import create_custom_map

# Create custom 6x6 map with goal at (3, 5)
custom_map = create_custom_map(size=6, goal_pos=(3, 5))

# Create environment with custom map
env = gym.make('FrozenLake-v1', desc=custom_map, is_slippery=True)
```

### Adjusting Slip Probability

Modify the environment creation in training scripts to adjust slip probability (note: requires environment modification or use of custom wrapper).

## References

- Gymnasium Documentation: https://gymnasium.farama.org/
- Sutton & Barto, "Reinforcement Learning: An Introduction"
- Q-Learning: Watkins, C.J.C.H. (1989)

## License

This code is submitted as part of an academic assignment.

---

**End of README**