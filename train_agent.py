import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
from frozen_lake_agent import FrozenLakeQLearning
import os

def create_custom_map(size, goal_pos=None):
    """
    Create a custom FrozenLake map.
    
    Args:
        size: Grid size (e.g., 4 for 4x4, 8 for 8x8)
        goal_pos: Tuple (row, col) for goal position, None for bottom-right
    """
    if goal_pos is None:
        goal_pos = (size - 1, size - 1)
    
    # Start with all frozen tiles
    map_grid = [['F' for _ in range(size)] for _ in range(size)]
    
    # Set start position (always top-left)
    map_grid[0][0] = 'S'
    
    # Set goal position
    map_grid[goal_pos[0]][goal_pos[1]] = 'G'
    
    # Add some holes (approximately 12% of tiles)
    num_holes = int(size * size * 0.12)
    holes_added = 0
    
    while holes_added < num_holes:
        row = np.random.randint(0, size)
        col = np.random.randint(0, size)
        
        # Don't place holes on start or goal
        if (row, col) != (0, 0) and (row, col) != goal_pos and map_grid[row][col] == 'F':
            map_grid[row][col] = 'H'
            holes_added += 1
    
    # Convert to list of strings
    return [''.join(row) for row in map_grid]

def train_standard_environments():
    """Train agents on standard 4x4 and 8x8 environments."""
    
    results = {}
    
    for env_size in [4, 8]:
        print(f"\n{'='*60}")
        print(f"Training on {env_size}x{env_size} Standard Environment")
        print(f"{'='*60}\n")
        
        # Create environment
        env = gym.make('FrozenLake-v1', 
                      desc=None,  # Use default map
                      map_name=f"{env_size}x{env_size}",
                      is_slippery=True)
        
        # Initialize agent with tuned hyperparameters
        if env_size == 4:
            agent = FrozenLakeQLearning(
                env,
                learning_rate=0.1,
                discount_factor=0.99,
                epsilon_start=1.0,
                epsilon_min=0.01,
                epsilon_decay=0.995
            )
            num_episodes = 15000
        else:  # 8x8
            agent = FrozenLakeQLearning(
                env,
                learning_rate=0.1,
                discount_factor=0.99,
                epsilon_start=1.0,
                epsilon_min=0.01,
                epsilon_decay=0.9995
            )
            num_episodes = 30000
        
        # Train the agent
        agent.train(num_episodes=num_episodes, eval_frequency=500, verbose=True)
        
        # Final evaluation
        print(f"\nFinal Evaluation for {env_size}x{env_size}:")
        success_rate = agent.evaluate(num_episodes=1000)
        print(f"Success Rate: {success_rate:.2%}")
        
        expected_steps, success_rate_detailed = agent.estimate_expected_steps(num_trials=1000)
        print(f"Expected Steps to Goal: {expected_steps:.2f}")
        print(f"Success Rate (detailed): {success_rate_detailed:.2%}")
        
        # Save model
        os.makedirs('models', exist_ok=True)
        agent.save_model(f'models/frozen_lake_{env_size}x{env_size}.pkl')
        
        # Store results
        results[f'{env_size}x{env_size}'] = {
            'agent': agent,
            'success_rate': success_rate,
            'expected_steps': expected_steps,
            'episode_steps': agent.episode_steps,
            'env_size': env_size
        }
        
        env.close()
    
    return results

def plot_learning_curves(results):
    """Plot learning curves matching the required format."""
    
    # Create single plot
    fig, ax = plt.subplots(figsize=(12, 7))
    
    # Color scheme for different environments
    colors = {'4x4': 'blue', '8x8': 'orange'}
    
    # Calculate cumulative steps for x-axis
    cumulative_steps = {}
    
    for env_name, data in results.items():
        episode_steps = data['episode_steps']
        
        # Calculate cumulative training steps
        cumulative = np.cumsum(episode_steps)
        
        # Estimate expected steps at each evaluation point
        # We'll evaluate every 100 episodes
        eval_interval = 100
        training_steps_points = []
        expected_steps_points = []
        
        for i in range(eval_interval, len(episode_steps), eval_interval):
            # Use last 500 episodes to estimate expected steps
            window_start = max(0, i - 500)
            window_end = i
            
            # Calculate mean steps in recent window (proxy for expected steps)
            recent_episodes = episode_steps[window_start:window_end]
            expected_steps_estimate = np.mean(recent_episodes)
            
            training_steps_points.append(cumulative[i])
            expected_steps_points.append(expected_steps_estimate)
        
        # Plot the learning curve
        ax.plot(training_steps_points, expected_steps_points, 
               label=env_name, color=colors[env_name], linewidth=2)
    
    # Set labels and title
    ax.set_xlabel('Training steps', fontsize=12)
    ax.set_ylabel('Expected steps to goal (estimate)', fontsize=12)
    ax.set_title('Learning curve (greedy evaluation)', fontsize=14, fontweight='bold')
    
    # Add legend
    ax.legend(loc='upper right', fontsize=11)
    
    # Add grid
    ax.grid(True, alpha=0.3)
    
    # Set y-axis to start from 0
    ax.set_ylim(bottom=0)
    
    plt.tight_layout()
    
    # Save plot
    os.makedirs('results', exist_ok=True)
    plt.savefig('results/learning_curves.png', dpi=300, bbox_inches='tight')
    print("\nLearning curves saved to results/learning_curves.png")
    
    plt.show()

if __name__ == "__main__":
    print("Starting Frozen Lake Q-Learning Training")
    print("=" * 60)
    
    # Train on standard environments
    results = train_standard_environments()
    
    # Plot results
    plot_learning_curves(results)
    
    print("\n" + "=" * 60)
    print("Training Complete!")
    print("=" * 60)
    print("\nSummary:")
    for env_name, data in results.items():
        print(f"\n{env_name}:")
        print(f"  Success Rate: {data['success_rate']:.2%}")
        print(f"  Expected Steps: {data['expected_steps']:.2f}")