import gymnasium as gym
import numpy as np
from frozen_lake_agent import FrozenLakeQLearning
import argparse
import os

def evaluate_agent(model_path, env_size, num_trials=1000, visualize=False):
    """
    Evaluate a trained agent.
    
    Args:
        model_path: Path to saved model
        env_size: Size of environment (4 or 8)
        num_trials: Number of evaluation episodes
        visualize: Whether to show some episodes
    """
    
    print(f"\n{'='*60}")
    print(f"Evaluating {env_size}x{env_size} Agent")
    print(f"{'='*60}\n")
    
    # Create environment
    env = gym.make('FrozenLake-v1',
                  desc=None,
                  map_name=f"{env_size}x{env_size}",
                  is_slippery=True,
                  render_mode='human' if visualize else None)
    
    # Initialize agent and load model
    agent = FrozenLakeQLearning(env)
    
    if os.path.exists(model_path):
        agent.load_model(model_path)
        print(f"Loaded model from {model_path}")
    else:
        print(f"Error: Model file {model_path} not found!")
        return
    
    # Detailed evaluation
    successes = 0
    total_steps = 0
    steps_to_goal = []
    episodes_until_success = []
    current_episode_count = 0
    
    for trial in range(num_trials):
        state, _ = env.reset()
        episode_steps = 0
        current_episode_count += 1
        
        for step in range(200):
            action = agent.get_action(state, training=False)
            next_state, reward, terminated, truncated, _ = env.step(action)
            episode_steps += 1
            total_steps += 1
            state = next_state
            
            if terminated:
                if reward == 1.0:
                    successes += 1
                    steps_to_goal.append(episode_steps)
                    episodes_until_success.append(current_episode_count)
                    current_episode_count = 0
                    
                    if visualize and trial < 5:
                        print(f"Trial {trial + 1}: Success in {episode_steps} steps!")
                    break
                else:
                    # Fell in hole, reset and continue
                    state, _ = env.reset()
            
            if truncated:
                break
    
    env.close()
    
    # Calculate metrics
    success_rate = successes / num_trials
    
    if steps_to_goal:
        avg_steps_when_successful = np.mean(steps_to_goal)
        std_steps_when_successful = np.std(steps_to_goal)
        min_steps = np.min(steps_to_goal)
        max_steps = np.max(steps_to_goal)
    else:
        avg_steps_when_successful = float('inf')
        std_steps_when_successful = 0
        min_steps = 0
        max_steps = 0
    
    if episodes_until_success:
        avg_episodes_until_success = np.mean(episodes_until_success)
        expected_total_steps = avg_steps_when_successful * avg_episodes_until_success
    else:
        avg_episodes_until_success = float('inf')
        expected_total_steps = float('inf')
    
    # Print results
    print(f"\n{'='*60}")
    print("EVALUATION RESULTS")
    print(f"{'='*60}")
    print(f"Number of Trials: {num_trials}")
    print(f"Successful Episodes: {successes}")
    print(f"Success Rate: {success_rate:.2%}")
    print(f"\nWhen Successful:")
    print(f"  Average Steps to Goal: {avg_steps_when_successful:.2f} ± {std_steps_when_successful:.2f}")
    print(f"  Min Steps: {min_steps}")
    print(f"  Max Steps: {max_steps}")
    print(f"\nExpected Performance:")
    print(f"  Average Episodes Until Success: {avg_episodes_until_success:.2f}")
    print(f"  Expected Total Steps to Goal: {expected_total_steps:.2f}")
    print(f"{'='*60}\n")
    
    return {
        'success_rate': success_rate,
        'avg_steps_when_successful': avg_steps_when_successful,
        'expected_total_steps': expected_total_steps,
        'avg_episodes_until_success': avg_episodes_until_success
    }

def compare_algorithms():
    """Compare performance across different environment sizes."""
    
    print("\n" + "="*60)
    print("COMPARATIVE ANALYSIS")
    print("="*60 + "\n")
    
    results = {}
    
    for env_size in [4, 8]:
        model_path = f'models/frozen_lake_{env_size}x{env_size}.pkl'
        if os.path.exists(model_path):
            results[f'{env_size}x{env_size}'] = evaluate_agent(
                model_path, env_size, num_trials=1000, visualize=False
            )
    
    # Print comparison
    print("\n" + "="*60)
    print("COMPARISON SUMMARY")
    print("="*60)
    
    for env_name, metrics in results.items():
        print(f"\n{env_name}:")
        print(f"  Success Rate: {metrics['success_rate']:.2%}")
        print(f"  Expected Steps to Goal: {metrics['expected_total_steps']:.2f}")
        print(f"  Avg Episodes Until Success: {metrics['avg_episodes_until_success']:.2f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Evaluate Frozen Lake Agent')
    parser.add_argument('--size', type=int, choices=[4, 8], 
                       help='Environment size (4 or 8)')
    parser.add_argument('--model', type=str,
                       help='Path to model file')
    parser.add_argument('--visualize', action='store_true',
                       help='Visualize some episodes')
    parser.add_argument('--compare', action='store_true',
                       help='Compare all trained models')
    
    args = parser.parse_args()
    
    if args.compare:
        compare_algorithms()
    elif args.size and args.model:
        evaluate_agent(args.model, args.size, num_trials=1000, visualize=args.visualize)
    else:
        print("Usage:")
        print("  Compare all models: python evaluate_agent.py --compare")
        print("  Evaluate specific model: python evaluate_agent.py --size 4 --model models/frozen_lake_4x4.pkl")
        print("  With visualization: python evaluate_agent.py --size 4 --model models/frozen_lake_4x4.pkl --visualize")