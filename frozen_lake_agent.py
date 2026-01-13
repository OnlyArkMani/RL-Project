import numpy as np
import gymnasium as gym
from collections import defaultdict
import pickle
import time

class FrozenLakeQLearning:
    """
    Q-Learning agent for FrozenLake environment with adaptive learning.
    Uses epsilon-greedy exploration and decaying learning parameters.
    """
    
    def __init__(self, env, learning_rate=0.1, discount_factor=0.99, 
                 epsilon_start=1.0, epsilon_min=0.01, epsilon_decay=0.995):
        """
        Initialize Q-Learning agent.
        
        Args:
            env: Gymnasium FrozenLake environment
            learning_rate: Alpha parameter for Q-learning
            discount_factor: Gamma parameter for future rewards
            epsilon_start: Initial exploration rate
            epsilon_min: Minimum exploration rate
            epsilon_decay: Decay rate for epsilon per episode
        """
        self.env = env
        self.q_table = defaultdict(lambda: np.zeros(env.action_space.n))
        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.epsilon = epsilon_start
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        
        # Track learning progress
        self.episode_steps = []
        self.episode_rewards = []
        self.success_rate_history = []
        
    def get_action(self, state, training=True):
        """
        Select action using epsilon-greedy policy.
        
        Args:
            state: Current state
            training: If True, use epsilon-greedy; if False, use greedy
        """
        if training and np.random.random() < self.epsilon:
            return self.env.action_space.sample()
        else:
            return np.argmax(self.q_table[state])
    
    def update_q_value(self, state, action, reward, next_state, done):
        """
        Update Q-value using Q-learning update rule.
        """
        current_q = self.q_table[state][action]
        
        if done:
            target_q = reward
        else:
            max_next_q = np.max(self.q_table[next_state])
            target_q = reward + self.discount_factor * max_next_q
        
        # Q-learning update
        self.q_table[state][action] = current_q + self.learning_rate * (target_q - current_q)
    
    def train(self, num_episodes=10000, max_steps_per_episode=100, 
              eval_frequency=100, verbose=True):
        """
        Train the agent using Q-learning.
        
        Args:
            num_episodes: Number of training episodes
            max_steps_per_episode: Maximum steps before resetting
            eval_frequency: Evaluate agent every N episodes
            verbose: Print training progress
        """
        total_steps = 0
        
        for episode in range(num_episodes):
            state, _ = self.env.reset()
            episode_reward = 0
            steps = 0
            
            for step in range(max_steps_per_episode):
                action = self.get_action(state, training=True)
                next_state, reward, terminated, truncated, _ = self.env.step(action)
                done = terminated or truncated
                
                # Custom reward shaping for faster learning
                if terminated and reward == 1.0:
                    reward = 1.0  # Goal reached
                elif terminated and reward == 0.0:
                    reward = -1.0  # Fell in hole
                else:
                    reward = -0.01  # Small penalty for each step
                
                self.update_q_value(state, action, reward, next_state, done)
                
                episode_reward += reward
                steps += 1
                total_steps += 1
                state = next_state
                
                if done:
                    break
            
            # Decay epsilon
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
            
            self.episode_steps.append(steps)
            self.episode_rewards.append(episode_reward)
            
            # Periodic evaluation
            if (episode + 1) % eval_frequency == 0:
                avg_steps = np.mean(self.episode_steps[-eval_frequency:])
                success_rate = self.evaluate(num_episodes=100)
                self.success_rate_history.append(success_rate)
                
                if verbose:
                    print(f"Episode {episode + 1}/{num_episodes} | "
                          f"Avg Steps: {avg_steps:.2f} | "
                          f"Success Rate: {success_rate:.2%} | "
                          f"Epsilon: {self.epsilon:.3f} | "
                          f"Total Steps: {total_steps}")
        
        return self.q_table
    
    def evaluate(self, num_episodes=1000, max_steps=100):
        """
        Evaluate the current policy.
        
        Returns:
            Success rate (percentage of episodes reaching goal)
        """
        successes = 0
        steps_to_goal = []
        
        for _ in range(num_episodes):
            state, _ = self.env.reset()
            
            for step in range(max_steps):
                action = self.get_action(state, training=False)
                next_state, reward, terminated, truncated, _ = self.env.step(action)
                state = next_state
                
                if terminated:
                    if reward == 1.0:
                        successes += 1
                        steps_to_goal.append(step + 1)
                    break
                
                if truncated:
                    break
        
        success_rate = successes / num_episodes
        expected_steps = np.mean(steps_to_goal) if steps_to_goal else max_steps
        
        return success_rate
    
    def estimate_expected_steps(self, num_trials=1000, max_steps=200):
        """
        Estimate expected number of steps to reach goal.
        Counts total steps including failed attempts.
        """
        total_steps = 0
        successful_episodes = 0
        
        for _ in range(num_trials):
            state, _ = self.env.reset()
            episode_steps = 0
            
            for step in range(max_steps):
                action = self.get_action(state, training=False)
                next_state, reward, terminated, truncated, _ = self.env.step(action)
                episode_steps += 1
                state = next_state
                
                if terminated:
                    if reward == 1.0:
                        successful_episodes += 1
                        total_steps += episode_steps
                        break
                    else:
                        # Fell in hole, continue counting
                        state, _ = self.env.reset()
                
                if truncated:
                    break
        
        if successful_episodes > 0:
            expected_steps = total_steps / successful_episodes
        else:
            expected_steps = float('inf')
        
        return expected_steps, successful_episodes / num_trials
    
    def save_model(self, filepath):
        """Save Q-table to file."""
        with open(filepath, 'wb') as f:
            pickle.dump(dict(self.q_table), f)
    
    def load_model(self, filepath):
        """Load Q-table from file."""
        with open(filepath, 'rb') as f:
            loaded_dict = pickle.load(f)
            self.q_table = defaultdict(lambda: np.zeros(self.env.action_space.n), loaded_dict)