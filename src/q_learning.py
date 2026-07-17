import numpy as np

class QLearningAgent:
    """
    Model-Free Q-Learning Agent.
    
    Learns Q(s, a) values through direct environment interaction.
    """

    def __init__(self, env, gamma=0.9, alpha=0.1):
        """
        Initialize Q-Learning agent.
        
        Args:
            env (GridWorld): The GridWorld environment.
            gamma (float): Discount factor.
            alpha (float): Constant learning rate (step size).
        """
        self.env = env
        self.gamma = gamma
        self.alpha = alpha
        
        # Initialize Q(s, a) to 0.0 for all valid (state, action) pairs
        self.Q = {}
        for state in self.env.states:
            self.Q[state] = {}
            for action in self.env.actions:
                self.Q[state][action] = 0.0

    def get_action(self, state, epsilon=0.1):
        """
        Select action using an epsilon-greedy strategy.
        
        Args:
            state (tuple): Current state (row, col)
            epsilon (float): Exploration probability.
            
        Returns:
            str: Action name ('UP', 'DOWN', 'LEFT', 'RIGHT')
        """
        if self.env.is_terminal(state):
            return None
            
        # Exploration: random action
        if np.random.rand() < epsilon:
            actions = list(self.env.actions.keys())
            return np.random.choice(actions)
            
        # Exploitation: greedy action with tie-breaking
        q_vals = self.Q[state]
        best_val = max(q_vals.values())
        best_actions = [a for a, q in q_vals.items() if q == best_val]
        return np.random.choice(best_actions)

    def update(self, state, action, reward, next_state, is_terminal):
        """
        Perform a single Q-learning temporal difference update:
        Q(s, a) <- Q(s, a) + alpha * [ r + gamma * max_a' Q(s', a') - Q(s, a) ]
        
        Args:
            state (tuple): Current state
            action (str): Taken action
            reward (float): Received reward
            next_state (tuple): Resulting state
            is_terminal (bool): True if next_state is terminal
        """
        old_q = self.Q[state][action]
        
        if is_terminal:
            max_next_q = 0.0  # Terminal state value is 0
        else:
            max_next_q = max(self.Q[next_state].values())
            
        # TD Target and TD Error
        td_target = reward + self.gamma * max_next_q
        td_error = td_target - old_q
        
        # Update
        self.Q[state][action] = old_q + self.alpha * td_error


def train_q_learning(env, agent, episodes=5000, max_steps_per_episode=100, 
                     start_epsilon=1.0, min_epsilon=0.01, decay_rate=0.999):
    """
    Train a Q-Learning agent in the environment.
    
    Args:
        env (GridWorld): The GridWorld environment.
        agent (QLearningAgent): The Q-learning agent.
        episodes (int): Number of training episodes.
        max_steps_per_episode (int): Safety limit to prevent infinite loops.
        start_epsilon (float): Initial exploration rate.
        min_epsilon (float): Minimum exploration rate limit.
        decay_rate (float): Multiplicative decay factor for epsilon per episode.
        
    Returns:
        dict: Derived state value function V(s) = max_a Q(s, a).
        dict: Derived policy pi(s) = argmax_a Q(s, a).
        list: History of total accumulated rewards per episode.
    """
    epsilon = start_epsilon
    reward_history = []
    
    # We will start 80% of episodes from the designated start state,
    # and 20% from a random non-terminal state to ensure thorough exploration.
    non_terminals = [s for s in env.states if not env.is_terminal(s)]
    
    for ep in range(episodes):
        # Determine start state
        if np.random.rand() < 0.8 and env.start_state is not None:
            state = env.start_state
        else:
            state = non_terminals[np.random.choice(len(non_terminals))]
            
        total_reward = 0.0
        
        for step in range(max_steps_per_episode):
            if env.is_terminal(state):
                break
                
            action = agent.get_action(state, epsilon)
            next_state, reward, term = env.step(state, action)
            
            agent.update(state, action, reward, next_state, term)
            
            state = next_state
            total_reward += reward
            
        reward_history.append(total_reward)
        
        # Decay epsilon
        epsilon = max(min_epsilon, epsilon * decay_rate)
        
    # Extract final Value Function and Policy
    V = {}
    policy = {}
    for state in env.states:
        if env.is_terminal(state):
            V[state] = 0.0
            policy[state] = None
        else:
            q_vals = agent.Q[state]
            V[state] = max(q_vals.values())
            # Consistent tie-breaking
            best_action = max(q_vals, key=lambda a: q_vals[a])
            policy[state] = best_action
            
    return V, policy, reward_history
