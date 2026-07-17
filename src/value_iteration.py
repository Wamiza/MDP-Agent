import numpy as np

class ValueIteration:
    """
    Value Iteration solver for a GridWorld MDP.
    
    Solves for the optimal value function V*(s) and optimal policy pi*(s)
    using the Bellman optimality equation:
    V(s) <- max_a sum_{s'} P(s'|s,a) [ R(s,a,s') + gamma * V(s') ]
    """

    def __init__(self, env, gamma=0.9, threshold=0.001, max_iterations=1000):
        """
        Initialize the Value Iteration solver.
        
        Args:
            env (GridWorld): The GridWorld environment.
            gamma (float): Discount factor.
            threshold (float): Convergence threshold (delta).
            max_iterations (int): Maximum number of iterations allowed.
        """
        self.env = env
        self.gamma = gamma
        self.threshold = threshold
        self.max_iterations = max_iterations
        
        # Initialize value function V(s) to 0.0 for all valid states
        self.V = {state: 0.0 for state in self.env.states}
        
        # Policy is a mapping from state to action
        self.policy = {state: None for state in self.env.states}
        
        # Track history for convergence visualization
        self.history = [self.V.copy()]
        self.delta_history = []
        self.iterations = 0
        self.converged = False

    def run(self):
        """
        Run the Value Iteration algorithm until convergence or max_iterations.
        
        Returns:
            dict: Converged value function.
            dict: Optimal policy.
        """
        for i in range(self.max_iterations):
            new_V = self.V.copy()
            max_delta = 0.0
            
            # Update value for each state
            for state in self.env.states:
                # Terminal states have value 0 (no future rewards)
                if self.env.is_terminal(state):
                    new_V[state] = 0.0
                    continue
                
                # Compute Q-value for each action and find the maximum
                q_values = {}
                for action in self.env.actions:
                    q_val = 0.0
                    transitions = self.env.get_transitions(state, action)
                    for next_state, prob, reward, term in transitions:
                        q_val += prob * (reward + self.gamma * self.V[next_state])
                    q_values[action] = q_val
                
                best_val = max(q_values.values())
                max_delta = max(max_delta, abs(best_val - self.V[state]))
                new_V[state] = best_val
            
            self.V = new_V
            self.history.append(self.V.copy())
            self.delta_history.append(max_delta)
            self.iterations += 1
            
            # Check for convergence
            if max_delta < self.threshold:
                self.converged = True
                break
                
        # Extract the optimal policy based on the converged value function
        self.extract_policy()
        
        print(f"Value Iteration converged in {self.iterations} iterations.")
        return self.V, self.policy

    def extract_policy(self):
        """
        Extract the optimal policy from the current value function V(s).
        """
        for state in self.env.states:
            if self.env.is_terminal(state):
                self.policy[state] = None  # No action in terminal state
                continue
                
            q_values = {}
            for action in self.env.actions:
                q_val = 0.0
                transitions = self.env.get_transitions(state, action)
                for next_state, prob, reward, term in transitions:
                    q_val += prob * (reward + self.gamma * self.V[next_state])
                q_values[action] = q_val
            
            # Select action with the maximum Q-value
            # Consistent tie-breaking (ordered by UP, DOWN, LEFT, RIGHT)
            best_action = max(q_values, key=lambda a: q_values[a])
            self.policy[state] = best_action
            
        return self.policy
