import numpy as np

class PolicyIteration:
    """
    Policy Iteration solver for a GridWorld MDP.
    
    Alternates between:
    1. Policy Evaluation: Computing V^pi for the current policy pi
    2. Policy Improvement: Extracting a new policy pi' greedy with respect to V^pi
    
    Terminates when the policy becomes stable (pi == pi').
    """

    def __init__(self, env, gamma=0.9, threshold=0.001, max_iterations=1000):
        """
        Initialize the Policy Iteration solver.
        
        Args:
            env (GridWorld): The GridWorld environment.
            gamma (float): Discount factor.
            threshold (float): Convergence threshold for Policy Evaluation.
            max_iterations (int): Max number of outer policy iterations.
        """
        self.env = env
        self.gamma = gamma
        self.threshold = threshold
        self.max_iterations = max_iterations
        
        # Initialize value function V(s) to 0.0 for all states
        self.V = {state: 0.0 for state in self.env.states}
        
        # Initialize policy arbitrarily (e.g. first action in list)
        self.actions_list = list(self.env.actions.keys())
        self.policy = {}
        for state in self.env.states:
            if self.env.is_terminal(state):
                self.policy[state] = None
            else:
                self.policy[state] = self.actions_list[0]
                
        # Track history of evaluation deltas across all evaluation steps
        self.eval_delta_history = []
        self.iterations = 0  # number of policy improvements
        self.converged = False

    def evaluate_policy(self, max_eval_steps=1000):
        """
        Perform Iterative Policy Evaluation to compute V^pi.
        
        Updates self.V in-place.
        """
        for step in range(max_eval_steps):
            new_V = self.V.copy()
            max_delta = 0.0
            
            for state in self.env.states:
                if self.env.is_terminal(state):
                    new_V[state] = 0.0
                    continue
                
                # Get the action chosen by current policy
                action = self.policy[state]
                
                # Compute Q-value for this specific action
                q_val = 0.0
                transitions = self.env.get_transitions(state, action)
                for next_state, prob, reward, term in transitions:
                    q_val += prob * (reward + self.gamma * self.V[next_state])
                
                max_delta = max(max_delta, abs(q_val - self.V[state]))
                new_V[state] = q_val
                
            self.V = new_V
            self.eval_delta_history.append(max_delta)
            
            # Stop evaluation if values converge
            if max_delta < self.threshold:
                break

    def run(self):
        """
        Run the Policy Iteration algorithm.
        
        Returns:
            dict: Converged value function.
            dict: Optimal policy.
        """
        for i in range(self.max_iterations):
            # 1. Policy Evaluation
            self.evaluate_policy()
            
            # 2. Policy Improvement
            policy_stable = True
            
            for state in self.env.states:
                if self.env.is_terminal(state):
                    continue
                    
                old_action = self.policy[state]
                
                # Compute Q-values for all actions to find the best one
                q_values = {}
                for action in self.env.actions:
                    q_val = 0.0
                    transitions = self.env.get_transitions(state, action)
                    for next_state, prob, reward, term in transitions:
                        q_val += prob * (reward + self.gamma * self.V[next_state])
                    q_values[action] = q_val
                
                # Choose the action that maximizes the Q-value
                # Consistent tie-breaking
                best_action = max(q_values, key=lambda a: q_values[a])
                
                if best_action != old_action:
                    self.policy[state] = best_action
                    policy_stable = False
            
            self.iterations += 1
            
            # If the policy did not change, we have found the optimal policy
            if policy_stable:
                self.converged = True
                break
                
        print(f"Policy Iteration converged in {self.iterations} iterations.")
        return self.V, self.policy
