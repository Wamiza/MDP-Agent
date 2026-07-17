import numpy as np

class GridWorld:
    """
    GridWorld environment for Markov Decision Processes (MDPs).
    
    Coordinate system: (row, col) where (0, 0) is top-left.
    - S: Start cell
    - N: Normal cell (reward = step_cost)
    - O: Obstacle cell (impassable)
    - G: Goal cell (+1.0 reward, terminal)
    - H: Hazard cell (-1.0 reward, terminal)
    """

    def __init__(self, grid, noise=0.2, step_cost=-0.04):
        """
        Initialize GridWorld.
        
        Args:
            grid (list of list of str): 2D grid layout.
            noise (float): Slipping probability. 
                           intended action: 1 - noise
                           left perpendicular: noise / 2
                           right perpendicular: noise / 2
            step_cost (float): Step reward for non-terminal, non-obstacle states.
        """
        self.grid = grid
        self.height = len(grid)
        self.width = len(grid[0])
        self.noise = noise
        self.step_cost = step_cost
        
        # Action coordinate offsets
        self.actions = {
            'UP': (-1, 0),
            'DOWN': (1, 0),
            'LEFT': (0, -1),
            'RIGHT': (0, 1)
        }
        
        # Define perpendicular actions for slipping logic
        self.perpendiculars = {
            'UP': ['LEFT', 'RIGHT'],
            'DOWN': ['LEFT', 'RIGHT'],
            'LEFT': ['UP', 'DOWN'],
            'RIGHT': ['UP', 'DOWN']
        }
        
        self.states = []
        self.start_state = None
        self.terminals = []
        self.obstacles = []
        
        # Parse states from grid layout
        for r in range(self.height):
            for c in range(self.width):
                cell = self.grid[r][c]
                state = (r, c)
                if cell == 'O':
                    self.obstacles.append(state)
                else:
                    self.states.append(state)
                    if cell == 'S':
                        self.start_state = state
                    elif cell in ('G', 'H'):
                        self.terminals.append(state)

    def is_terminal(self, state):
        """Check if a state is a Goal or Hazard cell."""
        return state in self.terminals

    def is_obstacle(self, state):
        """Check if a coordinate is an obstacle."""
        return state in self.obstacles

    def is_within_bounds(self, state):
        """Check if a coordinate is within grid bounds."""
        r, c = state
        return 0 <= r < self.height and 0 <= c < self.width

    def get_cell_type(self, state):
        """Get the character code representing the cell type of the state."""
        r, c = state
        return self.grid[r][c]

    def get_reward(self, state):
        """
        Return the reward associated with entering a state.
        
        Args:
            state (tuple): State coordinate (row, col)
        Returns:
            float: Reward value
        """
        cell = self.get_cell_type(state)
        if cell == 'G':
            return 1.0
        elif cell == 'H':
            return -1.0
        else:
            return self.step_cost

    def step_transition(self, state, action):
        """
        Compute the deterministic result of trying to take an action from state.
        If it hits a boundary or obstacle, the agent stays in the current state.
        
        Args:
            state (tuple): (row, col)
            action (str): Action name ('UP', 'DOWN', 'LEFT', 'RIGHT')
        Returns:
            tuple: (next_state, reward, is_terminal)
        """
        # If already in a terminal state, no further transitions occur
        if self.is_terminal(state):
            return state, 0.0, True
            
        dr, dc = self.actions[action]
        next_r, next_c = state[0] + dr, state[1] + dc
        candidate_state = (next_r, next_c)
        
        if self.is_within_bounds(candidate_state) and not self.is_obstacle(candidate_state):
            next_state = candidate_state
        else:
            # Bounce back to current state
            next_state = state
            
        reward = self.get_reward(next_state)
        is_terminal = self.is_terminal(next_state)
        return next_state, reward, is_terminal

    def get_transitions(self, state, action):
        """
        Get the transition probabilities and rewards for taking action in state.
        
        Args:
            state (tuple): Current state (row, col)
            action (str): Intended action
            
        Returns:
            list of tuple: List of (next_state, probability, reward, is_terminal)
        """
        # If in a terminal state, there are no next transitions.
        # Self-transition with 0 reward and probability 1.0.
        if self.is_terminal(state):
            return [(state, 1.0, 0.0, True)]
            
        transitions = []
        
        # 1. Intended direction
        intended_prob = 1.0 - self.noise
        next_s, reward, term = self.step_transition(state, action)
        transitions.append((next_s, intended_prob, reward, term))
        
        # 2. Perpendicular slip directions
        slip_prob = self.noise / 2.0
        for perp_action in self.perpendiculars[action]:
            next_s, reward, term = self.step_transition(state, perp_action)
            transitions.append((next_s, slip_prob, reward, term))
            
        # Combine duplicates if any (e.g. bouncing off different walls leads to same state)
        combined_transitions = {}
        for next_s, prob, rew, term in transitions:
            key = (next_s, term)
            if key not in combined_transitions:
                combined_transitions[key] = {'prob': 0.0, 'reward': rew}
            combined_transitions[key]['prob'] += prob
            
        return [
            (next_s, info['prob'], info['reward'], term)
            for (next_s, term), info in combined_transitions.items()
        ]

    def step(self, state, action):
        """
        Take a stochastic step in the environment starting from the given state.
        
        Args:
            state (tuple): Current state (row, col)
            action (str): Intended action
            
        Returns:
            tuple: (next_state, reward, is_terminal)
        """
        transitions = self.get_transitions(state, action)
        
        # Sample a transition based on the probability distribution
        probs = [t[1] for t in transitions]
        indices = np.arange(len(transitions))
        selected_idx = np.random.choice(indices, p=probs)
        
        next_s, _, reward, term = transitions[selected_idx]
        return next_s, reward, term

