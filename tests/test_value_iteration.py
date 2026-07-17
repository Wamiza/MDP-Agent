import unittest
from src.environment import GridWorld
from src.value_iteration import ValueIteration

class TestValueIteration(unittest.TestCase):
    
    def setUp(self):
        # Create a simple 3x3 grid:
        # N N G
        # N O H
        # S N N
        # Where:
        # S = Start (at 2, 0)
        # O = Obstacle (at 1, 1)
        # G = Goal (at 0, 2)
        # H = Hazard (at 1, 2)
        self.grid = [
            ['N', 'N', 'G'],
            ['N', 'O', 'H'],
            ['S', 'N', 'N']
        ]
        self.noise = 0.2
        self.step_cost = -0.04
        self.gamma = 0.9
        
        self.env = GridWorld(self.grid, noise=self.noise, step_cost=self.step_cost)
        self.solver = ValueIteration(self.env, gamma=self.gamma, threshold=0.001)

    def test_environment_parsing(self):
        """Test that states, terminals, and obstacles are parsed correctly."""
        self.assertEqual(len(self.env.states), 8)  # 9 cells minus 1 obstacle
        self.assertEqual(len(self.env.terminals), 2)  # 1 Goal + 1 Hazard
        self.assertIn((1, 1), self.env.obstacles)
        self.assertIn((0, 2), self.env.terminals)
        self.assertIn((1, 2), self.env.terminals)
        self.assertEqual(self.env.start_state, (2, 0))

    def test_transition_probabilities(self):
        """Test transition probability calculations and duplicate merging."""
        # State (0, 1) is next to the Goal (0, 2) and Obstacle (1, 1)
        # Taking 'RIGHT' intended to go to (0, 2).
        # Perpendiculars: 'UP' (bounces off top wall -> stays at (0, 1)),
        #                 'DOWN' (hits obstacle (1, 1) -> stays at (0, 1)).
        # Intended prob: 1.0 - 0.2 = 0.8.
        # Slip prob: 0.1 for each perpendicular, combined = 0.2 chance of staying at (0, 1).
        transitions = self.env.get_transitions((0, 1), 'RIGHT')
        
        # We expect transitions to (0, 2) with prob 0.8, and (0, 1) with prob 0.2
        dest_states = {t[0]: (t[1], t[2], t[3]) for t in transitions}
        
        self.assertEqual(len(dest_states), 2)
        self.assertIn((0, 2), dest_states)
        self.assertIn((0, 1), dest_states)
        
        # Probabilities
        self.assertAlmostEqual(dest_states[(0, 2)][0], 0.8)
        self.assertAlmostEqual(dest_states[(0, 1)][0], 0.2)
        
        # Rewards (Goal is +1.0, Normal is -0.04)
        self.assertAlmostEqual(dest_states[(0, 2)][1], 1.0)
        self.assertAlmostEqual(dest_states[(0, 1)][1], -0.04)
        
        # Terminal status
        self.assertTrue(dest_states[(0, 2)][2])
        self.assertFalse(dest_states[(0, 1)][2])

    def test_value_iteration_convergence(self):
        """Test that Value Iteration converges and returns correct optimal policy."""
        V, policy = self.solver.run()
        
        # Solver should converge
        self.assertTrue(self.solver.converged)
        self.assertTrue(self.solver.iterations > 0)
        
        # Terminal states should have value 0
        self.assertEqual(V[(0, 2)], 0.0)  # Goal
        self.assertEqual(V[(1, 2)], 0.0)  # Hazard
        
        # Cell (0, 1) is next to the Goal. With gamma=0.9, noise=0.2, step_cost=-0.04:
        # V(0, 1) = 0.8 * (1.0 + 0.9 * 0.0) + 0.2 * (-0.04 + 0.9 * V(0, 1))
        # V(0, 1) = 0.8 - 0.008 + 0.18 * V(0, 1) => 0.82 * V(0, 1) = 0.792
        # V(0, 1) = 0.792 / 0.82 = 0.9658536...
        self.assertAlmostEqual(V[(0, 1)], 0.792 / 0.82, places=3)
        
        # Optimal actions checking:
        # From (0, 1), the optimal action should definitely be 'RIGHT' to go into the Goal.
        self.assertEqual(policy[(0, 1)], 'RIGHT')
        
        # From (0, 0), moving 'RIGHT' to (0, 1) should be optimal
        self.assertEqual(policy[(0, 0)], 'RIGHT')
        
        # From (2, 0) (Start), going 'UP' to (1, 0) is optimal (moving away from obstacle/hazard route)
        self.assertEqual(policy[(2, 0)], 'UP')

    def test_policy_iteration_convergence(self):
        """Test that Policy Iteration converges and yields the same policy as Value Iteration."""
        from src.policy_iteration import PolicyIteration
        pi_solver = PolicyIteration(self.env, gamma=self.gamma, threshold=0.001)
        V_pi, policy_pi = pi_solver.run()
        
        self.assertTrue(pi_solver.converged)
        
        # Values should match Value Iteration closely
        self.assertAlmostEqual(V_pi[(0, 1)], 0.792 / 0.82, places=3)
        self.assertEqual(policy_pi[(0, 1)], 'RIGHT')
        self.assertEqual(policy_pi[(0, 0)], 'RIGHT')
        self.assertEqual(policy_pi[(2, 0)], 'UP')

    def test_q_learning_policy(self):
        """Test that Q-learning learns the optimal policy on the 3x3 grid."""
        import numpy as np
        from src.q_learning import QLearningAgent, train_q_learning
        np.random.seed(42)  # Set seed for reproducibility
        q_agent = QLearningAgent(self.env, gamma=self.gamma)
        V_ql, policy_ql, _ = train_q_learning(self.env, q_agent, episodes=1500, start_epsilon=1.0, decay_rate=0.99)
        
        # Check critical states
        self.assertEqual(policy_ql[(0, 1)], 'RIGHT')
        self.assertEqual(policy_ql[(0, 0)], 'RIGHT')

if __name__ == '__main__':
    unittest.main()

