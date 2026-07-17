import os
import yaml
import argparse
import time
import numpy as np

from environment import GridWorld
from value_iteration import ValueIteration

# We will try to import Policy Iteration and Q-Learning classes for stretch goals
try:
    from policy_iteration import PolicyIteration
except ImportError:
    PolicyIteration = None

try:
    from q_learning import QLearningAgent, train_q_learning
except ImportError:
    QLearningAgent = None
    train_q_learning = None

from visualize import plot_value_heatmap, plot_convergence_curve, plot_solver_comparison, plot_q_learning_rewards

def parse_args():
    parser = argparse.ArgumentParser(description="Grid World MDP Agent Solver and Visualizer")
    parser.add_argument("--config", type=str, default="config/default_env.yaml",
                        help="Path to the environment config YAML file")
    parser.add_argument("--solver", type=str, default="vi", choices=["vi", "pi", "ql", "all"],
                        help="Solver to run: 'vi' (Value Iteration), 'pi' (Policy Iteration), 'ql' (Q-Learning), 'all' (all solvers)")
    parser.add_argument("--gamma", type=float, help="Override discount factor gamma")
    parser.add_argument("--noise", type=float, help="Override noise probability")
    parser.add_argument("--threshold", type=float, help="Override convergence threshold")
    parser.add_argument("--episodes", type=int, default=5000, help="Number of training episodes for Q-learning")
    return parser.parse_args()

def load_config(config_path):
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config

def print_grid_values(env, V, title="Values"):
    print(f"\n--- {title} ---")
    for r in range(env.height):
        row_strs = []
        for c in range(env.width):
            state = (r, c)
            cell = env.get_cell_type(state)
            if cell == 'O':
                row_strs.append("  [ O ]  ")
            elif cell == 'G':
                row_strs.append("  [ G ]  ")
            elif cell == 'H':
                row_strs.append("  [ H ]  ")
            else:
                row_strs.append(f" {V[state]:6.3f} ")
        print("".join(row_strs))

def print_grid_policy(env, policy, title="Policy"):
    arrow_symbols = {
        'UP': '  ^  ',
        'DOWN': '  v  ',
        'LEFT': '  <  ',
        'RIGHT': '  >  ',
        None: '  .  '
    }
    print(f"\n--- {title} ---")
    for r in range(env.height):
        row_strs = []
        for c in range(env.width):
            state = (r, c)
            cell = env.get_cell_type(state)
            if cell == 'O':
                row_strs.append("  O  ")
            elif cell == 'G':
                row_strs.append("  G  ")
            elif cell == 'H':
                row_strs.append("  H  ")
            else:
                act = policy.get(state)
                row_strs.append(arrow_symbols.get(act, '  .  '))
        print("".join(row_strs))

def main():
    args = parse_args()
    
    # 1. Load config
    if not os.path.exists(args.config):
        print(f"Error: Config file not found at {args.config}")
        return
        
    config = load_config(args.config)
    
    # Overrides
    grid = config['grid']
    noise = args.noise if args.noise is not None else config.get('noise', 0.2)
    gamma = args.gamma if args.gamma is not None else config.get('gamma', 0.9)
    threshold = args.threshold if args.threshold is not None else config.get('threshold', 0.001)
    step_cost = config.get('step_cost', -0.04)
    
    print("=" * 60)
    print("              Grid World MDP Solver & Benchmark")
    print("=" * 60)
    print(f"Grid Size:             {len(grid)}x{len(grid[0])}")
    print(f"Discount Factor (gamma): {gamma}")
    print(f"Noise Probability:     {noise} (intended action prob: {1.0 - noise:.2f})")
    print(f"Step Cost:             {step_cost}")
    print(f"Convergence Threshold: {threshold}")
    print("=" * 60)
    
    # 2. Build environment
    env = GridWorld(grid, noise=noise, step_cost=step_cost)
    
    os.makedirs("output", exist_ok=True)
    
    benchmark_data = {}
    
    # 3. Execute requested solver(s)
    # A. Value Iteration
    if args.solver in ("vi", "all"):
        print("\nRunning Value Iteration...")
        vi = ValueIteration(env, gamma=gamma, threshold=threshold)
        start_time = time.perf_counter()
        V_vi, policy_vi = vi.run()
        elapsed_vi = time.perf_counter() - start_time
        
        print(f"Value Iteration computed in {elapsed_vi*1000:.2f} ms")
        print_grid_values(env, V_vi, "Value Iteration V(s)")
        print_grid_policy(env, policy_vi, "Value Iteration Policy")
        
        plot_value_heatmap(env, V_vi, policy_vi, save_path="output/vi_heatmap.png", title="Value Iteration: V* and pi*")
        plot_convergence_curve(vi.delta_history, save_path="output/vi_convergence.png", title="Value Iteration Convergence Curve")
        
        benchmark_data['Value Iteration'] = {
            'iterations': vi.iterations,
            'time': elapsed_vi
        }
        
    # B. Policy Iteration (Stretch Goal)
    if args.solver in ("pi", "all"):
        if PolicyIteration is None:
            print("\n[WARNING] PolicyIteration class not found. Skipping Policy Iteration.")
        else:
            print("\nRunning Policy Iteration...")
            pi_solver = PolicyIteration(env, gamma=gamma, threshold=threshold)
            start_time = time.perf_counter()
            V_pi, policy_pi = pi_solver.run()
            elapsed_pi = time.perf_counter() - start_time
            
            print(f"Policy Iteration computed in {elapsed_pi*1000:.2f} ms")
            print_grid_values(env, V_pi, "Policy Iteration V(s)")
            print_grid_policy(env, policy_pi, "Policy Iteration Policy")
            
            plot_value_heatmap(env, V_pi, policy_pi, save_path="output/pi_heatmap.png", title="Policy Iteration: V* and pi*")
            plot_convergence_curve(pi_solver.eval_delta_history, save_path="output/pi_evaluation_convergence.png", 
                                   title="Policy Iteration Evaluation Delta Curve")
            
            benchmark_data['Policy Iteration'] = {
                'iterations': pi_solver.iterations,
                'time': elapsed_pi
            }
            
    # C. Q-Learning (Stretch Goal)
    if args.solver in ("ql", "all"):
        if QLearningAgent is None or train_q_learning is None:
            print("\n[WARNING] Q-Learning implementation not found. Skipping Q-Learning.")
        else:
            print(f"\nRunning Q-Learning (Model-Free, {args.episodes} episodes)...")
            start_time = time.perf_counter()
            q_agent = QLearningAgent(env, gamma=gamma)
            V_ql, policy_ql, reward_history = train_q_learning(env, q_agent, episodes=args.episodes)
            elapsed_ql = time.perf_counter() - start_time
            
            print(f"Q-Learning finished in {elapsed_ql:.2f} s")
            print_grid_values(env, V_ql, "Q-Learning V(s) (derived from max Q)")
            print_grid_policy(env, policy_ql, "Q-Learning Policy")
            
            plot_value_heatmap(env, V_ql, policy_ql, save_path="output/ql_heatmap.png", title=f"Q-Learning (after {args.episodes} episodes)")
            
            # Save Q-learning training progress
            plot_q_learning_rewards(reward_history, save_path="output/ql_learning_curve.png")
            
    # 4. Draw benchmark comparisons if multiple analytic solvers converged
    if len(benchmark_data) > 1:
        plot_solver_comparison(benchmark_data, save_path="output/solver_comparison.png")
        print("\nBenchmark saved to output/solver_comparison.png")

if __name__ == "__main__":
    main()
