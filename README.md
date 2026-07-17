# Grid World MDP Agent

This project demonstrates Markov Decision Processes (MDPs) solved via manually implemented **Value Iteration**, **Policy Iteration**, and model-free **Q-Learning** in a stochastic grid-world environment. It visualizes the computed state-value heatmaps, optimal policy directions, and convergence benchmarks.

## Real-World Analogy: Warehouse Robot Navigation under Uncertainty

Consider a self-driving warehouse robot tasked with fetching items from a storage bay (Goal `+1`) while avoiding dangerous areas like exposed high-voltage charging slots or deep drop-off docks (Hazard `-1`). 

Due to physical slip, dusty floors, or loose motor gearboxes, the robot's locomotion is **stochastic**: if it attempts to move forward, there is only an 80% chance it succeeds, and a 10% chance it slips left or right. The robot must plan its optimal route not just as a straight-line trajectory, but as a robust policy that determines the safest action for *every* location, minimizing steps (a constant step cost) and ensuring it stays far away from hazards.

---

## How It Works

### The Bellman Optimality Equation
Value Iteration solves for the optimal value function $V^*(s)$ for every state by iteratively applying the Bellman optimality equation:

$$V(s) \leftarrow \max_{a \in A} \sum_{s' \in S} P(s' | s, a) \left[ R(s, a, s') + \gamma V(s') \right]$$

1. **State Space $S$**: All valid grid locations $(row, col)$ excluding obstacles.
2. **Transition Probability $P(s' | s, a)$**: The probability of landing in state $s'$ when taking action $a$ in state $s$.
3. **Reward $R(s, a, s')$**: The step reward received (e.g. `-0.04` to encourage speed, `+1.0` for reaching the Goal, `-1.0` for entering the Hazard).
4. **Discount Factor $\gamma$**: Configurable parameter (default `0.9`) that adjusts how much the agent values immediate rewards versus future gains.

During each iteration, the solver updates the values of all states. When the maximum value update $\Delta = \max_s |V_{new}(s) - V(s)|$ drops below a convergence threshold (default `0.001`), the value function is considered converged, and the optimal policy is extracted greedily:

$$\pi^*(s) = \arg\max_{a \in A} \sum_{s'} P(s' | s, a) \left[ R(s, a, s') + \gamma V(s') \right]$$

---

## Project Structure

- `src/environment.py`: GridWorld coordinates, stochastic transitions, and rewards.
- `src/value_iteration.py`: Value Iteration solver using Bellman optimality updates.
- `src/policy_iteration.py`: Policy Iteration solver evaluating and improving policy alternatingly.
- `src/q_learning.py`: Model-Free Q-learning agent learning values through episodes of environment trial-and-error.
- `src/visualize.py`: Renders grid heatmaps, optimal policy arrow overlays, and convergence curves using Matplotlib.
- `src/main.py`: Command Line Interface to run and benchmark different solvers.
- `config/default_env.yaml`: YAML configuration for grid layouts and hyperparameters.
- `tests/test_value_iteration.py`: Unit test suite testing solvers on a small verifiable 3x3 grid.

---

## Installation & Setup

1. **Prerequisites**: Python 3.10+
2. **Clone / navigate to the folder**:
   ```bash
   cd "Grid World MDP Agent"
   ```
3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

---

## Usage

Run the main command line interface to execute, benchmark, and save plots:

```bash
# Run Value Iteration (Default Solver)
python src/main.py --config config/default_env.yaml --solver vi

# Run Policy Iteration
python src/main.py --config config/default_env.yaml --solver pi

# Run Q-Learning
python src/main.py --config config/default_env.yaml --solver ql --episodes 5000

# Run all solvers and compare performance
python src/main.py --config config/default_env.yaml --solver all
```

### Running Tests
Execute the unit tests using Python's built-in `unittest` framework:
```bash
python -m unittest discover -s tests
```

---

## Visualizations & Results

Plots are automatically saved to the `output/` folder.

### Value Heatmap & Policy Arrows
Below is the solved value heatmap and optimal policy for the default 5x5 grid. The color intensity represents state value (red for danger, green for goal). The arrows represent optimal actions ($\uparrow, \downarrow, \leftarrow, \rightarrow$).

![Value Heatmap & Optimal Policy](output/vi_heatmap.png)

### Solver Benchmark
Comparing computation time and convergence iterations between Value Iteration and Policy Iteration:

![Solver Benchmark](output/solver_comparison.png)

### Convergence Curves
The speed at which Value Iteration converges:

![Convergence Curve](output/vi_convergence.png)
