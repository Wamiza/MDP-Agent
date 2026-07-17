import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches

def plot_value_heatmap(env, V, policy, save_path=None, title="Value Function & Optimal Policy"):
    """
    Render the grid world as a value heatmap with overlaid optimal policy arrows.
    
    Args:
        env (GridWorld): The GridWorld environment.
        V (dict): State values.
        policy (dict): Optimal policy mapping states to actions.
        save_path (str): Filepath to save the plot.
        title (str): Title of the plot.
    """
    height, width = env.height, env.width
    
    # 1. Create value matrix for plotting (obstacles are filled with NaN for distinct representation)
    value_grid = np.zeros((height, width))
    for r in range(height):
        for c in range(width):
            state = (r, c)
            if env.is_obstacle(state):
                value_grid[r][c] = np.nan
            else:
                value_grid[r][c] = V.get(state, 0.0)
                
    # 2. Setup Plot
    fig, ax = plt.subplots(figsize=(width * 1.8, height * 1.8))
    
    # Define custom diverging colormap (crimson/red for low value, neutral for 0, emerald/green for high)
    cmap = plt.colormaps['RdYlGn'].copy()
    cmap.set_bad(color='#d3d3d3')  # Grey color for obstacles
    
    # Render value heatmap
    # Using vmin/vmax to center normal cells relative to Goals (+1.0) and Hazards (-1.0)
    im = ax.imshow(value_grid, cmap=cmap, vmin=-1.0, vmax=1.0, aspect='equal')
    
    # Add grid lines
    ax.set_xticks(np.arange(width) - 0.5, minor=True)
    ax.set_yticks(np.arange(height) - 0.5, minor=True)
    ax.grid(which="minor", color="black", linestyle='-', linewidth=2)
    ax.tick_params(which="minor", bottom=False, left=False)
    
    # Labels for axes
    ax.set_xticks(np.arange(width))
    ax.set_yticks(np.arange(height))
    ax.set_xticklabels([f"C{c}" for c in range(width)])
    ax.set_yticklabels([f"R{r}" for r in range(height)])
    
    # Remove outer spines
    for spine in ax.spines.values():
        spine.set_visible(False)
        
    # 3. Add text and arrow overlays
    for r in range(height):
        for c in range(width):
            state = (r, c)
            cell_type = env.get_cell_type(state)
            
            if cell_type == 'O':
                # Obstacle representation
                ax.text(c, r, 'Obstacle\n(X)', ha="center", va="center", 
                        color="#555555", weight="bold", fontsize=10)
                # Draw diagonal hatch lines inside obstacle for premium look
                rect = patches.Rectangle((c-0.5, r-0.5), 1, 1, fill=False, hatch='//', edgecolor='#999999')
                ax.add_patch(rect)
                continue
                
            val = V.get(state, 0.0)
            
            # Construct label
            label = ""
            if cell_type == 'G':
                label = f"Goal (+1.0)\n[Terminal]"
                color = "darkgreen"
                weight = "bold"
            elif cell_type == 'H':
                label = f"Hazard (-1.0)\n[Terminal]"
                color = "darkred"
                weight = "bold"
            elif cell_type == 'S':
                label = f"Start (S)\nV: {val:.2f}"
                color = "blue"
                weight = "semibold"
            else:
                label = f"V: {val:.2f}"
                color = "black"
                weight = "normal"
                
            ax.text(c, r - 0.25 if not env.is_terminal(state) else r, label, 
                    ha="center", va="center", color=color, weight=weight, fontsize=10)
            
            # Draw policy arrows for non-terminal cells
            if not env.is_terminal(state):
                action = policy.get(state)
                if action:
                    # Arrow components mapping: (dx, dy) in pixel coordinates
                    # UP moves along negative Y-axis, DOWN moves along positive Y-axis
                    dx, dy = 0, 0
                    if action == 'UP':
                        dy = -0.25
                    elif action == 'DOWN':
                        dy = 0.25
                    elif action == 'LEFT':
                        dx = -0.25
                    elif action == 'RIGHT':
                        dx = 0.25
                        
                    ax.arrow(c, r + 0.15, dx, dy, head_width=0.08, head_length=0.08, 
                             fc='black', ec='black', length_includes_head=True)
                    
    # Add Colorbar
    cbar = fig.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label('State Value V(s)', rotation=270, labelpad=15)
    
    plt.title(title, pad=15, fontsize=14, weight="bold")
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved value heatmap to {save_path}")
    plt.close()

def plot_convergence_curve(delta_history, save_path=None, title="Value Iteration Convergence"):
    """
    Plot the value function delta (change in values) across iterations.
    
    Args:
        delta_history (list): Max value difference at each iteration.
        save_path (str): Filepath to save the plot.
        title (str): Title of the plot.
    """
    plt.figure(figsize=(8, 5))
    plt.plot(range(1, len(delta_history) + 1), delta_history, marker='o', color='purple', linestyle='-', linewidth=2, markersize=4)
    plt.xlabel('Iteration Number', fontsize=11)
    plt.ylabel(r'Max Value Change ($\Delta$)', fontsize=11)
    plt.title(title, fontsize=13, weight="bold", pad=12)
    plt.grid(True, linestyle='--', alpha=0.6)
    
    # Draw convergence threshold reference line
    # Default threshold from solver is ~0.001
    plt.axhline(y=0.001, color='red', linestyle=':', label='Threshold (0.001)', linewidth=1.5)
    plt.yscale('log')
    plt.legend()
    
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved convergence curve to {save_path}")
    plt.close()

def plot_solver_comparison(solvers_data, save_path=None):
    """
    Plot a side-by-side benchmark comparison of convergence speeds.
    
    Args:
        solvers_data (dict): Dictionary with keys like 'Value Iteration', 'Policy Iteration'
                             containing dict values: {'iterations': int, 'time': float}
        save_path (str): Filepath to save the plot.
    """
    names = list(solvers_data.keys())
    iterations = [solvers_data[name]['iterations'] for name in names]
    times = [solvers_data[name]['time'] * 1000 for name in names]  # Convert to ms
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.5))
    
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
    
    # 1. Iterations Plot
    bars1 = ax1.bar(names, iterations, color=colors[:len(names)], width=0.5, edgecolor='black', alpha=0.85)
    ax1.set_title('Iterations to Convergence', weight='bold')
    ax1.set_ylabel('Number of Iterations')
    ax1.grid(axis='y', linestyle='--', alpha=0.5)
    for bar in bars1:
        yval = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2, yval + (yval * 0.02), f'{yval}', ha='center', va='bottom', weight='bold')
        
    # 2. Time Plot
    bars2 = ax2.bar(names, times, color=colors[:len(names)], width=0.5, edgecolor='black', alpha=0.85)
    ax2.set_title('Computation Time', weight='bold')
    ax2.set_ylabel('Execution Time (ms)')
    ax2.grid(axis='y', linestyle='--', alpha=0.5)
    for bar in bars2:
        yval = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2, yval + (yval * 0.02), f'{yval:.2f} ms', ha='center', va='bottom', weight='bold')
        
    plt.suptitle('Solver Convergence Benchmark', fontsize=14, weight='bold', y=0.98)
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved benchmark comparison to {save_path}")
    plt.close()


def plot_q_learning_rewards(reward_history, save_path=None):
    """
    Plot the rolling average of rewards per episode for Q-learning.
    
    Args:
        reward_history (list): Raw rewards per training episode.
        save_path (str): Filepath to save the plot.
    """
    plt.figure(figsize=(8, 4))
    # Smooth the rewards using a rolling window of 100 episodes
    window = min(100, len(reward_history))
    smoothed = np.convolve(reward_history, np.ones(window)/window, mode='valid')
    plt.plot(range(window, len(reward_history) + 1), smoothed, color='teal', linewidth=1.5)
    plt.xlabel('Episode', fontsize=11)
    plt.ylabel(f'Smoothed Reward (window={window})', fontsize=11)
    plt.title('Q-Learning Training Progress', fontsize=13, weight="bold", pad=12)
    plt.grid(True, linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved Q-Learning reward curve to {save_path}")
    plt.close()

