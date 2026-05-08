import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyArrowPatch
from gridworld_env import GridWorldEnv
from dqn_model import DQN


def load_state_dict_any(model_path, device):
    checkpoint = torch.load(model_path, map_location=device)
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
        state_dict = {
            key.replace("policy_net.", "", 1) if key.startswith("policy_net.") else key: value
            for key, value in state_dict.items()
        }
        return state_dict
    return checkpoint


def load_model(model_path, device):
    """Load the trained model."""
    env = GridWorldEnv(mode="random")
    state_dim = env.state_dim
    model = DQN(input_dim=state_dim, num_actions=4, hidden=256).to(device)
    model.load_state_dict(load_state_dict_any(model_path, device))
    model.eval()
    return model, env


def get_path(model, env, device, max_steps=200):
    """Get the path taken by the trained model."""
    state = env.reset()
    path = [env.player]
    actions_taken = []
    
    for step in range(max_steps):
        with torch.no_grad():
            s = torch.from_numpy(state).float().unsqueeze(0).to(device)
            qvals = model(s)
            action = int(qvals.argmax().item())
        
        state, reward, done, _ = env.step(action)
        path.append(env.player)
        actions_taken.append(action)
        
        if done:
            break
    
    return path, actions_taken


def draw_single_result(ax, env, path, title, show_legend=False):
    """Draw one gridworld result on a subplot."""
    for i in range(env.size + 1):
        ax.axhline(y=i, color='black', linewidth=1)
        ax.axvline(x=i, color='black', linewidth=1)

    for wall_y, wall_x in env.walls:
        rect = patches.Rectangle((wall_x, wall_y), 1, 1, linewidth=1,
                                 edgecolor='black', facecolor='darkgray', alpha=0.5)
        ax.add_patch(rect)

    pit_y, pit_x = env.pit
    ax.add_patch(patches.Rectangle((pit_x, pit_y), 1, 1, linewidth=1,
                                   edgecolor='red', facecolor='lightcoral', alpha=0.5))

    goal_y, goal_x = env.goal
    ax.add_patch(patches.Rectangle((goal_x, goal_y), 1, 1, linewidth=1,
                                   edgecolor='green', facecolor='lightgreen', alpha=0.5))

    start_y, start_x = env.player_start
    ax.add_patch(patches.Rectangle((start_x, start_y), 1, 1, linewidth=1,
                                   edgecolor='blue', facecolor='lightblue', alpha=0.5))

    for wall_y, wall_x in env.walls:
        ax.text(wall_x + 0.5, wall_y + 0.5, 'WALL', fontsize=9,
                ha='center', va='center', color='white', fontweight='bold')

    ax.text(pit_x + 0.5, pit_y + 0.5, 'PIT', fontsize=10,
            ha='center', va='center', color='darkred', fontweight='bold')
    ax.text(goal_x + 0.5, goal_y + 0.5, 'GOAL', fontsize=10,
            ha='center', va='center', color='darkgreen', fontweight='bold')
    ax.text(start_x + 0.5, start_y + 0.5, 'START', fontsize=10,
            ha='center', va='center', color='darkblue', fontweight='bold')

    for i in range(len(path) - 1):
        y1, x1 = path[i]
        y2, x2 = path[i + 1]
        if (y1, x1) != (y2, x2):
            ax.add_patch(FancyArrowPatch((x1 + 0.5, y1 + 0.5),
                                         (x2 + 0.5, y2 + 0.5),
                                         arrowstyle='->', mutation_scale=16,
                                         linewidth=2.2, color='blue', alpha=0.7))
        if (y1, x1) != env.player_start and (y1, x1) != env.goal:
            ax.text(x1 + 0.7, y1 + 0.2, str(i), fontsize=8,
                    ha='center', va='center', color='gray', alpha=0.6)

    ax.set_xlim(0, env.size)
    ax.set_ylim(0, env.size)
    ax.set_aspect('equal')
    ax.invert_yaxis()
    ax.set_xticks(range(env.size + 1))
    ax.set_yticks(range(env.size + 1))
    ax.set_xticklabels(range(env.size + 1))
    ax.set_yticklabels(range(env.size + 1))
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)

    if show_legend:
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor='lightblue', edgecolor='blue', label='START'),
            Patch(facecolor='lightgreen', edgecolor='green', label='GOAL'),
            Patch(facecolor='lightcoral', edgecolor='red', label='PIT'),
            Patch(facecolor='darkgray', edgecolor='black', label='WALL'),
        ]
        ax.legend(handles=legend_elements, loc='upper left', fontsize=9)


def plot_paths(results, save_path="gridworld_path.png"):
    """Plot multiple gridworld results in one figure."""
    fig, axes = plt.subplots(1, len(results), figsize=(6 * len(results), 6))
    if len(results) == 1:
        axes = [axes]

    for idx, (env, path, actions_taken, seed) in enumerate(results):
        title = (
            f"Result {idx + 1} (seed={seed})\n"
            f"Start={env.player_start}, Goal={env.goal}\n"
            f"Steps={len(path) - 1}, Success={path[-1] == env.goal}"
        )
        draw_single_result(axes[idx], env, path, title, show_legend=(idx == 0))

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Path visualization saved to {save_path}")
    plt.close()

    return results


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model_path = "dqn_random_mode_optimized.pth"
    model, _ = load_model(model_path, device)
    print(f"Model loaded from {model_path}")

    seeds = list(range(0, 200))
    results = []
    for seed in seeds:
        env = GridWorldEnv(mode="random", seed=seed)
        path, actions_taken = get_path(model, env, device)
        success = path[-1] == env.goal
        print(f"Seed {seed}: start={env.player_start}, goal={env.goal}, pit={env.pit}, walls={env.walls}, success={success}, steps={len(path) - 1}")
        if success:
            results.append((env, path, actions_taken, seed))
        if len(results) == 3:
            break

    if len(results) < 3:
        print(f"Warning: only found {len(results)} successful results; plotting available successes plus failures if needed.")
        for seed in seeds:
            if len(results) == 3:
                break
            if any(item[3] == seed for item in results):
                continue
            env = GridWorldEnv(mode="random", seed=seed)
            path, actions_taken = get_path(model, env, device)
            results.append((env, path, actions_taken, seed))

    plot_paths(results)

    print("\n=== Path Summary ===")
    for idx, (env, path, _, seed) in enumerate(results, start=1):
        print(f"Result {idx} | Seed: {seed}")
        print(f"Start: {env.player_start}")
        print(f"Goal: {env.goal}")
        print(f"Pit: {env.pit}")
        print(f"Walls: {env.walls}")
        print(f"Final position: {path[-1]}")
        print(f"Steps taken: {len(path) - 1}")
        print(f"Success: {path[-1] == env.goal}")
        print()


if __name__ == "__main__":
    main()
