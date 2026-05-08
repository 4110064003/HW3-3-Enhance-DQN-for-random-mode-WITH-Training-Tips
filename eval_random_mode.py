import torch
import numpy as np
from dqn_model import DQN
from gridworld_env import GridWorldEnv


def load_state_dict_any(path, model):
    """Load state dict from checkpoint, handling both raw and Lightning formats."""
    checkpoint = torch.load(path, map_location="cpu")
    
    if isinstance(checkpoint, dict):
        if "state_dict" in checkpoint:
            # Lightning checkpoint format
            state_dict = checkpoint["state_dict"]
            # Remove 'policy_net.' prefix from Lightning checkpoint
            cleaned_state = {}
            for k, v in state_dict.items():
                if k.startswith("policy_net."):
                    new_key = k.replace("policy_net.", "")
                    cleaned_state[new_key] = v
                else:
                    cleaned_state[k] = v
            model.load_state_dict(cleaned_state)
        else:
            # Raw state dict
            model.load_state_dict(checkpoint)
    
    return model


def eval_random_env(model_path, num_episodes=5, seed=42):
    """Evaluate trained model on random environments."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    # Load model
    env_template = GridWorldEnv(mode="random", seed=seed)
    model = DQN(input_dim=env_template.state_dim, num_actions=4, hidden=256)
    model = load_state_dict_any(model_path, model)
    model.eval()
    
    print(f"=== Evaluating Random Mode Model ===")
    print(f"Model: {model_path}")
    print(f"Testing on {num_episodes} random environments\n")
    
    successes = 0
    total_steps = 0
    total_reward = 0
    
    for ep in range(num_episodes):
        env = GridWorldEnv(mode="random", seed=seed + ep)
        state = env.reset()
        done = False
        episode_reward = 0.0
        steps = 0
        
        print(f"Episode {ep + 1}:")
        print(f"  Start: {env.player_start}, Goal: {env.goal}")
        print(f"  Pit: {env.pit}, Walls: {env.walls}")
        
        while not done:
            with torch.no_grad():
                s = torch.from_numpy(state).float().unsqueeze(0)
                qvals = model(s)
                action = int(qvals.argmax(dim=1).item())
            
            next_state, reward, done, _ = env.step(action)
            state = next_state
            episode_reward += reward
            steps += 1
            
            if steps >= 200:
                done = True
        
        success = 1 if env.player == env.goal else 0
        successes += success
        total_steps += steps
        total_reward += episode_reward
        
        print(f"  Reward: {episode_reward:.1f}, Steps: {steps}, Success: {'✓' if success else '✗'}")
        print()
    
    avg_reward = total_reward / num_episodes
    success_rate = successes / num_episodes * 100
    avg_steps = total_steps / num_episodes
    
    print(f"=== Summary ===")
    print(f"Success Rate: {success_rate:.1f}% ({successes}/{num_episodes})")
    print(f"Average Reward: {avg_reward:.2f}")
    print(f"Average Steps: {avg_steps:.1f}")


if __name__ == "__main__":
    eval_random_env("dqn_random_mode_optimized.pth", num_episodes=10, seed=123)
