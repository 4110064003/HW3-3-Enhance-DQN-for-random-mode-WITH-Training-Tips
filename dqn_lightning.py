from collections import deque

import pytorch_lightning as pl
import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import Dataset

from dqn_model import DQN
from gridworld_env import GridWorldEnv
from replay_buffer import ReplayBuffer


class EpisodeIndexDataset(Dataset):
    def __init__(self, episodes):
        self.episodes = int(episodes)

    def __len__(self):
        return self.episodes

    def __getitem__(self, index):
        return index


def write_training_log(episode_history, log_path="training_log.txt"):
    if not episode_history:
        return

    rewards = [item["reward"] for item in episode_history]
    with open(log_path, "w", encoding="utf-8") as f:
        for i, item in enumerate(episode_history, start=1):
            avg_reward = float(np.mean(rewards[max(0, i - 50):i]))
            f.write(
                f"Episode {i}\tAvgReward {avg_reward:.2f}\tReward {item['reward']:.2f}\t"
                f"Loss {item['loss']:.4f}\tEps {item['epsilon']:.3f}\tSteps {item['steps']}\n"
            )


class DQNLightning(pl.LightningModule):
    def __init__(
        self,
        episodes=500,
        batch_size=64,
        gamma=0.99,
        lr=1e-3,
        capacity=10000,
        target_update=10,
        seed=0,
        hidden=128,
        eps_start=1.0,
        eps_final=0.05,
        eps_decay=5000,
        model_path="artifacts/dqn_gridworld.pth",
        env_mode="static",
        save_every=250,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.automatic_optimization = False

        self.env = GridWorldEnv(mode=env_mode, seed=seed)
        self.state_dim = self.env.state_dim
        self.n_actions = 4

        self.policy_net = DQN(input_dim=self.state_dim, num_actions=self.n_actions, hidden=hidden)
        self.target_net = DQN(input_dim=self.state_dim, num_actions=self.n_actions, hidden=hidden)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.replay = ReplayBuffer(capacity)
        self.frame_idx = 0
        self.episode_idx = 0
        self.episode_history = []
        self.recent_rewards = deque(maxlen=50)
        self.best_reward = float("-inf")
        self.model_path = model_path
        self.save_every = save_every
        self.optimizer_step_count = 0

    def forward(self, x):
        return self.policy_net(x)

    def epsilon_by_frame(self, frame_idx):
        return self.hparams.eps_final + (
            self.hparams.eps_start - self.hparams.eps_final
        ) * np.exp(-1.0 * frame_idx / self.hparams.eps_decay)

    def _select_action(self, state, epsilon):
        if np.random.rand() < epsilon:
            return np.random.randint(self.n_actions)

        with torch.no_grad():
            s = torch.from_numpy(state).float().unsqueeze(0).to(self.device)
            qvals = self.policy_net(s)
            return int(qvals.argmax(dim=1).item())

    def _run_episode(self):
        state = self.env.reset()
        episode_reward = 0.0
        done = False
        steps = 0
        last_loss = None
        optimizer_steps = 0

        optimizer = self.optimizers()
        scheduler = self.lr_schedulers()

        while not done:
            epsilon = self.epsilon_by_frame(self.frame_idx)
            self.frame_idx += 1
            action = self._select_action(state, epsilon)

            next_state, reward, done, _ = self.env.step(action)
            self.replay.push(state, action, reward, next_state, done)
            state = next_state
            episode_reward += reward
            steps += 1

            if len(self.replay) >= self.hparams.batch_size:
                loss = self._sample_loss()
                optimizer.zero_grad()
                self.manual_backward(loss)
                torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 1.0)
                optimizer.step()
                optimizer_steps += 1
                self.optimizer_step_count += 1
                last_loss = loss

                if self.optimizer_step_count % self.hparams.target_update == 0:
                    self.target_net.load_state_dict(self.policy_net.state_dict())

        if optimizer_steps > 0:
            scheduler.step()

        if last_loss is None:
            last_loss = torch.tensor(0.0, device=self.device)

        return episode_reward, steps, epsilon, last_loss

    def _sample_loss(self):
        if len(self.replay) < self.hparams.batch_size:
            dummy = torch.zeros((1, self.state_dim), device=self.device)
            return self.policy_net(dummy).sum() * 0.0

        states, actions, rewards, next_states, dones = self.replay.sample(self.hparams.batch_size)
        states_v = torch.from_numpy(states).float().to(self.device)
        next_states_v = torch.from_numpy(next_states).float().to(self.device)
        actions_v = torch.from_numpy(actions).long().to(self.device)
        rewards_v = torch.from_numpy(rewards).float().to(self.device)
        done_mask = torch.from_numpy(dones).float().to(self.device)

        q_values = self.policy_net(states_v).gather(1, actions_v.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            next_actions = self.policy_net(next_states_v).argmax(dim=1, keepdim=True)
            next_q_values = self.target_net(next_states_v).gather(1, next_actions).squeeze(1)
            expected_q = rewards_v + self.hparams.gamma * next_q_values * (1.0 - done_mask)

        return F.smooth_l1_loss(q_values, expected_q)

    def training_step(self, batch, batch_idx):
        episode_reward, steps, epsilon, loss = self._run_episode()

        self.episode_idx += 1
        self.best_reward = max(self.best_reward, episode_reward)
        self.recent_rewards.append(episode_reward)
        avg_reward = float(np.mean(self.recent_rewards)) if self.recent_rewards else episode_reward

        self.log("train/loss", loss, prog_bar=True, on_step=True, on_epoch=False)
        self.log("train/episode_reward", episode_reward, prog_bar=True, on_step=True, on_epoch=False)
        self.log("train/avg_reward", avg_reward, prog_bar=True, on_step=True, on_epoch=False)
        self.log("train/epsilon", epsilon, prog_bar=False, on_step=True, on_epoch=False)

        self.episode_history.append(
            {
                "episode": self.episode_idx,
                "reward": float(episode_reward),
                "loss": float(loss.detach().item()),
                "epsilon": float(epsilon),
                "steps": int(steps),
            }
        )

        if self.episode_idx % self.save_every == 0:
            # ensure parent dir exists before saving
            from pathlib import Path

            Path(self.model_path).parent.mkdir(parents=True, exist_ok=True)
            torch.save(self.policy_net.state_dict(), self.model_path)

        if self.episode_idx % 10 == 0:
            self.print(
                f"Episode {self.episode_idx}\tAvgReward {avg_reward:.2f}\t"
                f"Best {self.best_reward:.2f}\tEps {epsilon:.3f}"
            )

        return loss

    def on_train_end(self):
        from pathlib import Path

        Path(self.model_path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.policy_net.state_dict(), self.model_path)

    def configure_optimizers(self):
        optimizer = Adam(self.policy_net.parameters(), lr=self.hparams.lr)
        scheduler = CosineAnnealingLR(optimizer, T_max=max(1, self.hparams.episodes), eta_min=self.hparams.lr * 0.1)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
            },
        }