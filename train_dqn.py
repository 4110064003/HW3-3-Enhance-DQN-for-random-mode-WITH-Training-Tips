import argparse
from pathlib import Path

import pytorch_lightning as pl
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import LearningRateMonitor
from pytorch_lightning.loggers import CSVLogger
from torch.utils.data import DataLoader

from dqn_lightning import DQNLightning, EpisodeIndexDataset, write_training_log


def train(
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
    log_path="artifacts/training_history.txt",
    env_mode="static",
):
    pl.seed_everything(seed, workers=True)

    model_path = str(Path(model_path).resolve())
    log_path = str(Path(log_path).resolve())

    model = DQNLightning(
        episodes=episodes,
        batch_size=batch_size,
        gamma=gamma,
        lr=lr,
        capacity=capacity,
        target_update=target_update,
        seed=seed,
        hidden=hidden,
        eps_start=eps_start,
        eps_final=eps_final,
        eps_decay=eps_decay,
        model_path=model_path,
        env_mode=env_mode,
        save_every=100,
    )

    train_loader = DataLoader(EpisodeIndexDataset(episodes), batch_size=1, shuffle=False)
    logger = CSVLogger("logs", name="dqn_gridworld")

    trainer = Trainer(
        max_epochs=1,
        accelerator="auto",
        devices="auto",
        logger=logger,
        enable_checkpointing=False,
        log_every_n_steps=1,
        enable_model_summary=False,
        enable_progress_bar=True,
        callbacks=[LearningRateMonitor(logging_interval="step")],
    )

    trainer.fit(model, train_dataloaders=train_loader)
    # ensure parent dir for log exists
    from pathlib import Path

    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    write_training_log(model.episode_history, log_path)
    print(f"Training finished. Model saved to {Path(model_path).resolve()}")
    print(f"Training log saved to {Path(log_path).resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--capacity", type=int, default=10000)
    parser.add_argument("--target_update", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--eps_start", type=float, default=1.0)
    parser.add_argument("--eps_final", type=float, default=0.05)
    parser.add_argument("--eps_decay", type=int, default=5000)
    parser.add_argument("--model_path", type=str, default="dqn_gridworld.pth")
    parser.add_argument("--log_path", type=str, default="training_history.txt")
    parser.add_argument("--env_mode", type=str, default="static", choices=["static", "random"], help="Environment mode: 'static' for fixed positions, 'random' for randomized positions")
    args = parser.parse_args()
    train(
        episodes=args.episodes,
        batch_size=args.batch_size,
        gamma=args.gamma,
        lr=args.lr,
        capacity=args.capacity,
        target_update=args.target_update,
        seed=args.seed,
        hidden=args.hidden,
        eps_start=args.eps_start,
        eps_final=args.eps_final,
        eps_decay=args.eps_decay,
        model_path=args.model_path,
        log_path=args.log_path,
        env_mode=args.env_mode,
    )
