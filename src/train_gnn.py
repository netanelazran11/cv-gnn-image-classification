"""
Train a GNN model on CIFAR-10 superpixel graphs.

Usage:
    python src/train_gnn.py --config configs/gnn_config.yaml
    python src/train_gnn.py --model gcn --epochs 100 --lr 5e-4

Supported models: gcn, gat, sage
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import yaml

from data.datasets import get_gnn_loaders
from models.gnn import build_gnn
from utils import AverageMeter, accuracy, save_checkpoint, TrainLogger, count_parameters


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train GNN on CIFAR-10 superpixel graphs")
    parser.add_argument("--config",     type=str, default=None)
    parser.add_argument("--model",      type=str, default="gcn",  choices=["gcn", "gat", "sage"])
    parser.add_argument("--epochs",     type=int, default=150)
    parser.add_argument("--lr",         type=float, default=5e-4)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--wd",         type=float, default=1e-4)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--num_layers", type=int, default=4)
    parser.add_argument("--dropout",    type=float, default=0.3)
    parser.add_argument("--pool",       type=str, default="mean", choices=["mean", "max", "add"])
    parser.add_argument("--n_segments", type=int, default=75)
    parser.add_argument("--heads",      type=int, default=4,
                        help="Attention heads for GAT only")
    parser.add_argument("--data_root",  type=str, default="data")
    parser.add_argument("--cache_dir",  type=str, default="data/graph_cache")
    parser.add_argument("--save_dir",   type=str, default="checkpoints/gnn")
    parser.add_argument("--log_dir",    type=str, default="logs")
    parser.add_argument("--seed",       type=int, default=42)
    parser.add_argument("--workers",    type=int, default=4)
    return parser.parse_args()


def load_config(args: argparse.Namespace) -> dict:
    cfg = vars(args).copy()
    if args.config:
        with open(args.config) as f:
            cfg.update(yaml.safe_load(f))
    return cfg


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model_from_cfg(cfg: dict) -> nn.Module:
    IN_FEATURES = 5  # [R, G, B, cx, cy]
    common = dict(
        in_features=IN_FEATURES,
        hidden_dim=cfg["hidden_dim"],
        num_layers=cfg["num_layers"],
        num_classes=10,
        dropout=cfg["dropout"],
        pool=cfg["pool"],
    )
    if cfg["model"] == "gat":
        common["heads"] = cfg.get("heads", 4)
        common["hidden_dim"] = cfg["hidden_dim"] // cfg.get("heads", 4)
    if cfg["model"] == "sage":
        common["jk"] = True
    return build_gnn(cfg["model"], **common)


def train_epoch(
    model: nn.Module,
    loader,
    optimizer: optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    model.train()
    loss_meter = AverageMeter()
    acc_meter  = AverageMeter()

    for batch, labels in loader:
        batch  = batch.to(device)
        labels = labels.to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(batch.x, batch.edge_index, batch.batch)
        loss   = criterion(logits, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        acc1 = accuracy(logits.detach(), labels)[0]
        loss_meter.update(loss.item(), labels.size(0))
        acc_meter.update(acc1, labels.size(0))

    return loss_meter.avg, acc_meter.avg


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    loss_meter = AverageMeter()
    acc_meter  = AverageMeter()

    for batch, labels in loader:
        batch  = batch.to(device)
        labels = labels.to(device)
        logits = model(batch.x, batch.edge_index, batch.batch)
        loss   = criterion(logits, labels)
        acc1   = accuracy(logits, labels)[0]
        loss_meter.update(loss.item(), labels.size(0))
        acc_meter.update(acc1, labels.size(0))

    return loss_meter.avg, acc_meter.avg


def main() -> None:
    args = parse_args()
    cfg  = load_config(args)
    set_seed(cfg["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    train_loader, test_loader = get_gnn_loaders(
        root=cfg["data_root"],
        batch_size=cfg["batch_size"],
        num_workers=cfg["workers"],
        n_segments=cfg["n_segments"],
        cache_dir=cfg.get("cache_dir"),
    )

    model = build_model_from_cfg(cfg).to(device)
    print(f"Model: {cfg['model']}  |  Parameters: {count_parameters(model):,}")

    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["epochs"], eta_min=1e-6)

    save_dir = Path(cfg["save_dir"]) / cfg["model"]
    log_path = Path(cfg["log_dir"]) / f"gnn_{cfg['model']}.jsonl"
    logger   = TrainLogger(log_path)

    best_acc = 0.0
    for epoch in range(1, cfg["epochs"] + 1):
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion, device)
        test_loss,  test_acc  = evaluate(model, test_loader, criterion, device)
        scheduler.step()

        metrics = {
            "train_loss": train_loss, "train_acc1": train_acc,
            "test_loss":  test_loss,  "test_acc1":  test_acc,
            "lr": optimizer.param_groups[0]["lr"],
        }
        logger.log(epoch, metrics)

        is_best = test_acc > best_acc
        best_acc = max(best_acc, test_acc)
        save_checkpoint(
            {"epoch": epoch, "model": model.state_dict(), "best_acc": best_acc, "cfg": cfg},
            save_dir=save_dir, is_best=is_best,
        )

    logger.close()
    print(f"\nBest test accuracy: {best_acc:.2f}%")


if __name__ == "__main__":
    main()
