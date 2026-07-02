"""
Train a CNN model on CIFAR-10.

Usage:
    python src/train_cnn.py --config configs/cnn_config.yaml
    python src/train_cnn.py --model resnet32 --epochs 200 --lr 0.1

Supports: basic, resnet20, resnet32, resnet56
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

from data.datasets import get_cnn_loaders
from models.cnn import build_cnn
from utils import AverageMeter, accuracy, save_checkpoint, TrainLogger, count_parameters


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train CNN on CIFAR-10")
    parser.add_argument("--config",    type=str, default=None)
    parser.add_argument("--model",     type=str, default="resnet32")
    parser.add_argument("--epochs",    type=int, default=200)
    parser.add_argument("--lr",        type=float, default=0.1)
    parser.add_argument("--batch_size",type=int, default=128)
    parser.add_argument("--wd",        type=float, default=5e-4)
    parser.add_argument("--dropout",   type=float, default=0.3)
    parser.add_argument("--data_root", type=str, default="data")
    parser.add_argument("--save_dir",  type=str, default="checkpoints/cnn")
    parser.add_argument("--log_dir",   type=str, default="logs")
    parser.add_argument("--seed",      type=int, default=42)
    parser.add_argument("--workers",   type=int, default=4)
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


def train_epoch(
    model: nn.Module,
    loader,
    optimizer: optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    scaler: torch.cuda.amp.GradScaler,
) -> tuple[float, float]:
    model.train()
    loss_meter = AverageMeter()
    acc_meter  = AverageMeter()

    for images, labels in loader:
        images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
            logits = model(images)
            loss = criterion(logits, labels)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        acc1 = accuracy(logits.detach(), labels)[0]
        loss_meter.update(loss.item(), images.size(0))
        acc_meter.update(acc1, images.size(0))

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

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
            logits = model(images)
            loss = criterion(logits, labels)
        acc1 = accuracy(logits, labels)[0]
        loss_meter.update(loss.item(), images.size(0))
        acc_meter.update(acc1, images.size(0))

    return loss_meter.avg, acc_meter.avg


def build_scheduler(optimizer, cfg: dict):
    """Cosine annealing with linear warmup (5 epochs)."""
    warmup = optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1, total_iters=5)
    cosine = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["epochs"] - 5, eta_min=1e-5)
    return optim.lr_scheduler.SequentialLR(optimizer, [warmup, cosine], milestones=[5])


def main() -> None:
    args = parse_args()
    cfg  = load_config(args)
    set_seed(cfg["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    train_loader, test_loader = get_cnn_loaders(
        root=cfg["data_root"],
        batch_size=cfg["batch_size"],
        num_workers=cfg["workers"],
    )

    model = build_cnn(cfg["model"], num_classes=10, dropout=cfg.get("dropout", 0.3))
    model = model.to(device)
    print(f"Model: {cfg['model']}  |  Parameters: {count_parameters(model):,}")

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.SGD(
        model.parameters(), lr=cfg["lr"], momentum=0.9,
        weight_decay=cfg["wd"], nesterov=True,
    )
    scheduler = build_scheduler(optimizer, cfg)
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")

    save_dir = Path(cfg["save_dir"]) / cfg["model"]
    log_path = Path(cfg["log_dir"]) / f"cnn_{cfg['model']}.jsonl"
    logger   = TrainLogger(log_path)

    best_acc = 0.0
    for epoch in range(1, cfg["epochs"] + 1):
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion, device, scaler)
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
