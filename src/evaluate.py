"""
Evaluate a trained CNN or GNN checkpoint and print a per-class accuracy table.

Usage:
    python src/evaluate.py --ckpt checkpoints/cnn/resnet32/best_model.pt --mode cnn
    python src/evaluate.py --ckpt checkpoints/gnn/gcn/best_model.pt --mode gnn --model gcn
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn as nn
import numpy as np

from data.datasets import get_cnn_loaders, get_gnn_loaders, CLASSES
from models.cnn import build_cnn
from models.gnn import build_gnn
from utils import count_parameters


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt",       type=str, required=True)
    parser.add_argument("--mode",       type=str, required=True, choices=["cnn", "gnn"])
    parser.add_argument("--model",      type=str, default=None)
    parser.add_argument("--data_root",  type=str, default="data")
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--n_segments", type=int, default=75)
    return parser.parse_args()


@torch.no_grad()
def evaluate_cnn(model: nn.Module, loader, device: torch.device) -> dict:
    model.eval()
    n_classes = len(CLASSES)
    correct = torch.zeros(n_classes, dtype=torch.long)
    total   = torch.zeros(n_classes, dtype=torch.long)

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        preds = model(images).argmax(dim=1)
        for c in range(n_classes):
            mask = labels == c
            correct[c] += (preds[mask] == labels[mask]).sum()
            total[c]   += mask.sum()

    per_class = (correct.float() / total.float() * 100).numpy()
    return {"per_class_acc": per_class, "top1": per_class.mean()}


@torch.no_grad()
def evaluate_gnn(model: nn.Module, loader, device: torch.device) -> dict:
    model.eval()
    n_classes = len(CLASSES)
    correct = torch.zeros(n_classes, dtype=torch.long)
    total   = torch.zeros(n_classes, dtype=torch.long)

    for batch, labels in loader:
        batch  = batch.to(device)
        labels = labels.to(device)
        preds  = model(batch.x, batch.edge_index, batch.batch).argmax(dim=1)
        for c in range(n_classes):
            mask = labels == c
            correct[c] += (preds[mask] == labels[mask]).sum()
            total[c]   += mask.sum()

    per_class = (correct.float() / total.float() * 100).numpy()
    return {"per_class_acc": per_class, "top1": per_class.mean()}


def print_results(results: dict, model_name: str, n_params: int) -> None:
    per_class = results["per_class_acc"]
    print(f"\n{'='*52}")
    print(f"  Model : {model_name}  ({n_params:,} parameters)")
    print(f"  Top-1 : {results['top1']:.2f}%")
    print(f"{'='*52}")
    print(f"  {'Class':<14} {'Accuracy':>10}")
    print(f"  {'-'*26}")
    for cls, acc in zip(CLASSES, per_class):
        bar = "█" * int(acc / 5)
        print(f"  {cls:<14} {acc:>6.2f}%  {bar}")
    print(f"{'='*52}\n")


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    cfg  = ckpt.get("cfg", {})
    model_name = args.model or cfg.get("model", "unknown")

    if args.mode == "cnn":
        _, loader = get_cnn_loaders(args.data_root, batch_size=args.batch_size, augment=False)
        model = build_cnn(model_name, num_classes=10).to(device)
        model.load_state_dict(ckpt["model"])
        results = evaluate_cnn(model, loader, device)
    else:
        _, loader = get_gnn_loaders(
            args.data_root, batch_size=args.batch_size,
            n_segments=args.n_segments, cache_dir="data/graph_cache"
        )
        common = dict(in_features=5, hidden_dim=cfg.get("hidden_dim", 128),
                      num_layers=cfg.get("num_layers", 4), num_classes=10,
                      dropout=cfg.get("dropout", 0.3), pool=cfg.get("pool", "mean"))
        if model_name == "gat":
            common["heads"] = cfg.get("heads", 4)
            common["hidden_dim"] //= common["heads"]
        if model_name == "sage":
            common["jk"] = True
        model = build_gnn(model_name, **common).to(device)
        model.load_state_dict(ckpt["model"])
        results = evaluate_gnn(model, loader, device)

    print_results(results, model_name, count_parameters(model))


if __name__ == "__main__":
    main()
