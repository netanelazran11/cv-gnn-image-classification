"""
Training utilities: metrics, logging, checkpointing, and visualization helpers.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

class AverageMeter:
    """Tracks running mean of a scalar (e.g., loss or accuracy)."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = self.avg = self.sum = self.count = 0.0

    def update(self, val: float, n: int = 1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def accuracy(logits: torch.Tensor, targets: torch.Tensor, topk: tuple[int, ...] = (1,)) -> list[float]:
    """Compute top-k accuracy (%) for a batch."""
    with torch.no_grad():
        maxk = max(topk)
        batch_size = targets.size(0)
        _, pred = logits.topk(maxk, dim=1, largest=True, sorted=True)
        pred = pred.t()
        correct = pred.eq(targets.view(1, -1).expand_as(pred))
        results = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum()
            results.append((correct_k / batch_size * 100).item())
    return results


# ---------------------------------------------------------------------------
# Checkpointing
# ---------------------------------------------------------------------------

def save_checkpoint(
    state: dict[str, Any],
    save_dir: str | Path,
    filename: str = "checkpoint.pt",
    is_best: bool = False,
) -> None:
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    torch.save(state, save_dir / filename)
    if is_best:
        torch.save(state, save_dir / "best_model.pt")


def load_checkpoint(path: str | Path, model: nn.Module, device: torch.device) -> dict:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    return ckpt


# ---------------------------------------------------------------------------
# Logger
# ---------------------------------------------------------------------------

class TrainLogger:
    """Writes epoch-level metrics to a JSONL file and to stdout."""

    def __init__(self, log_path: str | Path):
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._file = open(self.log_path, "a")
        self._start = time.time()

    def log(self, epoch: int, metrics: dict[str, float]) -> None:
        row = {"epoch": epoch, "elapsed_s": round(time.time() - self._start, 1), **metrics}
        self._file.write(json.dumps(row) + "\n")
        self._file.flush()
        parts = [f"Ep {epoch:>3d}"] + [f"{k}={v:.4f}" for k, v in metrics.items()]
        print("  ".join(parts))

    def close(self):
        self._file.close()


def load_log(log_path: str | Path) -> dict[str, list]:
    """Parse a JSONL training log into lists keyed by metric name."""
    records = [json.loads(l) for l in open(log_path)]
    out: dict[str, list] = {}
    for r in records:
        for k, v in r.items():
            out.setdefault(k, []).append(v)
    return out


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def plot_training_curves(
    log_paths: dict[str, str | Path],
    metric_pairs: list[tuple[str, str]] = [("train_loss", "test_loss"), ("train_acc1", "test_acc1")],
    save_path: str | Path = "results/training_curves.png",
) -> None:
    """
    Plot training/validation curves for multiple models on one figure.

    Args:
        log_paths  : {model_name: path_to_jsonl}
        metric_pairs : list of (train_metric, test_metric) pairs to plot
        save_path  : output PNG path
    """
    n_plots = len(metric_pairs)
    fig, axes = plt.subplots(1, n_plots, figsize=(6 * n_plots, 4))
    if n_plots == 1:
        axes = [axes]

    colors = plt.cm.tab10.colors

    for ax, (train_key, test_key) in zip(axes, metric_pairs):
        for idx, (name, path) in enumerate(log_paths.items()):
            data = load_log(path)
            epochs = data.get("epoch", range(len(data[train_key])))
            c = colors[idx % len(colors)]
            ax.plot(epochs, data[train_key], color=c, linestyle="--", alpha=0.6, label=f"{name} train")
            ax.plot(epochs, data[test_key], color=c, linestyle="-",  label=f"{name} test")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(test_key.replace("_", " "))
        ax.set_title(test_key.replace("_", " ").title())
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved training curves → {save_path}")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
