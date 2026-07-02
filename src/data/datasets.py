"""
CIFAR-10 data loaders for both CNN (grid) and GNN (graph) pipelines.

CNN pipeline  : standard torchvision transforms → Tensor images.
GNN pipeline  : SLIC superpixel conversion → PyG Data objects.
"""

from __future__ import annotations

import os
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader
from torch_geometric.data import Data, Batch
import torchvision
import torchvision.transforms as T
from PIL import Image

from .superpixel import ImageToGraph


CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD  = (0.2470, 0.2435, 0.2616)

CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]


# ---------------------------------------------------------------------------
# CNN dataset (standard torchvision)
# ---------------------------------------------------------------------------

def get_cnn_loaders(
    root: str = "data",
    batch_size: int = 128,
    num_workers: int = 4,
    augment: bool = True,
) -> tuple[DataLoader, DataLoader]:
    """
    Return (train_loader, test_loader) with standard CIFAR-10 transforms.

    Train augmentation: random crop + horizontal flip.
    """
    train_tf = T.Compose([
        T.RandomCrop(32, padding=4),
        T.RandomHorizontalFlip(),
        T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        T.ToTensor(),
        T.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ] if augment else [
        T.ToTensor(),
        T.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])

    test_tf = T.Compose([
        T.ToTensor(),
        T.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])

    train_ds = torchvision.datasets.CIFAR10(root, train=True,  download=True, transform=train_tf)
    test_ds  = torchvision.datasets.CIFAR10(root, train=False, download=True, transform=test_tf)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=True)
    return train_loader, test_loader


# ---------------------------------------------------------------------------
# GNN dataset (superpixel graphs)
# ---------------------------------------------------------------------------

class CIFAR10GraphDataset(Dataset):
    """
    CIFAR-10 as a dataset of PyG Data objects (superpixel graphs).

    Each item is a (Data, label) tuple where Data contains:
      x          [N, 5]  float32 node features
      edge_index [2, E]  long edge list

    Args:
        root        : directory to download/cache CIFAR-10
        train       : train split if True, else test
        n_segments  : SLIC superpixels per image
        compactness : SLIC compactness parameter
        cache_dir   : if set, converted graphs are saved/loaded from here
    """

    def __init__(
        self,
        root: str = "data",
        train: bool = True,
        n_segments: int = 75,
        compactness: float = 10.0,
        cache_dir: str | None = None,
    ):
        self.cifar = torchvision.datasets.CIFAR10(
            root, train=train, download=True, transform=None
        )
        self.transform = ImageToGraph(n_segments=n_segments, compactness=compactness)
        self.cache_dir: Path | None = Path(cache_dir) if cache_dir else None
        self._split = "train" if train else "test"
        self._seg = n_segments

        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def __len__(self) -> int:
        return len(self.cifar)

    def __getitem__(self, idx: int) -> tuple[Data, int]:
        label = self.cifar.targets[idx]

        if self.cache_dir:
            cache_path = self.cache_dir / f"{self._split}_seg{self._seg}_{idx}.pt"
            if cache_path.exists():
                data = torch.load(cache_path, weights_only=True)
                return data, label

        img, _ = self.cifar[idx]   # PIL Image
        data = self.transform(img)

        if self.cache_dir:
            torch.save(data, cache_path)

        return data, label


def graph_collate(batch: list[tuple[Data, int]]) -> tuple[Batch, torch.Tensor]:
    """Collate function for GNN DataLoader — stacks graphs into a PyG Batch."""
    graphs, labels = zip(*batch)
    return Batch.from_data_list(list(graphs)), torch.tensor(labels, dtype=torch.long)


def get_gnn_loaders(
    root: str = "data",
    batch_size: int = 64,
    num_workers: int = 4,
    n_segments: int = 75,
    compactness: float = 10.0,
    cache_dir: str | None = "data/graph_cache",
) -> tuple[DataLoader, DataLoader]:
    """Return (train_loader, test_loader) that yield (Batch, labels) tuples."""
    train_ds = CIFAR10GraphDataset(
        root, train=True, n_segments=n_segments,
        compactness=compactness, cache_dir=cache_dir
    )
    test_ds = CIFAR10GraphDataset(
        root, train=False, n_segments=n_segments,
        compactness=compactness, cache_dir=cache_dir
    )

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, collate_fn=graph_collate, pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, collate_fn=graph_collate, pin_memory=True,
    )
    return train_loader, test_loader
