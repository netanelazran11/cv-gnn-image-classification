"""
Image → superpixel graph conversion for graph-based image classification.

Pipeline:
  1. Convert PIL image to numpy array.
  2. Segment with SLIC (Simple Linear Iterative Clustering).
  3. Build a Region Adjacency Graph (RAG) from the segmentation.
  4. Encode each superpixel as a node with features:
       [mean_R, mean_G, mean_B, centroid_x_norm, centroid_y_norm]
  5. Encode adjacency as undirected edge_index (COO format).

The resulting PyG Data object can be batched with DataLoader exactly
like any other geometric dataset.
"""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image
from skimage.segmentation import slic
from skimage.future import graph as skimage_graph
from torch_geometric.data import Data


# ---------------------------------------------------------------------------
# Core conversion
# ---------------------------------------------------------------------------

def image_to_graph(
    img: Image.Image | np.ndarray,
    n_segments: int = 75,
    compactness: float = 10.0,
    sigma: float = 1.0,
) -> Data:
    """
    Convert a PIL image (or HxWx3 numpy uint8 array) to a PyG Data graph.

    Args:
        img         : input image (PIL or numpy uint8, HxWx3)
        n_segments  : target number of SLIC superpixels
        compactness : SLIC compactness (higher = more square segments)
        sigma       : SLIC Gaussian smoothing

    Returns:
        PyG Data with:
          x          [N, 5]  float32 node features
          edge_index [2, E]  long edge list (undirected → each edge appears twice)
    """
    if isinstance(img, Image.Image):
        img_np = np.array(img.convert("RGB"), dtype=np.uint8)
    else:
        img_np = img.astype(np.uint8)

    H, W = img_np.shape[:2]

    # ── SLIC segmentation ──────────────────────────────────────────────────
    segments = slic(
        img_np,
        n_segments=n_segments,
        compactness=compactness,
        sigma=sigma,
        start_label=0,
        channel_axis=-1,
    )
    n_nodes = segments.max() + 1

    # ── Node features: mean RGB + normalised centroid ──────────────────────
    mean_rgb = np.zeros((n_nodes, 3), dtype=np.float32)
    centroid = np.zeros((n_nodes, 2), dtype=np.float32)
    counts = np.zeros(n_nodes, dtype=np.int64)

    img_f = img_np.astype(np.float32) / 255.0
    ys, xs = np.mgrid[0:H, 0:W]

    np.add.at(mean_rgb, segments.ravel(), img_f.reshape(-1, 3))
    np.add.at(centroid[:, 0], segments.ravel(), xs.ravel())
    np.add.at(centroid[:, 1], segments.ravel(), ys.ravel())
    np.add.at(counts, segments.ravel(), 1)

    mean_rgb /= counts[:, None]
    centroid[:, 0] /= (W - 1)   # normalise to [0, 1]
    centroid[:, 1] /= (H - 1)

    node_features = np.concatenate([mean_rgb, centroid], axis=1)  # [N, 5]

    # ── Build RAG edges ────────────────────────────────────────────────────
    rag = skimage_graph.rag_mean_color(img_np, segments, mode="similarity")

    src, dst = [], []
    for u, v in rag.edges():
        if u < n_nodes and v < n_nodes:
            src += [u, v]   # undirected: add both directions
            dst += [v, u]

    if len(src) == 0:
        # Fallback: self-loops when image is uniform
        src = list(range(n_nodes))
        dst = list(range(n_nodes))

    edge_index = torch.tensor([src, dst], dtype=torch.long)
    x = torch.tensor(node_features, dtype=torch.float32)

    return Data(x=x, edge_index=edge_index)


# ---------------------------------------------------------------------------
# PyTorch transform wrapper
# ---------------------------------------------------------------------------

class ImageToGraph:
    """
    Callable transform: converts a PIL image into a PyG Data graph.

    Designed for use in torchvision-style transform chains when the label
    is handled separately (e.g., via SuperpixelDataset).

    Args:
        n_segments  : target superpixel count
        compactness : SLIC compactness
    """

    def __init__(self, n_segments: int = 75, compactness: float = 10.0):
        self.n_segments = n_segments
        self.compactness = compactness

    def __call__(self, img: Image.Image) -> Data:
        return image_to_graph(img, n_segments=self.n_segments, compactness=self.compactness)

    def __repr__(self) -> str:
        return f"ImageToGraph(n_segments={self.n_segments}, compactness={self.compactness})"
