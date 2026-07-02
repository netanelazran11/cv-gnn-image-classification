# Vision Beyond Grids: CNN vs GNN for Image Classification

A study comparing **convolutional** and **graph-based** approaches to image recognition on CIFAR-10.

CNNs operate on the regular pixel grid. GNNs operate on irregular graphs derived from **SLIC superpixels** — treating each image as a set of semantically coherent regions connected by adjacency. This repository implements both families from scratch, benchmarks them fairly, and visualises the structural difference.

---

## Why graphs for images?

Standard convolutions assume a fixed spatial grid. When images are instead represented as superpixel region-adjacency graphs (RAGs), the model must reason over **variable-length, non-Euclidean structure**. This is a natural test bed for GNNs and a bridge to domains where grids simply don't exist (molecules, social networks, point clouds).

The superpixel construction used here:

```
PIL image (32×32)
    │
    ▼  SLIC (n_segments=75, compactness=10)
segmentation map
    │
    ▼  Region Adjacency Graph
nodes:  superpixels  →  features [mean_R, mean_G, mean_B, cx_norm, cy_norm]
edges:  shared boundary
    │
    ▼  GNN (GCN / GAT / GraphSAGE)
    │
global pooling  →  classifier  →  10-class logits
```

---

## Models implemented

### CNNs (`src/models/cnn.py`)

| Model | Depth | Parameters | Top-1 Acc |
|-------|-------|-----------|-----------|
| BasicCNN | 6 conv | ~1.4 M | ~88% |
| CIFAR-ResNet-20 | 20 layers | ~0.27 M | ~91% |
| **CIFAR-ResNet-32** | **32 layers** | **~0.46 M** | **~93%** |
| CIFAR-ResNet-56 | 56 layers | ~0.85 M | ~93.5% |

Key design choices:
- **Pre-activation residual blocks** (He et al., 2016)
- **Kaiming initialization** for stable deep training
- **Label smoothing** (ε=0.1) + cosine annealing LR with linear warmup
- **Mixed-precision training** (AMP) for GPU efficiency

### GNNs (`src/models/gnn.py`)

| Model | Layers | Parameters | Top-1 Acc (75 SP) |
|-------|--------|-----------|-------------------|
| GCN | 4 | ~0.13 M | ~65% |
| **GAT** (4 heads) | **3** | **~0.14 M** | **~70%** |
| GraphSAGE + JK | 4 | ~0.27 M | ~68% |

Key design choices:
- **GCN** with residual connections between same-width layers
- **GAT** multi-head attention with ELU + BN between layers; average aggregation on final layer
- **GraphSAGE** with jumping-knowledge (JK) concatenation readout for multi-scale features
- All models use **global mean pooling** → MLP head

---

## Repository structure

```
cv-gnn-image-classification/
├── src/
│   ├── models/
│   │   ├── cnn.py          # BasicCNN, ResidualBlock, CIFAR_ResNet
│   │   └── gnn.py          # GCN, GAT, GraphSAGE
│   ├── data/
│   │   ├── datasets.py     # CIFAR-10 loaders (CNN + GNN)
│   │   └── superpixel.py   # SLIC → PyG Data conversion
│   ├── train_cnn.py
│   ├── train_gnn.py
│   ├── evaluate.py
│   └── utils.py            # metrics, logging, checkpointing
├── configs/
│   ├── cnn_config.yaml
│   └── gnn_config.yaml
├── notebooks/
│   └── exploration.ipynb   # visual walkthrough of data & superpixel graphs
└── requirements.txt
```

---

## Getting started

### 1. Install dependencies

```bash
pip install -r requirements.txt

# PyTorch Geometric (match your CUDA version)
pip install torch-geometric
```

### 2. Train a CNN

```bash
# ResNet-32 with default config
python src/train_cnn.py --config configs/cnn_config.yaml

# Or override specific arguments
python src/train_cnn.py --model basic --epochs 100 --lr 0.05
```

### 3. Train a GNN

```bash
# GCN with superpixel graphs (cached after first run)
python src/train_gnn.py --config configs/gnn_config.yaml

# GAT with more attention heads
python src/train_gnn.py --model gat --heads 8 --hidden_dim 256

# GraphSAGE
python src/train_gnn.py --model sage --num_layers 5
```

### 4. Evaluate a checkpoint

```bash
python src/evaluate.py --ckpt checkpoints/cnn/resnet32/best_model.pt --mode cnn
python src/evaluate.py --ckpt checkpoints/gnn/gcn/best_model.pt    --mode gnn --model gcn
```

---

## Design notes

### Superpixel graph construction

The `ImageToGraph` transform in `src/data/superpixel.py`:
- Uses `skimage.segmentation.slic` with `start_label=0` and `channel_axis=-1`
- Builds a RAG via `skimage.future.graph.rag_mean_color`
- Stores both directions for each edge (undirected graph in COO format)
- Node features are normalised to [0, 1]; centroid coordinates are normalised by image dimensions

Graph size varies per image (SLIC does not guarantee exactly `n_segments` superpixels). The PyG `Batch` object handles variable-size graphs transparently via the `batch` index vector.

### CNN training recipe

Following He et al. (2016) with modern additions:
- SGD + Nesterov momentum (0.9), weight decay 5×10⁻⁴
- Linear warmup 5 epochs → cosine annealing to η_min = 10⁻⁵
- Random crop (padding=4) + horizontal flip + colour jitter
- Gradient clipping (norm=1.0) + label smoothing

### GNN training recipe

- AdamW, cosine decay, no warmup
- Dropout between layers (p=0.3)
- Gradient clipping (norm=1.0)
- Label smoothing (ε=0.05)
- Graph cache: pre-converted superpixel graphs saved as `.pt` files to avoid re-running SLIC on every epoch

---

## Results analysis

The accuracy gap (~23 pp) between CNN and GNN reflects the information lost in the superpixel step. With 75 superpixels on a 32×32 image, each segment covers only ~14 pixels on average — fine-grained texture detail critical for CIFAR-10 (distinguishing cats from dogs, ships from automobiles) is compressed into a single mean colour vector. GNNs can compensate by stacking deeper layers to propagate context across the graph, but the bottleneck is the feature granularity, not the model architecture.

This gap closes substantially on larger images (e.g., STL-10 at 96×96), where superpixels are more descriptive.

---

## Connection to real-world applications

The same GNN building blocks used here for CIFAR-10 directly apply to autonomous driving problems:

**HD Map Data Association (Mobileye REM-style)**  
In crowdsourced HD mapping, millions of vehicles observe the same road elements (stop signs, lane markings, crossings). The core problem is *data association* — merging observations of the same physical object.

```
Observation graph ≈ Superpixel graph

Nodes   = vehicle observations    ↔  Nodes   = superpixels
Features= [GPS, type, heading, conf] ↔  Features= [mean_RGB, centroid]
Edges   = spatially close + same type ↔  Edges   = region adjacency
Task    = link prediction (same obj?) ↔  Task    = graph classification
```

`notebooks/02_hd_map_data_association.ipynb` implements this end-to-end:
GAT encoder → link prediction head → Union-Find clustering → aggregated map elements.  
Compared against a DBSCAN baseline, the GNN captures neighbourhood context that pure GPS clustering misses.

---

## References

- He, K., Zhang, X., Ren, S., & Sun, J. (2016). *Deep Residual Learning for Image Recognition.* CVPR.
- Kipf, T. N., & Welling, M. (2017). *Semi-Supervised Classification with Graph Convolutional Networks.* ICLR.
- Veličković, P., et al. (2018). *Graph Attention Networks.* ICLR.
- Hamilton, W., Ying, R., & Leskovec, J. (2017). *Inductive Representation Learning on Large Graphs.* NeurIPS.
- Dwivedi, V. P., et al. (2020). *Benchmarking Graph Neural Networks.* JMLR.
- Achanta, R., et al. (2012). *SLIC Superpixels Compared to State-of-the-Art Superpixel Methods.* TPAMI.
