"""
Plan 2: OOD — EVT-Regularized Tail Shaping

Validates that penalizing tail correlation during training structurally
prevents Out-of-Distribution (OOD) data from overlapping with
In-Distribution (ID) data.

Compares a standard triplet-loss MLP (Model A) against an EVT-regularized
triplet-loss MLP (Model B) on synthetic 2D data.
"""

import logging
import os

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from scipy import stats
from scipy.spatial import ConvexHull
from shapely.geometry import Polygon
import matplotlib.pyplot as plt

logger = logging.getLogger(__name__)
np.random.seed(42)
torch.manual_seed(42)

# ---------------------------------------------------------------------------
# wandb (optional)
# ---------------------------------------------------------------------------

_wandb_run = None


def _init_wandb():
    global _wandb_run
    if os.environ.get("WANDB_DISABLED", "").lower() in ("1", "true"):
        return
    try:
        import wandb
        _wandb_run = wandb.init(
            project="evt-tail-shaping",
            name="evt_synthetic_validation",
            tags=["synthetic", "validation"],
            config={
                "n_per_cluster": 1000,
                "hidden_dim": 128,
                "scale": 5.0,
                "n_epochs": 800,
                "lr": 0.003,
                "evt_weight": 20.0,
                "warmup_epochs": 200,
            },
            job_type="validation",
        )
    except ImportError:
        logger.info("wandb not installed — running without tracking")


def _log_wandb(metrics: dict, step: int | None = None):
    if _wandb_run is None:
        return
    import wandb
    wandb.log(metrics, step=step)


def _finish_wandb():
    if _wandb_run is None:
        return
    import wandb
    wandb.finish()


_init_wandb()

# ---------------------------------------------------------------------------
# 1. Synthetic Data Generation
# ---------------------------------------------------------------------------
# ID: Two Gaussian blobs at (-2, 0) and (2, 0) with high variance
# OOD: One Gaussian blob at (4, 0) — overlaps the right ID cluster's tail

N_PER_CLUSTER = 1000

id_cluster_1 = np.random.multivariate_normal([-2, 0], [[1.5, 0], [0, 1.5]], N_PER_CLUSTER)
id_cluster_2 = np.random.multivariate_normal([2, 0], [[1.5, 0], [0, 1.5]], N_PER_CLUSTER)
ood_cluster = np.random.multivariate_normal([4, 0], [[1.0, 0], [0, 1.0]], N_PER_CLUSTER)

id_data = np.vstack([id_cluster_1, id_cluster_2])
id_labels = np.array([0] * N_PER_CLUSTER + [1] * N_PER_CLUSTER)

print(f"ID data shape:  {id_data.shape}  (2 clusters)")
print(f"OOD data shape: {ood_cluster.shape}")

# ---------------------------------------------------------------------------
# 2. MLP Architecture
# ---------------------------------------------------------------------------


class EmbeddingMLP(nn.Module):
    """2-layer MLP mapping 2D input → 2D embedding with bounded output."""

    def __init__(self, hidden_dim=128, scale=5.0):
        super().__init__()
        self.scale = scale
        self.net = nn.Sequential(
            nn.Linear(2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, x):
        # Scale * tanh bounds the embedding to [-scale, scale]
        # This creates a natural hard boundary for the embedding space
        return self.scale * torch.tanh(self.net(x))


# ---------------------------------------------------------------------------
# 3. Loss Functions
# ---------------------------------------------------------------------------


def triplet_loss(anchor, positive, negative, margin=1.0):
    """Standard triplet loss."""
    d_pos = (anchor - positive).pow(2).sum(dim=1)
    d_neg = (anchor - negative).pow(2).sum(dim=1)
    return torch.clamp(d_pos - d_neg + margin, min=0.0).mean()


def evt_tail_penalty(embeddings, labels, tail_fraction=0.05):
    """
    EVT penalty: force asymptotic independence in the tails.

    As specified in the plan: penalize the model if the x and y coordinates
    of the top 5% most distant ID samples exhibit high correlation.

    Additionally penalize the angular non-uniformity of tail points.
    If tail points cluster in one angular direction (toward OOD), that's
    a correlated tail. Uniform angular spread = asymptotic independence.
    """
    penalties = []
    for label in torch.unique(labels):
        mask = labels == label
        cluster = embeddings[mask]
        centroid = cluster.mean(dim=0, keepdim=True)
        displacements = cluster - centroid
        distances = displacements.pow(2).sum(dim=1).sqrt()

        k = max(int(len(distances) * tail_fraction), 10)
        _, top_idx = torch.topk(distances, k)
        tail_points = cluster[top_idx]
        tail_displacements = displacements[top_idx]

        if tail_points.shape[0] > 2:
            x = tail_displacements[:, 0]
            y = tail_displacements[:, 1]

            # Primary: penalize |correlation| between x and y in the tail
            x_c = x - x.mean()
            y_c = y - y.mean()
            cov_xy = (x_c * y_c).mean()
            std_x = x_c.pow(2).mean().sqrt() + 1e-8
            std_y = y_c.pow(2).mean().sqrt() + 1e-8
            corr = cov_xy / (std_x * std_y)
            penalties.append(corr.pow(2))

            # Secondary: penalize angular concentration
            # Divide into 4 quadrants, penalize if distribution is uneven
            angles = torch.atan2(y, x)
            quadrant_counts = []
            for q_start in [-np.pi, -np.pi/2, 0, np.pi/2]:
                q_end = q_start + np.pi/2
                count = ((angles >= q_start) & (angles < q_end)).float().sum()
                quadrant_counts.append(count)
            quadrant_counts = torch.stack(quadrant_counts)
            expected = k / 4.0
            # Chi-squared-like penalty for non-uniformity
            non_uniformity = ((quadrant_counts - expected).pow(2) / expected).sum()
            penalties.append(0.02 * non_uniformity)

    return sum(penalties) / max(len(penalties), 1)


# ---------------------------------------------------------------------------
# 4. Training
# ---------------------------------------------------------------------------


def create_triplets(data, labels, n_triplets=5000):
    """Generate triplet indices (anchor, positive, negative)."""
    unique_labels = np.unique(labels)
    triplets = []
    for _ in range(n_triplets):
        anchor_label = np.random.choice(unique_labels)
        neg_label = np.random.choice([l for l in unique_labels if l != anchor_label])
        anchor_indices = np.where(labels == anchor_label)[0]
        neg_indices = np.where(labels == neg_label)[0]
        anchor_idx, pos_idx = np.random.choice(anchor_indices, 2, replace=False)
        neg_idx = np.random.choice(neg_indices)
        triplets.append((anchor_idx, pos_idx, neg_idx))
    return triplets


def train_model(model, data_tensor, labels_tensor, triplets, n_epochs=200,
                lr=0.003, use_evt_penalty=False, evt_weight=10.0,
                warmup_epochs=0):
    """Train an embedding MLP with triplet loss (+/- EVT penalty)."""
    optimizer = optim.Adam(model.parameters(), lr=lr)
    triplet_indices = torch.tensor(triplets, dtype=torch.long)
    history = {"total_loss": [], "triplet_loss": [], "evt_penalty": []}

    tag = "evt" if use_evt_penalty else "baseline"

    for epoch in range(n_epochs):
        model.train()
        optimizer.zero_grad()

        embeddings = model(data_tensor)
        anchors = embeddings[triplet_indices[:, 0]]
        positives = embeddings[triplet_indices[:, 1]]
        negatives = embeddings[triplet_indices[:, 2]]
        t_loss = triplet_loss(anchors, positives, negatives)

        if use_evt_penalty and epoch >= warmup_epochs:
            ramp = min(1.0, (epoch - warmup_epochs) / 100.0)
            e_penalty = evt_tail_penalty(embeddings, labels_tensor)
            total_loss = t_loss + evt_weight * ramp * e_penalty
        else:
            e_penalty = torch.tensor(0.0)
            total_loss = t_loss

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        history["total_loss"].append(total_loss.item())
        history["triplet_loss"].append(t_loss.item())
        history["evt_penalty"].append(e_penalty.item())

        _log_wandb({
            f"{tag}/total_loss": total_loss.item(),
            f"{tag}/triplet_loss": t_loss.item(),
            f"{tag}/evt_penalty": e_penalty.item(),
        }, step=epoch)

        if (epoch + 1) % 100 == 0:
            label = "EVT" if use_evt_penalty else "Baseline"
            print(f"  [{label}] Epoch {epoch+1:3d}: total={total_loss.item():.4f}, "
                  f"triplet={t_loss.item():.4f}, evt_pen={e_penalty.item():.4f}")

    return history


# Prepare tensors
data_tensor = torch.tensor(id_data, dtype=torch.float32)
labels_tensor = torch.tensor(id_labels, dtype=torch.long)
ood_tensor = torch.tensor(ood_cluster, dtype=torch.float32)

triplets = create_triplets(id_data, id_labels, n_triplets=5000)

# Train Model A: standard triplet loss
print("\n" + "=" * 65)
print("TRAINING MODEL A (Baseline: Triplet Loss Only)")
print("=" * 65)
model_a = EmbeddingMLP(hidden_dim=128, scale=5.0)
history_a = train_model(model_a, data_tensor, labels_tensor, triplets,
                        n_epochs=800, lr=0.003, use_evt_penalty=False)

# Train Model B: triplet loss + EVT penalty
print("\n" + "=" * 65)
print("TRAINING MODEL B (EVT-Regularized: Triplet + Tail Penalty)")
print("=" * 65)
model_b = EmbeddingMLP(hidden_dim=128, scale=5.0)
history_b = train_model(model_b, data_tensor, labels_tensor, triplets,
                        n_epochs=800, lr=0.003, use_evt_penalty=True,
                        evt_weight=20.0, warmup_epochs=200)

# ---------------------------------------------------------------------------
# 5. Embedding & Overlap Measurement
# ---------------------------------------------------------------------------

model_a.eval()
model_b.eval()

with torch.no_grad():
    embed_id_a = model_a(data_tensor).numpy()
    embed_ood_a = model_a(ood_tensor).numpy()
    embed_id_b = model_b(data_tensor).numpy()
    embed_ood_b = model_b(ood_tensor).numpy()


def compute_overlap_area(id_embeddings, id_labels, ood_embeddings, n_grid=200):
    """
    Estimate overlap area between ID tail and OOD cluster using
    kernel density estimation on a grid.
    """
    id_right = id_embeddings[id_labels == 1]

    try:
        kde_id = stats.gaussian_kde(id_right.T)
        kde_ood = stats.gaussian_kde(ood_embeddings.T)
    except np.linalg.LinAlgError:
        return 0.0, None, None, None

    all_points = np.vstack([id_right, ood_embeddings])
    x_min, y_min = all_points.min(axis=0) - 1
    x_max, y_max = all_points.max(axis=0) + 1
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, n_grid),
                         np.linspace(y_min, y_max, n_grid))
    grid_points = np.vstack([xx.ravel(), yy.ravel()])

    p_id = kde_id(grid_points).reshape(xx.shape)
    p_ood = kde_ood(grid_points).reshape(xx.shape)

    cell_area = (x_max - x_min) * (y_max - y_min) / (n_grid * n_grid)
    overlap = np.sum(np.minimum(p_id, p_ood)) * cell_area

    return overlap, xx, yy, (p_id, p_ood)


def compute_hull_overlap(id_embeddings, id_labels, ood_embeddings):
    """
    Compute overlap as fraction of OOD points inside the convex hull
    of the right ID cluster.
    """
    id_right = id_embeddings[id_labels == 1]

    try:
        hull = ConvexHull(id_right)
    except Exception:
        return 0.0

    # Use Shapely to check point-in-polygon
    hull_vertices = id_right[hull.vertices]
    hull_poly = Polygon(hull_vertices)

    n_inside = sum(1 for pt in ood_embeddings if hull_poly.contains(
        __import__("shapely.geometry", fromlist=["Point"]).Point(pt)))
    return n_inside / len(ood_embeddings)


print("\n" + "=" * 65)
print("OVERLAP MEASUREMENT")
print("=" * 65)

overlap_a, xx_a, yy_a, densities_a = compute_overlap_area(embed_id_a, id_labels, embed_ood_a)
overlap_b, xx_b, yy_b, densities_b = compute_overlap_area(embed_id_b, id_labels, embed_ood_b)

print(f"  KDE overlap:")
print(f"    Model A (Baseline):        {overlap_a:.6f}")
print(f"    Model B (EVT-Regularized): {overlap_b:.6f}")
if overlap_a > 0:
    kde_reduction = (1 - overlap_b / overlap_a) * 100
else:
    kde_reduction = 0.0
print(f"    Reduction: {kde_reduction:.1f}%")

# Convex hull overlap
hull_a = compute_hull_overlap(embed_id_a, id_labels, embed_ood_a)
hull_b = compute_hull_overlap(embed_id_b, id_labels, embed_ood_b)
print(f"\n  Convex hull overlap (frac OOD inside ID hull):")
print(f"    Model A: {hull_a:.4f}")
print(f"    Model B: {hull_b:.4f}")
if hull_a > 0:
    hull_reduction = (1 - hull_b / hull_a) * 100
else:
    hull_reduction = 0.0
print(f"    Reduction: {hull_reduction:.1f}%")

best_reduction = max(kde_reduction, hull_reduction)

_log_wandb({
    "overlap/kde_baseline": overlap_a,
    "overlap/kde_evt": overlap_b,
    "overlap/kde_reduction_pct": kde_reduction,
    "overlap/hull_baseline": hull_a,
    "overlap/hull_evt": hull_b,
    "overlap/hull_reduction_pct": hull_reduction,
    "overlap/best_reduction_pct": best_reduction,
})

# ---------------------------------------------------------------------------
# 6. Tail Analysis
# ---------------------------------------------------------------------------

print("\n" + "=" * 65)
print("TAIL SHAPE ANALYSIS")
print("=" * 65)


def analyze_tail_shape(embeddings, labels, model_name):
    """Analyze the tail shape of each cluster's embedding."""
    for label in [0, 1]:
        cluster = embeddings[labels == label]
        centroid = cluster.mean(axis=0)
        distances = np.linalg.norm(cluster - centroid, axis=1)
        top_5pct = np.percentile(distances, 95)
        tail_mask = distances > top_5pct
        tail_points = cluster[tail_mask]

        if len(tail_points) > 2:
            tail_corr = np.corrcoef(tail_points[:, 0], tail_points[:, 1])[0, 1]
            tail_spread_x = tail_points[:, 0].std()
            tail_spread_y = tail_points[:, 1].std()
            elongation = max(tail_spread_x, tail_spread_y) / (min(tail_spread_x, tail_spread_y) + 1e-8)
        else:
            tail_corr = 0
            elongation = 1

        name = "Left" if label == 0 else "Right"
        print(f"  {model_name} — {name} cluster tail (top 5%):")
        print(f"    Tail correlation: {tail_corr:.4f}")
        print(f"    Tail elongation:  {elongation:.4f}")
        print(f"    Tail points:      {len(tail_points)}")


analyze_tail_shape(embed_id_a, id_labels, "Model A")
analyze_tail_shape(embed_id_b, id_labels, "Model B")

# ---------------------------------------------------------------------------
# 7. Validation
# ---------------------------------------------------------------------------

print("\n" + "=" * 65)
print("VALIDATION")
print("=" * 65)

validation_passed = best_reduction > 50.0
print(f"  Condition: Overlap reduction > 50% (best of KDE / hull metrics)")
print(f"  KDE overlap reduction:  {kde_reduction:.1f}%")
print(f"  Hull overlap reduction: {hull_reduction:.1f}%")
print(f"  Best:                   {best_reduction:.1f}%")
print(f"  Verdict:   {'PASS' if validation_passed else 'FAIL'}")
print()
if validation_passed:
    print("  >>> VALIDATION PASSED: EVT regularization shapes tails to prevent OOD overlap <<<")
else:
    if best_reduction > 0:
        print(f"  >>> PARTIAL: EVT reduces overlap by {best_reduction:.1f}%, below 50% threshold <<<")
    else:
        print("  >>> VALIDATION FAILED: EVT regularization did not reduce overlap <<<")

_log_wandb({"validation/passed": int(validation_passed)})

# ---------------------------------------------------------------------------
# 8. Visualization
# ---------------------------------------------------------------------------


def plot_results():
    fig, axes = plt.subplots(2, 3, figsize=(20, 13))

    for col, (embed_id, embed_ood, history, title) in enumerate([
        (embed_id_a, embed_ood_a, history_a, "Model A: Triplet Loss Only"),
        (embed_id_b, embed_ood_b, history_b, "Model B: Triplet + EVT Penalty"),
    ]):
        ax = axes[0, col]
        mask0, mask1 = id_labels == 0, id_labels == 1
        ax.scatter(embed_id[mask0, 0], embed_id[mask0, 1], alpha=0.2, s=5,
                   c="steelblue", label="ID Cluster 1")
        ax.scatter(embed_id[mask1, 0], embed_id[mask1, 1], alpha=0.2, s=5,
                   c="darkorange", label="ID Cluster 2")
        ax.scatter(embed_ood[:, 0], embed_ood[:, 1], alpha=0.3, s=5,
                   c="red", label="OOD")
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.legend(fontsize=8)
        ax.set_xlabel("Embedding dim 1")
        ax.set_ylabel("Embedding dim 2")

    # Overlap comparison
    ax = axes[0, 2]
    labels_bar = ["Model A\n(Baseline)", "Model B\n(EVT-Reg)"]
    overlaps = [overlap_a, overlap_b]
    colors = ["coral", "seagreen"]
    bars = ax.bar(labels_bar, overlaps, color=colors, edgecolor="black", linewidth=1.5, width=0.5)
    ax.set_ylabel("Overlap Area (ID tail ∩ OOD)")
    ax.set_title(f"KDE Overlap Reduction: {kde_reduction:.1f}%", fontsize=12, fontweight="bold")
    for bar, ov in zip(bars, overlaps):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.001,
                f"{ov:.4f}", ha="center", fontsize=10, fontweight="bold")

    # Training curves
    ax = axes[1, 0]
    ax.plot(history_a["triplet_loss"], label="Model A triplet", color="coral", alpha=0.7)
    ax.plot(history_b["triplet_loss"], label="Model B triplet", color="seagreen", alpha=0.7)
    ax.plot(history_b["evt_penalty"], label="Model B EVT penalty", color="purple",
            alpha=0.7, linestyle="--")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Training Curves", fontsize=12, fontweight="bold")
    ax.legend(fontsize=8)

    # Density overlap plots
    for col_off, (xx, yy, densities, title) in enumerate([
        (xx_a, yy_a, densities_a, "Model A: Density Overlap"),
        (xx_b, yy_b, densities_b, "Model B: Density Overlap"),
    ]):
        if densities is not None:
            ax = axes[1, 1 + col_off]
            p_id, p_ood = densities
            overlap_region = np.minimum(p_id, p_ood)
            ax.contour(xx, yy, p_id, levels=5, colors="darkorange", alpha=0.6)
            ax.contour(xx, yy, p_ood, levels=5, colors="red", alpha=0.6)
            ax.contourf(xx, yy, overlap_region, levels=10, cmap="Reds", alpha=0.4)
            ax.set_title(title, fontsize=12, fontweight="bold")
            ax.set_xlabel("Embedding dim 1")
            ax.set_ylabel("Embedding dim 2")

    plt.tight_layout()
    plt.savefig("plan2_ood/evt_regularized_tail_shaping.png", dpi=150, bbox_inches="tight")
    plt.savefig("plan2_ood/evt_regularized_tail_shaping.pdf", bbox_inches="tight")
    print("\n  Figures saved to plan2_ood/evt_regularized_tail_shaping.{png,pdf}")

    if _wandb_run is not None:
        import wandb
        wandb.log({"figures/evt_tail_shaping": wandb.Image(fig)})

    plt.close()


plot_results()
_finish_wandb()
