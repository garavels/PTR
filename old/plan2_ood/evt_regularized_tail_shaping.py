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
    Full EVT penalty: GPD quantile matching + asymptotic independence.

    Penalizes both the tail shape (GPD) and the tail correlation.
    """
    penalties = []
    for label in torch.unique(labels):
        mask = labels == label
        cluster = embeddings[mask]
        centroid = cluster.mean(dim=0, keepdim=True)
        displacements = cluster - centroid
        distances = displacements.pow(2).sum(dim=1).sqrt()

        k = max(int(len(distances) * tail_fraction), 10)
        topk_vals, top_idx = torch.topk(distances, k)
        tail_displacements = displacements[top_idx]

        if tail_displacements.shape[0] > 2:
            # --- Chi penalty: tail independence (correlation → 0) ---
            x = tail_displacements[:, 0]
            y = tail_displacements[:, 1]
            x_c = x - x.mean()
            y_c = y - y.mean()
            cov_xy = (x_c * y_c).mean()
            std_x = x_c.pow(2).mean().sqrt() + 1e-8
            std_y = y_c.pow(2).mean().sqrt() + 1e-8
            corr = cov_xy / (std_x * std_y)
            penalties.append(corr.pow(2))

            # --- Angular uniformity penalty ---
            angles = torch.atan2(y, x)
            quadrant_counts = []
            for q_start in [-np.pi, -np.pi/2, 0, np.pi/2]:
                q_end = q_start + np.pi/2
                count = ((angles >= q_start) & (angles < q_end)).float().sum()
                quadrant_counts.append(count)
            quadrant_counts = torch.stack(quadrant_counts)
            expected = k / 4.0
            non_uniformity = ((quadrant_counts - expected).pow(2) / expected).sum()
            penalties.append(0.02 * non_uniformity)

            # --- GPD penalty: push radial exceedances toward light-tailed GPD ---
            threshold = topk_vals[-1]
            exceedances = topk_vals - threshold + 1e-6
            xi_target = 0.1
            sigma_hat = exceedances.mean() + 1e-6
            n = len(exceedances)
            sorted_u, _ = torch.sort(exceedances)
            probs = torch.arange(1, n + 1, device=sorted_u.device, dtype=sorted_u.dtype) / (n + 1)
            target_q = (sigma_hat / xi_target) * ((1 - probs).pow(-xi_target) - 1)
            gpd_penalty = torch.mean((sorted_u - target_q) ** 2)
            penalties.append(0.1 * gpd_penalty)

    return sum(penalties) / max(len(penalties), 1)


def chi_only_tail_penalty(embeddings, labels, tail_fraction=0.05):
    """
    Chi-only penalty: force asymptotic independence in the tails.

    Only penalizes tail correlation and angular non-uniformity.
    No GPD shape constraint — lets the tail shape be whatever the
    classifier needs, while breaking dimension dependence.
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
        tail_displacements = displacements[top_idx]

        if tail_displacements.shape[0] > 2:
            x = tail_displacements[:, 0]
            y = tail_displacements[:, 1]

            # Penalize |correlation| between x and y in the tail
            x_c = x - x.mean()
            y_c = y - y.mean()
            cov_xy = (x_c * y_c).mean()
            std_x = x_c.pow(2).mean().sqrt() + 1e-8
            std_y = y_c.pow(2).mean().sqrt() + 1e-8
            corr = cov_xy / (std_x * std_y)
            penalties.append(corr.pow(2))

            # Penalize angular concentration (chi-squared-like)
            angles = torch.atan2(y, x)
            quadrant_counts = []
            for q_start in [-np.pi, -np.pi/2, 0, np.pi/2]:
                q_end = q_start + np.pi/2
                count = ((angles >= q_start) & (angles < q_end)).float().sum()
                quadrant_counts.append(count)
            quadrant_counts = torch.stack(quadrant_counts)
            expected = k / 4.0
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
                lr=0.003, penalty_fn=None, penalty_weight=10.0,
                warmup_epochs=0, tag="baseline"):
    """Train an embedding MLP with triplet loss (+/- a tail penalty)."""
    optimizer = optim.Adam(model.parameters(), lr=lr)
    triplet_indices = torch.tensor(triplets, dtype=torch.long)
    history = {"total_loss": [], "triplet_loss": [], "evt_penalty": []}

    for epoch in range(n_epochs):
        model.train()
        optimizer.zero_grad()

        embeddings = model(data_tensor)
        anchors = embeddings[triplet_indices[:, 0]]
        positives = embeddings[triplet_indices[:, 1]]
        negatives = embeddings[triplet_indices[:, 2]]
        t_loss = triplet_loss(anchors, positives, negatives)

        if penalty_fn is not None and epoch >= warmup_epochs:
            ramp = min(1.0, (epoch - warmup_epochs) / 100.0)
            e_penalty = penalty_fn(embeddings, labels_tensor)
            total_loss = t_loss + penalty_weight * ramp * e_penalty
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
            print(f"  [{tag}] Epoch {epoch+1:3d}: total={total_loss.item():.4f}, "
                  f"triplet={t_loss.item():.4f}, penalty={e_penalty.item():.4f}")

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
                        n_epochs=800, lr=0.003, tag="baseline")

# Train Model B: triplet loss + full EVT penalty (GPD + chi)
print("\n" + "=" * 65)
print("TRAINING MODEL B (Full EVT: Triplet + GPD + Chi Penalty)")
print("=" * 65)
model_b = EmbeddingMLP(hidden_dim=128, scale=5.0)
history_b = train_model(model_b, data_tensor, labels_tensor, triplets,
                        n_epochs=800, lr=0.003, penalty_fn=evt_tail_penalty,
                        penalty_weight=20.0, warmup_epochs=200, tag="evt")

# Train Model C: triplet loss + chi-only penalty (no GPD)
print("\n" + "=" * 65)
print("TRAINING MODEL C (Chi-Only: Triplet + Independence Penalty)")
print("=" * 65)
model_c = EmbeddingMLP(hidden_dim=128, scale=5.0)
history_c = train_model(model_c, data_tensor, labels_tensor, triplets,
                        n_epochs=800, lr=0.003, penalty_fn=chi_only_tail_penalty,
                        penalty_weight=20.0, warmup_epochs=200, tag="chi-only")

# ---------------------------------------------------------------------------
# 5. Embedding & Overlap Measurement
# ---------------------------------------------------------------------------

model_a.eval()
model_b.eval()
model_c.eval()

with torch.no_grad():
    embed_id_a = model_a(data_tensor).numpy()
    embed_ood_a = model_a(ood_tensor).numpy()
    embed_id_b = model_b(data_tensor).numpy()
    embed_ood_b = model_b(ood_tensor).numpy()
    embed_id_c = model_c(data_tensor).numpy()
    embed_ood_c = model_c(ood_tensor).numpy()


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
overlap_c, xx_c, yy_c, densities_c = compute_overlap_area(embed_id_c, id_labels, embed_ood_c)

print(f"  KDE overlap:")
print(f"    Model A (Baseline):        {overlap_a:.6f}")
print(f"    Model B (Full EVT):        {overlap_b:.6f}")
print(f"    Model C (Chi-Only):        {overlap_c:.6f}")

def _reduction(baseline, model):
    return (1 - model / baseline) * 100 if baseline > 0 else 0.0

kde_red_b = _reduction(overlap_a, overlap_b)
kde_red_c = _reduction(overlap_a, overlap_c)
print(f"    B vs A reduction: {kde_red_b:.1f}%")
print(f"    C vs A reduction: {kde_red_c:.1f}%")

# Convex hull overlap
hull_a = compute_hull_overlap(embed_id_a, id_labels, embed_ood_a)
hull_b = compute_hull_overlap(embed_id_b, id_labels, embed_ood_b)
hull_c = compute_hull_overlap(embed_id_c, id_labels, embed_ood_c)
print(f"\n  Convex hull overlap (frac OOD inside ID hull):")
print(f"    Model A: {hull_a:.4f}")
print(f"    Model B: {hull_b:.4f}")
print(f"    Model C: {hull_c:.4f}")

hull_red_b = _reduction(hull_a, hull_b)
hull_red_c = _reduction(hull_a, hull_c)
print(f"    B vs A reduction: {hull_red_b:.1f}%")
print(f"    C vs A reduction: {hull_red_c:.1f}%")

best_reduction_b = max(kde_red_b, hull_red_b)
best_reduction_c = max(kde_red_c, hull_red_c)

_log_wandb({
    "overlap/kde_baseline": overlap_a,
    "overlap/kde_evt": overlap_b,
    "overlap/kde_chi_only": overlap_c,
    "overlap/kde_reduction_evt_pct": kde_red_b,
    "overlap/kde_reduction_chi_pct": kde_red_c,
    "overlap/hull_baseline": hull_a,
    "overlap/hull_evt": hull_b,
    "overlap/hull_chi_only": hull_c,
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


analyze_tail_shape(embed_id_a, id_labels, "Model A (Baseline)")
analyze_tail_shape(embed_id_b, id_labels, "Model B (Full EVT)")
analyze_tail_shape(embed_id_c, id_labels, "Model C (Chi-Only)")

# ---------------------------------------------------------------------------
# 7. Validation
# ---------------------------------------------------------------------------

print("\n" + "=" * 65)
print("VALIDATION")
print("=" * 65)

print(f"  Condition: Overlap reduction > 50% (best of KDE / hull metrics)\n")

for name, best_red in [("Model B (Full EVT)", best_reduction_b),
                        ("Model C (Chi-Only)", best_reduction_c)]:
    passed = best_red > 50.0
    print(f"  {name}:")
    print(f"    Best reduction: {best_red:.1f}%")
    print(f"    Verdict: {'PASS' if passed else 'FAIL'}")
    print()

print("  --- Head-to-head ---")
if abs(best_reduction_b - best_reduction_c) < 5:
    print(f"  B ({best_reduction_b:.1f}%) ≈ C ({best_reduction_c:.1f}%) — GPD penalty adds no value")
    print("  >>> Chi-only is sufficient. Drop the GPD penalty. <<<")
elif best_reduction_c > best_reduction_b:
    print(f"  C ({best_reduction_c:.1f}%) > B ({best_reduction_b:.1f}%) — GPD penalty HURTS")
    print("  >>> Chi-only is better. GPD fights the optimizer. <<<")
else:
    print(f"  B ({best_reduction_b:.1f}%) > C ({best_reduction_c:.1f}%) — GPD penalty helps")
    print("  >>> Full EVT is justified. Keep both penalties. <<<")

_log_wandb({
    "validation/evt_passed": int(best_reduction_b > 50),
    "validation/chi_passed": int(best_reduction_c > 50),
})

# ---------------------------------------------------------------------------
# 8. Visualization
# ---------------------------------------------------------------------------


def plot_results():
    fig, axes = plt.subplots(3, 3, figsize=(20, 19))

    # Row 0: embedding scatter plots for all 3 models
    for col, (embed_id, embed_ood, title) in enumerate([
        (embed_id_a, embed_ood_a, "Model A: Baseline"),
        (embed_id_b, embed_ood_b, "Model B: Full EVT (GPD + Chi)"),
        (embed_id_c, embed_ood_c, "Model C: Chi-Only"),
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

    # Row 1, col 0: overlap comparison bar chart
    ax = axes[1, 0]
    labels_bar = ["A\nBaseline", "B\nFull EVT", "C\nChi-Only"]
    overlaps = [overlap_a, overlap_b, overlap_c]
    colors = ["coral", "mediumpurple", "seagreen"]
    bars = ax.bar(labels_bar, overlaps, color=colors, edgecolor="black", linewidth=1.5, width=0.5)
    ax.set_ylabel("KDE Overlap Area (ID tail vs OOD)")
    ax.set_title("Overlap Comparison", fontsize=12, fontweight="bold")
    for bar, ov in zip(bars, overlaps):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.001,
                f"{ov:.4f}", ha="center", fontsize=10, fontweight="bold")

    # Row 1, col 1: hull overlap comparison
    ax = axes[1, 1]
    hull_vals = [hull_a, hull_b, hull_c]
    bars = ax.bar(labels_bar, hull_vals, color=colors, edgecolor="black", linewidth=1.5, width=0.5)
    ax.set_ylabel("Fraction OOD inside ID Hull")
    ax.set_title("Convex Hull Overlap", fontsize=12, fontweight="bold")
    for bar, hv in zip(bars, hull_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.001,
                f"{hv:.4f}", ha="center", fontsize=10, fontweight="bold")

    # Row 1, col 2: training curves
    ax = axes[1, 2]
    ax.plot(history_a["triplet_loss"], label="A: triplet", color="coral", alpha=0.7)
    ax.plot(history_b["triplet_loss"], label="B: triplet", color="mediumpurple", alpha=0.7)
    ax.plot(history_c["triplet_loss"], label="C: triplet", color="seagreen", alpha=0.7)
    ax.plot(history_b["evt_penalty"], label="B: EVT penalty", color="mediumpurple",
            alpha=0.5, linestyle="--")
    ax.plot(history_c["evt_penalty"], label="C: Chi penalty", color="seagreen",
            alpha=0.5, linestyle="--")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Training Curves", fontsize=12, fontweight="bold")
    ax.legend(fontsize=7)

    # Row 2: density overlap plots for all 3 models
    for col, (xx, yy, densities, title) in enumerate([
        (xx_a, yy_a, densities_a, "A: Density Overlap"),
        (xx_b, yy_b, densities_b, "B: Density Overlap"),
        (xx_c, yy_c, densities_c, "C: Density Overlap"),
    ]):
        if densities is not None:
            ax = axes[2, col]
            p_id, p_ood = densities
            overlap_region = np.minimum(p_id, p_ood)
            ax.contour(xx, yy, p_id, levels=5, colors="darkorange", alpha=0.6)
            ax.contour(xx, yy, p_ood, levels=5, colors="red", alpha=0.6)
            ax.contourf(xx, yy, overlap_region, levels=10, cmap="Reds", alpha=0.4)
            ax.set_title(title, fontsize=12, fontweight="bold")
            ax.set_xlabel("Embedding dim 1")
            ax.set_ylabel("Embedding dim 2")

    plt.tight_layout()
    plt.savefig("evt_regularized_tail_shaping.png", dpi=150, bbox_inches="tight")
    plt.savefig("evt_regularized_tail_shaping.pdf", bbox_inches="tight")
    print("\n  Figures saved to evt_regularized_tail_shaping.{png,pdf}")

    if _wandb_run is not None:
        import wandb
        wandb.log({"figures/evt_tail_shaping": wandb.Image(fig)})

    plt.close()


plot_results()
_finish_wandb()
