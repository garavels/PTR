"""UMAP visualization of extremal samples and boundary sharpness."""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from scipy.spatial import ConvexHull
from sklearn.decomposition import PCA
from umap import UMAP


def extract_extremal_samples(
    embeddings: np.ndarray,
    labels: np.ndarray,
    centroids: np.ndarray,
    tail_fraction: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """Select the most distant samples from each class centroid.

    Parameters
    ----------
    embeddings : array of shape (n, d)
    labels : array of shape (n,) with integer class labels
    centroids : array of shape (n_classes, d), indexed by class label
    tail_fraction : float
        Fraction of most distant samples to keep per class.

    Returns
    -------
    Tuple of (extremal_embeddings, extremal_labels).
    """
    extremal_idx = []
    unique_classes = np.unique(labels)

    for cls in unique_classes:
        mask = labels == cls
        cls_indices = np.where(mask)[0]
        cls_embeds = embeddings[cls_indices]

        centroid = centroids[cls] if cls < len(centroids) else cls_embeds.mean(axis=0)
        dists = np.linalg.norm(cls_embeds - centroid, axis=1)

        k = max(1, int(len(cls_indices) * tail_fraction))
        top_k = np.argpartition(dists, -k)[-k:]
        extremal_idx.extend(cls_indices[top_k])

    extremal_idx = np.array(extremal_idx)
    return embeddings[extremal_idx], labels[extremal_idx]


def plot_umap_comparison(
    baseline_id: np.ndarray,
    baseline_ood: np.ndarray,
    evt_id: np.ndarray,
    evt_ood: np.ndarray,
    labels_id: np.ndarray,
    save_path: str,
    log_to_wandb: bool = False,
    n_neighbors: int = 15,
    min_dist: float = 0.1,
) -> None:
    """Two-panel UMAP: baseline (left) vs EVT-regularized (right).

    ID extremals are colored by class, OOD points in red.
    """
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    n_classes = len(np.unique(labels_id))
    cmap = plt.cm.get_cmap("tab20", n_classes)

    for ax, id_embeds, ood_embeds, title in [
        (axes[0], baseline_id, baseline_ood, "Baseline"),
        (axes[1], evt_id, evt_ood, "EVT-Regularized"),
    ]:
        combined = np.vstack([id_embeds, ood_embeds])
        n_id = len(id_embeds)

        reducer = UMAP(
            n_neighbors=n_neighbors,
            min_dist=min_dist,
            random_state=42,
        )
        proj = reducer.fit_transform(combined)

        id_proj = proj[:n_id]
        ood_proj = proj[n_id:]

        for cls_idx in np.unique(labels_id):
            cls_mask = labels_id == cls_idx
            ax.scatter(
                id_proj[cls_mask, 0],
                id_proj[cls_mask, 1],
                c=[cmap(cls_idx % n_classes)],
                s=12,
                alpha=0.6,
                label=f"ID {cls_idx}" if cls_idx < 5 else None,
            )

        ax.scatter(
            ood_proj[:, 0],
            ood_proj[:, 1],
            c="red",
            s=8,
            alpha=0.4,
            marker="x",
            label="OOD",
        )
        ax.set_title(title, fontsize=14, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])

    axes[0].legend(loc="lower left", fontsize=7, framealpha=0.7)
    fig.suptitle("Extremal ID Samples + OOD in Embedding Space", fontsize=15)
    plt.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")

    if log_to_wandb:
        try:
            import wandb
            if wandb.run is not None:
                wandb.log({"diagnostics/umap_comparison": wandb.Image(fig)})
        except ImportError:
            pass

    plt.close(fig)


def plot_boundary_sharpness(
    baseline_id: np.ndarray,
    evt_id: np.ndarray,
    baseline_ood: np.ndarray,
    evt_ood: np.ndarray,
    labels: np.ndarray,
    save_path: str,
    log_to_wandb: bool = False,
    max_classes: int = 10,
) -> None:
    """Convex hull comparison of ID class boundaries in PCA-2D space.

    Shows how EVT regularization produces tighter class hulls.
    """
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    unique_classes = np.unique(labels)
    if len(unique_classes) > max_classes:
        rng = np.random.default_rng(0)
        unique_classes = rng.choice(unique_classes, max_classes, replace=False)

    mask = np.isin(labels, unique_classes)
    sub_labels = labels[mask]

    n_classes = len(unique_classes)
    cmap = plt.cm.get_cmap("tab10", n_classes)
    cls_to_color = {cls: i for i, cls in enumerate(unique_classes)}

    for ax, id_embeds, ood_embeds, title in [
        (axes[0], baseline_id, baseline_ood, "Baseline"),
        (axes[1], evt_id, evt_ood, "EVT-Regularized"),
    ]:
        sub_id = id_embeds[mask]
        combined = np.vstack([sub_id, ood_embeds])
        pca = PCA(n_components=2, random_state=42)
        proj = pca.fit_transform(combined)

        id_proj = proj[: len(sub_id)]
        ood_proj = proj[len(sub_id):]

        for cls in unique_classes:
            cls_mask = sub_labels == cls
            pts = id_proj[cls_mask]
            color = cmap(cls_to_color[cls])

            ax.scatter(pts[:, 0], pts[:, 1], c=[color], s=8, alpha=0.3)

            if len(pts) >= 3:
                try:
                    hull = ConvexHull(pts)
                    vertices = np.append(hull.vertices, hull.vertices[0])
                    ax.plot(
                        pts[vertices, 0],
                        pts[vertices, 1],
                        c=color,
                        linewidth=1.5,
                        alpha=0.8,
                    )
                except Exception:
                    pass

        ax.scatter(
            ood_proj[:, 0],
            ood_proj[:, 1],
            c="red",
            s=6,
            alpha=0.3,
            marker="x",
            label="OOD",
        )
        ax.set_title(title, fontsize=14, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.legend(loc="lower left", fontsize=8)

    fig.suptitle("Class Boundary Sharpness (Convex Hulls in PCA-2D)", fontsize=15)
    plt.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")

    if log_to_wandb:
        try:
            import wandb
            if wandb.run is not None:
                wandb.log({"diagnostics/boundary_sharpness": wandb.Image(fig)})
        except ImportError:
            pass

    plt.close(fig)
