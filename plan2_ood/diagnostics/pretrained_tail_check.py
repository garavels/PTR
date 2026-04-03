"""
Static tail analysis on pretrained ViT-Base features (no training needed).

Extracts embeddings from a pretrained ViT-Base on ImageNet-100 validation set,
then checks whether the tails are heavy enough to warrant EVT regularization.

Usage:
    python -m diagnostics.pretrained_tail_check [--batch-size 64] [--device cpu]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from datasets import load_dataset

# Allow running from plan2_ood/ directory
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.imagenet import IMAGENET_MEAN, IMAGENET_STD, HF_IMAGENET_REPO, HFImageDataset
from diagnostics.tail_analysis import compute_tail_index, compute_tail_dependence_eta


def build_pretrained_model(proj_dim: int = 128, device: str = "cpu"):
    """Load pretrained ViT-Base and attach a random projection head."""
    import timm

    backbone = timm.create_model("vit_base_patch16_224", pretrained=True, num_classes=0)
    backbone.eval()
    backbone.to(device)

    # Random projection head (untrained) — matches the architecture in vit_backbone.py
    # This shows what the pretrained features look like BEFORE any training
    import torch.nn as nn
    proj_head = nn.Sequential(
        nn.Linear(768, 768),
        nn.GELU(),
        nn.Linear(768, proj_dim),
    )
    proj_head.eval()
    proj_head.to(device)

    return backbone, proj_head


@torch.no_grad()
def extract_embeddings(
    backbone,
    proj_head,
    loader: DataLoader,
    device: str = "cpu",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract raw features (768D) and projected embeddings (128D) + labels."""
    all_features, all_embeds, all_labels = [], [], []

    for i, (images, labels) in enumerate(loader):
        images = images.to(device)
        features = backbone(images)
        embeddings = proj_head(features)
        embeddings = torch.nn.functional.normalize(embeddings, dim=-1)

        all_features.append(features.cpu().numpy())
        all_embeds.append(embeddings.cpu().numpy())
        all_labels.append(labels.numpy())

        if (i + 1) % 10 == 0:
            n = sum(len(l) for l in all_labels)
            print(f"  Processed {n} images...")

    return (
        np.concatenate(all_features),
        np.concatenate(all_embeds),
        np.concatenate(all_labels),
    )


def analyze_tails(
    features: np.ndarray,
    embeddings: np.ndarray,
    labels: np.ndarray,
    max_classes: int = 20,
    tail_quantile: float = 0.90,
):
    """Compute tail statistics on both raw features and projected embeddings."""
    unique_classes = np.unique(labels)
    rng = np.random.default_rng(42)
    if len(unique_classes) > max_classes:
        unique_classes = rng.choice(unique_classes, max_classes, replace=False)
        unique_classes.sort()

    n_per_class = min(np.bincount(labels)[unique_classes])

    print("\n" + "=" * 70)
    print("PRETRAINED TAIL ANALYSIS — No training, just pretrained ViT-Base")
    print("=" * 70)
    print(f"  Samples/class: ~{n_per_class} | Tail quantile: {tail_quantile}")
    print(f"  Expected tail samples/class: ~{int(n_per_class * (1 - tail_quantile))}")

    # --- POOLED analysis (all classes merged, much more data) ---
    print("\n--- POOLED GPD tail index (all classes, radial from per-class centroids) ---")

    all_feat_dists, all_emb_dists = [], []
    for cls in unique_classes:
        mask = labels == cls
        feat_c = features[mask]
        emb_c = embeddings[mask]
        all_feat_dists.append(np.linalg.norm(feat_c - feat_c.mean(0), axis=1))
        all_emb_dists.append(np.linalg.norm(emb_c - emb_c.mean(0), axis=1))

    pooled_feat = np.concatenate(all_feat_dists)
    pooled_emb = np.concatenate(all_emb_dists)

    pooled_feat_tail = compute_tail_index(pooled_feat, threshold_quantile=tail_quantile)
    pooled_emb_tail = compute_tail_index(pooled_emb, threshold_quantile=tail_quantile)

    print(f"  Features 768D  — xi = {pooled_feat_tail['xi']:.4f}  (n_tail = {pooled_feat_tail['n_exceedances']})")
    print(f"  Projected 128D — xi = {pooled_emb_tail['xi']:.4f}  (n_tail = {pooled_emb_tail['n_exceedances']})")

    # --- Per-class GPD tail index (xi) ---
    print("\n--- Per-class GPD tail index (xi) ---")
    print("  xi > 0  → heavy tail (Pareto-like, OOD risk)")
    print("  xi ~ 0  → exponential tail (moderate)")
    print("  xi < 0  → bounded tail (light)")
    print(f"  Target after EVT training: xi = 0.1 (light)")
    print(f"  Using tail quantile = {tail_quantile} (top {100*(1-tail_quantile):.0f}%)\n")

    feat_xis, embed_xis = [], []

    print(f"  {'Class':>6}  {'n':>5}  {'Features xi':>12}  {'Projected xi':>13}  {'n_tail':>7}")
    print(f"  {'-----':>6}  {'---':>5}  {'-----------':>12}  {'------------':>13}  {'------':>7}")

    for cls in unique_classes:
        mask = labels == cls
        n_cls = mask.sum()

        # Features (768D)
        feat_c = features[mask]
        feat_centroid = feat_c.mean(axis=0)
        feat_dists = np.linalg.norm(feat_c - feat_centroid, axis=1)
        feat_tail = compute_tail_index(feat_dists, threshold_quantile=tail_quantile)

        # Projected embeddings (128D, normalized)
        emb_c = embeddings[mask]
        emb_centroid = emb_c.mean(axis=0)
        emb_dists = np.linalg.norm(emb_c - emb_centroid, axis=1)
        emb_tail = compute_tail_index(emb_dists, threshold_quantile=tail_quantile)

        feat_xis.append(feat_tail["xi"])
        embed_xis.append(emb_tail["xi"])

        xi_f = f"{feat_tail['xi']:.4f}" if not np.isnan(feat_tail['xi']) else "nan (few)"
        xi_e = f"{emb_tail['xi']:.4f}" if not np.isnan(emb_tail['xi']) else "nan (few)"

        print(
            f"  {cls:>6}  {n_cls:>5}  {xi_f:>12}  {xi_e:>13}"
            f"  {emb_tail['n_exceedances']:>7}"
        )

    feat_xis = np.array(feat_xis)
    embed_xis = np.array(embed_xis)

    n_valid = np.sum(~np.isnan(feat_xis))
    print(f"\n  Valid fits: {n_valid}/{len(feat_xis)} classes")
    print(f"  Mean xi (features 768D):    {np.nanmean(feat_xis):.4f} ± {np.nanstd(feat_xis):.4f}")
    print(f"  Mean xi (projected 128D):   {np.nanmean(embed_xis):.4f} ± {np.nanstd(embed_xis):.4f}")

    # --- Tail dependence (eta) ---
    print("\n--- Tail dependence coefficient (eta) ---")
    print("  eta = 1.0 → full tail dependence (bad)")
    print("  eta = 0.5 → tail independence (target)")
    print("  eta < 0.5 → negative tail association\n")

    feat_etas, embed_etas = [], []
    for cls in unique_classes[:5]:  # just 5 classes for speed
        mask = labels == cls
        feat_eta = compute_tail_dependence_eta(features[mask], n_pairs=30)
        emb_eta = compute_tail_dependence_eta(embeddings[mask], n_pairs=30)
        feat_etas.append(np.nanmean(feat_eta))
        embed_etas.append(np.nanmean(emb_eta))
        print(f"  Class {cls:>3}: feat eta={np.nanmean(feat_eta):.3f}, proj eta={np.nanmean(emb_eta):.3f}")

    print(f"\n  Mean eta (features):   {np.nanmean(feat_etas):.3f}")
    print(f"  Mean eta (projected):  {np.nanmean(embed_etas):.3f}")

    # --- Verdict ---
    # Prefer pooled xi (more statistically robust) over per-class mean
    mean_xi = pooled_feat_tail["xi"] if not np.isnan(pooled_feat_tail["xi"]) else np.nanmean(feat_xis)
    mean_eta = np.nanmean(feat_etas)

    print("\n" + "=" * 70)
    print("VERDICT")
    print("=" * 70)

    if mean_xi > 0.2:
        print(f"  xi = {mean_xi:.3f} → Tails are HEAVY. EVT regularization has room to work.")
    elif mean_xi > 0.05:
        print(f"  xi = {mean_xi:.3f} → Tails are MODERATE. EVT may help but effect could be small.")
    else:
        print(f"  xi = {mean_xi:.3f} → Tails are already LIGHT. EVT regularization may be redundant.")

    if mean_eta > 0.6:
        print(f"  eta = {mean_eta:.3f} → Dimensions are DEPENDENT in the tail. Chi penalty has room to work.")
    elif mean_eta > 0.45:
        print(f"  eta = {mean_eta:.3f} → Dimensions are near-INDEPENDENT. Chi penalty may not help much.")
    else:
        print(f"  eta = {mean_eta:.3f} → Dimensions already INDEPENDENT. Chi penalty is redundant.")

    print()
    return {
        "pooled_feat_xi": pooled_feat_tail["xi"],
        "pooled_embed_xi": pooled_emb_tail["xi"],
        "per_class_feat_xi_mean": np.nanmean(feat_xis),
        "per_class_feat_xi_std": np.nanstd(feat_xis),
        "per_class_embed_xi_mean": np.nanmean(embed_xis),
        "per_class_embed_xi_std": np.nanstd(embed_xis),
        "feat_eta_mean": np.nanmean(feat_etas),
        "embed_eta_mean": np.nanmean(embed_etas),
    }


def main():
    parser = argparse.ArgumentParser(description="Static tail analysis on pretrained ViT-Base")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--max-classes", type=int, default=20)
    parser.add_argument("--max-samples", type=int, default=0,
                        help="Cap total samples for speed (0 = use all)")
    parser.add_argument("--tail-quantile", type=float, default=0.90,
                        help="Quantile for tail threshold (default 0.90 = top 10%%)")
    args = parser.parse_args()

    device = args.device
    if device == "cpu" and torch.backends.mps.is_available():
        device = "mps"
        print(f"MPS detected, using device: {device}")
    elif device == "cpu" and torch.cuda.is_available():
        device = "cuda"
        print(f"CUDA detected, using device: {device}")

    print("Loading pretrained ViT-Base...")
    backbone, proj_head = build_pretrained_model(device=device)

    print("Loading ImageNet-100 validation set from HuggingFace...")
    val_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    raw_val = load_dataset(HF_IMAGENET_REPO, split="validation")
    if args.max_samples > 0:
        raw_val = raw_val.select(range(min(args.max_samples, len(raw_val))))
        print(f"  Using {len(raw_val)} samples (capped)")
    val_dataset = HFImageDataset(raw_val, val_transform)
    loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4)
    print(f"  {len(val_dataset)} images, {args.batch_size} batch size")

    print("\nExtracting embeddings...")
    features, embeddings, labels = extract_embeddings(backbone, proj_head, loader, device=device)
    print(f"  Features shape: {features.shape}")
    print(f"  Embeddings shape: {embeddings.shape}")
    print(f"  Classes: {len(np.unique(labels))}")

    results = analyze_tails(features, embeddings, labels, max_classes=args.max_classes,
                            tail_quantile=args.tail_quantile)
    return results


if __name__ == "__main__":
    main()
