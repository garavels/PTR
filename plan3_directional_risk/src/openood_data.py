"""
openood_data.py — OpenOOD ImageNet-1K benchmark loader.

Reads OpenOOD's standard image-list manifests and extracts ViT-B/16 features
+ logits, caching to plan3_directional_risk/cache/. Mirrors the conventions
of coda_pipeline.py / coda_full_eval.py so the rest of the pipeline can reuse
the same FA + GPD scoring code without modification.

Expected on-disk layout (the script does not download anything; populate
once and the cache makes re-runs free):

    data/openood/
        imglists/imagenet/
            test_imagenet.txt        # ID: ImageNet-1k validation
            test_ssb_hard.txt        # near-OOD
            test_ninco.txt           # near-OOD
            test_inaturalist.txt     # far-OOD
            test_textures.txt        # far-OOD
            test_openimage_o.txt     # far-OOD
        images/
            imagenet_1k/val/...      # ILSVRC2012 val
            ssb_hard/...
            ninco/NINCO_OOD_classes/...
            inaturalist/images/...
            textures/dtd/images/...
            openimage_o/images/...

Image-list files follow OpenOOD's format: one line per image, two
whitespace-separated fields, `<relative_path> <label>`. The label is
ignored for the OOD task. Relative paths are resolved against
`data/openood/images/`.

Usage:
    from plan3_directional_risk.src.openood_data import (
        OPENOOD_SPLITS, get_or_extract_split,
    )
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import timm
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from ._paths import CACHE_DIR, REPO_ROOT

OPENOOD_DIR = REPO_ROOT / "data" / "openood"
# Layout produced by OpenOOD's `scripts/download/download.py`:
#   data/openood/images/benchmark_imglist/imagenet/test_*.txt    (manifests)
#   data/openood/images/images_largescale/<dataset>/...          (recent benchmarks)
#   data/openood/images/images_classic/<dataset>/...             (older datasets, e.g. texture)
IMGLIST_DIR = OPENOOD_DIR / "images" / "benchmark_imglist" / "imagenet"
IMAGE_ROOT = OPENOOD_DIR / "images" / "images_largescale"
IMAGE_ROOT_CLASSIC = OPENOOD_DIR / "images" / "images_classic"

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)

# OpenOOD ImageNet-1k benchmark splits (excluding ID) plus their tier label.
# `image_root_key` selects which top-level image tree the manifest's relative
# paths resolve under: "largescale" (default) or "classic" (DTD/textures).
OPENOOD_SPLITS: dict[str, dict] = {
    "imagenet":         {"role": "id",     "tier": None,   "imglist": "test_imagenet.txt",     "image_root_key": "largescale"},
    "ssb_hard":         {"role": "ood",    "tier": "near", "imglist": "test_ssb_hard.txt",     "image_root_key": "largescale"},
    "ninco":            {"role": "ood",    "tier": "near", "imglist": "test_ninco.txt",        "image_root_key": "largescale"},
    "inaturalist":      {"role": "ood",    "tier": "far",  "imglist": "test_inaturalist.txt",  "image_root_key": "largescale"},
    "textures":         {"role": "ood",    "tier": "far",  "imglist": "test_textures.txt",     "image_root_key": "classic"},
    "openimage_o":      {"role": "ood",    "tier": "far",  "imglist": "test_openimage_o.txt",  "image_root_key": "largescale"},
    # OpenOOD-v1.5 D_val splits — used for hyperparameter / polarity selection
    # to keep D_test untouched (paper §3, "Validation data for hyperparameter tuning").
    "val_imagenet":     {"role": "id_val", "tier": None,   "imglist": "val_imagenet.txt",      "image_root_key": "largescale"},
    "val_openimage_o":  {"role": "ood_val","tier": None,   "imglist": "val_openimage_o.txt",   "image_root_key": "largescale"},
}


def _val_transform():
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


class _ImglistDataset(Dataset):
    """Wraps an OpenOOD-format imglist into a torch Dataset.

    Lines that fail to load (missing file, decode error) yield a black
    tensor; downstream callers should not interpret those rows as features.
    The expected miss rate on a properly populated tree is zero.
    """

    def __init__(self, paths: list[Path], transform):
        self.paths = paths
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        try:
            return self.transform(Image.open(self.paths[idx]).convert("RGB"))
        except Exception:
            return torch.zeros(3, 224, 224)


def _image_root_for(split: str) -> Path:
    key = OPENOOD_SPLITS[split].get("image_root_key", "largescale")
    return IMAGE_ROOT_CLASSIC if key == "classic" else IMAGE_ROOT


def read_imglist(split: str) -> list[Path]:
    """Resolve an OpenOOD imglist file into absolute image paths."""
    if split not in OPENOOD_SPLITS:
        raise KeyError(f"Unknown split '{split}'. Expected one of {list(OPENOOD_SPLITS)}.")
    imglist_path = IMGLIST_DIR / OPENOOD_SPLITS[split]["imglist"]
    if not imglist_path.exists():
        raise FileNotFoundError(
            f"OpenOOD imglist not found: {imglist_path}\n"
            f"Place OpenOOD's benchmark imglists under {IMGLIST_DIR}/.\n"
            f"They are distributed in the OpenOOD repository at "
            f"data/benchmark_imglist/imagenet/."
        )
    image_root = _image_root_for(split)
    paths: list[Path] = []
    with open(imglist_path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            rel = line.split()[0]
            paths.append(image_root / rel)
    return paths


def build_backbone(device: str, with_head: bool = False):
    """ViT-B/16 timm model, same checkpoint as Chapter 5."""
    n_classes = 1000 if with_head else 0
    model = timm.create_model(
        "vit_base_patch16_224", pretrained=True, num_classes=n_classes,
    )
    return model.eval().to(device)


@torch.no_grad()
def _extract(
    model, paths: list[Path], batch_size: int, device: str, label: str,
) -> np.ndarray:
    ds = _ImglistDataset(paths, _val_transform())
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    parts = []
    for i, batch in enumerate(loader):
        parts.append(model(batch.to(device)).cpu().numpy())
        done = sum(len(p) for p in parts)
        if (i + 1) % 10 == 0:
            print(f"    {label}: {done}/{len(paths)}", end="\r", flush=True)
    print()
    return np.concatenate(parts) if parts else np.empty((0,))


def get_or_extract_features(
    split: str, device: str, batch_size: int = 64,
) -> np.ndarray:
    """Return cached ViT-B/16 features (768D) for one OpenOOD split."""
    paths = read_imglist(split)
    n = len(paths)
    cache_path = CACHE_DIR / f"openood_{split}_{n}.npy"
    if cache_path.exists():
        print(f"  Cache hit: {cache_path.name}")
        return np.load(cache_path)
    CACHE_DIR.mkdir(exist_ok=True)
    print(f"  Extracting features for split={split} ({n} images)…")
    model = build_backbone(device, with_head=False)
    feats = _extract(model, paths, batch_size, device, label=f"feat[{split}]")
    np.save(cache_path, feats)
    print(f"  Saved → {cache_path.name}  shape={feats.shape}")
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return feats


def get_or_extract_logits(
    split: str, device: str, batch_size: int = 64,
) -> np.ndarray:
    """Return cached ViT-B/16 logits (1000D) for one OpenOOD split."""
    paths = read_imglist(split)
    n = len(paths)
    cache_path = CACHE_DIR / f"openood_{split}_logits_{n}.npy"
    if cache_path.exists():
        print(f"  Cache hit: {cache_path.name}")
        return np.load(cache_path)
    CACHE_DIR.mkdir(exist_ok=True)
    print(f"  Extracting logits for split={split} ({n} images)…")
    model = build_backbone(device, with_head=True)
    logits = _extract(model, paths, batch_size, device, label=f"logit[{split}]")
    np.save(cache_path, logits)
    print(f"  Saved → {cache_path.name}  shape={logits.shape}")
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return logits


def get_or_extract_split(
    split: str, device: str, batch_size: int = 64, with_logits: bool = True,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Convenience: features and (optionally) logits for one split."""
    feats = get_or_extract_features(split, device, batch_size)
    logits = get_or_extract_logits(split, device, batch_size) if with_logits else None
    return feats, logits
