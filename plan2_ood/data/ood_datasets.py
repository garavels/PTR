from pathlib import Path

from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from config import Config

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

OOD_DATASET_PATHS: dict[str, str] = {
    "imagenet_o": "imagenet_o",
    "openimage_o": "openimage_o",
    "inaturalist": "inaturalist",
    "textures": "dtd/images",
    "ssb_hard": "ssb_hard",
}

DEFAULT_OOD_ROOT = "/data/ood_datasets"


def _val_transform(image_size: int) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def get_ood_loader(dataset_name: str, cfg: Config, ood_root: str = DEFAULT_OOD_ROOT) -> DataLoader:
    if dataset_name not in OOD_DATASET_PATHS:
        raise ValueError(
            f"Unknown OOD dataset: {dataset_name}. "
            f"Available: {list(OOD_DATASET_PATHS.keys())}"
        )

    data_path = Path(ood_root) / OOD_DATASET_PATHS[dataset_name]
    dataset = datasets.ImageFolder(
        root=str(data_path),
        transform=_val_transform(cfg.data.image_size),
    )

    return DataLoader(
        dataset,
        batch_size=cfg.eval.batch_size,
        shuffle=False,
        num_workers=cfg.eval.num_workers,
        pin_memory=cfg.train.pin_memory,
    )


def get_all_ood_loaders(cfg: Config, ood_root: str = DEFAULT_OOD_ROOT) -> dict[str, DataLoader]:
    return {
        name: get_ood_loader(name, cfg, ood_root=ood_root)
        for name in cfg.eval.ood_datasets
    }
