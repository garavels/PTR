from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from timm.data.mixup import Mixup

from config import Config

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def get_imagenet_loaders(cfg: Config) -> tuple[DataLoader, DataLoader]:
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(cfg.data.image_size),
        transforms.RandAugment(num_ops=2, magnitude=9),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    val_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(cfg.data.image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    train_dataset = datasets.ImageFolder(
        root=f"{cfg.data.imagenet_root}/train",
        transform=train_transform,
    )
    val_dataset = datasets.ImageFolder(
        root=f"{cfg.data.imagenet_root}/val",
        transform=val_transform,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.train.batch_size,
        shuffle=True,
        num_workers=cfg.train.num_workers,
        pin_memory=cfg.train.pin_memory,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.eval.batch_size,
        shuffle=False,
        num_workers=cfg.train.num_workers,
        pin_memory=cfg.train.pin_memory,
    )

    return train_loader, val_loader


def get_mixup_fn(cfg: Config) -> Mixup:
    return Mixup(
        mixup_alpha=cfg.train.mixup_alpha,
        cutmix_alpha=cfg.train.cutmix_alpha,
        label_smoothing=cfg.train.label_smoothing,
        num_classes=cfg.data.num_classes,
    )
