from datasets import load_dataset
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from config import Config

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

HF_DATASETS: dict[str, dict] = {
    "imagenet_o": {"repo": "cais/imagenet-o", "split": "test"},
    "openimage_o": {"repo": "torch-uncertainty/Openimage-O", "split": "test"},
    "inaturalist": {"repo": "torch-uncertainty/inaturalist", "split": "train"},
    "textures": {"repo": "torch-uncertainty/Texture", "split": "train"},
    "ssb_hard": {"repo": "detectors/ssb_hard-ood", "split": "train"},
}


class HFImageDataset(Dataset):
    """Wraps a HuggingFace image dataset to apply torchvision transforms."""

    def __init__(self, hf_dataset, transform):
        self.hf_dataset = hf_dataset
        self.transform = transform

    def __len__(self):
        return len(self.hf_dataset)

    def __getitem__(self, idx):
        item = self.hf_dataset[idx]
        image = item["image"].convert("RGB")
        return self.transform(image), 0  # label=0 placeholder for OOD


def _val_transform(image_size: int) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def get_ood_loader(dataset_name: str, cfg: Config) -> DataLoader:
    if dataset_name not in HF_DATASETS:
        raise ValueError(
            f"Unknown OOD dataset: {dataset_name}. "
            f"Available: {list(HF_DATASETS.keys())}"
        )

    info = HF_DATASETS[dataset_name]
    hf_dataset = load_dataset(
        info["repo"],
        split=info["split"],
        trust_remote_code=True,
    )

    dataset = HFImageDataset(hf_dataset, _val_transform(cfg.data.image_size))

    return DataLoader(
        dataset,
        batch_size=cfg.eval.batch_size,
        shuffle=False,
        num_workers=cfg.eval.num_workers,
        pin_memory=cfg.train.pin_memory,
    )


def get_all_ood_loaders(cfg: Config) -> dict[str, DataLoader]:
    return {
        name: get_ood_loader(name, cfg)
        for name in cfg.eval.ood_datasets
    }
