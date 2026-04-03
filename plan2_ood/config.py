"""
Central configuration for EVT-Regularized Tail Shaping experiments.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class ModelConfig:
    backbone: str = "vit_base_patch16_224"
    pretrained: bool = True
    embed_dim: int = 768
    proj_dim: int = 128
    drop_rate: float = 0.0
    freeze_layers: int = 0


@dataclass
class EVTConfig:
    tail_fraction: float = 0.05
    evt_weight: float = 10.0
    chi_weight: float = 1.0
    warmup_epochs: int = 5
    ramp_epochs: int = 20
    score_type: str = "hyvarinen"
    mode: str = "full"  # "full" (GPD + chi), "chi_only", or "gpd_only"


@dataclass
class TrainConfig:
    epochs: int = 30
    batch_size: int = 128
    lr: float = 1e-4
    weight_decay: float = 0.05
    warmup_lr: float = 1e-6
    min_lr: float = 1e-6
    warmup_epochs: int = 3
    label_smoothing: float = 0.1
    mixup_alpha: float = 0.8
    cutmix_alpha: float = 1.0
    grad_clip: float = 1.0
    amp: bool = True
    num_workers: int = 8
    pin_memory: bool = True
    seed: int = 42
    compile_model: bool = False
    ema_decay: float = 0.9999
    accumulation_steps: int = 1


@dataclass
class ReactConfig:
    percentile: float = 99.0
    threshold: Optional[float] = None


@dataclass
class EnergyConfig:
    temperature: float = 1.0


@dataclass
class DataConfig:
    image_size: int = 224
    num_classes: int = 100


@dataclass
class EvalConfig:
    ood_datasets: list = field(default_factory=lambda: [
        "imagenet_o",
        "openimage_o",
        "inaturalist",
        "textures",
        "ssb_hard",
    ])
    batch_size: int = 256
    num_workers: int = 8


@dataclass
class DiagnosticsConfig:
    umap_n_neighbors: int = 15
    umap_min_dist: float = 0.1
    tail_fraction: float = 0.05
    n_bootstrap: int = 1000


@dataclass
class WandbConfig:
    enabled: bool = True
    project: str = "evt-tail-shaping"
    entity: Optional[str] = None
    group: Optional[str] = None
    tags: list = field(default_factory=list)
    log_freq: int = 50
    watch_model: bool = False


@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    evt: EVTConfig = field(default_factory=EVTConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    react: ReactConfig = field(default_factory=ReactConfig)
    energy: EnergyConfig = field(default_factory=EnergyConfig)
    data: DataConfig = field(default_factory=DataConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    diagnostics: DiagnosticsConfig = field(default_factory=DiagnosticsConfig)
    wandb: WandbConfig = field(default_factory=WandbConfig)
    output_dir: str = "outputs"
    experiment_name: str = "evt_tail_shaping"

    @property
    def run_dir(self) -> Path:
        return Path(self.output_dir) / self.experiment_name

    def save(self, path: Optional[Path] = None):
        import json
        from dataclasses import asdict
        path = path or self.run_dir / "config.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2)

    @classmethod
    def load(cls, path: Path) -> "Config":
        import json
        with open(path) as f:
            d = json.load(f)
        cfg = cls()
        for section_name, section_dict in d.items():
            if hasattr(cfg, section_name) and isinstance(section_dict, dict):
                section = getattr(cfg, section_name)
                for k, v in section_dict.items():
                    if hasattr(section, k):
                        setattr(section, k, v)
            elif hasattr(cfg, section_name):
                setattr(cfg, section_name, section_dict)
        return cfg
