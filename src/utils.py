# =============================================================================
# utils.py — Yardımcı fonksiyonlar
# NOT: Küçük ama önemli işler burada; her dosyada tekrar yazmamak için.
# =============================================================================

import random
from pathlib import Path

import numpy as np
import torch
import yaml


def load_config(path: str = "config.yaml") -> dict:
    """NOT: Hiperparametreleri YAML'dan oku — epoch, lr, batch size vb."""
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    """NOT: Derste anlatıldığı gibi seed sabitleyince sonuçlar tekrarlanabilir."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """NOT: GPU varsa cuda, Mac'te MPS, yoksa CPU — otomatik seç."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def ensure_dir(path: Path) -> Path:
    """Çıktı klasörü yoksa oluştur (model, grafik, metrik)."""
    path.mkdir(parents=True, exist_ok=True)
    return path
