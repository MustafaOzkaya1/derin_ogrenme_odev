# =============================================================================
# dataset.py — Veri yükleme, bölme ve augmentation
# NOT: Model ham piksellerle çalışmaz; önce görüntüleri hazırlayıp
#      batch'ler halinde DataLoader ile veriyoruz (Hafta 1-2).
# =============================================================================

import json
import random
from pathlib import Path
from typing import Optional

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from labels import DISEASE_CLASSES, DISEASE_CLASS_TO_PLANT, PLANTVILLAGE_PLANT_CLASSES

# NOT: ResNet18 ImageNet'te bu ortalama/std ile eğitildi — aynısını kullanmalıyız
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _train_transform(image_size: int) -> transforms.Compose:
    """
    NOT: Eğitim transformları — Hafta 5 data augmentation
    Flip, rotate, renk değişimi → model ezberlemesin, genelleme yapsın
    """
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),  # NOT: PIL → Tensor, 0-1 aralığı
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def _eval_transform(image_size: int) -> transforms.Compose:
    """NOT: Val/test'te augmentation YOK — adil karşılaştırma için."""
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def _collect_disease_images(data_dir: Path) -> list[tuple[str, str]]:
    """PlantVillage klasörlerinden (yol, sınıf_adı) çiftleri topla."""
    samples = []
    for class_name in DISEASE_CLASSES:
        class_dir = data_dir / class_name
        if not class_dir.is_dir():
            continue
        for image_path in class_dir.rglob("*"):
            if image_path.suffix.lower() in IMAGE_EXTENSIONS:
                samples.append((str(image_path), class_name))
    return samples


def _stratified_split(
    samples: list[tuple[str, str]],
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> dict[str, list[tuple[str, str]]]:
    """
    NOT: Stratified split — her sınıftan orantılı train/val/test
    Rastgele bölmek bazı sınıfları test'te hiç bırakabilir, bu daha güvenli.
    """
    by_class: dict[str, list[tuple[str, str]]] = {}
    for sample in samples:
        by_class.setdefault(sample[1], []).append(sample)

    splits = {"train": [], "val": [], "test": []}
    rng = random.Random(seed)

    for class_samples in by_class.values():
        rng.shuffle(class_samples)
        n = len(class_samples)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)
        splits["train"].extend(class_samples[:n_train])
        splits["val"].extend(class_samples[n_train : n_train + n_val])
        splits["test"].extend(class_samples[n_train + n_val :])

    for split_name in splits:
        rng.shuffle(splits[split_name])

    return splits


def create_or_load_disease_split(
    data_dir: str,
    split_dir: str,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> dict[str, list[tuple[str, str]]]:
    """NOT: Split bir kez oluşturulup JSON'a kaydedilir — her seferinde yeniden bölünmez."""
    split_path = Path(split_dir) / "disease_split.json"
    if split_path.exists():
        with open(split_path, encoding="utf-8") as f:
            raw = json.load(f)
        return {k: [tuple(item) for item in v] for k, v in raw.items()}

    samples = _collect_disease_images(Path(data_dir))
    if not samples:
        raise FileNotFoundError(f"PlantVillage görüntüsü bulunamadı: {data_dir}")

    splits = _stratified_split(samples, train_ratio, val_ratio, test_ratio, seed)
    split_path.parent.mkdir(parents=True, exist_ok=True)
    with open(split_path, "w", encoding="utf-8") as f:
        json.dump(splits, f, indent=2, ensure_ascii=False)

    return splits


class _PathLabelDataset(torch.utils.data.Dataset):
    """
    NOT: PyTorch Dataset arayüzü — __len__ ve __getitem__ zorunlu.
    DataLoader bu sınıftan batch'ler oluşturur.
    """

    def __init__(
        self,
        samples: list[tuple[str, str]],
        class_to_idx: dict[str, int],
        transform: transforms.Compose,
    ) -> None:
        self.samples = samples
        self.class_to_idx = class_to_idx
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        path, label = self.samples[index]
        from PIL import Image

        image = Image.open(path).convert("RGB")
        # NOT: (görüntü_tensor, sınıf_indeksi) döndür — train loop bunu bekler
        return self.transform(image), self.class_to_idx[label]


def _compute_class_weights(samples: list[tuple[str, str]], num_classes: int) -> torch.Tensor:
    """
    NOT: Hafta 5 — dengesiz sınıflar için class weights
    Az örneği olan sınıfların loss'una daha fazla ağırlık verilir.
    """
    counts = torch.zeros(num_classes, dtype=torch.float32)
    class_to_idx = {name: idx for idx, name in enumerate(DISEASE_CLASSES)}
    for _, label in samples:
        counts[class_to_idx[label]] += 1
    weights = counts.sum() / (num_classes * counts.clamp(min=1))
    return weights


def _remap_samples_to_plants(
    samples: list[tuple[str, str]],
) -> list[tuple[str, str]]:
    """15 hastalık sınıfını 3 bitki sınıfına indirger (fallback mod)."""
    remapped = []
    for path, disease_class in samples:
        plant = DISEASE_CLASS_TO_PLANT.get(disease_class)
        if plant:
            remapped.append((path, plant))
    return remapped


def create_or_load_plant_split(
    data_dir: str,
    split_dir: str,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> dict[str, list[tuple[str, str]]]:
    """Bitki fallback split'i hastalık split'inden türetilir."""
    disease_splits = create_or_load_disease_split(
        data_dir, split_dir, train_ratio, val_ratio, test_ratio, seed
    )
    return {
        split_name: _remap_samples_to_plants(samples)
        for split_name, samples in disease_splits.items()
    }


def get_plantvillage_plant_dataloaders(
    disease_cfg: dict, seed: int
) -> tuple[DataLoader, DataLoader, DataLoader, list[str]]:
    """NOT: 30 Plants yoksa PlantVillage'den 3 bitki sınıfı (geçici fallback)."""
    splits = create_or_load_plant_split(
        disease_cfg["data_dir"],
        disease_cfg["split_dir"],
        disease_cfg["train_ratio"],
        disease_cfg["val_ratio"],
        disease_cfg["test_ratio"],
        seed,
    )
    class_to_idx = {name: idx for idx, name in enumerate(PLANTVILLAGE_PLANT_CLASSES)}
    image_size = disease_cfg["image_size"]

    train_ds = _PathLabelDataset(
        splits["train"], class_to_idx, _train_transform(image_size)
    )
    val_ds = _PathLabelDataset(splits["val"], class_to_idx, _eval_transform(image_size))
    test_ds = _PathLabelDataset(
        splits["test"], class_to_idx, _eval_transform(image_size)
    )

    loader_kwargs = {
        "batch_size": disease_cfg["batch_size"],
        "num_workers": disease_cfg["num_workers"],
        "pin_memory": torch.cuda.is_available(),
    }

    return (
        DataLoader(train_ds, shuffle=True, **loader_kwargs),
        DataLoader(val_ds, shuffle=False, **loader_kwargs),
        DataLoader(test_ds, shuffle=False, **loader_kwargs),
        PLANTVILLAGE_PLANT_CLASSES,
    )


def get_plant_dataloaders(
    cfg: dict, disease_cfg: Optional[dict] = None, seed: int = 42
) -> tuple[DataLoader, DataLoader, DataLoader, list[str], str]:
    """
    NOT: Önce 30 Plants var mı bak; varsa ImageFolder, yoksa PlantVillage fallback.
    ImageFolder: klasör adı = sınıf adı (PyTorch'un hazır dataset sınıfı).
    """
    data_dir = Path(cfg["data_dir"])
    if (data_dir / "train").is_dir():
        image_size = cfg["image_size"]
        train_ds = datasets.ImageFolder(
            data_dir / "train", transform=_train_transform(image_size)
        )
        val_ds = datasets.ImageFolder(data_dir / "val", transform=_eval_transform(image_size))
        test_ds = datasets.ImageFolder(
            data_dir / "test", transform=_eval_transform(image_size)
        )

        loader_kwargs = {
            "batch_size": cfg["batch_size"],
            "num_workers": cfg["num_workers"],
            "pin_memory": torch.cuda.is_available(),
        }

        return (
            DataLoader(train_ds, shuffle=True, **loader_kwargs),
            DataLoader(val_ds, shuffle=False, **loader_kwargs),
            DataLoader(test_ds, shuffle=False, **loader_kwargs),
            train_ds.classes,
            "plants30",
        )

    if disease_cfg is None:
        raise FileNotFoundError(
            f"30 Plants dataset bulunamadı: {data_dir / 'train'}\n"
            "Kaggle marquis03/plants-classification indirip data/plants30/ altına koyun."
        )

    loaders = get_plantvillage_plant_dataloaders(disease_cfg, seed)
    return (*loaders, "plantvillage")


def get_disease_dataloaders(
    cfg: dict, seed: int
) -> tuple[DataLoader, DataLoader, DataLoader, list[str], Optional[torch.Tensor]]:
    """PlantVillage hastalık verisi için train/val/test DataLoader'ları."""
    splits = create_or_load_disease_split(
        cfg["data_dir"],
        cfg["split_dir"],
        cfg["train_ratio"],
        cfg["val_ratio"],
        cfg["test_ratio"],
        seed,
    )
    class_to_idx = {name: idx for idx, name in enumerate(DISEASE_CLASSES)}
    image_size = cfg["image_size"]

    train_ds = _PathLabelDataset(
        splits["train"], class_to_idx, _train_transform(image_size)
    )
    val_ds = _PathLabelDataset(splits["val"], class_to_idx, _eval_transform(image_size))
    test_ds = _PathLabelDataset(
        splits["test"], class_to_idx, _eval_transform(image_size)
    )

    class_weights = _compute_class_weights(splits["train"], len(DISEASE_CLASSES))

    loader_kwargs = {
        "batch_size": cfg["batch_size"],
        "num_workers": cfg["num_workers"],
        "pin_memory": torch.cuda.is_available(),
    }

    return (
        DataLoader(train_ds, shuffle=True, **loader_kwargs),
        DataLoader(val_ds, shuffle=False, **loader_kwargs),
        DataLoader(test_ds, shuffle=False, **loader_kwargs),
        DISEASE_CLASSES,
        class_weights,
    )
