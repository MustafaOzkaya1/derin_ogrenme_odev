# =============================================================================
# model.py — Sinir ağı mimarileri
# NOT: İki seçenek var:
#   1) SimpleCNN  → Hafta 7-8, sıfırdan CNN (derste Conv/Pool/ReLU)
#   2) ResNet18   → Hafta 4/9, transfer learning (asıl kullandığımız)
# =============================================================================

import torch
import torch.nn as nn
from torchvision import models


class SimpleCNN(nn.Module):
    """
    NOT: Derste çizdiğimiz basit CNN.
    Conv → BatchNorm → ReLU → MaxPool katmanları tekrarlanıyor.
    Sonunda Dropout ile overfitting azaltılıyor (Hafta 5).
    """

    def __init__(self, num_classes: int) -> None:
        super().__init__()
        # NOT: features = görüntüden özellik çıkaran katmanlar (CNN gövdesi)
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),  # 3 kanal RGB → 32 filtre
            nn.BatchNorm2d(32),  # NOT: BatchNorm eğitimi stabilize eder
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # NOT: görüntüyü yarı boyuta indir
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),  # NOT: her boyuttan 1×1 vektör
        )
        # NOT: classifier = sınıf tahmini yapan son katmanlar
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.5),  # NOT: ezberlemeyi azalt (Hafta 5)
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


def build_model(model_name: str, num_classes: int) -> nn.Module:
    """Komut satırından gelen model adına göre ağ oluştur."""
    if model_name == "simple_cnn":
        return SimpleCNN(num_classes)

    if model_name == "resnet18":
        # NOT: Transfer learning — ImageNet'te önceden eğitilmiş ağırlıklar (Hafta 4)
        weights = models.ResNet18_Weights.IMAGENET1K_V1
        model = models.resnet18(weights=weights)
        in_features = model.fc.in_features
        # NOT: Son FC katmanını kendi sınıf sayımıza göre değiştiriyoruz
        model.fc = nn.Linear(in_features, num_classes)
        return model

    raise ValueError(f"Bilinmeyen model: {model_name}")


def set_backbone_trainable(model: nn.Module, freeze_backbone: bool) -> None:
    """
    NOT: Fine-tuning stratejisi (Hafta 9)
    - freeze_backbone=True  → sadece son katman (fc) eğitilir
    - freeze_backbone=False → tüm ağ eğitilir (düşük lr ile)
    """
    if not hasattr(model, "fc"):
        return
    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False  # NOT: gradyan hesaplanmasın = dondur
        for param in model.fc.parameters():
            param.requires_grad = True  # NOT: sadece baş eğitilsin
    else:
        for param in model.parameters():
            param.requires_grad = True


def get_optimizer(
    model: nn.Module,
    lr: float,
    weight_decay: float,
    model_name: str,
) -> torch.optim.Optimizer:
    """NOT: Adam optimizer + weight decay (Hafta 6 — L2 düzenlileştirme)."""
    if model_name == "resnet18":
        # NOT: Dondurulmuş parametreleri optimizer'a vermiyoruz
        params = [p for p in model.parameters() if p.requires_grad]
        return torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
    return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
