# =============================================================================
# train.py — Model eğitimi
# NOT: Derste öğrendiğimiz eğitim döngüsünün tam hali:
#   forward → loss → backward → optimizer.step()
# Kullanım: python src/train.py --task plant --model resnet18
# =============================================================================

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from tqdm import tqdm

from dataset import get_disease_dataloaders, get_plant_dataloaders
from model import build_model, get_optimizer, set_backbone_trainable
from utils import ensure_dir, get_device, load_config, set_seed


def train_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[float, float]:
    """
    NOT: Tek epoch = tüm eğitim setinin bir kez modelden geçmesi.
    Hafta 3 — backprop burada: loss.backward() + optimizer.step()
    """
    model.train()  # NOT: dropout/batchnorm eğitim modunda
    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in tqdm(loader, desc="Train", leave=False):
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()  # NOT: önceki batch'in gradyanlarını sıfırla
        outputs = model(images)  # forward pass
        loss = criterion(outputs, labels)  # CrossEntropyLoss
        loss.backward()  # NOT: geri yayılım — gradyanları hesapla
        optimizer.step()  # NOT: ağırlıkları güncelle (Adam)

        total_loss += loss.item() * labels.size(0)
        preds = outputs.argmax(dim=1)  # NOT: en yüksek olasılıklı sınıf
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    return total_loss / total, correct / total


@torch.no_grad()  # NOT: val/test'te gradyan hesaplamaya gerek yok (hız + bellek)
def evaluate(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    """Validation veya test — model.eval() modunda çalışır."""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in tqdm(loader, desc="Eval", leave=False):
        images = images.to(device)
        labels = labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)

        total_loss += loss.item() * labels.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    return total_loss / total, correct / total


def save_history_plot(history: dict, output_path: Path) -> None:
    """NOT: Eğitim eğrilerini kaydet — overfitting var mı train vs val'a bakarak anlarız."""
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(epochs, history["train_loss"], label="Train")
    axes[0].plot(epochs, history["val_loss"], label="Val")
    axes[0].set_title("Loss")
    axes[0].legend()

    axes[1].plot(epochs, history["train_acc"], label="Train")
    axes[1].plot(epochs, history["val_acc"], label="Val")
    axes[1].set_title("Accuracy")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Bitki / hastalık modeli eğitimi")
    parser.add_argument("--task", choices=["plant", "disease"], required=True)
    parser.add_argument("--model", choices=["simple_cnn", "resnet18"], default="resnet18")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    config = load_config(args.config)
    set_seed(config["seed"])
    device = get_device()
    task_cfg = config[args.task]

    # --- Veri yükle ---
    if args.task == "plant":
        train_loader, val_loader, _, class_names, data_source = get_plant_dataloaders(
            task_cfg, config["disease"], config["seed"]
        )
        class_weights = None
        print(f"Bitki veri kaynağı: {data_source} ({len(class_names)} sınıf)")
    else:
        train_loader, val_loader, _, class_names, class_weights = get_disease_dataloaders(
            task_cfg, config["seed"]
        )
        data_source = "plantvillage"

    model = build_model(args.model, len(class_names)).to(device)
    output_dir = ensure_dir(Path(config["output_dir"]) / f"{args.task}_model")
    figures_dir = ensure_dir(Path(config["output_dir"]) / "figures")

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_loss = float("inf")
    patience_counter = 0  # NOT: early stopping sayacı (Hafta 6)
    checkpoint_path = output_dir / "best_model.pt"

    for epoch in range(1, task_cfg["epochs"] + 1):
        # NOT: Transfer learning — ilk N epoch sadece head, sonra fine-tune (Hafta 9)
        if args.model == "resnet18":
            if epoch <= task_cfg["freeze_epochs"]:
                set_backbone_trainable(model, freeze_backbone=True)
                lr = task_cfg["lr_head"]
            else:
                set_backbone_trainable(model, freeze_backbone=False)
                lr = task_cfg["lr_finetune"]
        else:
            lr = task_cfg["lr_head"]

        if class_weights is not None:
            criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
        else:
            criterion = nn.CrossEntropyLoss()

        optimizer = get_optimizer(
            model, lr, task_cfg["weight_decay"], args.model
        )

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        print(
            f"Epoch {epoch:02d}/{task_cfg['epochs']} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
        )

        # NOT: Early stopping — val loss iyileşirse kaydet, 5 epoch iyileşmezse dur
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "task": args.task,
                    "model_name": args.model,
                    "class_names": class_names,
                    "data_source": data_source,
                    "epoch": epoch,
                    "val_loss": val_loss,
                    "val_acc": val_acc,
                },
                checkpoint_path,
            )
        else:
            patience_counter += 1
            if patience_counter >= task_cfg["patience"]:
                print("Early stopping tetiklendi.")
                break

    with open(output_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    save_history_plot(history, figures_dir / f"{args.task}_training_curve.png")
    print(f"En iyi model kaydedildi: {checkpoint_path}")


if __name__ == "__main__":
    main()
