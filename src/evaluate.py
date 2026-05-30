# =============================================================================
# evaluate.py — Test seti değerlendirme
# NOT: Eğitim bittikten sonra modeli görmediği test verisinde ölçüyoruz.
# Metrikler: accuracy, precision, recall, F1, confusion matrix
# Kullanım: python src/evaluate.py --task disease --checkpoint outputs/...
# =============================================================================

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix
from tqdm import tqdm

from dataset import get_disease_dataloaders, get_plant_dataloaders
from labels import get_disease_label_tr, get_plant_name_tr
from model import build_model
from utils import ensure_dir, get_device, load_config, set_seed


@torch.no_grad()
def collect_predictions(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
) -> tuple[list[int], list[int]]:
    """Tüm test seti için gerçek (y_true) ve tahmin (y_pred) etiketlerini topla."""
    model.eval()
    y_true: list[int] = []
    y_pred: list[int] = []

    for images, labels in tqdm(loader, desc="Test"):
        images = images.to(device)
        outputs = model(images)
        preds = outputs.argmax(dim=1).cpu().tolist()
        y_pred.extend(preds)
        y_true.extend(labels.tolist())

    return y_true, y_pred


def save_confusion_matrix(
    y_true: list[int],
    y_pred: list[int],
    class_names: list[str],
    output_path: Path,
    task: str,
) -> None:
    """
    NOT: Confusion matrix — hangi sınıflar birbirine karışıyor?
    Köşegen yüksekse iyi; off-diagonal yüksekse o iki sınıf benzer.
    """
    if task == "plant":
        labels = [get_plant_name_tr(name) for name in class_names]
    else:
        labels = [get_disease_label_tr(name)["disease_tr"] for name in class_names]

    cm = confusion_matrix(y_true, y_pred)
    fig_size = max(8, len(class_names) * 0.45)
    fig, ax = plt.subplots(figsize=(fig_size, fig_size))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(len(labels)),
        yticks=np.arange(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        ylabel="Gerçek",
        xlabel="Tahmin",
        title="Confusion Matrix",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    thresh = cm.max() / 2 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Model değerlendirme")
    parser.add_argument("--task", choices=["plant", "disease"], required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    config = load_config(args.config)
    set_seed(config["seed"])
    device = get_device()
    task_cfg = config[args.task]

    # NOT: Kaydedilmiş ağırlıkları yükle — eğitim yapmadan sadece test
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    class_names = checkpoint["class_names"]
    model = build_model(checkpoint["model_name"], len(class_names)).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])

    if args.task == "plant":
        _, _, test_loader, _, _ = get_plant_dataloaders(
            task_cfg, config["disease"], config["seed"]
        )
    else:
        _, _, test_loader, _, _ = get_disease_dataloaders(task_cfg, config["seed"])

    y_true, y_pred = collect_predictions(model, test_loader, device)

    # NOT: Sınıf isimlerini Türkçe yap — rapor okunabilir olsun
    if args.task == "plant":
        target_names = [get_plant_name_tr(name) for name in class_names]
    else:
        target_names = [
            f"{get_disease_label_tr(name)['plant']} - {get_disease_label_tr(name)['disease_tr']}"
            for name in class_names
        ]

    report = classification_report(
        y_true,
        y_pred,
        target_names=target_names,
        output_dict=True,
        zero_division=0,
    )

    metrics_dir = ensure_dir(Path(config["output_dir"]) / "metrics")
    figures_dir = ensure_dir(Path(config["output_dir"]) / "figures")

    report_path = metrics_dir / f"{args.task}_classification_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    cm_path = figures_dir / f"{args.task}_confusion_matrix.png"
    save_confusion_matrix(y_true, y_pred, class_names, cm_path, args.task)

    accuracy = report["accuracy"]
    print(f"Test accuracy: {accuracy:.4f}")
    print(f"Rapor: {report_path}")
    print(f"Confusion matrix: {cm_path}")


if __name__ == "__main__":
    main()
