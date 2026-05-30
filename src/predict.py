# =============================================================================
# predict.py — Tek fotoğrafla tahmin (inference)
# NOT: Eğitim bittikten sonra gerçek kullanım burada.
# İki aşamalı pipeline: önce bitki tanı → uygunsa hastalık tespiti
# Kullanım: python src/predict.py --image foto.jpg --mode both
# =============================================================================

import argparse
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from dataset import IMAGENET_MEAN, IMAGENET_STD
from labels import (
    get_disease_label_tr,
    get_plant_name_tr,
    supports_disease_model,
)
from model import build_model
from utils import get_device, load_config


def build_transform(image_size: int) -> transforms.Compose:
    """NOT: Tahminde augmentation yok — sadece resize + normalize (eval gibi)."""
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def load_checkpoint(checkpoint_path: str, device: torch.device):
    """Kayıtlı model ağırlıklarını yükle ve eval moduna al."""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = build_model(checkpoint["model_name"], len(checkpoint["class_names"])).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()  # NOT: dropout kapalı, batchnorm sabit
    return model, checkpoint


@torch.no_grad()
def predict_image(
    model: torch.nn.Module,
    image_path: str,
    class_names: list[str],
    transform: transforms.Compose,
    device: torch.device,
) -> tuple[str, float]:
    """
    NOT: Tek görüntü tahmini
    1) Görüntüyü tensor'a çevir
    2) Model çıktısına softmax uygula → olasılıklar
    3) En yüksek olasılıklı sınıf = tahmin
    """
    image = Image.open(image_path).convert("RGB")
    tensor = transform(image).unsqueeze(0).to(device)  # NOT: batch boyutu 1 ekle
    probs = torch.softmax(model(tensor), dim=1)[0]
    confidence, pred_idx = probs.max(dim=0)
    return class_names[pred_idx.item()], confidence.item()


def print_plant_result(class_name: str, confidence: float) -> None:
    print(f"Bitki     : {get_plant_name_tr(class_name)} ({class_name})")
    print(f"Güven     : %{confidence * 100:.1f}")


def print_disease_result(class_name: str, confidence: float) -> None:
    info = get_disease_label_tr(class_name)
    status = "Sağlıklı" if info["healthy"] else "Hastalıklı"
    print(f"Bitki     : {info['plant']}")
    print(f"Durum     : {status}")
    print(f"Hastalık  : {info['disease_tr']}")
    print(f"Güven     : %{confidence * 100:.1f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Bitki ve hastalık tahmini")
    parser.add_argument("--image", required=True)
    parser.add_argument(
        "--mode",
        choices=["auto", "both", "plant", "disease"],
        default="auto",
        help="auto: önce bitki, uygunsa hastalık; both: her iki model; plant/disease: tek model",
    )
    parser.add_argument("--plant-checkpoint", default="outputs/plant_model/best_model.pt")
    parser.add_argument("--disease-checkpoint", default="outputs/disease_model/best_model.pt")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    if not Path(args.image).exists():
        raise FileNotFoundError(f"Görüntü bulunamadı: {args.image}")

    config = load_config(args.config)
    device = get_device()

    # --- Mod 1: Bitki tanıma (ve belki hastalık) ---
    if args.mode in ("auto", "both", "plant"):
        plant_ckpt = Path(args.plant_checkpoint)
        if not plant_ckpt.exists():
            if args.mode in ("plant", "both"):
                raise FileNotFoundError(
                    f"Bitki modeli bulunamadı: {plant_ckpt}\n"
                    "Önce `python src/train.py --task plant` çalıştırın."
                )
            if args.mode == "auto":
                print("Bitki modeli bulunamadı, yalnızca hastalık tahmini yapılıyor.")
        else:
            plant_model, plant_checkpoint = load_checkpoint(str(plant_ckpt), device)
            transform = build_transform(config["plant"]["image_size"])
            plant_class, plant_conf = predict_image(
                plant_model,
                args.image,
                plant_checkpoint["class_names"],
                transform,
                device,
            )
            print("=== Bitki Tanıma ===")
            print_plant_result(plant_class, plant_conf)

            # NOT: auto modda — domates/biber/patates ise 2. modeli çalıştır
            run_disease = args.mode == "both" or (
                args.mode == "auto" and supports_disease_model(plant_class)
            )
            if run_disease:
                print("\n=== Hastalık Tespiti ===")
                disease_ckpt = Path(args.disease_checkpoint)
                if not disease_ckpt.exists():
                    print("Hastalık modeli henüz eğitilmedi.")
                    return
                disease_model, disease_checkpoint = load_checkpoint(
                    str(disease_ckpt), device
                )
                disease_transform = build_transform(config["disease"]["image_size"])
                disease_class, disease_conf = predict_image(
                    disease_model,
                    args.image,
                    disease_checkpoint["class_names"],
                    disease_transform,
                    device,
                )
                print_disease_result(disease_class, disease_conf)
            elif args.mode == "auto":
                print("\nHastalık modeli bu bitki için uygulanamaz.")
                print("Domates/patates/biber yaprakları için:")
                print("  python src/predict.py --image <yol> --mode disease")
            return

    # --- Mod 2: Sadece hastalık ---
    if args.mode == "disease":
        disease_ckpt = Path(args.disease_checkpoint)
        if not disease_ckpt.exists():
            raise FileNotFoundError(
                f"Hastalık modeli bulunamadı: {disease_ckpt}\n"
                "Önce `python src/train.py --task disease` çalıştırın."
            )
        disease_model, disease_checkpoint = load_checkpoint(str(disease_ckpt), device)
        transform = build_transform(config["disease"]["image_size"])
        disease_class, disease_conf = predict_image(
            disease_model,
            args.image,
            disease_checkpoint["class_names"],
            transform,
            device,
        )
        print("=== Hastalık Tespiti ===")
        print_disease_result(disease_class, disease_conf)


if __name__ == "__main__":
    main()
