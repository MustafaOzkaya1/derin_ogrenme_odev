# Bitki Tanıma ve Hastalık Tespiti

**Derin Öğrenme Dersi — Bitirme Projesi**

Yaprak ve bitki fotoğraflarından **bitki türü tanıma** ve **hastalık tespiti** yapan iki aşamalı bir görüntü sınıflandırma sistemi. PyTorch + ResNet18 transfer learning kullanılmıştır.

---

## Özet

| | Bitki Modeli | Hastalık Modeli |
|---|---|---|
| **Görev** | 30 bitki türü tanıma | Domates / patates / biber hastalık tespiti |
| **Dataset** | 30 Plants (`archive (3)`) | PlantVillage |
| **Sınıf sayısı** | 30 | 15 |
| **Mimari** | ResNet18 (transfer learning) | ResNet18 (transfer learning) |
| **Test accuracy** | **%88.60** | **%99.36** |
| **En iyi epoch (val)** | 13 (%88.53 val acc) | 16 (%99.06 val acc) |
| **Toplam epoch** | 18 (early stopping) | 21 (early stopping) |
| **Checkpoint** | `outputs/plant_model/best_model.pt` | `outputs/disease_model/best_model.pt` |

---

## Sistem Mimarisi

```
                    ┌─────────────────────┐
  Girdi Fotoğrafı ─►│  Model 1 — Bitki    │──► "Domates", "Biber", "Muz" …
                    │  (30 sınıf)         │
                    └──────────┬──────────┘
                               │  domates / patates / biber / peperchili
                               ▼
                    ┌─────────────────────┐
                    │  Model 2 — Hastalık │──► "Erken yanıklık", "Sağlıklı" …
                    │  (15 sınıf)         │
                    └─────────────────────┘
```

- **Model 1** tüm bitki türlerini tanır (30 Plants dataset).
- **Model 2** yalnızca domates, patates ve biber yapraklarında hastalık sınıflarını ayırır (PlantVillage).
- `predict.py --mode auto` önce bitkiyi tanır; desteklenen türlerde otomatik olarak hastalık modelini de çalıştırır.

---

## Datasetler

### 1. 30 Plants — Bitki Tanıma

| Özellik | Değer |
|---|---|
| Kaynak | Kaggle — 30 Plant Types Image Classification |
| Proje yolu | `data/plants30/` → `archive (3)/` |
| Train / Val / Test | 21.000 / 3.000 / 6.000 görüntü |
| Sınıf sayısı | 30 (aloevera, muz, biber, domates vb.) |

```
archive (3)/
├── train/   (30 sınıf × ~700 görüntü)
├── val/     (30 sınıf × ~100 görüntü)
└── test/    (30 sınıf × ~200 görüntü)
```

### 2. PlantVillage — Hastalık Tespiti

| Özellik | Değer |
|---|---|
| Proje yolu | `PlantVillage/` |
| Toplam görüntü | ~20.638 |
| Sınıf sayısı | 15 |
| Bitkiler | Biber (2), Patates (3), Domates (10) |
| Bölünme | %70 train / %15 val / %15 test (stratified) |

Hastalık sınıfları örneği: `Tomato_Early_blight`, `Potato___Late_blight`, `Pepper__bell___healthy` …

---

## Eğitim Ayarları

Tüm hiperparametreler `config.yaml` dosyasında tanımlıdır.

| Parametre | Değer | Açıklama |
|---|---|---|
| Mimari | ResNet18 | ImageNet ön-eğitimli ağırlıklar |
| Görüntü boyutu | 224×224 | ImageNet standardı |
| Batch size | 32 | |
| Optimizer | Adam | Hafta 6 — Optimization |
| LR (head) | 0.001 | İlk 5 epoch — dondurulmuş backbone |
| LR (fine-tune) | 0.0001 | Epoch 6+ — tüm ağ eğitilir |
| Weight decay | 0.0001 | L2 düzenlileştirme |
| Max epoch | 25 | |
| Early stopping | patience = 5 | Val loss 5 epoch iyileşmezse dur |
| Augmentation | flip, rotate, color jitter | Ezberlemeyi azaltır (Hafta 5) |
| Class weights | Hastalık modelinde | Dengesiz sınıflar için |

**Transfer learning stratejisi (Hafta 4, 9):**
1. Epoch 1–5: ResNet18 gövdesi dondurulur, yalnızca son FC katmanı eğitilir.
2. Epoch 6+: Tüm ağ düşük learning rate ile fine-tune edilir.

---

## Eğitim Sonuçları

### Bitki Modeli (30 sınıf)

| Metrik | Değer |
|---|---|
| Test accuracy | **88.60%** |
| En iyi validation accuracy | 88.53% (epoch 13) |
| Early stopping | Epoch 18'de durdu |
| Macro avg F1 | ~0.88 |

**Güçlü sınıflar:** Aloe Vera, Muz, Bilimbi, Mısır (F1 > 0.93)

**Zor sınıflar:** Kavun (Cantaloupe) ↔ Kavun karışması (F1 ≈ 0.43), benzer görünümlü sınıflar

Confusion matrix: `outputs/figures/plant_confusion_matrix.png`

![Bitki modeli confusion matrix](docs/images/plant_confusion_matrix.png)

> **Notumuz:** 30 sınıf derste gördüğümüz "çok sınıflı sınıflandırma"nın zorluğunu gösterdi. Transfer learning yardımcı olsa da benzer görünümlü sınıflar (kavun türleri) hâlâ karışıyor. Hafta 5'te öğrendiğimiz augmentation ve early stopping olmasa sonuç muhtemelen daha da düşük olurdu.

![Bitki modeli eğitim eğrisi](docs/images/plant_training_curve.png)

### Hastalık Modeli (15 sınıf)

| Metrik | Değer |
|---|---|
| Test accuracy | **99.36%** |
| En iyi validation accuracy | 99.06% (epoch 16) |
| Early stopping | Epoch 21'de durdu |
| Macro avg F1 | ~0.99 |

**Tüm domates, patates ve biber sınıfları** F1 > 0.98 ile sınıflandırıldı.

Confusion matrix: `outputs/figures/disease_confusion_matrix.png`

![Hastalık modeli confusion matrix](docs/images/disease_confusion_matrix.png)

Eğitim eğrileri: `outputs/figures/plant_training_curve.png`, `outputs/figures/disease_training_curve.png`

![Hastalık modeli eğitim eğrisi](docs/images/disease_training_curve.png)

Detaylı raporlar: `outputs/metrics/plant_classification_report.json`, `outputs/metrics/disease_classification_report.json`

> **Notumuz:** Hastalık modeli, derste anlatılan transfer learning'in en iyi örneği oldu. ImageNet'te öğrenilmiş kenar/doku filtreleri, yaprak lekelerini ayırt etmede çok etkili çıktı. Class weights sayesinde az örneği olan sınıflar da (ör. sağlıklı patates) ihmal edilmedi.

---

## Demo Tahminler

Tahmin testlerinde kullandığımız örnek görüntüler `docs/images/` klasöründe saklanmaktadır. GitHub'da doğrudan görüntülenebilir.

| # | Görüntü | Kaynak | Komut |
|---|---|---|---|
| 1 | Erken yanıklık yaprağı | PlantVillage test seti | `--mode disease` |
| 2 | Sağlıklı domates yaprağı | PlantVillage test seti | `--mode both` |
| 3 | Saha fotoğrafı (internet) | `input example/` | `--mode both` |

---

### 1. PlantVillage — Domates erken yanıklık (beklenen davranış)

Dataset'ten alınan yaprak close-up görüntüsü. Model bu tür fotoğraflarla eğitildi.

<p align="center">
  <img src="docs/images/tomato_early_blight.jpg" alt="Domates erken yanıklık yaprak görüntüsü" width="320">
</p>

```bash
python src/predict.py \
  --image "docs/images/tomato_early_blight.jpg" \
  --mode disease
```

| Alan | Sonuç |
|---|---|
| Bitki | Domates |
| Durum | Hastalıklı |
| Hastalık | Erken yanıklık |
| Güven | **%87.0** |

---

### 2. PlantVillage — Sağlıklı domates yaprağı

<p align="center">
  <img src="docs/images/tomato_healthy.jpg" alt="Sağlıklı domates yaprak görüntüsü" width="320">
</p>

```bash
python src/predict.py \
  --image "docs/images/tomato_healthy.jpg" \
  --mode both
```

| Model | Tahmin | Güven |
|---|---|---|
| Bitki (30 sınıf) | Tütün *(yanlış)* | %37.1 |
| Hastalık (15 sınıf) | Domates — Sağlıklı | **%100.0** |

> Hastalık modeli yaprak görüntüsünde doğru çalıştı. Bitki modeli 30 sınıf arasında yaprak fotosunu tütün sanabiliyor — bu, iki modelin farklı görevlere odaklandığını gösteriyor.

---

### 3. Saha fotoğrafı — Domain mismatch örneği

İnternetten alınan, tüm bitkiyi gösteren saha fotoğrafı (`input example/tomatodisease.jpg`).

<p align="center">
  <img src="docs/images/field_tomato.jpg" alt="Sahada çekilmiş domates hastalık fotoğrafı" width="320">
</p>

```bash
python src/predict.py \
  --image "docs/images/field_tomato.jpg" \
  --mode both
```

| Model | Tahmin | Güven |
|---|---|---|
| Bitki (30 sınıf) | Ispanak *(yanlış)* | %98.4 |
| Hastalık (15 sınıf) | Domates — Erken yanıklık | %51.7 |

**Yorum:** Model yaprak close-up görüntüleriyle eğitildi; saha fotoğrafları farklı bir dağılıma sahip (*domain mismatch*). Derste "eğitim dağılımı ≠ gerçek dünya" uyarısını burada bizzat gördük — güven skoru %51.7'ye düştü. Sunumda bu örneği modelin sınırlılığını göstermek için kullanmayı planlıyoruz.

---

### Test görüntüleri özeti

<p align="center">
  <img src="docs/images/tomato_early_blight.jpg" width="220" alt="Erken yanıklık">
  &nbsp;&nbsp;
  <img src="docs/images/tomato_healthy.jpg" width="220" alt="Sağlıklı yaprak">
  &nbsp;&nbsp;
  <img src="docs/images/field_tomato.jpg" width="220" alt="Saha fotoğrafı">
</p>

<p align="center"><sub>Soldan sağa: Erken yanıklık yaprak · Sağlıklı yaprak · Saha fotoğrafı</sub></p>

---

## Kurulum

```bash
cd derin_ogrenme_odev
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Gereksinimler:** Python 3.9+, PyTorch, torchvision, scikit-learn, matplotlib, PyYAML, tqdm, Pillow

---

## Kullanım

### Eğitim

```bash
# Hastalık modeli
python src/train.py --task disease --model resnet18

# Bitki tanıma modeli (30 sınıf)
python src/train.py --task plant --model resnet18

# Basit CNN ile karşılaştırma (opsiyonel)
python src/train.py --task disease --model simple_cnn
```

### Değerlendirme (test seti)

```bash
python src/evaluate.py --task plant   --checkpoint outputs/plant_model/best_model.pt
python src/evaluate.py --task disease --checkpoint outputs/disease_model/best_model.pt
```

Çıktılar:
- Terminalde test accuracy
- `outputs/metrics/*_classification_report.json` — precision, recall, F1
- `outputs/figures/*_confusion_matrix.png` — karışan sınıflar

### Tahmin

```bash
# Otomatik: bitki tanı → uygunsa hastalık
python src/predict.py --image path/to/photo.jpg --mode auto

# Her iki modeli zorla çalıştır
python src/predict.py --image path/to/photo.jpg --mode both

# Yalnızca hastalık (domates/patates/biber yaprakları)
python src/predict.py --image path/to/leaf.jpg --mode disease
```

---

## Proje Yapısı

```
derin_ogrenme_odev/
├── archive (3)/          # 30 Plants dataset
├── PlantVillage/         # Hastalık dataset
├── data/
│   ├── plants30/         # → archive (3) symlink
│   └── splits/           # disease_split.json
├── input example/        # Demo saha fotoğrafı (kaynak)
├── docs/
│   └── images/           # README & GitHub için test görüntüleri ve grafikler
├── ders_dökümanları/     # Ders sunumları (PDF)
├── src/
│   ├── labels.py         # Sınıf etiketleri (TR/EN)
│   ├── dataset.py        # DataLoader, augmentation, split
│   ├── model.py          # SimpleCNN + ResNet18
│   ├── train.py          # Eğitim döngüsü, early stopping
│   ├── evaluate.py       # Test metrikleri, confusion matrix
│   ├── predict.py        # İki aşamalı tahmin pipeline
│   └── utils.py          # Config, seed, device
├── config.yaml           # Hiperparametreler
└── outputs/
    ├── plant_model/      # best_model.pt, history.json
    ├── disease_model/    # best_model.pt, history.json
    ├── figures/          # Eğitim eğrileri, confusion matrix
    └── metrics/          # Classification report (JSON)
```

---

## Derste Gördüklerimizi Projede Nasıl Kullandık?

Bu projeyi derste işlediğimiz konuları bir araya getirerek geliştirdik. Aşağıda hangi haftanın konusunu nerede uyguladığımızı ve sonuçlardan ne anladığımızı özetledik.

### Hafta 1–2 — Temeller ve PyTorch altyapısı

Derste PyTorch'un temel yapısını (`Tensor`, `Dataset`, `DataLoader`) öğrenmiştik. Projede veriyi `dataset.py` içinde yükledik; eğitim döngüsünü `train.py`'de kurduk. `utils.py`'de seed sabitleyerek (`set_seed`) her çalıştırmada aynı sonuçları almaya çalıştık — hocamızın vurguladığı tekrarlanabilirlik meselesini burada pratiğe döktük.

### Hafta 3 — Gradient Descent ve Backpropagation

Her epoch'ta model tahmin yapıyor, `CrossEntropyLoss` ile hatayı hesaplıyor, ardından `loss.backward()` ve `optimizer.step()` ile ağırlıkları güncelliyoruz. Derste defterde çizdiğimiz geri yayılım zinciri, bu projede gerçek bir görüntü sınıflandırma problemine uygulanmış oldu. Eğitim eğrilerinde (`outputs/figures/*_training_curve.png`) train loss'un düşüşünü görmek, backprop'un işe yaradığını somut olarak gösterdi.

### Hafta 4 & 9 — Transfer Learning ve Fine-Tuning

Sıfırdan model eğitmek yerine ImageNet'te önceden eğitilmiş **ResNet18**'i aldık (`model.py`). Derste anlatılan iki aşamalı stratejiyi birebir uyguladık:

1. **İlk 5 epoch:** Backbone donduruldu, yalnızca son katman (`fc`) eğitildi — hocamızın "önce başı eğit, sonra gövdeyi aç" dediği yaklaşım.
2. **Epoch 6+:** Tüm ağ daha düşük learning rate ile fine-tune edildi.

Sonuçta hastalık modelinde **%99.36** test accuracy elde ettik. Transfer learning'in özellikle az veri ve benzer görsel domain (doğal görüntüler) olduğunda ne kadar etkili olduğunu burada net gördük.

### Hafta 5 — Ezberleme (Overfitting) ve Düzenlileştirme

Derste overfitting kavramını konuşmuştuk; projede birkaç yöntemle karşılaştık:

| Yöntem | Nerede? | Ne işe yaradı? |
|---|---|---|
| **Data augmentation** | `dataset.py` — flip, rotate, color jitter | Eğitim setini çeşitlendirerek ezberlemeyi azalttı |
| **Dropout (0.5)** | `SimpleCNN` sınıfında | Alternatif mimari için düzenlileştirme |
| **Weight decay** | Adam optimizer | Ağırlıkların büyümesini sınırladı |
| **Class weights** | Hastalık modelinde | Az örneği olan sınıflara daha fazla ağırlık verdik |
| **Early stopping** | `train.py`, patience=5 | Val loss iyileşmeyince durduk; gereksiz epoch'ları kestik |

Bitki modelinde epoch 13'ten sonra val accuracy'nin artmaması, early stopping'in devreye girmesine yol açtı. Derste gördüğümüz "train iyi, val kötüleşiyor" durumunu burada yaşamış olduk.

### Hafta 6 — Optimizasyon (Adam, Learning Rate)

SGD yerine **Adam** optimizer kullandık; derste Adam'ın adaptif learning rate avantajından bahsedilmişti. `config.yaml`'da iki farklı LR tanımladık: head eğitimi için `0.001`, fine-tuning için `0.0001`. Bu ayrım, transfer learning sürecinde modelin kararlı ve hızlı yakınsamasına yardımcı oldu.

### Hafta 7–8 — CNN Mimarisi

`model.py`'de derste öğrendiğimiz katman türlerini **SimpleCNN** ile uyguladık:

```
Conv2d → BatchNorm → ReLU → MaxPool → ... → Linear
```

ResNet18'i ana model olarak seçtik, ancak `--model simple_cnn` ile basit CNN'i de deneyebiliyoruz. Derste Conv katmanlarının kenar/doku özelliklerini çıkardığını öğrenmiştik; PlantVillage yaprak lekelerinde modelin bu özellikleri ayırt edebildiğini confusion matrix'te gördük.

### Hafta 7 — Makinelere Görmeyi Öğretmek

Görüntüleri 224×224 boyutuna getirip ImageNet ortalama/std ile normalize ettik (`IMAGENET_MEAN`, `IMAGENET_STD`). Derste anlatılan "modelin beklediği girdi formatı" kavramını burada ResNet18'in ön-eğitim koşullarına uyarak uyguladık.

### Değerlendirme — Derste Gördüğümüz Metrikler

`evaluate.py` ile test setinde şu metrikleri hesapladık:

- **Accuracy** — genel doğruluk oranı
- **Precision / Recall / F1** — sınıf bazlı performans (`classification_report.json`)
- **Confusion Matrix** — hangi sınıfların birbirine karıştığını görselleştirdik

Örneğin bitki modelinde *Kavun (Cantaloupe)* ile *Kavun* sınıflarının birbirine karışması, confusion matrix'te net görünüyor — derste "model hangi sınıfları ayırt edemiyor?" sorusunun cevabını burada bulduk.

---

## Sonuç ve Kişisel Değerlendirme

Bu projede derin öğrenmenin teori → kod → sonuç zincirini uçtan uca deneyimledik. Öne çıkan gözlemlerimiz:

**Transfer learning fark yarattı.** Hastalık modelinde ResNet18 + fine-tuning ile **%99.36** test accuracy elde ettik. Sıfırdan bir CNN eğitseydik (SimpleCNN), muhtemelen bu sonuca ulaşmak çok daha uzun sürerdi ve daha fazla veri gerekirdi. Derste anlatılan "büyük dataset'te öğrenilmiş bilgiyi aktarma" fikrini burada pratikte doğruladık.

**30 sınıflı problem daha zor.** Bitki modelinde **%88.60** accuracy elde ettik. 30 sınıf, birbirine benzeyen yaprak görselleri ve sınırlı veri bu sonucu açıklıyor. Confusion matrix, benzer sınıfların (kavun türleri gibi) en çok karışan sınıflar olduğunu gösterdi — derste gördüğümüz "sınıflar arası benzerlik" problemini burada yaşadık.

**Early stopping zaman kazandırdı.** Her iki model de 25 epoch'a ulaşmadan durdu (bitki: 18, hastalık: 21). Val loss 5 epoch iyileşmeyince eğitimi kestik; en iyi model zaten kaydedilmişti. Derste öğrendiğimiz "ezberlemeye geçmeden dur" prensibini uygulamış olduk.

**Gerçek dünya ≠ eğitim verisi.** `input example/tomatodisease.jpg` ile test ettiğimizde saha fotoğrafında güven skoru düştü (%51.7). Model yaprak close-up ile eğitildi; tüm bitkiyi gösteren fotoğraflar farklı bir dağılıma sahip (*domain mismatch*). Bu, derste konuşulan "modelin eğitim dağılımı dışına çıkınca performans düşer" uyarısının canlı bir örneği oldu.

**İki aşamalı pipeline mantıklı.** Önce bitki türünü tanıyıp sonra yalnızca ilgili bitkilerde hastalık aramak, tek bir dev model yerine modüler ve anlaşılır bir yapı sunuyor. Sunumda bu mimariyi "neden iki model?" sorusuna cevap olarak kullanabiliriz.

**Gelecekte ne yapılabilir?** Derste gördüğümüz YOLO konusu (PDF: `YOLO_Object_Detection_Guide.pdf`) burada ilginç olabilir — saha fotoğrafından önce yaprağı tespit edip modele vermek, domain mismatch sorununu azaltabilir.

---

## Referans — Ders PDF'leri

| PDF | Konu |
|---|---|
| Hafta 3 — Gradient Descent & Backpropagation | Geri yayılım, loss |
| Hafta 4 — Transfer Öğrenmesi | ResNet18 ön-eğitim |
| Hafta 5 — Ezberleme ve Düzenlileştirme | Augmentation, dropout |
| Hafta 6 — The Optimization Quest | Adam, early stopping |
| Hafta 7 — Makinelere Görmeyi Öğretmek | Görüntü ön işleme |
| Hafta 8 — Modern CNN Mimarileri | Conv, BatchNorm, Pool |
| Hafta 9 — Transfer Öğrenme ve İnce Ayar | Freeze + fine-tune |
| YOLO Object Detection Guide | Gelecek çalışma fikri |
