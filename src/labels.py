# =============================================================================
# labels.py — Sınıf etiketleri ve Türkçe karşılıklar
# NOT: Model ham İngilizce sınıf adları döndürür; biz burada kullanıcıya
#      Türkçe göstermek için sözlük tutuyoruz.
# =============================================================================

# NOT: 30 Plants dataset'indeki tüm bitki sınıfları (Hafta 1 — sınıflandırma)
PLANT_CLASSES = [
    "aloevera",
    "banana",
    "bilimbi",
    "cantaloupe",
    "cassava",
    "coconut",
    "corn",
    "cucumber",
    "curcuma",
    "eggplant",
    "galangal",
    "ginger",
    "guava",
    "kale",
    "longbeans",
    "mango",
    "melon",
    "orange",
    "paddy",
    "papaya",
    "peperchili",
    "pineapple",
    "pomelo",
    "shallot",
    "soybeans",
    "spinach",
    "sweetpotatoes",
    "tobacco",
    "waterapple",
    "watermelon",
]

# NOT: predict.py çıktısında İngilizce yerine Türkçe bitki adı göstermek için
PLANT_NAMES_TR = {
    "aloevera": "Aloe Vera",
    "banana": "Muz",
    "bilimbi": "Bilimbi",
    "cantaloupe": "Kavun (Cantaloupe)",
    "cassava": "Manyok",
    "coconut": "Hindistan Cevizi",
    "corn": "Mısır",
    "cucumber": "Salatalık",
    "curcuma": "Zerdeçal",
    "eggplant": "Patlıcan",
    "galangal": "Galangal",
    "ginger": "Zencefil",
    "guava": "Guava",
    "kale": "Kara Lahana",
    "longbeans": "Uzun Fasulye",
    "mango": "Mango",
    "melon": "Kavun",
    "orange": "Portakal",
    "paddy": "Pirinç",
    "papaya": "Papaya",
    "peperchili": "Biber",
    "pineapple": "Ananas",
    "pomelo": "Pomelo",
    "shallot": "Arpacık Soğanı",
    "soybeans": "Soya",
    "spinach": "Ispanak",
    "sweetpotatoes": "Tatlı Patates",
    "tobacco": "Tütün",
    "waterapple": "Su Elması",
    "watermelon": "Karpuz",
}

# NOT: İki aşamalı pipeline — hastalık modeli yalnızca bu bitkilerde çalışır
DISEASE_SUPPORTED_PLANTS = {"peperchili", "pepper", "potato", "tomato"}

# NOT: PlantVillage fallback (30 Plants yokken geçici 3 sınıflı bitki tanıma)
PLANTVILLAGE_PLANT_CLASSES = ["pepper", "potato", "tomato"]

PLANTVILLAGE_PLANT_NAMES_TR = {
    "pepper": "Biber",
    "potato": "Patates",
    "tomato": "Domates",
}

# NOT: PlantVillage'deki 15 hastalık sınıfı — klasör adlarıyla birebir aynı
DISEASE_CLASSES = [
    "Pepper__bell___Bacterial_spot",
    "Pepper__bell___healthy",
    "Potato___Early_blight",
    "Potato___healthy",
    "Potato___Late_blight",
    "Tomato__Target_Spot",
    "Tomato__Tomato_mosaic_virus",
    "Tomato__Tomato_YellowLeaf__Curl_Virus",
    "Tomato_Bacterial_spot",
    "Tomato_Early_blight",
    "Tomato_healthy",
    "Tomato_Late_blight",
    "Tomato_Leaf_Mold",
    "Tomato_Septoria_leaf_spot",
    "Tomato_Spider_mites_Two_spotted_spider_mite",
]

# NOT: Her hastalık sınıfının Türkçe açıklaması + sağlıklı mı değil mi bilgisi
DISEASE_INFO = {
    "Pepper__bell___Bacterial_spot": {
        "plant": "Biber",
        "plant_en": "Pepper",
        "disease_tr": "Bakteriyel leke",
        "healthy": False,
    },
    "Pepper__bell___healthy": {
        "plant": "Biber",
        "plant_en": "Pepper",
        "disease_tr": "Sağlıklı",
        "healthy": True,
    },
    "Potato___Early_blight": {
        "plant": "Patates",
        "plant_en": "Potato",
        "disease_tr": "Erken yanıklık",
        "healthy": False,
    },
    "Potato___healthy": {
        "plant": "Patates",
        "plant_en": "Potato",
        "disease_tr": "Sağlıklı",
        "healthy": True,
    },
    "Potato___Late_blight": {
        "plant": "Patates",
        "plant_en": "Potato",
        "disease_tr": "Geç yanıklık",
        "healthy": False,
    },
    "Tomato__Target_Spot": {
        "plant": "Domates",
        "plant_en": "Tomato",
        "disease_tr": "Hedef leke",
        "healthy": False,
    },
    "Tomato__Tomato_mosaic_virus": {
        "plant": "Domates",
        "plant_en": "Tomato",
        "disease_tr": "Mozaik virüsü",
        "healthy": False,
    },
    "Tomato__Tomato_YellowLeaf__Curl_Virus": {
        "plant": "Domates",
        "plant_en": "Tomato",
        "disease_tr": "Yaprak kıvırma virüsü",
        "healthy": False,
    },
    "Tomato_Bacterial_spot": {
        "plant": "Domates",
        "plant_en": "Tomato",
        "disease_tr": "Bakteriyel leke",
        "healthy": False,
    },
    "Tomato_Early_blight": {
        "plant": "Domates",
        "plant_en": "Tomato",
        "disease_tr": "Erken yanıklık",
        "healthy": False,
    },
    "Tomato_healthy": {
        "plant": "Domates",
        "plant_en": "Tomato",
        "disease_tr": "Sağlıklı",
        "healthy": True,
    },
    "Tomato_Late_blight": {
        "plant": "Domates",
        "plant_en": "Tomato",
        "disease_tr": "Geç yanıklık",
        "healthy": False,
    },
    "Tomato_Leaf_Mold": {
        "plant": "Domates",
        "plant_en": "Tomato",
        "disease_tr": "Yaprak küfü",
        "healthy": False,
    },
    "Tomato_Septoria_leaf_spot": {
        "plant": "Domates",
        "plant_en": "Tomato",
        "disease_tr": "Septoria yaprak lekesi",
        "healthy": False,
    },
    "Tomato_Spider_mites_Two_spotted_spider_mite": {
        "plant": "Domates",
        "plant_en": "Tomato",
        "disease_tr": "Kırmızı örümcek akarı",
        "healthy": False,
    },
}

# NOT: Hastalık sınıfından hangi bitkiye ait olduğunu otomatik çıkarıyoruz
DISEASE_CLASS_TO_PLANT = {}
for _cls in DISEASE_CLASSES:
    if _cls.startswith("Pepper"):
        DISEASE_CLASS_TO_PLANT[_cls] = "pepper"
    elif _cls.startswith("Potato"):
        DISEASE_CLASS_TO_PLANT[_cls] = "potato"
    elif _cls.startswith("Tomato"):
        DISEASE_CLASS_TO_PLANT[_cls] = "tomato"


def get_plant_name_tr(class_name: str) -> str:
    """Model çıktısını Türkçe bitki adına çevirir."""
    if class_name in PLANTVILLAGE_PLANT_NAMES_TR:
        return PLANTVILLAGE_PLANT_NAMES_TR[class_name]
    return PLANT_NAMES_TR.get(class_name, class_name)


def get_disease_label_tr(class_name: str) -> dict:
    """Hastalık sınıfı için bitki + hastalık + sağlıklı bilgisi döndürür."""
    return DISEASE_INFO.get(
        class_name,
        {
            "plant": "Bilinmiyor",
            "plant_en": "Unknown",
            "disease_tr": class_name,
            "healthy": False,
        },
    )


def supports_disease_model(plant_class: str) -> bool:
    """NOT: auto modda — bitki domates/biber/patates ise 2. modeli çalıştır."""
    return plant_class in DISEASE_SUPPORTED_PLANTS
