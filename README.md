# YZO 201 — Drone vs Bird: Hava Nesnesi Sınıflandırma

**Ders:** YZO 201 Yapay Sinir Ağları ve Derin Öğrenme (Dönem Sonu Proje Ödevi)  
**Öğrenci:** Ahmet Göktuğ Karakökçek (`250563001`)  
**Teslim Tarihi:** 28 Aralık 2026  

---

## 1. Proje Özeti

Bu projede gökyüzü ve açık alan görsellerinde kuş (`bird`) ve insansız hava aracı (`drone`) sınıflarını ayırt eden bir **ikili görüntü sınıflandırma (*binary image classification*)** hattı geliştirilmiştir.

Çalışmanın temel mühendislik katkıları:
- **Veri Sızıntısı (*Data Leakage*) Önleme:** Veri kümesindeki ardışık video kareleri ve kopya dosyaların `train/val/test` setlerine dağılmasını önlemek için sınıf içi algısal özet (**pHash**, `Hamming <= 8`) + **Union-Find** grup bazlı bölme (`splits.csv`, `%70 / %15 / %15`, sıfır grup kesişimi `assert` doğrulamalı).
- **Kontrollü Deneyler ve Ablasyonlar:**
  - `exp1`: Sıfırdan 3 bloklu `CustomCNN` (93.954 parametre, *augmentation* yok).
  - `exp1_v2`: 4 bloklu VGG tarzı `DeepCustomCNN` (1.173.730 parametre) + `AdamW` + `CosineAnnealingLR`.
  - `exp1_v3`: `exp1_v2` + `RandomResizedCrop` içeren agresif *augmentation* ablasyonu.
  - `exp1_v4`: `DeepCustomCNN` + `drone_g00421` alt örnekleme (*subsampling*) + sentetik çözünürlük dengeleme (`350` düşük çözünürlüklü drone + `240` yüksek çözünürlüklü FLUX.1-dev kuş) + güvenli *augmentation* (`RandomResizedCrop` yok).
  - `exp2`: ImageNet ön eğitimli `ResNet18` (*transfer learning*, 11.177.538 parametre) + yalnızca `train` setinde *data augmentation*.
- **Çözünürlük Yanlılığı (*Domain Bias*) Stres Testi:** Test setindeki `drone` görsellerini bellekte `275×183` + JPEG `quality=45` seviyesine düşürerek modellerin çözünürlük kestirmesine ne kadar dayandığını ölçen doğrulama testi.

---

## 2. Veri Kümesi

- **Adı:** Drone vs Bird: Aerial Object Classification Dataset  
- **Kaynak (Kaggle):** https://www.kaggle.com/datasets/muhammadsaoodsarwar/drone-vs-bird  
- **Geçerli Görsel Sayısı:** `4.104` (`bird`: `1.605` [%39.11], `drone`: `2.499` [%60.89], bozuk dosya: `0`)  
- **Klasör Yerleşimi:** İndirilen veri kümesini proje kökündeki `dataset/bird/` ve `dataset/drone/` klasörlerine yerleştirin.

---

## 3. Ortam Kurulumu ve Tekrarlanabilirlik

### Donanım ve Yazılım Ortamı
- **İşletim Sistemi:** Windows (64-bit)
- **Python:** `3.13.7`
- **GPU:** NVIDIA GeForce RTX 5060 Ti (16 GB VRAM, CUDA 13.0)
- **Sabit Protokol:** `SEED = 42` (`random`, `numpy`, `torch`, `torch.cuda`, `cudnn.deterministic=True`), `batch_size = 32`, giriş boyutu `(3, 224, 224)` RGB + ImageNet normalizasyonu, `CrossEntropyLoss` (model çıkışında Softmax yok).

### Kurulum (PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Başlıca paket sürümleri ([requirements.txt](requirements.txt)):
- `torch==2.14.1+cu130`, `torchvision==0.29.1+cu130`
- `numpy==2.5.4`, `pandas==3.1.2`, `pillow==13.0.0`, `opencv-python-headless==5.1.0.95`
- `scikit-learn==1.10.0`, `matplotlib==3.11.2`, `imagehash==5.0.3`, `scipy==1.18.1`, `PyWavelets==1.10.0`

---

## 4. Çalıştırma Adımları

### 4.1. Veri Sızıntısız Bölme (`splits.csv`)
```powershell
python prepare_splits.py
```
`dataset/` altındaki sınıfları dinamik tarar, sınıf içi pHash (`Hamming <= 8`) + Union-Find ile gruplar ve `splits.csv` dosyasını oluşturur.

### 4.2. Temel Deneyler (`exp1` Baseline CNN ve `exp2` ResNet18)
```powershell
python train_and_eval.py
```
Çıktılar `outputs/` klasörüne kaydedilir (`exp1_best.pt`, `exp2_best.pt`, `*_curves.png`, `*_cm.png`, `exp2_errors.png`, `results_summary.json`).

### 4.3. Sıfırdan Derin CNN Ablasyonu (`exp1_v2` ve `exp1_v3`)
```powershell
python train_deep_cnn.py
```
Çıktılar `outputs/deep_cnn/` klasörüne kaydedilir.

### 4.4. Sentetik Çözünürlük Dengeleme ve `exp1_v4`
```powershell
# 1) Sadece Train setinden 350 düşük çözünürlüklü sentetik drone üret
python generate_lowres_drones.py

# 2) Yerel ComfyUI (http://127.0.0.1:8188, flux1-dev-fp8) ile 240 yüksek çözünürlüklü kuş üret
python generate_highres_birds_comfyui.py

# 3) Subsampling + Sentetik veri + Güvenli Augmentation ile exp1_v4 eğitimi
python train_exp1_v4.py

# 4) Sentetik veri + Subsampling ile ResNet18 (exp2_v2) eğitimi ve stres karşılaştırması
python train_exp2_v2.py

# 5) Çözünürlük yanlılığı stres testi (exp1, exp1_v2, exp1_v4, exp2)
python stress_test_resolution.py
```

### 4.5. PDF Rapor ve Sunum Üretimi
```powershell
python build_report.py          # YZO201_Proje_Raporu_250563001.pdf üretir
python build_presentations.py   # V1 Editorial ve V2 RadarDark .pptx sunumlarını üretir
```

---

## 5. Proje Klasör Yapısı

```text
DL-HW/
├── dataset/                            # Kaggle veri kümesi (bird/, drone/)
├── data/synthetic/                     # Sadece Train için sentetik veriler (lowres_drones/, highres_birds/)
├── outputs/                            # exp1 & exp2 ağırlık, grafik ve sonuçları
│   ├── deep_cnn/                       # exp1_v2 & exp1_v3 ablasyon çıktıları
│   ├── exp1_v4/                        # exp1_v4 ve stres testi çıktıları
│   └── report/                         # Ara HTML rapor ve birleşik görseller
├── prepare_splits.py                   # pHash + Union-Find veri bölme
├── train_and_eval.py                   # exp1 (CustomCNN) & exp2 (ResNet18)
├── train_deep_cnn.py                   # exp1_v2 & exp1_v3 (DeepCustomCNN)
├── generate_lowres_drones.py           # Train-only düşük çözünürlüklü drone üretimi
├── generate_highres_birds_comfyui.py   # ComfyUI FLUX.1-dev yüksek çözünürlüklü kuş üretimi
├── train_exp1_v4.py                    # Sentetik verili exp1_v4 eğitimi
├── stress_test_resolution.py           # Çözünürlük yanlılığı stres testi
├── build_report.py                     # A4 PDF rapor üretici
├── build_presentations.py              # PowerPoint sunum üretici
├── splits.csv                          # Grup bazlı train/val/test tablosu
├── requirements.txt                    # Sabitlenmiş paket sürümleri
└── README.md                           # Bu dosya
```
