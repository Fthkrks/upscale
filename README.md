# 📚 PDF Çizgi Roman Upscaler

PDF formatındaki çizgi roman dosyalarının görüntü kalitesini **Real-ESRGAN** yapay zeka modeli ile artıran Python aracı.

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red?logo=pytorch)
![CUDA](https://img.shields.io/badge/CUDA-GPU%20Accelerated-green?logo=nvidia)

## 🎯 Ne Yapar?

```
PDF → Sayfa Görüntüleri → AI Upscale → Yüksek Kaliteli PDF
```

1. PDF'deki her sayfayı JPEG görüntüye çevirir
2. Real-ESRGAN AI modeli ile görüntü kalitesini artırır (4x'e kadar)
3. Upscale edilmiş görüntüleri tekrar PDF olarak birleştirir

## ⚡ Kurulum

### 1. Python Bağımlılıkları
```bash
pip install PyMuPDF Pillow opencv-python tqdm
```

### 2. PyTorch (GPU desteği ile)
```bash
# NVIDIA GPU için (CUDA 12.4)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# Sadece CPU (GPU yoksa)
pip install torch torchvision
```

### 3. Model Ağırlıkları
İlk çalıştırmada otomatik indirilir. Manuel indirmek istersen:
```bash
mkdir weights
# Çizgi roman/anime için (önerilen, ~17 MB)
wget https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth -P weights/
```

## 🚀 Kullanım

```bash
# Varsayılan ayarlarla (4x upscale, anime modeli, 400 DPI)
python upscale_pdf.py manga.pdf

# Çıktı dosyası belirt
python upscale_pdf.py manga.pdf -o manga_hd.pdf

# 2x upscale (daha hızlı)
python upscale_pdf.py manga.pdf -s 2

# Farklı model kullan
python upscale_pdf.py manga.pdf --model RealESRGAN_x4plus

# Özel DPI
python upscale_pdf.py manga.pdf --dpi 300
```

### Parametreler

| Parametre | Varsayılan | Açıklama |
|-----------|-----------|----------|
| `input` | *(zorunlu)* | Giriş PDF dosyası |
| `-o, --output` | `input_upscaled.pdf` | Çıktı PDF dosyası |
| `-s, --scale` | `4` | Upscale oranı (2, 3, 4) |
| `--model` | `RealESRGAN_x4plus_anime_6B` | AI model seçimi |
| `--dpi` | `400` | PDF sayfa çıkarma DPI değeri |

### Modeller

| Model | Kullanım Alanı | Boyut |
|-------|---------------|-------|
| `RealESRGAN_x4plus_anime_6B` | **Çizgi roman / Anime** (önerilen) | ~17 MB |
| `RealESRGAN_x4plus` | Genel görüntüler / fotoğraflar | ~64 MB |
| `RealESRGAN_x2plus` | 2x upscale | ~64 MB |

## 📂 Proje Yapısı

```
upscale/
├── upscale_pdf.py          # Ana script
├── requirements.txt        # Python bağımlılıkları
├── README.md               # Bu dosya
├── TECHNICAL.md            # Teknik doküman
├── weights/                # Model ağırlıkları (otomatik indirilir)
│   └── RealESRGAN_x4plus_anime_6B.pth
└── temp/                   # Ara dosyalar (işlem sırasında)
    ├── extracted/          # PDF'den çıkarılan JPEG'ler
    └── upscaled/           # AI ile upscale edilmiş JPEG'ler
```

## ✨ Özellikler

- 🎮 **GPU hızlandırma** — NVIDIA CUDA otomatik algılama
- 🧠 **Akıllı bellek yönetimi** — Tile processing + otomatik downsample
- 📊 **İlerleme çubuğu** — Her adım için görsel ilerleme
- 🔄 **Otomatik model indirme** — İlk çalıştırmada model indirilir
- 🛡️ **Hata toleransı** — Bellek yetersizse otomatik fallback
- 💾 **Disk tabanlı işleme** — Ara dosyalar `temp/` klasörüne kaydedilir
- 🐍 **Python 3.13 uyumlu** — `basicsr` bağımlılığı yok

## 📋 Gereksinimler

- Python 3.10+
- NVIDIA GPU (önerilir, RTX serisi ideal)
- En az 6 GB VRAM (GPU kullanımı için)
- En az 8 GB RAM

## 📄 Lisans

Bu proje [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) model ağırlıklarını kullanmaktadır.
