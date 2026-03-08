# 🔧 Teknik Doküman — PDF Çizgi Roman Upscaler

Bu doküman projenin teknik detaylarını, kullanılan kütüphaneleri, mimari kararları ve karşılaşılan sorunların çözümlerini açıklar.

---

## 📐 Mimari Genel Bakış

```
┌─────────────┐     ┌──────────────┐     ┌─────────────────┐     ┌──────────────┐
│   PDF Giriş  │────▶│  PyMuPDF ile  │────▶│  Real-ESRGAN AI  │────▶│  PyMuPDF ile  │
│  (.pdf)      │     │  JPEG Çıkarma │     │  Upscale (4x)    │     │  PDF Birleştir│
└─────────────┘     └──────────────┘     └─────────────────┘     └──────────────┘
                     temp/extracted/       temp/upscaled/          output.pdf
```

### İşlem Akışı

1. **PDF → JPEG**: PyMuPDF kütüphanesi ile PDF'nin her sayfası belirlenen DPI değerinde JPEG görüntüye dönüştürülür
2. **JPEG → AI Upscale**: Her görüntü tek tek GPU'ya gönderilir, Real-ESRGAN modeli ile upscale edilir, hemen diske kaydedilip bellekten silinir
3. **JPEG → PDF**: Upscale edilmiş görüntüler PyMuPDF ile tek tek PDF'e eklenir (tümü aynı anda RAM'e yüklenmez)

---

## 📦 Kullanılan Kütüphaneler

### PyMuPDF (`fitz`)
- **Neden**: PDF okuma/yazma için en hızlı ve en düşük bellekli Python kütüphanesi
- **Kullanım**:
  - PDF sayfalarını pixmap'e çevirme (`page.get_pixmap()`)
  - Upscale edilmiş görüntüleri PDF'e dönüştürme (`convert_to_pdf()`)
  - Sayfa sayfa PDF birleştirme (`insert_pdf()`)
- **Avantajı**: Pillow'un `save_all` yönteminin aksine, tüm görüntüleri RAM'e yüklemeden tek tek PDF'e ekleyebilir

### OpenCV (`cv2`)
- **Neden**: Görüntü okuma/yazma ve resize işlemleri için en performanslı kütüphane
- **Kullanım**:
  - JPEG okuma (`cv2.imread`)
  - JPEG kaydetme (`cv2.imwrite` + `IMWRITE_JPEG_QUALITY`)
  - Lanczos4 resize (fallback ve outscale ayarı için)

### PyTorch (`torch`)
- **Neden**: Real-ESRGAN modelinin çalışması için gerekli deep learning framework
- **Kritik**: `pip install torch` varsayılan olarak **CPU-only** sürüm kurar!
- **CUDA kurulumu**:
  ```bash
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
  ```
- **Kullanım**:
  - Model ağırlıklarını yükleme (`torch.load`)
  - Tensör işlemleri ve GPU inference
  - Bellek yönetimi (`torch.cuda.empty_cache()`)

### tqdm
- **Neden**: Kullanıcı dostu ilerleme çubuğu
- **Kullanım**: Her üç adım için ayrı ilerleme göstergesi

### Pillow (`PIL`)
- **Neden**: requirements.txt'te listelenmiş ancak mevcut kodda aktif olarak kullanılmıyor
- **Not**: Eski sürümde PDF birleştirme için kullanılıyordu, PyMuPDF ile değiştirildi

---

## 🤖 Real-ESRGAN Model Mimarisi

### Neden Standalone Implementasyon?

Resmi `realesrgan` pip paketi → `basicsr` kütüphanesine bağımlı → `basicsr` **Python 3.13 ile uyumsuz**.

**Sorun**: `basicsr` versiyon bilgisini almak için `exec()` kullanıyor. Python 3.13'te `exec()` lokal değişkenleri güncellemiyor → `KeyError: '__version__'` hatası.

**Çözüm**: RRDB (Residual-in-Residual Dense Block) ağ mimarisini doğrudan script içine gömdük. Bu sayede:
- `basicsr` bağımlılığı **tamamen kaldırıldı**
- `realesrgan` paketi de gereksiz hale geldi
- Python 3.10–3.13 arası tüm sürümlerle uyumlu

### RRDB Ağ Yapısı

```
Girdi (3 kanal BGR)
  │
  ├── conv_first (3→64 kanal)
  │
  ├── body: N × RRDB Bloğu
  │     │
  │     └── Her RRDB = 3 × ResidualDenseBlock
  │           │
  │           └── Her RDB = 5 Conv katmanı (dense bağlantı)
  │               • conv1: 64→32
  │               • conv2: 96→32
  │               • conv3: 128→32
  │               • conv4: 160→32
  │               • conv5: 192→64
  │               + Residual scaling (×0.2)
  │
  ├── conv_body (64→64)
  │
  ├── conv_up1 + Nearest 2× upsample
  ├── conv_up2 + Nearest 2× upsample
  │   (toplam 4× büyütme)
  │
  ├── conv_hr (64→64)
  └── conv_last (64→3 kanal)
       │
     Çıktı (3 kanal BGR, 4× büyük)
```

### Model Ağırlık İsimleri Sorunu

**Sorun**: İlk implementasyonda upsample katmanlarını `nn.ModuleList` ile tanımladık:
```python
self.upsamples = nn.ModuleList()  # upsamples.0.weight, upsamples.1.weight
```

Ancak pretrained ağırlıklar şu isimleri kullanıyor:
```python
conv_up1.weight, conv_up1.bias, conv_up2.weight, conv_up2.bias
```

**Sonuç**: `Missing key(s)` / `Unexpected key(s)` hatası

**Çözüm**: Katmanları orijinal isimleriyle tanımladık:
```python
self.conv_up1 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
self.conv_up2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
```

### Kullanılan Modeller

| Model | RRDB Blok Sayısı | Parametre | Hedef |
|-------|-----------------|-----------|-------|
| `RealESRGAN_x4plus_anime_6B` | **6** blok | ~17 MB | Çizgi roman, anime, illüstrasyon |
| `RealESRGAN_x4plus` | **23** blok | ~64 MB | Genel fotoğraflar |
| `RealESRGAN_x2plus` | **23** blok (2× scale) | ~64 MB | Hafif büyütme |

Anime modeli daha az blok içerdiği için hem daha hızlı hem de çizgi çizimlerde daha iyi sonuç verir.

---

## 🧠 Bellek Yönetimi ve Karşılaşılan Sorunlar

### Sorun 1: CUDA Out of Memory (GPU VRAM)

**Neden**: 300 DPI'da çıkarılan bir PDF sayfası yaklaşık 3991×2494 piksel. 4× upscale sonrası ~16000×10000 piksel → 6 GB VRAM'li GPU için devasa bir tensör.

**VRAM hesabı** (float16 precision):
```
Girdi:   3991 × 2494 × 3 kanal × 2 byte = ~57 MB
Ara katmanlar: 64 kanal × H × W × 2 byte = ~çok büyük
4× Çıktı:  15964 × 9976 × 3 × 2 byte = ~912 MB
+ Gradient + optimizer buffers...
```

**Çözümler (uygulanan)**:

#### Çözüm 1: Tile Processing
Görüntüyü küçük karelere (tile) bölerek her birini ayrı ayrı işle:
```python
self.tile_size = 512  # 512×512 piksellik kareler
```
- Her tile ayrı ayrı GPU'ya gönderilir
- Tile'lar arasında `tile_pad=10` piksel örtüşme bırakılır (kenar artifact'lerini önler)
- Sonuçlar birleştirilerek tam çıktı oluşturulur

#### Çözüm 2: Otomatik Downsample
Çok büyük görüntüleri modele göndermeden önce küçült:
```python
max_pixels = 1500 * 1500  # ~2.25 megapiksel sınırı
if h * w > max_pixels:
    ratio = (max_pixels / (h * w)) ** 0.5
    img = cv2.resize(img, ...)
    outscale = outscale / ratio  # Sonuçta orijinal hedef boyuta ulaş
```

#### Çözüm 3: Kademeli Fallback
```
Normal (tile=512) → Başarısız → tile=256 → Başarısız → tile=128 → Başarısız → Lanczos resize
```

#### Çözüm 4: Half Precision (FP16)
GPU'da `float16` kullanarak VRAM kullanımını yarıya düşür:
```python
use_half = device.type == "cuda"
if half:
    model = model.half()
    img_tensor = img_tensor.half()
```

---

### Sorun 2: RAM MemoryError (Sistem Belleği)

**Neden 1 — Numpy allocation hatası**:
```
numpy._core._exceptions._ArrayMemoryError: Unable to allocate 114. MiB
for an array with shape (3991, 2494, 3) and data type float32
```
Büyük görüntüyü `float32`'ye çevirirken numpy yeni bir array oluşturur. Birden fazla büyük görüntü bellekte birikince RAM patlar.

**Çözüm**: Her görüntüden sonra hemen `del img, output` ile bellekten sil.

---

**Neden 2 — Pillow PDF birleştirme**:
```python
# ESKİ KOD (SORUNLU):
images = []
for img_path in paths:
    images.append(Image.open(img_path).convert("RGB"))  # HEPSİ RAM'DE!
first_image.save("output.pdf", save_all=True, append_images=images)
```
Pillow `save_all=True` ile PDF oluşturduğunda tüm görüntüleri aynı anda RAM'de tutar. 191 sayfalık upscale edilmiş bir çizgi roman = **gigabyte'larca RAM**.

**Çözüm**: PyMuPDF ile sayfa sayfa ekleme:
```python
# YENİ KOD (ÇÖZÜM):
doc = fitz.open()
for img_path in paths:
    img = fitz.open(img_path)       # Tek görüntü yükle
    pdfbytes = img.convert_to_pdf() # PDF byte'larına çevir
    img.close()                     # Hemen kapat

    img_pdf = fitz.open("pdf", pdfbytes)
    doc.insert_pdf(img_pdf)         # PDF'e ekle
    img_pdf.close()                 # Hemen kapat
# Hiçbir zaman birden fazla görüntü aynı anda bellekte değil
```

---

### Sorun 3: PNG vs JPEG Bellek Farkı

**PNG**: Kayıpsız, çok büyük dosya boyutu. 191 sayfalık bir çizgi roman, 400 DPI PNG olarak ~8-15 GB disk alanı + RAM'de açarken büyük.

**JPEG (kalite 95%)**: Neredeyse görünmez kalite kaybı ile ~3-5× daha küçük dosya boyutu.

```python
# JPEG olarak kaydet (disk + RAM dostu)
cv2.imwrite(out_path, output, [cv2.IMWRITE_JPEG_QUALITY, 95])
```

---

## 🎮 GPU (CUDA) vs CPU

### Neden GPU Algılanamadı?

`pip install torch` komutu Windows'ta varsayılan olarak **CPU-only** PyTorch kurar. CUDA destekli sürüm için özel index URL gerekir:

```bash
# CPU sürüm (varsayılan — YANLIŞ)
pip install torch torchvision
# → torch-2.10.0      (sadece CPU)

# CUDA sürüm (DOĞRU)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
# → torch-2.6.0+cu124  (GPU destekli)
```

### Performans Karşılaştırması

| Metrik | CPU | GPU (RTX 4050) |
|--------|-----|----------------|
| Sayfa başına süre | ~60-120 sn | ~10 sn |
| 191 sayfa toplam | ~4-6 saat | ~30 dk |
| Precision | float32 | float16 (half) |
| Bellek | Sistem RAM | 6 GB VRAM |

### FP16 (Half Precision)

GPU'da `float16` kullanılır:
- **Avantaj**: VRAM kullanımı yarıya düşer, hesaplama ~2× hızlanır
- **Dezavantaj**: Minimal hassasiyet kaybı (görüntüde fark edilmez)
- **Not**: CPU'da `float16` desteklenmez/yavaştır, bu yüzden sadece GPU'da aktif

---

## 💾 Disk Tabanlı İşleme Pipeline

Her adım sonuçlarını hemen diske kaydeder:

```
Adım 1: PDF → temp/extracted/page_0000.jpg, page_0001.jpg, ...
         (her pixmap çıkarıldıktan sonra del pix)

Adım 2: temp/extracted/ → temp/upscaled/upscaled_page_0000.jpg, ...
         (her görüntü işlendikten sonra del img, output + cuda.empty_cache)

Adım 3: temp/upscaled/ → output.pdf
         (PyMuPDF ile tek tek ekleme, hiçbir zaman hepsi RAM'de değil)
```

**Faydası**: Program çökse bile `temp/` klasöründe ara dosyalar korunur. Upscale adımı bitmiş ama PDF birleştirme çökmüşse, upscale edilmiş görüntüler hâlâ diskte duruyor.

---

## 🔧 Model Ağırlıklarının Yüklenmesi

```python
# PyTorch checkpoint yapısı:
loadnet = torch.load(model_path, weights_only=True)

# Real-ESRGAN checkpoint'ları iki format kullanır:
if 'params_ema' in loadnet:    # EMA (Exponential Moving Average) ağırlıkları
    state_dict = loadnet['params_ema']
elif 'params' in loadnet:       # Normal ağırlıklar
    state_dict = loadnet['params']
else:                           # Düz state_dict
    state_dict = loadnet

model.load_state_dict(state_dict, strict=True)
```

`weights_only=True` güvenlik için önemli — pickle deserialization saldırılarını engeller.

---

## 📊 Önerilen Ayarlar

| Senaryo | DPI | Scale | Model | Tahmini Süre (GPU) |
|---------|-----|-------|-------|-------------------|
| Hızlı önizleme | 150 | 2 | anime_6B | ~5 dk |
| Dengeli kalite | 250 | 4 | anime_6B | ~25 dk |
| Maksimum kalite | 400 | 4 | anime_6B | ~45 dk |
| Fotoğraf içerikli | 250 | 4 | x4plus | ~40 dk |

*Süreler 191 sayfalık bir PDF ve RTX 4050 GPU için yaklaşıktır.*
