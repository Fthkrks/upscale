"""
PDF Çizgi Roman Upscaler
========================
PDF formatındaki çizgi roman dosyalarının görüntü kalitesini
Real-ESRGAN AI modeli kullanarak artırır.

basicsr/realesrgan paketlerine bağımlılık YOKTUR.
RRDB mimarisi doğrudan burada tanımlıdır (Python 3.13 uyumlu).

Kullanım:
    python upscale_pdf.py input.pdf
    python upscale_pdf.py input.pdf -o output.pdf
    python upscale_pdf.py input.pdf -s 2
    python upscale_pdf.py input.pdf --model RealESRGAN_x4plus
"""

import argparse
import math
import os
import sys
import tempfile
import shutil
import urllib.request
from pathlib import Path

import cv2
import fitz  # PyMuPDF
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm


# ─────────────────────────────────────────────────────────────
# RRDB Network Architecture (Real-ESRGAN / BasicSR compatible)
# Embedded here to avoid basicsr dependency issues
# ─────────────────────────────────────────────────────────────


def make_layer(basic_block, num_basic_block, **kwarg):
    layers = []
    for _ in range(num_basic_block):
        layers.append(basic_block(**kwarg))
    return nn.Sequential(*layers)


class ResidualDenseBlock(nn.Module):
    def __init__(self, num_feat=64, num_grow_ch=32):
        super().__init__()
        self.conv1 = nn.Conv2d(num_feat, num_grow_ch, 3, 1, 1)
        self.conv2 = nn.Conv2d(num_feat + num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv3 = nn.Conv2d(num_feat + 2 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv4 = nn.Conv2d(num_feat + 3 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv5 = nn.Conv2d(num_feat + 4 * num_grow_ch, num_feat, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x):
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
        return x5 * 0.2 + x


class RRDB(nn.Module):
    def __init__(self, num_feat, num_grow_ch=32):
        super().__init__()
        self.rdb1 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb2 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb3 = ResidualDenseBlock(num_feat, num_grow_ch)

    def forward(self, x):
        out = self.rdb1(x)
        out = self.rdb2(out)
        out = self.rdb3(out)
        return out * 0.2 + x


class RRDBNet(nn.Module):
    def __init__(self, num_in_ch=3, num_out_ch=3, scale=4,
                 num_feat=64, num_block=23, num_grow_ch=32):
        super().__init__()
        self.scale = scale

        self.conv_first = nn.Conv2d(num_in_ch, num_feat, 3, 1, 1)
        self.body = make_layer(RRDB, num_block, num_feat=num_feat, num_grow_ch=num_grow_ch)
        self.conv_body = nn.Conv2d(num_feat, num_feat, 3, 1, 1)

        # Upsample layers — named conv_up1, conv_up2 to match pretrained weights
        self.conv_up1 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)

        self.conv_hr = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x):
        feat = self.conv_first(x)
        body_feat = self.conv_body(self.body(feat))
        feat = feat + body_feat

        # Upsample 2x twice = 4x total
        feat = self.lrelu(self.conv_up1(
            F.interpolate(feat, scale_factor=2, mode='nearest')
        ))
        feat = self.lrelu(self.conv_up2(
            F.interpolate(feat, scale_factor=2, mode='nearest')
        ))

        out = self.conv_last(self.lrelu(self.conv_hr(feat)))
        return out


# ─────────────────────────────────────────────────────────────
# Real-ESRGAN Upsampler (standalone, no realesrgan package)
# ─────────────────────────────────────────────────────────────


class RealESRGANUpscaler:
    """Real-ESRGAN model wrapper for image upscaling."""

    def __init__(self, model, scale, model_path, device, half=False, tile=512, tile_pad=10):
        self.scale = scale
        self.device = device
        self.half = half
        self.tile_size = tile
        self.tile_pad = tile_pad

        # Model ağırlıklarını yükle
        loadnet = torch.load(model_path, map_location=torch.device('cpu'), weights_only=True)
        if 'params_ema' in loadnet:
            keyname = 'params_ema'
        elif 'params' in loadnet:
            keyname = 'params'
        else:
            keyname = None

        if keyname:
            model.load_state_dict(loadnet[keyname], strict=True)
        else:
            model.load_state_dict(loadnet, strict=True)

        model.eval()
        model = model.to(device)
        if half:
            model = model.half()
        self.model = model

    @torch.no_grad()
    def enhance(self, img, outscale=None):
        """
        Görüntüyü upscale eder.
        img: BGR numpy array (OpenCV format)
        outscale: Son çıktı ölçeği (None ise model ölçeği kullanılır)
        """
        if outscale is None:
            outscale = self.scale

        # Çok büyük görüntüleri önce küçült (VRAM koruması)
        h, w = img.shape[:2]
        max_pixels = 1500 * 1500  # GPU için güvenli sınır
        if h * w > max_pixels:
            ratio = (max_pixels / (h * w)) ** 0.5
            img = cv2.resize(img, (int(w * ratio), int(h * ratio)),
                             interpolation=cv2.INTER_LANCZOS4)
            # outscale'i orijinal boyuta ulaşacak şekilde ayarla
            outscale = outscale / ratio

        # BGR -> RGB, normalize
        img_rgb = img[:, :, ::-1].copy().astype(np.float32) / 255.0
        img_tensor = torch.from_numpy(np.transpose(img_rgb, (2, 0, 1))).float()
        img_tensor = img_tensor.unsqueeze(0).to(self.device)

        if self.half:
            img_tensor = img_tensor.half()

        # Her zaman tile processing kullan (güvenli)
        if self.tile_size > 0:
            output = self._tile_process(img_tensor)
        else:
            output = self.model(img_tensor)

        # Tensor -> numpy BGR
        output = output.squeeze(0).float().cpu().clamp_(0, 1).numpy()
        output = np.transpose(output, (1, 2, 0))[:, :, ::-1]  # RGB -> BGR
        output = (output * 255.0).round().astype(np.uint8)

        # Belleği temizle
        del img_tensor
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # outscale model scale'den farklıysa resize et
        if outscale != self.scale:
            h_out, w_out = output.shape[:2]
            new_h = int(h_out * outscale / self.scale)
            new_w = int(w_out * outscale / self.scale)
            output = cv2.resize(output, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)

        return output

    def _tile_process(self, img):
        """Tile-based processing for large images to avoid OOM."""
        batch, channel, height, width = img.shape
        output_height = height * self.scale
        output_width = width * self.scale
        output = img.new_zeros((batch, channel, output_height, output_width))

        tiles_x = math.ceil(width / self.tile_size)
        tiles_y = math.ceil(height / self.tile_size)

        for y in range(tiles_y):
            for x in range(tiles_x):
                ofs_x = x * self.tile_size
                ofs_y = y * self.tile_size

                input_start_x = max(ofs_x - self.tile_pad, 0)
                input_end_x = min(ofs_x + self.tile_size + self.tile_pad, width)
                input_start_y = max(ofs_y - self.tile_pad, 0)
                input_end_y = min(ofs_y + self.tile_size + self.tile_pad, height)

                input_tile = img[:, :, input_start_y:input_end_y, input_start_x:input_end_x]

                output_tile = self.model(input_tile)

                output_start_x = input_start_x * self.scale
                output_end_x = input_end_x * self.scale
                output_start_y = input_start_y * self.scale
                output_end_y = input_end_y * self.scale

                output_start_x_tile = (ofs_x - input_start_x) * self.scale
                output_end_x_tile = output_start_x_tile + self.tile_size * self.scale
                output_start_y_tile = (ofs_y - input_start_y) * self.scale
                output_end_y_tile = output_start_y_tile + self.tile_size * self.scale

                output[:, :, ofs_y * self.scale:(ofs_y + self.tile_size) * self.scale,
                       ofs_x * self.scale:(ofs_x + self.tile_size) * self.scale] = \
                    output_tile[:, :, output_start_y_tile:output_end_y_tile,
                                output_start_x_tile:output_end_x_tile]

        return output


# ─────────────────────────────────────────────────────────────
# Model Configurations
# ─────────────────────────────────────────────────────────────

MODEL_CONFIGS = {
    "RealESRGAN_x4plus_anime_6B": {
        "num_block": 6,
        "num_feat": 64,
        "num_grow_ch": 32,
        "scale": 4,
        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth",
    },
    "RealESRGAN_x4plus": {
        "num_block": 23,
        "num_feat": 64,
        "num_grow_ch": 32,
        "scale": 4,
        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
    },
    "RealESRGAN_x2plus": {
        "num_block": 23,
        "num_feat": 64,
        "num_grow_ch": 32,
        "scale": 2,
        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth",
    },
}


# ─────────────────────────────────────────────────────────────
# Helper Functions
# ─────────────────────────────────────────────────────────────


def get_device():
    """Kullanılabilir en iyi cihazı döndürür."""
    if torch.cuda.is_available():
        device_name = torch.cuda.get_device_name(0)
        print(f"🎮 GPU bulundu: {device_name}")
        return torch.device("cuda")
    else:
        print("💻 GPU bulunamadı, CPU kullanılacak (daha yavaş olacak)")
        return torch.device("cpu")


def download_model(url, model_path):
    """Model ağırlıklarını indirir."""
    print(f"⬇️  Model indiriliyor...")
    print(f"   {url}")

    os.makedirs(os.path.dirname(model_path), exist_ok=True)

    # İlerleme çubuğu ile indirme
    class DownloadProgressBar(tqdm):
        def update_to(self, b=1, bsize=1, tsize=None):
            if tsize is not None:
                self.total = tsize
            self.update(b * bsize - self.n)

    with DownloadProgressBar(unit='B', unit_scale=True, miniters=1, desc="   İndiriliyor") as t:
        urllib.request.urlretrieve(url, model_path, reporthook=t.update_to)

    print(f"✅ Model başarıyla indirildi: {os.path.basename(model_path)}")


def create_upsampler(model_name, device):
    """Real-ESRGAN upsampler oluşturur."""
    if model_name not in MODEL_CONFIGS:
        available = ", ".join(MODEL_CONFIGS.keys())
        print(f"❌ Bilinmeyen model: {model_name}")
        print(f"   Kullanılabilir modeller: {available}")
        sys.exit(1)

    config = MODEL_CONFIGS[model_name]

    # Model dosya yolu
    model_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights")
    model_path = os.path.join(model_dir, f"{model_name}.pth")

    # Model yoksa indir
    if not os.path.exists(model_path):
        download_model(config["url"], model_path)

    # RRDB Network oluştur
    model = RRDBNet(
        num_in_ch=3,
        num_out_ch=3,
        num_feat=config["num_feat"],
        num_block=config["num_block"],
        num_grow_ch=config["num_grow_ch"],
        scale=config["scale"],
    )

    use_half = device.type == "cuda"

    upsampler = RealESRGANUpscaler(
        model=model,
        scale=config["scale"],
        model_path=model_path,
        device=device,
        half=use_half,
        tile=512,
        tile_pad=10,
    )

    print(f"🤖 Model yüklendi: {model_name}")
    return upsampler


def extract_pages_as_images(pdf_path, output_dir, dpi=150):
    """PDF sayfalarını JPEG olarak çıkarır (RAM dostu)."""
    doc = fitz.open(pdf_path)
    total_pages = len(doc)
    image_paths = []

    print(f"\n📄 PDF: {os.path.basename(pdf_path)}")
    print(f"   Toplam sayfa: {total_pages}")
    print(f"   Çıkarma DPI: {dpi}")

    zoom = dpi / 72
    matrix = fitz.Matrix(zoom, zoom)

    for page_num in tqdm(range(total_pages), desc="📤 Sayfalar çıkarılıyor", unit="sayfa"):
        page = doc[page_num]
        pix = page.get_pixmap(matrix=matrix, alpha=False)

        img_path = os.path.join(output_dir, f"page_{page_num:04d}.jpg")
        pix.save(img_path)  # PyMuPDF otomatik JPEG kaydeder .jpg uzantısıyla
        image_paths.append(img_path)

        # Pixmap belleğini hemen serbest bırak
        del pix

    doc.close()
    return image_paths


def upscale_images(image_paths, output_dir, upsampler, outscale=4):
    """Görüntüleri Real-ESRGAN ile upscale eder."""
    upscaled_paths = []

    print(f"\n🔍 Upscale oranı: {outscale}x")

    for img_path in tqdm(image_paths, desc="🚀 Upscale ediliyor", unit="görüntü"):
        img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)

        if img is None:
            print(f"⚠️  Görüntü okunamadı: {img_path}")
            continue

        try:
            output = upsampler.enhance(img, outscale=outscale)
        except (RuntimeError, Exception) as e:
            error_msg = str(e).lower()
            if "out of memory" in error_msg or "unable to allocate" in error_msg:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                original_tile = upsampler.tile_size
                for tile_size in [256, 128]:
                    try:
                        tqdm.write(f"⚠️  Bellek yetersiz, tile={tile_size} deneniyor...")
                        upsampler.tile_size = tile_size
                        output = upsampler.enhance(img, outscale=outscale)
                        break
                    except (RuntimeError, Exception):
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        continue
                else:
                    tqdm.write(f"⚠️  AI upscale başarısız, Lanczos resize kullanılıyor: {os.path.basename(img_path)}")
                    output = cv2.resize(
                        img, None, fx=outscale, fy=outscale,
                        interpolation=cv2.INTER_LANCZOS4
                    )
                upsampler.tile_size = original_tile
            else:
                raise

        # Hemen diske kaydet ve RAM'den sil
        basename = os.path.splitext(os.path.basename(img_path))[0]
        out_path = os.path.join(output_dir, f"upscaled_{basename}.jpg")
        cv2.imwrite(out_path, output, [cv2.IMWRITE_JPEG_QUALITY, 95])
        upscaled_paths.append(out_path)

        # Belleği hemen serbest bırak
        del img, output
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return upscaled_paths


def images_to_pdf(image_paths, output_pdf_path):
    """Upscale edilmiş görüntüleri tek bir PDF'e birleştirir (bellek dostu)."""
    if not image_paths:
        print("❌ Birleştirilecek görüntü bulunamadı!")
        return False

    # PyMuPDF ile sayfa sayfa ekle — tüm görüntüleri RAM'e yüklemez
    doc = fitz.open()

    for img_path in tqdm(image_paths, desc="📥 PDF oluşturuluyor", unit="sayfa"):
        # Görüntü boyutunu oku
        img = fitz.open(img_path)
        pdfbytes = img.convert_to_pdf()
        img.close()

        # PDF sayfası olarak ekle
        img_pdf = fitz.open("pdf", pdfbytes)
        doc.insert_pdf(img_pdf)
        img_pdf.close()

    doc.save(output_pdf_path, deflate=True, garbage=4)
    doc.close()
    return True


# ─────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(
        description="📚 PDF Çizgi Roman Upscaler - Real-ESRGAN ile kalite artırma",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Örnekler:
  python upscale_pdf.py manga.pdf
  python upscale_pdf.py manga.pdf -o manga_hd.pdf
  python upscale_pdf.py manga.pdf -s 2 --model RealESRGAN_x4plus
  python upscale_pdf.py manga.pdf --dpi 200
        """,
    )

    parser.add_argument("input", help="Giriş PDF dosyası")
    parser.add_argument("-o", "--output", help="Çıktı PDF dosyası (varsayılan: input_upscaled.pdf)")
    parser.add_argument(
        "-s", "--scale", type=float, default=4,
        help="Upscale oranı (varsayılan: 4)"
    )
    parser.add_argument(
        "--model", default="RealESRGAN_x4plus_anime_6B",
        choices=list(MODEL_CONFIGS.keys()),
        help="Kullanılacak model (varsayılan: RealESRGAN_x4plus_anime_6B)"
    )
    parser.add_argument(
        "--dpi", type=int, default=150,
        help="PDF sayfa çıkarma DPI değeri (varsayılan: 150)"
    )

    args = parser.parse_args()

    # Giriş dosyası kontrolü
    if not os.path.exists(args.input):
        print(f"❌ Dosya bulunamadı: {args.input}")
        sys.exit(1)

    if not args.input.lower().endswith(".pdf"):
        print("❌ Giriş dosyası bir PDF olmalıdır!")
        sys.exit(1)

    # Çıktı dosya adı
    if args.output:
        output_path = args.output
    else:
        name = Path(args.input).stem
        output_path = str(Path(args.input).parent / f"{name}_upscaled.pdf")

    print("=" * 60)
    print("📚 PDF Çizgi Roman Upscaler")
    print("   Real-ESRGAN AI ile Kalite Artırma")
    print("=" * 60)

    # Cihaz algılama
    device = get_device()

    # Model yükleme
    print(f"\n⏳ Model yükleniyor: {args.model}")
    upsampler = create_upsampler(model_name=args.model, device=device)

    # Proje klasöründe temp dizini oluştur (ara dosyalar burada gözükür)
    project_dir = os.path.dirname(os.path.abspath(args.input))
    temp_dir = os.path.join(project_dir, "temp")
    extracted_dir = os.path.join(temp_dir, "extracted")
    upscaled_dir = os.path.join(temp_dir, "upscaled")
    os.makedirs(extracted_dir, exist_ok=True)
    os.makedirs(upscaled_dir, exist_ok=True)
    print(f"\n📂 Ara dosyalar: {temp_dir}")

    try:
        # 1. PDF'den sayfaları çıkar
        print("\n" + "─" * 40)
        print("📤 Adım 1/3: PDF sayfaları çıkarılıyor...")
        print("─" * 40)
        image_paths = extract_pages_as_images(args.input, extracted_dir, dpi=args.dpi)

        # 2. Görüntüleri upscale et
        print("\n" + "─" * 40)
        print("🚀 Adım 2/3: Görüntüler upscale ediliyor...")
        print("─" * 40)
        upscaled_paths = upscale_images(
            image_paths, upscaled_dir, upsampler, outscale=args.scale
        )

        # 3. PDF'e birleştir
        print("\n" + "─" * 40)
        print("📥 Adım 3/3: PDF oluşturuluyor...")
        print("─" * 40)
        success = images_to_pdf(upscaled_paths, output_path)

        if success:
            input_size = os.path.getsize(args.input) / (1024 * 1024)
            output_size = os.path.getsize(output_path) / (1024 * 1024)

            print("\n" + "=" * 60)
            print("✅ İşlem tamamlandı!")
            print(f"   📁 Giriş:  {args.input} ({input_size:.1f} MB)")
            print(f"   📁 Çıktı:  {output_path} ({output_size:.1f} MB)")
            print(f"   🔍 Upscale: {args.scale}x")
            print(f"   🤖 Model:  {args.model}")
            print("=" * 60)
        else:
            print("\n❌ PDF oluşturma başarısız!")
            sys.exit(1)

    finally:
        print("\n🧹 Geçici dosyalar temizleniyor...")
        shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
