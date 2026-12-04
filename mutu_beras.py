"""Fungsi inti SiMUTU Beras Merauke: deteksi gundukan beras di kertas merah, pemotongan petak, dan prediksi mutu.

Alur ini sama dengan yang dipakai pada penelitian (notebook v5):
  foto -> koreksi orientasi EXIF -> deteksi gundukan beras di atas kertas merah -> 8 petak acak 224x224
       -> MobileNetV2 -> rata-rata probabilitas 8 petak -> kelas dengan probabilitas tertinggi.
Parameter deteksi (ambang HSV, margin, pecahan petak) sengaja tidak diubah dari penelitian.
"""
import json
import os

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy import ndimage as ndi

IMG_SIZE = (224, 224)
N_PATCH = 8          # petak per foto
CROP_FRAC = 0.7      # sisi petak = 70% sisi kotak gundukan
SEED = 42            # tetap, supaya foto yang sama selalu memberi hasil yang sama
ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(ROOT, 'model')

# Urutan kelas HARUS sama dengan saat pelatihan (alfabetis). Dibaca dari model_info.json bila ada.
DEFAULT_CLASSES = ['medium', 'menir', 'premium']
NAMA_TAMPIL = {'premium': 'Premium', 'medium': 'Medium', 'menir': 'Menir (butir patah)'}


# ---------------------------------------------------------------- foto dan deteksi
def load_photo(file_or_path):
    img = Image.open(file_or_path)
    img = ImageOps.exif_transpose(img)
    return img.convert('RGB')


def red_fraction(img, work=200):
    """Bagian foto yang berwarna merah (kertas latar). Dipakai untuk memperingatkan bila foto bukan di kertas merah."""
    w, h = img.size
    s = work / max(w, h)
    small = img.resize((max(1, int(w * s)), max(1, int(h * s))))
    hsv = np.array(small.convert('HSV')).astype(int)
    H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    red = (S > 90) & ((H > 215) | (H < 15)) & (V > 60)
    return float(red.mean())


def find_cluster(img, work=400, margin=0.12):
    """Kotak (x0, y0, x1, y1) di sekitar gundukan beras pada kertas merah, atau None bila tidak ditemukan."""
    w, h = img.size
    s = work / max(w, h)
    small = img.resize((max(1, int(w * s)), max(1, int(h * s))))
    hsv = np.array(small.convert('HSV')).astype(int)
    H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    red = (S > 90) & ((H > 215) | (H < 15)) & (V > 60)
    red = ndi.binary_closing(red, iterations=2)
    filled = ndi.binary_fill_holes(red)
    rice = filled & ~red & (S < 90) & (V > 110)
    clean = ndi.binary_opening(rice, iterations=1)
    rice = rice & ndi.binary_dilation(clean, iterations=2)
    merged = ndi.binary_dilation(rice, iterations=int(0.035 * work))
    lab, n = ndi.label(merged)
    if n == 0:
        return None
    areas = ndi.sum(rice, lab, range(1, n + 1))
    k = int(np.argmax(areas)) + 1
    if areas[k - 1] < 15:
        return None
    ys, xs = np.where((lab == k) & rice)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    side = max(x1 - x0, y1 - y0) * (1 + 2 * margin)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    box = [cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2]
    sw, sh = small.size
    if box[0] < 0: box[2] -= box[0]; box[0] = 0
    if box[1] < 0: box[3] -= box[1]; box[1] = 0
    if box[2] > sw: box[0] -= box[2] - sw; box[2] = sw
    if box[3] > sh: box[1] -= box[3] - sh; box[3] = sh
    box = [max(0, b) for b in box]
    return tuple(int(v / s) for v in box)


def get_box(img):
    """Kembalikan (kotak, berhasil). Bila deteksi gagal, dipakai bagian tengah foto dan berhasil=False."""
    box = find_cluster(img)
    if box is not None:
        return box, True
    w, h = img.size
    side = min(w, h) // 2
    return ((w - side) // 2, (h - side) // 2, (w + side) // 2, (h + side) // 2), False


def cut_patches(img, box, n=N_PATCH, seed=SEED):
    bx0, by0, bx1, by1 = box
    cs = int(CROP_FRAC * min(bx1 - bx0, by1 - by0))
    rng = np.random.default_rng(seed)
    patches, coords = [], []
    for _ in range(n):
        x = int(rng.integers(bx0, max(bx0 + 1, bx1 - cs + 1)))
        y = int(rng.integers(by0, max(by0 + 1, by1 - cs + 1)))
        patches.append(img.crop((x, y, x + cs, y + cs)).resize(IMG_SIZE))
        coords.append((x, y, x + cs, y + cs))
    return patches, coords


def draw_overlay(img, box, ok, coords=None, max_side=1000):
    """Salinan foto dengan kotak deteksi (hijau = berhasil, kuning = gagal) dan petak (garis putih tipis)."""
    s = min(1.0, max_side / max(img.size))
    out = img.resize((max(1, int(img.width * s)), max(1, int(img.height * s)))) if s < 1 else img.copy()
    d = ImageDraw.Draw(out)
    lw = max(3, int(max(out.size) * 0.006))
    if coords:
        for c in coords:
            d.rectangle([v * s for v in c], outline=(255, 255, 255), width=1)
    d.rectangle([v * s for v in box], outline=(40, 220, 60) if ok else (255, 210, 0), width=lw)
    return out


# ---------------------------------------------------------------- model
def load_info():
    p = os.path.join(MODEL_DIR, 'model_info.json')
    if os.path.exists(p):
        with open(p, encoding='utf-8') as f:
            return json.load(f)
    return {}


def build_inference_model(n_cls=3):
    """Arsitektur inferensi yang sama dengan notebook pelatihan final (tanpa augmentasi)."""
    import tensorflow as tf
    from tensorflow.keras import layers, models
    base = tf.keras.applications.MobileNetV2(input_shape=IMG_SIZE + (3,), include_top=False, weights=None)
    inputs = layers.Input(shape=IMG_SIZE + (3,))
    x = layers.Rescaling(1. / 127.5, offset=-1)(inputs)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(n_cls, activation='softmax')(x)
    return models.Model(inputs, outputs)


def load_model():
    """Muat model. Utama: berkas .keras. Cadangan (bila versi Keras berbeda): bangun ulang arsitektur dan muat bobot .weights.h5."""
    import tensorflow as tf
    info = load_info()
    n_cls = len(info.get('class_names', DEFAULT_CLASSES))
    keras_path = os.path.join(MODEL_DIR, 'model_mutu_beras.keras')
    w_path = os.path.join(MODEL_DIR, 'model_mutu_beras.weights.h5')
    err = None
    if os.path.exists(keras_path):
        try:
            return tf.keras.models.load_model(keras_path, compile=False), 'keras'
        except Exception as e:  # versi Keras berbeda, dsb.
            err = e
    if os.path.exists(w_path):
        m = build_inference_model(n_cls)
        m.load_weights(w_path)
        return m, 'bobot'
    raise FileNotFoundError(f'Berkas model tidak ditemukan di {MODEL_DIR}. Galat muat .keras: {err}')


def predict(model, img, class_names):
    """Prediksi mutu satu foto. Mengembalikan dict berisi hasil dan bahan visualisasi."""
    box, ok = get_box(img)
    patches, coords = cut_patches(img, box)
    x = np.stack([np.asarray(p, dtype='float32') for p in patches])
    probs = model.predict(x, verbose=0)               # (N_PATCH, K)
    mean = probs.mean(axis=0)
    k = int(mean.argmax())
    return dict(kelas=class_names[k], prob=mean, prob_per_petak=probs, kotak=box, deteksi_ok=ok,
                petak=patches, koordinat=coords, red_fraction=red_fraction(img),
                suara_petak=[class_names[i] for i in probs.argmax(1)])
