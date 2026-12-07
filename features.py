"""
Ekstraksi fitur WheelScan.

Dipakai oleh skrip training DAN aplikasi, supaya foto yang diunggah diolah
persis sama dengan foto latih.

Satu foto 128x128 -> 1863 angka:
  Warna        57  = histogram HSV (16+16+16) + momen warna H,S,V (mean, std, skew)
  Tekstur      34  = GLCM (6 properti x 4 arah) + histogram LBP uniform (10)
  Bentuk/tepi 1772 = HOG (1764) + kepadatan tepi Canny (1) + Hu moments (7)
"""
import numpy as np
from PIL import Image
from skimage.color import rgb2gray, rgb2hsv
from skimage.feature import canny, graycomatrix, graycoprops, hog, local_binary_pattern
from skimage.measure import moments_central, moments_hu, moments_normalized

IMG_SIZE = 128

HSV_BINS = 16
GLCM_LEVELS = 32
GLCM_PROPS = ["contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"]
GLCM_ANGLES = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
LBP_P, LBP_R = 8, 1
HOG_ORIENT, HOG_CELL, HOG_BLOCK = 9, 16, 2


def preprocess(img):
    """PIL.Image / array apa pun -> array uint8 RGB 128x128."""
    if not isinstance(img, Image.Image):
        img = Image.fromarray(np.asarray(img))
    img = img.convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    return np.asarray(img, dtype=np.uint8)


def _moments(x):
    m = x.mean()
    s = x.std()
    skew = ((x - m) ** 3).mean() / (s ** 3 + 1e-8)
    return [m, s, skew]


def color_features(rgb):
    hsv = rgb2hsv(rgb)
    feats = []
    for c in range(3):
        h, _ = np.histogram(hsv[..., c], bins=HSV_BINS, range=(0.0, 1.0))
        feats.extend(h / h.sum())
    for c in range(3):
        feats.extend(_moments(hsv[..., c].ravel()))
    return np.asarray(feats, dtype=np.float32)


def texture_features(gray_u8):
    q = (gray_u8 // (256 // GLCM_LEVELS)).astype(np.uint8)
    glcm = graycomatrix(q, distances=[1], angles=GLCM_ANGLES, levels=GLCM_LEVELS,
                        symmetric=True, normed=True)
    feats = []
    for p in GLCM_PROPS:
        feats.extend(graycoprops(glcm, p).ravel())  # 4 arah per properti
    lbp = local_binary_pattern(gray_u8, P=LBP_P, R=LBP_R, method="uniform")
    h, _ = np.histogram(lbp, bins=LBP_P + 2, range=(0, LBP_P + 2))
    feats.extend(h / h.sum())
    return np.nan_to_num(np.asarray(feats, dtype=np.float32))


def shape_edge_features(gray_f):
    hog_vec = hog(gray_f, orientations=HOG_ORIENT,
                  pixels_per_cell=(HOG_CELL, HOG_CELL),
                  cells_per_block=(HOG_BLOCK, HOG_BLOCK),
                  block_norm="L2-Hys", feature_vector=True)
    edges = canny(gray_f, sigma=1.5).astype(np.float64)
    density = [edges.mean()]
    if edges.sum() > 0:
        mu = moments_central(edges)
        hu = moments_hu(moments_normalized(mu))
        hu = -np.sign(hu) * np.log10(np.abs(hu) + 1e-12)
    else:
        hu = np.zeros(7)
    return np.nan_to_num(np.concatenate([hog_vec, density, hu]).astype(np.float32))


def extract_features(rgb):
    """rgb: uint8 (128,128,3) hasil preprocess() -> vektor float32 (1863,)."""
    gray_f = rgb2gray(rgb)                     # 0..1
    gray_u8 = (gray_f * 255).astype(np.uint8)
    return np.concatenate([
        color_features(rgb),
        texture_features(gray_u8),
        shape_edge_features(gray_f),
    ])


def feature_names():
    names = []
    for ch in "HSV":
        names += [f"warna_hist_{ch}_{i:02d}" for i in range(HSV_BINS)]
    for ch in "HSV":
        names += [f"warna_{ch}_{s}" for s in ("mean", "std", "skew")]
    for p in GLCM_PROPS:
        names += [f"tekstur_glcm_{p}_{a}" for a in (0, 45, 90, 135)]
    names += [f"tekstur_lbp_{i}" for i in range(LBP_P + 2)]
    n_hog = len(shape_edge_features(np.zeros((IMG_SIZE, IMG_SIZE)))) - 8
    names += [f"bentuk_hog_{i:04d}" for i in range(n_hog)]
    names += ["tepi_kepadatan"] + [f"bentuk_hu_{i}" for i in range(1, 8)]
    return names


N_FEATURES = 1863

# Label kelas (urutan tetap). Nama Indonesia untuk tampilan aplikasi.
CLASSES = ["airplane", "bicycle", "boat", "bus", "car", "motorcycle", "train", "truck"]
DISPLAY_EN = {"airplane": "Airplane", "bicycle": "Bicycle", "boat": "Boat", "bus": "Bus",
              "car": "Car", "motorcycle": "Motorcycle", "train": "Train", "truck": "Truck"}
DISPLAY_ID = {"airplane": "pesawat", "bicycle": "sepeda", "boat": "kapal", "bus": "bus",
              "car": "mobil", "motorcycle": "motor", "train": "kereta", "truck": "truk"}


# Versi fitur: ganti angka ini kalau isi fitur diubah, supaya cache tabel fitur dibuat ulang.
FEATURE_VERSION = 1


def feature_group(name):
    """Nama kolom -> kelompok fitur (warna / tekstur / bentuk-tepi)."""
    if name.startswith("warna"):
        return "warna"
    if name.startswith("tekstur"):
        return "tekstur"
    return "bentuk/tepi"


# ---------- transformer preprocessing (dipakai di Pipeline; harus ada di modul ini
# supaya model joblib bisa dibuka oleh aplikasi) ----------
from sklearn.base import BaseEstimator, TransformerMixin  # noqa: E402


class QuantileClipper(BaseEstimator, TransformerMixin):
    """Penanganan outlier: nilai tiap fitur dipotong ke kuantil [lower, upper] data latih.

    Batas dihitung hanya dari data latih (fit), lalu dipakai apa adanya untuk data
    validasi/uji/aplikasi, jadi tidak ada kebocoran informasi.
    """

    def __init__(self, lower=0.01, upper=0.99):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=np.float64)
        self.lo_ = np.nanquantile(X, self.lower, axis=0)
        self.hi_ = np.nanquantile(X, self.upper, axis=0)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=np.float64), self.lo_, self.hi_)

    def outlier_fraction(self, X):
        X = np.asarray(X, dtype=np.float64)
        return float(((X < self.lo_) | (X > self.hi_)).mean())
