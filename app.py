"""
WheelScan: unggah foto kendaraan -> tebakan jenis kendaraan (Streamlit).

Jalankan lokal:            streamlit run app.py
Streamlit Community Cloud: otomatis (Main file path: app.py)
"""
import io
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from features import CLASSES, DISPLAY_EN, DISPLAY_ID, IMG_SIZE, N_FEATURES, extract_features, preprocess

ROOT = Path(__file__).parent
MODELS = ROOT / "models"
EXAMPLES = ROOT / "examples"
ORDER = ["SVM", "kNN", "Naive Bayes", "CNN"]
NO_EXAMPLE = "(tidak memakai contoh)"
NO_MODEL = "(tidak ditampilkan)"

st.set_page_config(page_title="WheelScan", page_icon="🚗", layout="wide")


# ---------- load model (sekali per server) ----------
def parts_of(path):
    """Bagian file model (svm.joblib.part00, .part01, ...) yang dipecah compare.py agar muat di GitHub."""
    return sorted(path.parent.glob(path.name + ".part*"))


def load_joblib(path):
    if path.exists():
        return joblib.load(path)
    return joblib.load(io.BytesIO(b"".join(p.read_bytes() for p in parts_of(path))))


@st.cache_resource
def load_models():
    meta = json.loads((MODELS / "meta.json").read_text()) if (MODELS / "meta.json").exists() else {}
    models = {}
    for name, fname in meta.get("models", {}).items():
        path = MODELS / fname
        if not path.exists() and not parts_of(path):
            continue
        if name == "CNN" and path.suffix == ".npz":   # versi aplikasi: NumPy, tanpa torch
            from cnn_infer import NumpyCNN
            models[name] = NumpyCNN(path)
        elif name == "CNN":                            # cnn.pt saat dijalankan dari folder training
            try:
                from cnn import CNNPredictor
                models[name] = CNNPredictor(path)
            except ImportError:
                print("torch tidak terpasang, CNN dilewati")
        else:
            models[name] = load_joblib(path)
    return meta, models


meta, models = load_models()
BEST = meta.get("best_model") if meta.get("best_model") in models else next(iter(models), None)


def proba_of(name, rgb, feats):
    m = models[name]
    if name == "CNN":
        p, cls = m.predict_proba(rgb), m.classes
    else:
        p, cls = m.predict_proba(feats[None])[0], list(m.classes_)
    out = np.zeros(len(CLASSES))
    for i, c in enumerate(cls):
        out[CLASSES.index(c)] = p[i]
    return out


def predict(img):
    """PIL.Image -> (foto 128x128, {model: probabilitas 8 kelas})."""
    rgb = preprocess(img)
    feats = extract_features(rgb)
    return rgb, {m: proba_of(m, rgb, feats) for m in ORDER if m in models}


def pct(p):
    return f"{round(100 * p)}%"


def top3(p):
    for i in np.argsort(p)[::-1][:3]:
        c = CLASSES[i]
        st.progress(float(p[i]), text=f"{DISPLAY_EN[c]} ({DISPLAY_ID[c]}): {pct(p[i])}")


def about_md():
    lines = ["| Model | macro-F1 validasi | macro-F1 uji |", "|---|---|---|"]
    for m in ORDER:
        if m in meta.get("metrics", {}):
            r = meta["metrics"][m]
            mark = " (terpilih)" if m == BEST else " (pembanding)" if m == "CNN" else ""
            lines.append(f"| {m}{mark} | {r['val_macro_f1']:.3f} | {r['test_macro_f1']:.3f} |")
    return (f"Foto diubah ke {IMG_SIZE}×{IMG_SIZE}, lalu dihitung {N_FEATURES} fitur warna, tekstur (GLCM, LBP), "
            "dan bentuk/tepi (HOG, Canny, Hu moments). SVM, kNN, dan Naive Bayes belajar dari tabel fitur "
            "itu; CNN belajar langsung dari piksel dan hanya menjadi pembanding. Model terpilih adalah "
            "model klasik dengan macro-F1 validasi tertinggi.\n\n" + "\n".join(lines) +
            "\n\nAplikasi hanya mengenal 8 jenis: mobil, motor, bus, truk, sepeda, kereta, kapal, "
            "dan pesawat. Paling cocok untuk foto dengan satu kendaraan yang terlihat jelas.")


# ---------- tampilan ----------
st.title("WheelScan")
st.caption("Unggah foto kendaraan, WheelScan menebak jenisnya.")

if not models:
    st.warning("Model belum ada di folder `models/`. Jalankan notebook training dulu "
               "(prepare_data → train_classic → train_cnn → compare), lalu buka aplikasi lagi.")
    st.stop()

left, right = st.columns(2, gap="large")

with left:
    up = st.file_uploader("Foto kendaraan", type=["jpg", "jpeg", "png", "webp", "bmp"])
    examples = sorted(EXAMPLES.glob("*.jpg")) if EXAMPLES.exists() else []
    choice = NO_EXAMPLE
    if examples:
        choice = st.selectbox("Atau pilih contoh foto", [NO_EXAMPLE] + [p.stem for p in examples],
                              format_func=lambda s: s if s == NO_EXAMPLE else f"{DISPLAY_EN[s]} ({DISPLAY_ID[s]})")
    img = None
    if up is not None:
        try:
            img = Image.open(up)
            img.load()
        except Exception:
            st.error("File ini tidak bisa dibuka sebagai foto. Coba file JPG atau PNG lain.")
    elif choice != NO_EXAMPLE:
        img = Image.open(EXAMPLES / f"{choice}.jpg")
    if img is not None:
        st.image(img.convert("RGB"), caption="Foto yang diperiksa")

with right:
    if img is None:
        st.info("Unggah foto satu kendaraan atau pilih contoh. Hasil prediksi muncul di sini.")
    else:
        with st.spinner("Menghitung fitur dan menebak..."):
            rgb, probs = predict(img)
        p_best = probs[BEST]
        order = np.argsort(p_best)[::-1]
        top, conf = CLASSES[order[0]], p_best[order[0]]
        color = "green" if conf >= 0.7 else ("orange" if conf >= 0.5 else "red")

        st.subheader(f"{DISPLAY_EN[top]} · {DISPLAY_ID[top]}")
        st.markdown(f":{color}[**Keyakinan {pct(conf)}**]  ·  Model terpilih: **{BEST}**")
        if conf < 0.5:
            st.caption("Keyakinan rendah. Coba foto yang kendaraannya terlihat penuh dan tidak terhalang.")

        st.markdown(f"**Tiga kemungkinan teratas ({BEST})**")
        top3(p_best)

        others = [m for m in ORDER if m in probs and m not in (BEST, "CNN")]
        if others:
            other = st.selectbox("Lihat tiga kemungkinan teratas model lain", [NO_MODEL] + others)
            if other != NO_MODEL:
                st.markdown(f"**Tiga kemungkinan teratas ({other})**")
                top3(probs[other])

        if len(probs) > 1:
            st.markdown("**Perbandingan semua model**")
            rows = []
            for m, p in probs.items():
                c = CLASSES[int(p.argmax())]
                rows.append({"Model": m + (" (terpilih)" if m == BEST else " (pembanding)" if m == "CNN" else ""),
                             "Tebakan": f"{DISPLAY_EN[c]} ({DISPLAY_ID[c]})",
                             "Keyakinan": pct(p.max()),
                             "Sama dengan model terpilih": "ya" if c == top else "tidak"})
            st.dataframe(pd.DataFrame(rows), hide_index=True)
            st.caption("Keyakinan Naive Bayes sering terlihat sangat tinggi walau salah.")

        st.image(rgb, width=96, caption=f"Setelah diproses: {IMG_SIZE}×{IMG_SIZE}, {N_FEATURES} fitur")

with st.expander("Cara kerja dan hasil evaluasi"):
    st.markdown(about_md())
