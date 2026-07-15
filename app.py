"""
app.py
======
Tugas 13 - Kecerdasan Buatan
Backend Flask untuk aplikasi web klasifikasi jenis kerbau menggunakan
model MobileNetV2 (transfer learning) yang sudah dilatih.

Menjalankan:
    python app.py
Lalu buka browser ke http://127.0.0.1:5000
"""

import os
import json
import uuid

import numpy as np
from flask import Flask, request, jsonify, render_template
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing import image
from werkzeug.utils import secure_filename

# ==========================================================
# KONFIGURASI APLIKASI
# ==========================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "kerbau_model.h5")
CLASS_INDICES_PATH = os.path.join(BASE_DIR, "model", "class_indices.json")
UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "uploads")
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}
IMG_SIZE = (224, 224)

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024  # batas upload 8MB

# ==========================================================
# LOAD MODEL & DAFTAR KELAS (dijalankan sekali saat server start)
# ==========================================================
print("Memuat model...")
model = load_model(MODEL_PATH, compile=False)

with open(CLASS_INDICES_PATH, "r") as f:
    CLASS_NAMES = json.load(f)

print(f"Model siap. Total kelas: {len(CLASS_NAMES)} -> {CLASS_NAMES}")


def allowed_file(filename: str) -> bool:
    """Cek apakah ekstensi file diizinkan (jpg/jpeg/png)."""
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def predict_image(filepath: str):
    """
    Melakukan preprocessing gambar dan prediksi menggunakan model.
    Mengembalikan nama kelas prediksi, confidence, dan rincian probabilitas
    semua kelas (untuk ditampilkan di UI jika diperlukan).
    """
    img = image.load_img(filepath, target_size=IMG_SIZE)
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)          # jadi shape (1, 224, 224, 3)
    img_array = preprocess_input(img_array)                # normalisasi khusus MobileNetV2

    predictions = model.predict(img_array)[0]               # shape (num_classes,)
    predicted_index = int(np.argmax(predictions))
    predicted_class = CLASS_NAMES[predicted_index]
    confidence = float(predictions[predicted_index])

    # Susun semua probabilitas kelas, diurutkan dari yang tertinggi
    all_probs = sorted(
        [{"class": CLASS_NAMES[i], "probability": float(p)} for i, p in enumerate(predictions)],
        key=lambda x: x["probability"],
        reverse=True,
    )

    return predicted_class, confidence, all_probs


# ==========================================================
# ROUTES
# ==========================================================
@app.route("/")
def index():
    """Halaman utama dengan form upload gambar."""
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    """
    Endpoint untuk menerima gambar dan mengembalikan hasil prediksi dalam
    format JSON.

    Request : multipart/form-data dengan field 'file'
    Response: {
        "success": true,
        "predicted_class": "Murrah",
        "confidence": 0.9421,
        "all_probabilities": [...],
        "image_url": "/static/uploads/xxxx.jpg"
    }
    """
    if "file" not in request.files:
        return jsonify({"success": False, "error": "Tidak ada file yang diunggah."}), 400

    file = request.files["file"]

    if file.filename == "":
        return jsonify({"success": False, "error": "Nama file kosong."}), 400

    if not allowed_file(file.filename):
        return jsonify({"success": False, "error": "Format file tidak didukung. Gunakan JPG/JPEG/PNG."}), 400

    try:
        # Beri nama unik agar tidak bentrok antar upload
        filename = secure_filename(file.filename)
        unique_name = f"{uuid.uuid4().hex}_{filename}"
        filepath = os.path.join(app.config["UPLOAD_FOLDER"], unique_name)
        file.save(filepath)

        predicted_class, confidence, all_probs = predict_image(filepath)

        return jsonify({
            "success": True,
            "predicted_class": predicted_class,
            "confidence": round(confidence * 100, 2),
            "all_probabilities": all_probs,
            "image_url": f"/static/uploads/{unique_name}",
        })

    except Exception as e:
        return jsonify({"success": False, "error": f"Terjadi kesalahan saat prediksi: {str(e)}"}), 500


if __name__ == "__main__":
    # debug=True hanya untuk pengembangan lokal, matikan saat deployment
    app.run(debug=True, host="0.0.0.0", port=5000)
