# 🐃 Klasifikasi Jenis Kerbau dengan Transfer Learning MobileNetV2

Tugas 13 — Mata Kuliah Kecerdasan Buatan
**Implementasi Transfer Learning MobileNetV2 untuk Klasifikasi Jenis Kerbau Berbasis Website Menggunakan Flask**

Aplikasi web yang mengklasifikasikan jenis (breed) kerbau dari foto menggunakan model
deep learning hasil *transfer learning* dari MobileNetV2 (pre-trained ImageNet).

---

## 📋 Daftar Isi
1. [Tentang Dataset](#-tentang-dataset)
2. [Struktur Proyek](#-struktur-proyek)
3. [Instalasi & Menjalankan di VS Code](#-instalasi--menjalankan-di-vs-code)
4. [Melatih Model](#-melatih-model)
5. [Menjalankan Aplikasi Web](#-menjalankan-aplikasi-web)
6. [Penjelasan Arsitektur Model](#-penjelasan-arsitektur-model)
7. [Deployment ke Render](#-deployment-ke-render)
8. [Troubleshooting](#-troubleshooting)

---

## 📊 Tentang Dataset

Dataset asli yang digunakan adalah **IndianCattleBuffaloeBreeds-Dataset**, yang berisi
41 breed sapi dan kerbau. Karena tugas ini berfokus khusus pada **klasifikasi kerbau**,
hanya **9 breed kerbau** yang dipakai:

| No | Breed Kerbau |
|----|--------------|
| 1  | Banni |
| 2  | Bhadawari |
| 3  | Jaffrabadi |
| 4  | Mehsana |
| 5  | Murrah |
| 6  | Nagpuri |
| 7  | Nili_Ravi |
| 8  | Surti |
| 9  | Toda |

> ⚠️ **Catatan penting**: pada dataset asli, folder `train/` dan `test/` berisi
> gambar yang **identik** (duplikat), sehingga tidak valid dipakai langsung sebagai
> split train/test. Karena itu, `train_model.py` membuat sendiri pembagian
> **70% train / 15% validation / 15% test** dari data yang tersedia.

### Menyiapkan dataset

1. Letakkan `archive.zip` (dataset asli) di root folder proyek.
2. Jalankan:
   ```bash
   python prepare_dataset.py --zip archive.zip --output dataset
   ```
3. Hasilnya adalah folder `dataset/` dengan struktur:
   ```
   dataset/
   ├── Banni/
   ├── Bhadawari/
   ├── Jaffrabadi/
   ├── Mehsana/
   ├── Murrah/
   ├── Nagpuri/
   ├── Nili_Ravi/
   ├── Surti/
   └── Toda/
   ```

---

## 📁 Struktur Proyek

```
kerbau-classifier/
├── app.py                  # Backend Flask (routing + prediksi)
├── train_model.py          # Script training model MobileNetV2
├── prepare_dataset.py      # Script bantu menyiapkan dataset (9 breed kerbau)
├── requirements.txt        # Daftar dependensi Python
├── .gitignore
├── Procfile                 # Perintah start untuk deployment (Render)
├── README.md
├── model/
│   ├── kerbau_model.h5       # Model hasil training (dihasilkan setelah training)
│   ├── class_indices.json    # Mapping urutan nama kelas
│   └── training_history.png  # Grafik akurasi & loss (dihasilkan setelah training)
├── templates/
│   └── index.html           # Halaman web (Bootstrap 5)
├── static/
│   └── uploads/              # Tempat penyimpanan gambar yang diunggah user
└── dataset/                  # Dataset hasil prepare_dataset.py (tidak di-commit ke git)
```

---

## 💻 Instalasi & Menjalankan di VS Code

### 1. Prasyarat
- Python 3.10 atau 3.11 (disarankan, kompatibel dengan TensorFlow 2.15)
- VS Code dengan ekstensi **Python** terpasang
- Git (opsional, untuk upload ke GitHub)

### 2. Buka proyek di VS Code
```bash
cd kerbau-classifier
code .
```

### 3. Buat virtual environment
Buka terminal di VS Code (`` Ctrl+` ``), lalu jalankan:

**Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

Pastikan VS Code menggunakan interpreter dari `venv` ini
(`Ctrl+Shift+P` → *Python: Select Interpreter* → pilih `venv`).

### 4. Install dependensi
```bash
pip install -r requirements.txt
```

---

## 🧠 Melatih Model

1. Siapkan dataset (lihat bagian [Tentang Dataset](#-tentang-dataset) di atas).
2. Jalankan training:
   ```bash
   python train_model.py
   ```
3. Proses ini akan:
   - Memuat & membagi dataset (70% train / 15% val / 15% test)
   - Melatih model selama maksimum 15 epoch (dengan *early stopping*)
   - Mengevaluasi model pada data test
   - Menyimpan model ke `model/kerbau_model.h5`
   - Menyimpan daftar kelas ke `model/class_indices.json`
   - Menyimpan grafik akurasi/loss ke `model/training_history.png`

   Waktu training tergantung perangkat (CPU/GPU). Di laptop tanpa GPU biasanya
   sekitar 10–30 menit untuk ±1000 gambar.

---

## 🌐 Menjalankan Aplikasi Web

Setelah model selesai dilatih (file `model/kerbau_model.h5` sudah ada):

```bash
python app.py
```

Buka browser ke **http://127.0.0.1:5000**

Cara pakai:
1. Klik area upload atau seret (*drag & drop*) gambar kerbau.
2. Preview gambar akan langsung muncul.
3. Klik tombol **"Prediksi Jenis Kerbau"**.
4. Hasil prediksi (nama breed + tingkat keyakinan + probabilitas semua kelas)
   akan ditampilkan tanpa reload halaman (AJAX ke endpoint `/predict`).

### Format respons endpoint `/predict`
```json
{
  "success": true,
  "predicted_class": "Murrah",
  "confidence": 94.21,
  "all_probabilities": [
    {"class": "Murrah", "probability": 0.9421},
    {"class": "Nagpuri", "probability": 0.0312}
  ],
  "image_url": "/static/uploads/xxxx.jpg"
}
```

---

## 🏗️ Penjelasan Arsitektur Model

```
Input (224x224x3)
   ↓
Data Augmentation (flip, rotate, zoom, contrast) — aktif hanya saat training
   ↓
Preprocessing MobileNetV2 (normalisasi ke rentang [-1, 1])
   ↓
MobileNetV2 base (pre-trained ImageNet, trainable=False)  → feature extraction
   ↓
GlobalAveragePooling2D
   ↓
Dense(128, activation='relu')
   ↓
Dropout(0.5)
   ↓
Dense(9, activation='softmax')  → probabilitas 9 breed kerbau
```

**Mengapa Transfer Learning (feature extraction)?**
MobileNetV2 sudah dilatih pada jutaan gambar ImageNet dan mampu mengenali fitur
visual umum (tepi, tekstur, bentuk, pola warna). Dengan membekukan
(`base_model.trainable = False`) seluruh layer MobileNetV2 dan hanya melatih
head klasifikasi baru, kita bisa mendapatkan akurasi yang baik meski dataset
kerbau relatif kecil (±1000 gambar), sekaligus mempercepat proses training
karena jutaan parameter MobileNetV2 tidak perlu dilatih ulang.

**Konfigurasi training:**
- Optimizer: `adam`
- Loss: `categorical_crossentropy`
- Metric: `accuracy`
- Epochs: hingga 15 (dengan *early stopping* jika validation loss tidak membaik)
- Batch size: 32

---

## 🚀 Deployment ke Render

[Render](https://render.com) menyediakan tier gratis untuk hosting aplikasi Flask.

### Langkah-langkah

1. **Push project ke GitHub**
   ```bash
   git init
   git add .
   git commit -m "Initial commit - Kerbau Classifier"
   git branch -M main
   git remote add origin https://github.com/username/kerbau-classifier.git
   git push -u origin main
   ```

   > ⚠️ File `dataset/` dan `archive.zip` sudah masuk `.gitignore` (tidak perlu
   > di-push). Pastikan `model/kerbau_model.h5` sudah ada sebelum push, karena
   > file ini **dibutuhkan** aplikasi untuk prediksi.
   >
   > Jika ukuran file model besar (>50MB) dan GitHub menolaknya, gunakan
   > [Git LFS](https://git-lfs.com/):
   > ```bash
   > git lfs install
   > git lfs track "*.h5"
   > git add .gitattributes
   > ```

2. **Buat Web Service baru di Render**
   - Login ke [dashboard.render.com](https://dashboard.render.com)
   - Klik **New** → **Web Service**
   - Hubungkan repository GitHub Anda
   - Isi konfigurasi:
     | Setting | Value |
     |---|---|
     | **Environment** | Python 3 |
     | **Build Command** | `pip install -r requirements.txt` |
     | **Start Command** | `gunicorn app:app --bind 0.0.0.0:$PORT` |
     | **Plan** | Free |

3. **Deploy**
   Klik **Create Web Service**. Render akan otomatis build & deploy setiap kali
   Anda push ke branch yang terhubung. Setelah selesai, aplikasi akan bisa
   diakses di URL `https://nama-app-anda.onrender.com`.

### Catatan penting soal free tier Render
- Layanan gratis akan "tidur" (*spin down*) setelah 15 menit tanpa aktivitas,
  dan butuh sekitar 30–60 detik untuk bangun kembali saat ada request baru
  (*cold start*). Ini normal untuk tier gratis.
- Ukuran image TensorFlow cukup besar; jika build terasa lambat/gagal karena
  limit memori pada tier gratis, pertimbangkan menggunakan `tensorflow-cpu`
  (sudah digunakan di `requirements.txt`) yang lebih ringan dibanding
  `tensorflow` penuh.
- Platform gratis alternatif lain: **Railway**, **PythonAnywhere**, atau
  **Hugging Face Spaces** (khusus untuk ML apps) — pola deployment serupa:
  `requirements.txt` + start command `gunicorn app:app`.

---

## 🐞 Troubleshooting

| Masalah | Solusi |
|---|---|
| `ModuleNotFoundError: No module named 'tensorflow'` | Pastikan virtual environment aktif dan `pip install -r requirements.txt` sudah dijalankan |
| `FileNotFoundError: model/kerbau_model.h5` | Jalankan `train_model.py` terlebih dahulu sebelum `app.py` |
| Training sangat lambat | Wajar jika menggunakan CPU. Pertimbangkan mengurangi `EPOCHS` di `train_model.py` atau gunakan Google Colab (gratis, ada GPU) untuk training, lalu unduh file `.h5`-nya |
| Error saat upload gambar besar | Ukuran maksimum upload adalah 8MB (`MAX_CONTENT_LENGTH` di `app.py`), kompres gambar terlebih dahulu jika lebih besar |
| Akurasi model rendah | Coba tambah `EPOCHS`, atau unfreeze beberapa layer terakhir MobileNetV2 untuk *fine-tuning* lanjutan |

---

## 📚 Teknologi yang Digunakan
- **TensorFlow / Keras** — Transfer learning MobileNetV2
- **Flask** — Backend web & REST API
- **Bootstrap 5** — Tampilan responsif
- **Gunicorn** — Production WSGI server untuk deployment

---

## 👤 Penulis
Tugas 13 — Mata Kuliah Kecerdasan Buatan
# klaifikasi-jenis-hewan-ternak-kerbau-
