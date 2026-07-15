"""
train_model.py
===============
Tugas 13 - Kecerdasan Buatan
Implementasi Transfer Learning MobileNetV2 untuk Klasifikasi Jenis Kerbau

Script ini melatih model klasifikasi gambar kerbau (9 breed) menggunakan
transfer learning dari MobileNetV2 (pre-trained ImageNet), lalu menyimpan
model dalam format .h5 beserta mapping nama kelasnya.

CARA PAKAI:
    1. Pastikan folder dataset sudah siap (lihat prepare_dataset.py), dengan
       struktur:
           dataset/
               Banni/*.jpg
               Bhadawari/*.jpg
               ...
    2. Jalankan:
           python train_model.py
"""

import os
import json

import matplotlib
matplotlib.use("Agg")  # agar bisa jalan tanpa GUI (server/CLI)
import matplotlib.pyplot as plt

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input

# ==========================================================
# 1. KONFIGURASI
# ==========================================================
DATASET_DIR = "dataset"          # folder hasil prepare_dataset.py
IMG_SIZE = (224, 224)            # ukuran input default MobileNetV2
BATCH_SIZE = 32
EPOCHS = 15
SEED = 42

MODEL_OUTPUT_PATH = "model/kerbau_model.h5"
CLASS_INDICES_PATH = "model/class_indices.json"
HISTORY_PLOT_PATH = "model/training_history.png"

os.makedirs("model", exist_ok=True)

# ==========================================================
# 2. MEMUAT DATASET
# ==========================================================
# Dataset asli tidak punya split train/test yang valid (folder train & test
# berisi gambar identik), sehingga kita buat sendiri split-nya di sini:
# 70% train, 15% validation, 15% test.

print("Memuat dataset dari:", DATASET_DIR)

# Tahap 1: split 70% train, 30% sisanya (akan dibagi lagi jadi val & test)
train_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_DIR,
    validation_split=0.3,
    subset="training",
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
)

val_test_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_DIR,
    validation_split=0.3,
    subset="validation",
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
)

class_names = train_ds.class_names
num_classes = len(class_names)
print("Kelas yang terdeteksi:", class_names)

# Tahap 2: bagi val_test_ds (30%) menjadi validation (15%) dan test (15%)
val_batches = tf.data.experimental.cardinality(val_test_ds)
test_ds = val_test_ds.take(val_batches // 2)
val_ds = val_test_ds.skip(val_batches // 2)

print(f"Jumlah batch -> train: {tf.data.experimental.cardinality(train_ds)}, "
      f"val: {tf.data.experimental.cardinality(val_ds)}, "
      f"test: {tf.data.experimental.cardinality(test_ds)}")

# Simpan urutan nama kelas -> dipakai lagi saat prediksi di app.py
with open(CLASS_INDICES_PATH, "w") as f:
    json.dump(class_names, f, indent=2)
print("Daftar kelas disimpan ke:", CLASS_INDICES_PATH)

# Optimasi pipeline (caching + prefetch agar training lebih cepat)
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.prefetch(buffer_size=AUTOTUNE)
test_ds = test_ds.prefetch(buffer_size=AUTOTUNE)

# ==========================================================
# 3. DATA AUGMENTATION
# ==========================================================
# Dataset relatif kecil (ratusan gambar per kelas), augmentasi membantu
# model tidak overfitting dan lebih general.
data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1),
    layers.RandomContrast(0.1),
], name="data_augmentation")

# ==========================================================
# 4. MEMBANGUN MODEL (TRANSFER LEARNING MOBILENETV2)
# ==========================================================
# Load MobileNetV2 pre-trained dari ImageNet, tanpa top layer (klasifikasi
# aslinya untuk 1000 kelas ImageNet dibuang, akan diganti dengan head
# klasifikasi kita sendiri).
base_model = MobileNetV2(
    input_shape=IMG_SIZE + (3,),
    include_top=False,
    weights="imagenet",
)

# Feature extraction: bekukan seluruh layer base_model agar bobot ImageNet
# tidak berubah saat training (hanya head baru yang dilatih).
base_model.trainable = False

inputs = tf.keras.Input(shape=IMG_SIZE + (3,))
x = data_augmentation(inputs)                 # augmentasi (aktif hanya saat training)
x = preprocess_input(x)                       # normalisasi khusus MobileNetV2 (rentang [-1, 1])
x = base_model(x, training=False)             # ekstraksi fitur dari MobileNetV2
x = layers.GlobalAveragePooling2D()(x)        # ubah feature map jadi vektor
x = layers.Dense(128, activation="relu")(x)   # hidden layer tambahan
x = layers.Dropout(0.5)(x)                    # mencegah overfitting
outputs = layers.Dense(num_classes, activation="softmax")(x)  # output klasifikasi

model = tf.keras.Model(inputs, outputs, name="kerbau_mobilenetv2")

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"],
)

model.summary()

# ==========================================================
# 5. CALLBACKS
# ==========================================================
callbacks = [
    # Simpan model terbaik berdasarkan validation accuracy
    tf.keras.callbacks.ModelCheckpoint(
        MODEL_OUTPUT_PATH,
        monitor="val_accuracy",
        save_best_only=True,
        verbose=1,
    ),
    # Hentikan lebih awal jika validation loss tidak membaik (mencegah overfitting)
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=4,
        restore_best_weights=True,
    ),
]

# ==========================================================
# 6. TRAINING
# ==========================================================
print("\nMemulai training...\n")
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks,
)

# ==========================================================
# 7. EVALUASI PADA TEST SET
# ==========================================================
print("\nEvaluasi pada data test...")
test_loss, test_acc = model.evaluate(test_ds)
print(f"Test Accuracy: {test_acc:.4f}")
print(f"Test Loss    : {test_loss:.4f}")

# ==========================================================
# 8. SIMPAN MODEL FINAL (.h5)
# ==========================================================
# ModelCheckpoint sudah menyimpan model terbaik, tapi kita pastikan lagi
# file akhir tersimpan sesuai path yang dipakai app.py.
model.save(MODEL_OUTPUT_PATH)
print(f"\nModel berhasil disimpan di: {MODEL_OUTPUT_PATH}")

# ==========================================================
# 9. VISUALISASI HASIL TRAINING (opsional, untuk laporan tugas)
# ==========================================================
acc = history.history["accuracy"]
val_acc = history.history["val_accuracy"]
loss = history.history["loss"]
val_loss = history.history["val_loss"]
epochs_range = range(len(acc))

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(epochs_range, acc, label="Training Accuracy")
plt.plot(epochs_range, val_acc, label="Validation Accuracy")
plt.legend(loc="lower right")
plt.title("Training vs Validation Accuracy")

plt.subplot(1, 2, 2)
plt.plot(epochs_range, loss, label="Training Loss")
plt.plot(epochs_range, val_loss, label="Validation Loss")
plt.legend(loc="upper right")
plt.title("Training vs Validation Loss")

plt.savefig(HISTORY_PLOT_PATH)
print(f"Grafik training disimpan di: {HISTORY_PLOT_PATH}")
