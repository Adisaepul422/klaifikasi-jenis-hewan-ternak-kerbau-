"""
prepare_dataset.py
===================
Script bantu (opsional) untuk menyiapkan folder dataset yang siap dipakai
oleh train_model.py.

LATAR BELAKANG:
Dataset asli "IndianCattleBuffaloeBreeds-Dataset" (archive.zip) berisi 41 folder
breed sapi & kerbau, dengan struktur:
    IndianCattleBuffaloeBreeds-Dataset/breeds/train/<breed>/*.jpg
    IndianCattleBuffaloeBreeds-Dataset/breeds/test/<breed>/*.jpg

Catatan penting:
1. Folder `train/` dan `test/` pada dataset asli berisi GAMBAR YANG SAMA PERSIS
   (duplikat), sehingga tidak bisa dipakai langsung sebagai split train/test.
   Karena itu, script ini hanya mengambil dari folder `train/`, dan pembagian
   train/validation/test yang benar akan dilakukan sendiri oleh train_model.py.
2. Dari 41 breed, hanya 9 yang benar-benar KERBAU (buffalo). Script ini hanya
   menyalin 9 breed tersebut agar sesuai dengan judul tugas
   "Klasifikasi Jenis Kerbau".

CARA PAKAI:
    python prepare_dataset.py --zip archive.zip --output dataset

Setelah dijalankan, akan terbentuk folder:
    dataset/
        Banni/
        Bhadawari/
        Jaffrabadi/
        Mehsana/
        Murrah/
        Nagpuri/
        Nili_Ravi/
        Surti/
        Toda/
"""

import argparse
import os
import shutil
import zipfile

# 9 breed kerbau (buffalo) yang tersedia di dataset asli
BUFFALO_BREEDS = [
    "Banni",
    "Bhadawari",
    "Jaffrabadi",
    "Mehsana",
    "Murrah",
    "Nagpuri",
    "Nili_Ravi",
    "Surti",
    "Toda",
]

SOURCE_PREFIX = "IndianCattleBuffaloeBreeds-Dataset/breeds/train/"


def prepare(zip_path: str, output_dir: str):
    if not os.path.exists(zip_path):
        raise FileNotFoundError(f"File zip tidak ditemukan: {zip_path}")

    os.makedirs(output_dir, exist_ok=True)

    with zipfile.ZipFile(zip_path, "r") as z:
        all_names = z.namelist()

        for breed in BUFFALO_BREEDS:
            breed_prefix = f"{SOURCE_PREFIX}{breed}/"
            breed_files = [
                n for n in all_names
                if n.startswith(breed_prefix) and n.lower().endswith((".jpg", ".jpeg", ".png"))
            ]

            if not breed_files:
                print(f"[PERINGATAN] Tidak ada file ditemukan untuk breed '{breed}'")
                continue

            dest_dir = os.path.join(output_dir, breed)
            os.makedirs(dest_dir, exist_ok=True)

            for member in breed_files:
                filename = os.path.basename(member)
                target_path = os.path.join(dest_dir, filename)
                with z.open(member) as src, open(target_path, "wb") as dst:
                    shutil.copyfileobj(src, dst)

            print(f"[OK] {breed}: {len(breed_files)} gambar disalin -> {dest_dir}")

    print("\nSelesai! Dataset siap dipakai oleh train_model.py")
    print(f"Lokasi: {os.path.abspath(output_dir)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Siapkan dataset 9 breed kerbau dari archive.zip")
    parser.add_argument("--zip", default="archive.zip", help="Path ke file archive.zip")
    parser.add_argument("--output", default="dataset", help="Folder output dataset")
    args = parser.parse_args()

    prepare(args.zip, args.output)
