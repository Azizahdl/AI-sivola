import os
import numpy as np
import json
import mysql.connector

# ============================================================
# KONFIGURASI — Sesuaikan jika perlu
# ============================================================
DB_CONFIG = {
    "host"    : "localhost",
    "user"    : "root",
    "password": "",          # kosong jika pakai Laragon default
    "database": "sivola"     # ✅ database baru
}

# Path output dari ekstraksi_fitur.py
BASE_PATH_GURU = r"D:\Documents\KULIAH\Semester 8\SKRIPSI\AI\sivola\dataset_fitur\guru"

# ============================================================
# KAMUS KATA DASAR (sama persis seperti script lama)
# ============================================================
MATERI_KATA = {
    'BUKU':['BU','KU'],'BOLA':['BO','LA'],'BAJU':['BA','JU'],
    'KAKI':['KA','KI'],'KUKU':['KU','KU'],'KACA':['KA','CA'],
    'KAYU':['KA','YU'],'MATA':['MA','TA'],'MEJA':['ME','JA'],
    'MAMA':['MA','MA'],'SUSU':['SU','SU'],'SAPI':['SA','PI'],
    'SATU':['SA','TU'],'LIMA':['LI','MA'],'ROTI':['RO','TI'],
    'BACA':['BA','CA'],'TULIS':['TU','LI','S'],'JALAN':['JA','LA','N'],
    'LARI':['LA','RI'],'DUDUK':['DU','DU','K'],'TIDUR':['TI','DU','R'],
    'MASAK':['MA','SA','K'],'MANDI':['MA','N','DI'],'CUCI':['CU','CI'],
    'BUKA':['BU','KA'],'TUTUP':['TU','TU','P']
}

# ============================================================
# KONEKSI DATABASE
# ============================================================
print("=" * 55)
print("UPLOAD VEKTOR GURU KE DATABASE SIVOLA")
print("=" * 55)

try:
    db     = mysql.connector.connect(**DB_CONFIG)
    cursor = db.cursor()
    print(f"✅ Koneksi ke database '{DB_CONFIG['database']}' berhasil!\n")
except Exception as e:
    print(f"❌ Gagal konek database: {e}")
    exit()

total_berhasil = 0
total_gagal    = 0
total_skip     = 0

# ============================================================
# BAGIAN 1 — ABJAD (A–Z)
# ============================================================
print("=" * 55)
print("BAGIAN 1: ABJAD")
print("=" * 55)

path_abjad = os.path.join(BASE_PATH_GURU, "abjad")

for huruf in [chr(i) for i in range(ord('A'), ord('Z') + 1)]:
    # ✅ Nama file baru: G01_Abjad_A.npy
    path_file = os.path.join(path_abjad, f"G01_Abjad_{huruf}.npy")

    if not os.path.exists(path_file):
        print(f"⚠️  File tidak ditemukan: G01_Abjad_{huruf}.npy → skip")
        total_skip += 1
        continue

    try:
        vektor      = np.load(path_file)
        vektor_json = json.dumps(vektor.tolist())

        sql = """
            UPDATE materi 
            SET vektor_referensi = %s 
            WHERE teks_bacaan = %s AND kategori = 'abjad'
        """
        cursor.execute(sql, (vektor_json, huruf))
        db.commit()

        if cursor.rowcount > 0:
            print(f"✅ Abjad '{huruf}' berhasil disimpan!")
            total_berhasil += 1
        else:
            print(f"⚠️  Abjad '{huruf}' tidak ada di DB — buat dulu materinya di web!")
            total_gagal += 1

    except Exception as e:
        print(f"❌ Error abjad '{huruf}': {e}")
        total_gagal += 1

# ============================================================
# BAGIAN 2 — SUKU KATA (BA, BI, BU, dst.)
# ============================================================
print("\n" + "=" * 55)
print("BAGIAN 2: SUKU KATA")
print("=" * 55)

path_kv = os.path.join(BASE_PATH_GURU, "konsonan_vokal")

KONSONAN = ['B','C','D','F','G','H','J','K','L','M','N','P','R','S','T','W','Y','Z']
VOKAL    = ['A','I','U','E','O']
SUKU_KATA = [k + v for k in KONSONAN for v in VOKAL]

for sk in SUKU_KATA:
    # ✅ Nama file baru: G01_Konsonan_BA.npy
    path_file = os.path.join(path_kv, f"G01_Konsonan_{sk}.npy")

    if not os.path.exists(path_file):
        print(f"⚠️  File tidak ditemukan: G01_Konsonan_{sk}.npy → skip")
        total_skip += 1
        continue

    try:
        vektor      = np.load(path_file)
        vektor_json = json.dumps(vektor.tolist())

        sql = """
            UPDATE materi 
            SET vektor_referensi = %s 
            WHERE teks_bacaan = %s AND kategori = 'suku_kata'
        """
        cursor.execute(sql, (vektor_json, sk))
        db.commit()

        if cursor.rowcount > 0:
            print(f"✅ Suku Kata '{sk}' berhasil disimpan!")
            total_berhasil += 1
        else:
            print(f"⚠️  Suku Kata '{sk}' tidak ada di DB — buat dulu materinya di web!")
            total_gagal += 1

    except Exception as e:
        print(f"❌ Error suku kata '{sk}': {e}")
        total_gagal += 1

# ============================================================
# BAGIAN 3 — KATA DASAR (averaging vektor komponennya)
# ============================================================
print("\n" + "=" * 55)
print("BAGIAN 3: KATA DASAR")
print("=" * 55)

for kata, komponen in MATERI_KATA.items():
    vektor_list = []

    for c in komponen:
        if len(c) == 1:
            # Komponen 1 huruf → ambil dari folder abjad
            path_file = os.path.join(path_abjad, f"G01_Abjad_{c}.npy")
        else:
            # Komponen 2 huruf → ambil dari folder konsonan_vokal
            path_file = os.path.join(path_kv, f"G01_Konsonan_{c}.npy")

        if os.path.exists(path_file):
            vektor_list.append(np.load(path_file))
        else:
            print(f"⚠️  Komponen '{c}' untuk kata '{kata}' tidak ditemukan!")

    if len(vektor_list) == len(komponen):
        try:
            # Averaging semua komponen → 1 vektor kata
            vektor_gabungan = np.mean(vektor_list, axis=0)
            vektor_json     = json.dumps(vektor_gabungan.tolist())

            sql = """
                UPDATE materi 
                SET vektor_referensi = %s 
                WHERE teks_bacaan = %s AND kategori = 'kata_dasar'
            """
            cursor.execute(sql, (vektor_json, kata))
            db.commit()

            if cursor.rowcount > 0:
                print(f"✅ Kata Dasar '{kata}' berhasil disimpan!")
                total_berhasil += 1
            else:
                print(f"⚠️  Kata Dasar '{kata}' tidak ada di DB — buat dulu materinya di web!")
                total_gagal += 1

        except Exception as e:
            print(f"❌ Error kata dasar '{kata}': {e}")
            total_gagal += 1
    else:
        print(f"❌ '{kata}' dilewati karena komponen tidak lengkap.")
        total_gagal += 1

# ============================================================
# RINGKASAN
# ============================================================
print("\n" + "=" * 55)
print("SELESAI!")
print("=" * 55)
print(f"✅ Berhasil  : {total_berhasil} materi")
print(f"⚠️  Tidak ada di DB : {total_gagal} materi")
print(f"⏭️  File tidak ada  : {total_skip} file")
print("=" * 55)

cursor.close()
db.close()