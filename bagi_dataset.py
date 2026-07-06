import os
import shutil
import re

# ============================================================
# KONFIGURASI PATH
# ============================================================
BASE_INPUT  = r"D:\Documents\KULIAH\Semester 8\SKRIPSI\AI\sivola\dataset_mentah\siswa"
BASE_OUTPUT = r"D:\Documents\KULIAH\Semester 8\SKRIPSI\AI\sivola\dataset_bagi"

# Format audio yang dikenali
AUDIO_EXT = (".wav", ".mp3", ".flac", ".ogg", ".m4a")

# ============================================================
# PEMBAGIAN SISWA 80/10/10
# ============================================================
# Total 25 siswa
# 80% → 20 siswa → Data Latih      (S01-S20)
# 10% →  3 siswa → Data Validasi   (S21-S23)
# 10% →  2 siswa → Data Uji        (S24-S25)
# ============================================================
BAGI = {
    "latih"    : [f"S{str(i).zfill(2)}" for i in range(1, 21)],   # S01-S20
    "validasi" : [f"S{str(i).zfill(2)}" for i in range(21, 24)],  # S21-S23
    "uji"      : [f"S{str(i).zfill(2)}" for i in range(24, 26)],  # S24-S25
}

# ============================================================
# STRUKTUR FOLDER DATASET
# ============================================================
# dataset_mentah\siswa\
# ├── benar\
# │   ├── abjad\
# │   │   ├── S01\  → S01_Abjad_A.wav ... S01_Abjad_Z.wav
# │   │   ├── S02\  → S02_Abjad_A.wav ... S02_Abjad_Z.wav
# │   │   └── S025\ → S025_Abjad_A.wav ...
# │   └── konsonan_vokal\
# │       ├── S01\  → S01_Konsonan_BA.wav ...
# │       └── ...
# └── salah\
#     ├── abjad\
#     └── konsonan_vokal\
#
# OUTPUT:
# dataset_bagi\
# ├── latih\
# │   ├── benar\
# │   │   ├── abjad\S01\ ... S20\
# │   │   └── konsonan_vokal\S01\ ... S20\
# │   └── salah\
# ├── validasi\
# │   └── benar\abjad\S21\ ... S23\  dst.
# └── uji\
#     └── benar\abjad\S24\ S25\      dst.
# ============================================================


# ============================================================
# FUNGSI NORMALISASI ID SISWA
# S01, S014, S025, S1 → semua dinormalisasi ke format S01-S25
# ============================================================
def normalisasi_id(id_raw):
    try:
        # Ambil angka saja dari string (misal S014 → 14, S01 → 1)
        angka = int(re.sub(r"[^0-9]", "", id_raw))
        return f"S{str(angka).zfill(2)}"   # → S14, S01
    except (ValueError, TypeError):
        return None


# ============================================================
# FUNGSI COPY FILE
# ============================================================
def copy_file(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy2(src, dst)


# ============================================================
# FUNGSI PROSES BAGI
# ============================================================
def proses_bagi():
    print("=" * 65)
    print("BAGI DATASET AUDIO MENTAH  —  80 / 10 / 10")
    print("(Sesuai Flowchart: Bagi SEBELUM Pra-pemrosesan)")
    print("=" * 65)
    print(f"\nInput  : {BASE_INPUT}")
    print(f"Output : {BASE_OUTPUT}")
    print(f"\nPembagian siswa:")
    print(f"  Data Latih    (80%) : S01 - S20  ({len(BAGI['latih'])} siswa)")
    print(f"  Data Validasi (10%) : S21 - S23  ({len(BAGI['validasi'])} siswa)")
    print(f"  Data Uji      (10%) : S24 - S25  ({len(BAGI['uji'])} siswa)")

    # Rekap per bagian
    rekap = {
        "latih"    : {"benar": 0, "salah": 0, "skip": 0},
        "validasi" : {"benar": 0, "salah": 0, "skip": 0},
        "uji"      : {"benar": 0, "salah": 0, "skip": 0},
    }

    # ── Loop kategori benar / salah ──────────────────────────
    for kategori in ["benar", "salah"]:
        folder_kategori = os.path.join(BASE_INPUT, kategori)

        if not os.path.exists(folder_kategori):
            print(f"\n[WARN] Folder tidak ditemukan: {folder_kategori}")
            continue

        print(f"\n{'='*65}")
        print(f"[INFO] Memproses: siswa/{kategori.upper()}")
        print(f"{'='*65}")

        # Walk semua subfolder (abjad/S01/, konsonan_vokal/S01/, dll)
        for lokasi, _, files in os.walk(folder_kategori):
            for file in files:

                # Hanya proses file AUDIO
                if not file.lower().endswith(AUDIO_EXT):
                    continue

                path_input = os.path.join(lokasi, file)

                # ── Deteksi ID siswa ─────────────────────────
                # Struktur folder: .../abjad/S01/S01_Abjad_A.wav
                # Ambil nama folder induk langsung (S01, S025, dst.)
                folder_siswa = os.path.basename(lokasi)   # → "S01" atau "S025"
                id_siswa = normalisasi_id(folder_siswa)

                # Fallback: coba baca dari nama file jika folder tidak dikenali
                if id_siswa is None:
                    nama_tanpa_ext = os.path.splitext(file)[0]
                    bagian = nama_tanpa_ext.split("_")
                    if bagian:
                        id_siswa = normalisasi_id(bagian[0])

                if id_siswa is None:
                    print(f"  [SKIP] ID tidak dikenali: {file}")
                    rekap["latih"]["skip"] += 1
                    continue

                # ── Tentukan bagian tujuan ───────────────────
                bagi_tujuan = None
                for nama_bagi, list_siswa in BAGI.items():
                    if id_siswa in list_siswa:
                        bagi_tujuan = nama_bagi
                        break

                if bagi_tujuan is None:
                    print(f"  [SKIP] {id_siswa} di luar range S01-S25: {file}")
                    rekap["latih"]["skip"] += 1
                    continue

                # ── Buat path output ─────────────────────────
                # Pertahankan struktur subfolder asli
                # Input  : .../siswa/benar/abjad/S01/S01_Abjad_A.wav
                # Output : .../dataset_bagi/latih/benar/abjad/S01/S01_Abjad_A.wav
                path_relatif  = os.path.relpath(lokasi, BASE_INPUT)
                folder_output = os.path.join(BASE_OUTPUT, bagi_tujuan, path_relatif)
                path_output   = os.path.join(folder_output, file)

                copy_file(path_input, path_output)
                rekap[bagi_tujuan][kategori] += 1

                print(f"  [OK] {id_siswa} | {file}  →  {bagi_tujuan}/")

    # ── RINGKASAN ────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("BAGI DATASET SELESAI")
    print("=" * 65)

    total_semua = 0
    for nama_bagi, data in rekap.items():
        total = data["benar"] + data["salah"]
        total_semua += total
        print(f"\n{nama_bagi.upper()}:")
        print(f"  Benar   : {data['benar']} file audio")
        print(f"  Salah   : {data['salah']} file audio")
        print(f"  Total   : {total} file audio")
        if data["skip"] > 0:
            print(f"  Di-skip : {data['skip']} file")

    print(f"\nTotal keseluruhan : {total_semua} file audio")
    print(f"Output            : {BASE_OUTPUT}")
    print("\n" + "=" * 65)
    print("LANGKAH SELANJUTNYA (sesuai flowchart):")
    print("  [3] Jalankan pra_pemrosesan.py  → untuk semua bagian")
    print("  [4] Jalankan augmentasi.py      → HANYA folder latih")
    print("  [5] Jalankan ekstraksi_fitur.py → untuk semua bagian")
    print("=" * 65)


# ============================================================
# PROSES UTAMA
# ============================================================
if __name__ == "__main__":
    proses_bagi()