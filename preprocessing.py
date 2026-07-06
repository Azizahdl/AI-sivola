import os
import librosa
import soundfile as sf
import numpy as np

# ============================================================
# KONFIGURASI PATH
# ============================================================
# Sesuai flowchart:
# [2] Bagi Data      → dataset_bagi    (INPUT script ini)
# [3] Pra-pemrosesan → dataset_bersih  (OUTPUT script ini)
# ============================================================
BASE_INPUT  = r"D:\Documents\KULIAH\Semester 8\SKRIPSI\AI\sivola\dataset_bagi"
BASE_OUTPUT = r"D:\Documents\KULIAH\Semester 8\SKRIPSI\AI\sivola\dataset_bersih"

# Format audio yang didukung (termasuk .m4a!)
FORMAT_DIDUKUNG = (".wav", ".mp3", ".flac", ".ogg", ".m4a")

# ============================================================
# FUNGSI PREPROCESSING
# ============================================================
def preprocess_audio(y, sr, min_durasi=0.1):
    # 1. Trim silence
    y_trimmed, _ = librosa.effects.trim(y, top_db=35)
    durasi = librosa.get_duration(y=y_trimmed, sr=sr)

    # 2. Jika terlalu pendek setelah trim, pakai audio asli
    if durasi < min_durasi:
        y_trimmed = y

    # 3. Normalisasi volume
    y_norm = librosa.util.normalize(y_trimmed)

    return y_norm, sr


# ============================================================
# FUNGSI PROSES FOLDER
# ============================================================
def proses_folder(folder_input, folder_output, label):
    total_berhasil = 0
    total_gagal    = 0
    total_dilewati = 0

    print(f"\n[INFO] Memproses: {label}")
    print(f"       Input  : {folder_input}")
    print(f"       Output : {folder_output}")

    for lokasi, _, files in os.walk(folder_input):
        for file in files:

            # ✅ Support semua format audio termasuk .m4a
            if not file.lower().endswith(FORMAT_DIDUKUNG):
                continue

            path_input = os.path.join(lokasi, file)

            # Pertahankan struktur folder relatif
            path_relatif  = os.path.relpath(lokasi, folder_input)
            folder_simpan = os.path.join(folder_output, path_relatif)
            os.makedirs(folder_simpan, exist_ok=True)

            # Output selalu .wav (konversi format di sini)
            nama_tanpa_ext = os.path.splitext(file)[0]
            path_output    = os.path.join(folder_simpan, f"{nama_tanpa_ext}.wav")

            # Skip jika sudah ada
            if os.path.exists(path_output):
                total_dilewati += 1
                continue

            try:
                # Load audio (resample ke 16000 Hz, mono)
                y, sr = librosa.load(path_input, sr=16000, mono=True)

                # Preprocessing: trim silence + normalisasi
                y_bersih, sr = preprocess_audio(y, sr)

                # Simpan hasil sebagai .wav
                sf.write(path_output, y_bersih, sr)
                total_berhasil += 1

                if total_berhasil % 100 == 0:
                    print(f"  {total_berhasil} file selesai...")

            except Exception as e:
                print(f"  [ERROR] {file}: {e}")
                total_gagal += 1

    return total_berhasil, total_gagal, total_dilewati


# ============================================================
# HITUNG TOTAL FILE DI FOLDER
# ============================================================
def hitung_total_file(folder):
    total = 0
    if os.path.exists(folder):
        for _, _, files in os.walk(folder):
            total += sum(1 for f in files if f.lower().endswith(FORMAT_DIDUKUNG))
    return total


# ============================================================
# PROSES UTAMA
# ============================================================
def main():
    print("=" * 65)
    print("PRA-PEMROSESAN SISWA")
    print("(Konversi format, Resampling 16kHz, Mono,")
    print(" Trim silence, Normalisasi audio)")
    print("=" * 65)
    print(f"\nInput  : {BASE_INPUT}")
    print(f"Output : {BASE_OUTPUT}")

    # Hitung total input
    print(f"\n[INFO] Total audio INPUT (dari dataset_bagi):")
    total_input = 0
    for bagian in ["latih", "validasi", "uji"]:
        for kategori in ["benar", "salah"]:
            folder = os.path.join(BASE_INPUT, bagian, kategori)
            jml    = hitung_total_file(folder)
            total_input += jml
            print(f"  [{bagian.upper():9}] {kategori} : {jml} file")
    print(f"  Total : {total_input} file")

    total_semua_berhasil = 0
    total_semua_gagal    = 0
    total_semua_dilewati = 0

    # ── Loop latih / validasi / uji ───────────────────────────
    for bagian in ["latih", "validasi", "uji"]:
        for kategori in ["benar", "salah"]:
            folder_input  = os.path.join(BASE_INPUT,  bagian, kategori)
            folder_output = os.path.join(BASE_OUTPUT, bagian, kategori)

            if not os.path.exists(folder_input):
                print(f"\n[WARN] Folder tidak ditemukan: {folder_input}")
                continue

            berhasil, gagal, dilewati = proses_folder(
                folder_input, folder_output,
                label=f"SISWA/{bagian.upper()}/{kategori.upper()}"
            )
            total_semua_berhasil += berhasil
            total_semua_gagal    += gagal
            total_semua_dilewati += dilewati

    # Hitung total output
    total_output = 0
    for bagian in ["latih", "validasi", "uji"]:
        for kategori in ["benar", "salah"]:
            total_output += hitung_total_file(
                os.path.join(BASE_OUTPUT, bagian, kategori)
            )

    # ── RINGKASAN ──────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("PRA-PEMROSESAN SISWA SELESAI")
    print("=" * 65)
    print(f"Berhasil diproses : {total_semua_berhasil} file")
    print(f"Dilewati (ada)    : {total_semua_dilewati} file")
    print(f"Gagal             : {total_semua_gagal} file")
    print(f"\nTotal INPUT  : {total_input} file")
    print(f"Total OUTPUT : {total_output} file")

    # Cek apakah ada file yang terlewat
    selisih = total_input - total_output
    if selisih > 0:
        print(f"\n[WARN] Ada {selisih} file yang tidak terproses!")
    else:
        print(f"\n[OK] Semua file berhasil diproses!")

    print(f"\nOutput : {BASE_OUTPUT}")
    print("\n" + "=" * 65)
    print("LANGKAH SELANJUTNYA (sesuai flowchart):")
    print("  Jalankan preprocessing_guru.py → pra-pemrosesan audio guru")
    print("  [4] Jalankan augmentasi.py     → HANYA folder latih siswa")
    print("  [5] Jalankan ekstraksi_fitur.py → untuk semua bagian + guru")
    print("=" * 65)


if __name__ == "__main__":
    main()