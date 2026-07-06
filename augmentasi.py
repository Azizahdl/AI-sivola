import os
import shutil
import librosa
import soundfile as sf
import numpy as np

# ============================================================
# KONFIGURASI PATH
# ============================================================
# Sesuai flowchart:
# [3] Pra-pemrosesan  → dataset_bersih      (INPUT script ini)
# [4] Augmentasi      → dataset_augmentasi  (OUTPUT script ini)
#     ⚠️  HANYA folder latih SISWA yang diaugmentasi!
#     validasi, uji, dan GURU tidak diaugmentasi
# ============================================================
BASE_INPUT  = r"D:\Documents\KULIAH\Semester 8\SKRIPSI\AI\sivola\dataset_bersih"
BASE_OUTPUT = r"D:\Documents\KULIAH\Semester 8\SKRIPSI\AI\sivola\dataset_augmentasi"

# Format audio yang didukung
FORMAT_DIDUKUNG = (".wav", ".m4a")

# ============================================================
# FUNGSI AUGMENTASI
# ============================================================
def augmentasi_audio(y, sr):
    """
    Menghasilkan 3 versi augmentasi dari 1 audio asli.
    Total per file: 1 asli + 3 augmentasi = 4 file
    """
    hasil = {}

    # 1. Pitch shift naik (simulasi suara lebih tinggi)
    hasil["pitch_up"] = librosa.effects.pitch_shift(y, sr=sr, n_steps=1.5)

    # 2. Time stretch lambat (simulasi bicara lebih lambat)
    hasil["slow"]     = librosa.effects.time_stretch(y, rate=0.85)

    # 3. Tambah noise (simulasi kondisi mikrofon berbeda)
    noise             = np.random.normal(0, 0.004, len(y))
    hasil["noise"]    = np.clip(y + noise, -1.0, 1.0)

    return hasil


# ============================================================
# FUNGSI PROSES FOLDER (AUGMENTASI)
# ============================================================
def proses_folder(folder_input, folder_output, label):
    total_berhasil = 0
    total_gagal    = 0

    print(f"\n[INFO] Memproses: {label}")
    print(f"       Input  : {folder_input}")
    print(f"       Output : {folder_output}")

    for lokasi, _, files in os.walk(folder_input):
        for file in files:
            if not file.lower().endswith(FORMAT_DIDUKUNG):
                continue

            path_input    = os.path.join(lokasi, file)
            path_relatif  = os.path.relpath(lokasi, folder_input)
            folder_simpan = os.path.join(folder_output, path_relatif)
            os.makedirs(folder_simpan, exist_ok=True)

            nama_file = os.path.splitext(file)[0]

            try:
                y, sr = librosa.load(path_input, sr=16000, mono=True)

                # Simpan audio ASLI
                path_asli = os.path.join(folder_simpan, f"{nama_file}_asli.wav")
                if not os.path.exists(path_asli):
                    sf.write(path_asli, y, sr)

                # Simpan hasil AUGMENTASI
                hasil_aug = augmentasi_audio(y, sr)
                for nama_aug, y_aug in hasil_aug.items():
                    path_aug = os.path.join(folder_simpan, f"{nama_file}_{nama_aug}.wav")
                    if not os.path.exists(path_aug):
                        sf.write(path_aug, y_aug, sr)

                total_berhasil += 1
                if total_berhasil % 50 == 0:
                    print(f"  {total_berhasil} file selesai...")

            except Exception as e:
                print(f"  [ERROR] {file}: {e}")
                total_gagal += 1

    return total_berhasil, total_gagal


# ============================================================
# FUNGSI SALIN TANPA AUGMENTASI
# ============================================================
def salin_tanpa_augmentasi(folder_input, folder_output, label):
    """
    Salin apa adanya — untuk validasi, uji, dan guru.
    TIDAK diaugmentasi.
    """
    total = 0

    print(f"\n[INFO] Menyalin (tanpa augmentasi): {label}")
    print(f"       Input  : {folder_input}")
    print(f"       Output : {folder_output}")

    for lokasi, _, files in os.walk(folder_input):
        for file in files:
            if not file.lower().endswith(FORMAT_DIDUKUNG):
                continue

            path_input    = os.path.join(lokasi, file)
            path_relatif  = os.path.relpath(lokasi, folder_input)
            folder_simpan = os.path.join(folder_output, path_relatif)
            os.makedirs(folder_simpan, exist_ok=True)

            path_output = os.path.join(folder_simpan, file)
            if not os.path.exists(path_output):
                shutil.copy2(path_input, path_output)
                total += 1

    print(f"       Disalin : {total} file")
    return total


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
    print("AUGMENTASI DATASET — HANYA DATA LATIH SISWA")
    print("(Validasi, Uji, dan Guru disalin tanpa augmentasi)")
    print("=" * 65)
    print(f"\nInput  : {BASE_INPUT}")
    print(f"Output : {BASE_OUTPUT}")

    # Hitung total input
    print(f"\n[INFO] Total audio INPUT (dari dataset_bersih):")
    total_input = 0
    for bagian in ["latih", "validasi", "uji"]:
        for kategori in ["benar", "salah"]:
            folder = os.path.join(BASE_INPUT, bagian, kategori)
            jml    = hitung_total_file(folder)
            total_input += jml
            print(f"  [{bagian.upper():9}] {kategori} : {jml} file")
    total_input_guru = hitung_total_file(os.path.join(BASE_INPUT, "guru"))
    total_input += total_input_guru
    print(f"  [GURU     ]          : {total_input_guru} file")
    print(f"  Total                : {total_input} file")

    total_berhasil = 0
    total_gagal    = 0

    # ── [1] LATIH SISWA → AUGMENTASI ─────────────────────────
    print(f"\n{'='*65}")
    print("AUGMENTASI DATA LATIH SISWA (1 asli + 3 aug = 4x lipat)")
    print(f"{'='*65}")
    for kategori in ["benar", "salah"]:
        folder_input  = os.path.join(BASE_INPUT,  "latih", kategori)
        folder_output = os.path.join(BASE_OUTPUT, "latih", kategori)

        if not os.path.exists(folder_input):
            print(f"[WARN] Folder tidak ditemukan: {folder_input}")
            continue

        berhasil, gagal = proses_folder(
            folder_input, folder_output,
            label=f"LATIH/{kategori.upper()}"
        )
        total_berhasil += berhasil
        total_gagal    += gagal

    # ── [2] VALIDASI & UJI SISWA → SALIN SAJA ────────────────
    print(f"\n{'='*65}")
    print("SALIN VALIDASI & UJI SISWA (tanpa augmentasi)")
    print(f"{'='*65}")
    for bagian in ["validasi", "uji"]:
        for kategori in ["benar", "salah"]:
            folder_input  = os.path.join(BASE_INPUT,  bagian, kategori)
            folder_output = os.path.join(BASE_OUTPUT, bagian, kategori)

            if not os.path.exists(folder_input):
                print(f"[WARN] Folder tidak ditemukan: {folder_input}")
                continue

            salin_tanpa_augmentasi(
                folder_input, folder_output,
                label=f"{bagian.upper()}/{kategori.upper()}"
            )

    # ── [3] GURU → SALIN SAJA (tidak diaugmentasi) ───────────
    print(f"\n{'='*65}")
    print("SALIN GURU (tanpa augmentasi)")
    print(f"{'='*65}")
    for sub in ["abjad", "konsonan_vokal"]:
        folder_input  = os.path.join(BASE_INPUT,  "guru", sub)
        folder_output = os.path.join(BASE_OUTPUT, "guru", sub)

        if not os.path.exists(folder_input):
            print(f"[WARN] Folder guru/{sub} tidak ditemukan: {folder_input}")
            continue

        salin_tanpa_augmentasi(
            folder_input, folder_output,
            label=f"GURU/{sub.upper()}"
        )

    # Hitung total output
    total_output = 0
    for bagian in ["latih", "validasi", "uji"]:
        for kategori in ["benar", "salah"]:
            total_output += hitung_total_file(
                os.path.join(BASE_OUTPUT, bagian, kategori)
            )
    total_output += hitung_total_file(os.path.join(BASE_OUTPUT, "guru"))

    # ── RINGKASAN ──────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("AUGMENTASI SELESAI")
    print("=" * 65)
    print(f"File latih diaugmentasi : {total_berhasil} file asli (~{total_berhasil * 4} setelah aug)")
    print(f"Gagal                   : {total_gagal} file")
    print(f"\nTotal audio INPUT  : {total_input} file")
    print(f"Total audio OUTPUT : {total_output} file")
    print(f"  (latih bertambah ~4x, validasi/uji/guru tetap)")
    print(f"\nOutput : {BASE_OUTPUT}")
    print("\n" + "=" * 65)
    print("LANGKAH SELANJUTNYA (sesuai flowchart):")
    print("  [5] Jalankan ekstraksi_fitur.py → untuk semua bagian + guru")
    print("=" * 65)


if __name__ == "__main__":
    main()