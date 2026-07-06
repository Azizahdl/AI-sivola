import os
import time
import librosa
import torch
import numpy as np
from transformers import Wav2Vec2Processor, Wav2Vec2Model

# ============================================================
# KONFIGURASI PATH
# ============================================================
BASE_INPUT  = r"D:\Documents\KULIAH\Semester 8\SKRIPSI\AI\sivola\dataset_augmentasi"
BASE_OUTPUT = r"D:\Documents\KULIAH\Semester 8\SKRIPSI\AI\sivola\dataset_fitur"

# ============================================================
# KONFIGURASI BATCH
# BATCH_SIZE = 4  → aman untuk RAM 8GB
# BATCH_SIZE = 8  → untuk RAM 16GB
# ============================================================
BATCH_SIZE = 4

# ============================================================
# LOAD MODEL (Hanya 1x)
# ============================================================
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[INFO] Memuat model (mode {device.upper()})...")

# Optimasi CPU: gunakan semua core yang tersedia
torch.set_num_threads(os.cpu_count())
print(f"[INFO] CPU threads : {os.cpu_count()}")

NAMA_MODEL = "indonesian-nlp/wav2vec2-large-xlsr-indonesian"
processor  = Wav2Vec2Processor.from_pretrained(NAMA_MODEL)
model      = Wav2Vec2Model.from_pretrained(NAMA_MODEL).to(device)
model.eval()
print("[INFO] Model siap!\n")


# ============================================================
# FUNGSI EKSTRAKSI FITUR MULTI-LAYER (SINGLE)
# ============================================================
def extract_feature(y: np.ndarray) -> np.ndarray:
    """
    Ekstrak representasi vektor dari audio menggunakan Wav2Vec2
    dengan pendekatan multi-layer pooling (layer 6, 9, 12).
    """
    inputs = processor(y, sampling_rate=16000, return_tensors="pt", padding=True)
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs, output_hidden_states=True)

    h1 = outputs.hidden_states[6]
    h2 = outputs.hidden_states[9]
    h3 = outputs.hidden_states[12]
    hidden = (h1 + h2 + h3) / 3

    mean_pool = torch.mean(hidden, dim=1)
    std_pool  = torch.std(hidden, dim=1)
    delta     = torch.mean(hidden[:, 1:, :] - hidden[:, :-1, :], dim=1)

    fitur = torch.cat((mean_pool, std_pool, delta), dim=1)
    fitur = torch.nn.functional.normalize(fitur, p=2, dim=1)

    return fitur.squeeze().cpu().numpy()


# ============================================================
# FUNGSI EKSTRAKSI FITUR BATCH
# ============================================================
def extract_feature_batch(batch_audio: list) -> list:
    """
    Ekstrak fitur untuk beberapa audio sekaligus.
    Lebih cepat daripada satu per satu.
    """
    inputs = processor(
        batch_audio,
        sampling_rate=16000,
        return_tensors="pt",
        padding=True
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs, output_hidden_states=True)

    h1 = outputs.hidden_states[6]
    h2 = outputs.hidden_states[9]
    h3 = outputs.hidden_states[12]
    hidden = (h1 + h2 + h3) / 3

    mean_pool = torch.mean(hidden, dim=1)
    std_pool  = torch.std(hidden, dim=1)
    delta     = torch.mean(hidden[:, 1:, :] - hidden[:, :-1, :], dim=1)

    fitur = torch.cat((mean_pool, std_pool, delta), dim=1)
    fitur = torch.nn.functional.normalize(fitur, p=2, dim=1)

    return [fitur[i].cpu().numpy() for i in range(fitur.shape[0])]


# ============================================================
# FUNGSI PROSES FOLDER (dengan batch + ETA)
# ============================================================
def proses_folder(folder_input, folder_output, label):
    total_berhasil = 0
    total_gagal    = 0
    total_dilewati = 0
    waktu_mulai    = time.time()

    print(f"\n[INFO] Memproses: {label}")
    print(f"       Input  : {folder_input}")
    print(f"       Output : {folder_output}")

    # Kumpulkan semua file WAV yang belum diproses
    antrian = []
    for lokasi, _, files in os.walk(folder_input):
        for file in files:
            if not file.lower().endswith(".wav"):
                continue
            path_input    = os.path.join(lokasi, file)
            path_relatif  = os.path.relpath(lokasi, folder_input)
            folder_simpan = os.path.join(folder_output, path_relatif)
            nama_npy      = os.path.splitext(file)[0] + ".npy"
            path_npy      = os.path.join(folder_simpan, nama_npy)

            if os.path.exists(path_npy):
                total_dilewati += 1
            else:
                antrian.append((path_input, folder_simpan, file, path_npy))

    print(f"       Dilewati : {total_dilewati} | Akan diproses : {len(antrian)}")

    # Proses dalam batch
    for i in range(0, len(antrian), BATCH_SIZE):
        batch = antrian[i:i + BATCH_SIZE]

        # Load semua audio dalam batch
        batch_audio = []
        batch_valid = []
        for path_input, folder_simpan, file, path_npy in batch:
            try:
                y, _ = librosa.load(path_input, sr=16000, mono=True)
                batch_audio.append(y)
                batch_valid.append((folder_simpan, file, path_npy))
            except Exception as e:
                print(f"  [ERROR load] {file}: {e}")
                total_gagal += 1

        if not batch_audio:
            continue

        # Ekstraksi batch — fallback ke single jika gagal
        try:
            hasil_batch = extract_feature_batch(batch_audio)
            for (folder_simpan, file, path_npy), fitur in zip(batch_valid, hasil_batch):
                os.makedirs(folder_simpan, exist_ok=True)
                np.save(path_npy, fitur)
                total_berhasil += 1
        except Exception:
            for j, y_audio in enumerate(batch_audio):
                folder_simpan, file, path_npy = batch_valid[j]
                try:
                    fitur = extract_feature(y_audio)
                    os.makedirs(folder_simpan, exist_ok=True)
                    np.save(path_npy, fitur)
                    total_berhasil += 1
                except Exception as e2:
                    print(f"  [ERROR] {file}: {e2}")
                    total_gagal += 1

        # Progress + estimasi waktu tersisa setiap 100 file
        if total_berhasil > 0 and total_berhasil % 100 == 0:
            elapsed  = time.time() - waktu_mulai
            per_file = elapsed / total_berhasil
            sisa     = len(antrian) - total_berhasil
            eta      = sisa * per_file
            print(f"  {total_berhasil}/{len(antrian)} selesai | "
                  f"ETA: {int(eta//3600)}j {int((eta%3600)//60)}m {int(eta%60)}s | "
                  f"{per_file:.2f}s/file")

    total_waktu = time.time() - waktu_mulai
    print(f"  Selesai dalam {int(total_waktu//3600)}j "
          f"{int((total_waktu%3600)//60)}m {int(total_waktu%60)}s")

    return total_berhasil, total_gagal, total_dilewati


# ============================================================
# HITUNG TOTAL FILE DI FOLDER
# ============================================================
def hitung_total_file(folder, ekstensi=".wav"):
    total = 0
    if os.path.exists(folder):
        for _, _, files in os.walk(folder):
            total += sum(1 for f in files if f.lower().endswith(ekstensi))
    return total


# ============================================================
# PROSES UTAMA
# ============================================================
def main():
    print("=" * 65)
    print("EKSTRAKSI FITUR WAV2VEC2")
    print(f"Batch size : {BATCH_SIZE} | Threads : {os.cpu_count()}")
    print("=" * 65)
    print(f"\nInput  : {BASE_INPUT}")
    print(f"Output : {BASE_OUTPUT}")

    # Hitung total input
    print(f"\n[INFO] Total audio INPUT (dari dataset_augmentasi):")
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

    total_semua_berhasil = 0
    total_semua_gagal    = 0
    total_semua_dilewati = 0

    # ── SISWA: latih / validasi / uji ─────────────────────────
    print(f"\n{'='*65}")
    print("EKSTRAKSI FITUR SISWA")
    print(f"{'='*65}")
    for bagian in ["latih", "validasi", "uji"]:
        for kategori in ["benar", "salah"]:
            folder_input  = os.path.join(BASE_INPUT,  bagian, kategori)
            folder_output = os.path.join(BASE_OUTPUT, bagian, kategori)

            if not os.path.exists(folder_input):
                print(f"[WARN] Folder tidak ditemukan: {folder_input}")
                continue

            berhasil, gagal, dilewati = proses_folder(
                folder_input, folder_output,
                label=f"SISWA/{bagian.upper()}/{kategori.upper()}"
            )
            total_semua_berhasil += berhasil
            total_semua_gagal    += gagal
            total_semua_dilewati += dilewati

    # ── GURU: abjad / konsonan_vokal ──────────────────────────
    print(f"\n{'='*65}")
    print("EKSTRAKSI FITUR GURU")
    print(f"{'='*65}")
    for sub in ["abjad", "konsonan_vokal"]:
        folder_input  = os.path.join(BASE_INPUT,  "guru", sub)
        folder_output = os.path.join(BASE_OUTPUT, "guru", sub)

        if not os.path.exists(folder_input):
            print(f"[WARN] Folder tidak ditemukan: {folder_input}")
            continue

        berhasil, gagal, dilewati = proses_folder(
            folder_input, folder_output,
            label=f"GURU/{sub.upper()}"
        )
        total_semua_berhasil += berhasil
        total_semua_gagal    += gagal
        total_semua_dilewati += dilewati

    # Hitung total output .npy
    total_output = 0
    for bagian in ["latih", "validasi", "uji"]:
        for kategori in ["benar", "salah"]:
            total_output += hitung_total_file(
                os.path.join(BASE_OUTPUT, bagian, kategori), ".npy"
            )
    total_output_guru = hitung_total_file(os.path.join(BASE_OUTPUT, "guru"), ".npy")
    total_output += total_output_guru

    # ── RINGKASAN ──────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("EKSTRAKSI FITUR SELESAI")
    print("=" * 65)
    print(f"Berhasil diproses : {total_semua_berhasil} file")
    print(f"Dilewati (ada)    : {total_semua_dilewati} file")
    print(f"Gagal             : {total_semua_gagal} file")
    print(f"\nTotal audio INPUT  : {total_input} file WAV")
    print(f"Total fitur OUTPUT : {total_output} file NPY")
    print(f"\nOutput : {BASE_OUTPUT}")
    print("\n" + "=" * 65)
    print("LANGKAH SELANJUTNYA (sesuai flowchart):")
    print("  [6] Jalankan similarity.py → hitung cosine similarity")
    print("=" * 65)


if __name__ == "__main__":
    main()