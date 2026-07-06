import librosa
import numpy as np
from pathlib import Path
from collections import defaultdict

# =========================
# ANALISIS KUALITAS AUDIO (HANYA WAV)
# =========================
def check_audio_quality(input_root):
    input_path = Path(input_root)
    all_files = [f for f in input_path.glob('**/*') if f.is_file()]

    audio_ext_all = ['.wav', '.m4a']
    audio_files_all = [f for f in all_files if f.suffix.lower().strip() in audio_ext_all]
    wav_files = [f for f in all_files if f.suffix.lower().strip() == '.wav']

    min_duration = 0.03
    silence_threshold = 0.01

    valid = 0
    too_short = 0
    silent = 0
    corrupt = 0

    print("===== INFO DATASET =====")
    print(f"Total file             : {len(all_files)}")
    print(f"Total audio (.wav+m4a): {len(audio_files_all)}")
    print(f"Total WAV dianalisis  : {len(wav_files)}")
    print(f"Total M4A (skip)      : {len(audio_files_all) - len(wav_files)}\n")

    for file_path in wav_files:
        try:
            audio, sr = librosa.load(file_path, sr=None, mono=True)
            duration = len(audio) / sr
            if duration < min_duration:
                too_short += 1
                continue

            rms = np.sqrt(np.mean(audio**2))
            if rms < silence_threshold:
                silent += 1
                continue

            valid += 1
        except:
            corrupt += 1

    print("===== HASIL ANALISIS WAV =====")
    print(f"Valid        : {valid}")
    print(f"Terlalu pendek: {too_short}")
    print(f"Hening       : {silent}")
    print(f"Corrupt      : {corrupt}")
    print("=============================")


# =========================
# HITUNG TOTAL & RATA-RATA DURASI PER FILE AUDIO
# =========================
def count_dataset(input_root):
    root = Path(input_root)
    audio_ext = ['.wav', '.m4a']

    total = 0
    folder_counts = defaultdict(int)
    
    # Tempat menyimpan durasi tiap satu file audio
    durations_abjad = []
    durations_konsonan_vokal = []

    print("\n[Sedang menghitung rata-rata durasi per file... Mohon tunggu]")

    for file in root.glob('**/*'):
        if file.is_file() and file.suffix.lower().strip() in audio_ext:
            total += 1
            folder_counts[str(file.parent)] += 1
            
            try:
                # Ambil durasi spesifik untuk 1 file ini
                duration = librosa.get_duration(path=file)
                
                # Mengubah path lengkap menjadi huruf kecil untuk pengecekan keyword
                full_path_lower = str(file).lower()

                # JIKA di dalam path/nama file ada kata 'abjad', dia masuk kategori abjad
                if 'abjad' in full_path_lower:
                    durations_abjad.append(duration)
                else:
                    # JIKA tidak ada kata 'abjad', otomatis dikelompokkan ke Konsonan+Vokal
                    durations_konsonan_vokal.append(duration)
            except:
                continue

    print("\n===== TOTAL DATASET =====")
    print(f"Total semua audio (.wav + .m4a): {total}")

    print("\n===== JUMLAH PER FOLDER =====")
    for folder, count in sorted(folder_counts.items()):
        print(f"{folder} : {count}")

    # PROSES UTAMA: Hitung rata-rata durasi per satu file audio di masing-masing kategori
    avg_durasi_abjad = np.mean(durations_abjad) if durations_abjad else 0
    avg_durasi_kv = np.mean(durations_konsonan_vokal) if durations_konsonan_vokal else 0

    print("\n===== RATA-RATA DURASI SATU AUDIO PER KATEGORI =====")
    print(f"Rata-rata durasi 1 file di folder ABJAD            : {avg_durasi_abjad:.3f} detik (dari {len(durations_abjad)} file)")
    print(f"Rata-rata durasi 1 file di folder KONSONAN+VOKAL   : {avg_durasi_kv:.3f} detik (dari {len(durations_konsonan_vokal)} file)")
    print("=====================================================")


# =========================
# MAIN
# =========================
if __name__ == "__main__":
    # Menggunakan path dataset_mentah sesuai instruksi terakhirmu
    PROCESSED_PATH = r"D:\Documents\KULIAH\Semester 8\SKRIPSI\AI\sivola\dataset_mentah"

    check_audio_quality(PROCESSED_PATH)
    count_dataset(PROCESSED_PATH)