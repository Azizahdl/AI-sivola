import os
import numpy as np
import csv
from scipy.spatial.distance import cosine

# =========================================================
# PATH
# Sesuai flowchart:
# [5] Ekstraksi Fitur → dataset_fitur  (INPUT script ini)
# [6] Cosine Similarity → hasil CSV   (OUTPUT script ini)
# =========================================================
BASE_FITUR    = r"D:\Documents\KULIAH\Semester 8\SKRIPSI\AI\sivola\dataset_fitur"

# Siswa: latih / validasi / uji → benar / salah
PATH_SISWA_LATIH     = os.path.join(BASE_FITUR, "latih")
PATH_SISWA_VALIDASI  = os.path.join(BASE_FITUR, "validasi")
PATH_SISWA_UJI       = os.path.join(BASE_FITUR, "uji")

# Guru: abjad / konsonan_vokal
PATH_GURU_ABJAD = os.path.join(BASE_FITUR, "guru", "abjad")
PATH_GURU_KV    = os.path.join(BASE_FITUR, "guru", "konsonan_vokal")

OUTPUT = r"D:\Documents\KULIAH\Semester 8\SKRIPSI\AI\sivola\hasil_cosine_similarity.csv"

# =========================================================
# DATA
# =========================================================
ABJAD = [chr(i) for i in range(ord('A'), ord('Z') + 1)]
KONSONAN = ['B','C','D','F','G','H','J','K','L','M','N','P','R','S','T','W','Y','Z']
VOKAL = ['A','I','U','E','O']
SUKU_KATA = [k+v for k in KONSONAN for v in VOKAL]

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

# =========================================================
# SIMILARITY
# =========================================================
def sim(p1, p2):
    try:
        if not os.path.exists(p1) or not os.path.exists(p2):
            return None
        a, b = np.load(p1), np.load(p2)
        if np.linalg.norm(a) == 0 or np.linalg.norm(b) == 0:
            return 0.0
        return float(max(0, min(1, 1 - cosine(a, b))))
    except:
        return None

# =========================================================
# FUNGSI PROSES SATU SPLIT (latih / validasi / uji)
# =========================================================
def proses_split(path_split, nama_split, hasil, set_siswa):
    """
    Proses satu bagian split siswa (latih/validasi/uji).
    Struktur: path_split/benar/abjad/S01/ dan path_split/benar/konsonan_vokal/S01/
    """
    for kategori in ["benar", "salah"]:

        # ── ABJAD ────────────────────────────────────────────
        print(f"  Proses Abjad [{nama_split}/{kategori.upper()}]...")
        for huruf in ABJAD:
            g = os.path.join(PATH_GURU_ABJAD, f"Guru_Abjad_{huruf}.npy")

            # Folder siswa: path_split/kategori/abjad/S01/
            folder_abjad = os.path.join(path_split, kategori, "abjad")
            if not os.path.exists(folder_abjad):
                continue

            # Walk semua subfolder siswa di dalam abjad
            for sid_folder in os.listdir(folder_abjad):
                s_folder = os.path.join(folder_abjad, sid_folder)
                if not os.path.isdir(s_folder):
                    continue

                for f in os.listdir(s_folder):
                    if not f.endswith(".npy"):
                        continue
                    # Cocokkan file yang mengandung nama huruf
                    if f"_Abjad_{huruf}" not in f:
                        continue

                    sid = f.split("_")[0]
                    set_siswa.add(sid)
                    score = sim(os.path.join(s_folder, f), g)
                    if score is not None:
                        hasil.append([sid, nama_split, kategori, "Abjad", huruf, "-",
                                       f, f"Guru_Abjad_{huruf}.npy", round(score, 4)])

        # ── SUKU KATA ─────────────────────────────────────────
        print(f"  Proses Suku Kata [{nama_split}/{kategori.upper()}]...")
        for sk in SUKU_KATA:
            g = os.path.join(PATH_GURU_KV, f"Guru_Konsonan_{sk}.npy")

            folder_kv = os.path.join(path_split, kategori, "konsonan_vokal")
            if not os.path.exists(folder_kv):
                continue

            for sid_folder in os.listdir(folder_kv):
                s_folder = os.path.join(folder_kv, sid_folder)
                if not os.path.isdir(s_folder):
                    continue

                for f in os.listdir(s_folder):
                    if not f.endswith(".npy"):
                        continue
                    if f"_Konsonan_{sk}" not in f:
                        continue

                    sid = f.split("_")[0]
                    set_siswa.add(sid)
                    score = sim(os.path.join(s_folder, f), g)
                    if score is not None:
                        hasil.append([sid, nama_split, kategori, "Suku Kata", sk, "-",
                                       f, f"Guru_Konsonan_{sk}.npy", round(score, 4)])

# =========================================================
# MAIN
# =========================================================
def main():
    hasil    = []
    set_siswa = set()

    print("=" * 60)
    print("PERHITUNGAN COSINE SIMILARITY")
    print("=" * 60)

    # ── Proses semua split siswa ──────────────────────────────
    for nama_split, path_split in [
        ("latih",    PATH_SISWA_LATIH),
        ("validasi", PATH_SISWA_VALIDASI),
        ("uji",      PATH_SISWA_UJI),
    ]:
        print(f"\n[INFO] Split: {nama_split.upper()}")
        proses_split(path_split, nama_split, hasil, set_siswa)

    # ── Kata Dasar ────────────────────────────────────────────
    print(f"\n[INFO] Proses Kata Dasar untuk {len(set_siswa)} siswa...")
    list_siswa_urut = sorted(list(set_siswa), key=lambda x: int(x.replace("S","")))

    for sid in list_siswa_urut:
        for kata, comps in MATERI_KATA.items():
            skor_list, fs_list, fg_list = [], [], []
            for c in comps:
                if len(c) == 2:
                    fs = f"{sid}_Konsonan_{c}.npy"
                    fg = f"Guru_Konsonan_{c}.npy"
                    # Cari file siswa di semua split dan kategori
                    ps = None
                    for nama_split, path_split in [
                        ("latih", PATH_SISWA_LATIH),
                        ("validasi", PATH_SISWA_VALIDASI),
                        ("uji", PATH_SISWA_UJI),
                    ]:
                        for kategori in ["benar", "salah"]:
                            cand = os.path.join(path_split, kategori, "konsonan_vokal", sid, fs)
                            if os.path.exists(cand):
                                ps = cand
                                break
                        if ps:
                            break
                    pg = os.path.join(PATH_GURU_KV, fg)
                else:
                    fs = f"{sid}_Abjad_{c}.npy"
                    fg = f"Guru_Abjad_{c}.npy"
                    ps = None
                    for nama_split, path_split in [
                        ("latih", PATH_SISWA_LATIH),
                        ("validasi", PATH_SISWA_VALIDASI),
                        ("uji", PATH_SISWA_UJI),
                    ]:
                        for kategori in ["benar", "salah"]:
                            cand = os.path.join(path_split, kategori, "abjad", sid, fs)
                            if os.path.exists(cand):
                                ps = cand
                                break
                        if ps:
                            break
                    pg = os.path.join(PATH_GURU_ABJAD, fg)

                sc = sim(ps, pg) if ps else None
                if sc is not None:
                    skor_list.append(sc)
                    fs_list.append(fs)
                    fg_list.append(fg)

            if len(skor_list) == len(comps):
                hasil.append([
                    sid, "-", "-", "Kata Dasar", kata, "-".join(comps),
                    " & ".join(fs_list), " & ".join(fg_list),
                    round(sum(skor_list)/len(skor_list), 4)
                ])

    # ── Sort & Save ───────────────────────────────────────────
    urutan_kategori = {"Abjad": 1, "Suku Kata": 2, "Kata Dasar": 3}
    hasil.sort(key=lambda x: (urutan_kategori.get(x[3], 4), int(x[0].replace("S",""))))

    os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
    with open(OUTPUT, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["ID_SISWA","SPLIT","KATEGORI_DATA","KATEGORI","MATERI",
                          "KOMPONEN","FILE_SISWA","FILE_GURU","SKOR"])
        writer.writerows(hasil)

    print(f"\n{'='*60}")
    print("COSINE SIMILARITY SELESAI")
    print(f"{'='*60}")
    print(f"Total baris hasil : {len(hasil)}")
    print(f"Output            : {OUTPUT}")
    print(f"{'='*60}")
    print("LANGKAH SELANJUTNYA (sesuai flowchart):")
    print("  [7] Jalankan threshold.py  → penentuan threshold validasi")
    print("=" * 60)

if __name__ == "__main__":
    main()