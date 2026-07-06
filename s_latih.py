import os
import numpy as np
import csv
from scipy.spatial.distance import cosine

# =========================================================
# PATH CONFIGURATION
# =========================================================
BASE_FITUR       = r"D:\Documents\KULIAH\Semester 8\SKRIPSI\AI\sivola\dataset_fitur"
PATH_SISWA_LATIH = os.path.join(BASE_FITUR, "latih")
PATH_GURU_ABJAD  = os.path.join(BASE_FITUR, "guru", "abjad")
PATH_GURU_KV     = os.path.join(BASE_FITUR, "guru", "konsonan_vokal")

OUTPUT = r"D:\Documents\KULIAH\Semester 8\SKRIPSI\AI\sivola\hasil_cosine_latih.csv"

# =========================================================
# DATA CONFIGURATION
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

def sim(p1, p2):
    try:
        if not os.path.exists(p1) or not os.path.exists(p2): return None
        a, b = np.load(p1), np.load(p2)
        if np.linalg.norm(a) == 0 or np.linalg.norm(b) == 0: return 0.0
        return float(max(0, min(1, 1 - cosine(a, b))))
    except:
        return None

def main():
    hasil_benar = []
    hasil_salah = []
    set_siswa = set()

    skor_abjad_benar, skor_abjad_salah = [], []
    skor_sk_benar, skor_sk_salah = [], []
    skor_kd_benar, skor_kd_salah = [], [] # <--- Menambahkan skor_kd_salah di sini

    print("=" * 60)
    print("PERHITUNGAN COSINE SIMILARITY (TABEL TERPISAH BENAR/SALAH) - LATIH")
    print("=" * 60)

    # 1. PROSES ABJAD
    for kategori in ["benar", "salah"]:
        folder_abjad = os.path.join(PATH_SISWA_LATIH, kategori, "abjad")
        if not os.path.exists(folder_abjad): continue

        if kategori == "benar":
            for sid_folder in os.listdir(folder_abjad):
                s_folder = os.path.join(folder_abjad, sid_folder)
                if not os.path.isdir(s_folder): continue
                for f in os.listdir(s_folder):
                    if not f.endswith(".npy"): continue
                    for huruf in ABJAD:
                        if f"_Abjad_{huruf}_" in f or f.endswith(f"_Abjad_{huruf}.npy"):
                            g_file = f"G01_Abjad_{huruf}.npy"
                            score = sim(os.path.join(s_folder, f), os.path.join(PATH_GURU_ABJAD, g_file))
                            if score is not None:
                                sid = f.split("_")[0]
                                set_siswa.add(sid)
                                hasil_benar.append([sid, "latih", kategori, "Abjad", huruf, "-", f, g_file, round(score, 4)])
                                skor_abjad_benar.append(score)
        else:
            for f in os.listdir(folder_abjad):
                if not f.endswith(".npy"): continue
                for huruf in ABJAD:
                    if f"_Abjad_{huruf}_" in f or f.endswith(f"_Abjad_{huruf}.npy"):
                        g_file = f"G01_Abjad_{huruf}.npy"
                        score = sim(os.path.join(folder_abjad, f), os.path.join(PATH_GURU_ABJAD, g_file))
                        if score is not None:
                            sid = f.split("_")[0]
                            set_siswa.add(sid)
                            hasil_salah.append([sid, "latih", kategori, "Abjad", huruf, "-", f, g_file, round(score, 4)])
                            skor_abjad_salah.append(score)

    # 2. PROSES SUKU KATA
    for kategori in ["benar", "salah"]:
        folder_kv = os.path.join(PATH_SISWA_LATIH, kategori, "konsonan_vokal")
        if not os.path.exists(folder_kv): continue

        if kategori == "benar":
            for sid_folder in os.listdir(folder_kv):
                s_folder = os.path.join(folder_kv, sid_folder)
                if not os.path.isdir(s_folder): continue
                for f in os.listdir(s_folder):
                    if not f.endswith(".npy"): continue
                    for sk in SUKU_KATA:
                        if f"_Konsonan_{sk}_" in f or f.endswith(f"_Konsonan_{sk}.npy"):
                            g_file = f"G01_Konsonan_{sk}.npy"
                            score = sim(os.path.join(s_folder, f), os.path.join(PATH_GURU_KV, g_file))
                            if score is not None:
                                sid = f.split("_")[0]
                                set_siswa.add(sid)
                                hasil_benar.append([sid, "latih", kategori, "Suku Kata", sk, "-", f, g_file, round(score, 4)])
                                skor_sk_benar.append(score)
        else:
            for f in os.listdir(folder_kv):
                if not f.endswith(".npy"): continue
                for sk in SUKU_KATA:
                    if f"_Konsonan_{sk}_" in f or f.endswith(f"_Konsonan_{sk}.npy"):
                        g_file = f"G01_Konsonan_{sk}.npy"
                        score = sim(os.path.join(folder_kv, f), os.path.join(PATH_GURU_KV, g_file))
                        if score is not None:
                            sid = f.split("_")[0]
                            set_siswa.add(sid)
                            hasil_salah.append([sid, "latih", kategori, "Suku Kata", sk, "-", f, g_file, round(score, 4)])
                            skor_sk_salah.append(score)

    # 3. PROSES KATA DASAR (Untuk kategori BENAR & SALAH)
    list_siswa_urut = sorted(list(set_siswa), key=lambda x: int(x.replace("S","")))
    
    for kategori in ["benar", "salah"]:
        # Tentukan list target berdasarkan kategorinya
        hasil_target = hasil_benar if kategori == "benar" else hasil_salah
        skor_kd_target = skor_kd_benar if kategori == "benar" else skor_kd_salah
        
        for sid in list_siswa_urut:
            for kata, comps in MATERI_KATA.items():
                skor_list, fs_list, fg_list = [], [], []
                for c in comps:
                    for row in hasil_target:
                        if row[0] == sid and row[2] == kategori:
                            if len(c) == 2 and row[3] == "Suku Kata" and row[4] == c:
                                skor_list.append(row[8])
                                fs_list.append(row[6]); fg_list.append(row[7])
                                break
                            elif len(c) == 1 and row[3] == "Abjad" and row[4] == c:
                                skor_list.append(row[8])
                                fs_list.append(row[6]); fg_list.append(row[7])
                                break
                if len(skor_list) == len(comps):
                    rata_rata_kata = sum(skor_list)/len(skor_list)
                    hasil_target.append([sid, "latih", kategori, "Kata Dasar", kata, "-".join(comps), " & ".join(fs_list), " & ".join(fg_list), round(rata_rata_kata, 4)])
                    skor_kd_target.append(rata_rata_kata)

    # SORTING KELOMPOK MASING-MASING
    urutan_kategori = {"Abjad": 1, "Suku Kata": 2, "Kata Dasar": 3}
    hasil_benar.sort(key=lambda x: (urutan_kategori.get(x[3], 4), int(x[0].replace("S",""))))
    hasil_salah.sort(key=lambda x: (urutan_kategori.get(x[3], 4), int(x[0].replace("S",""))))

    # GABUNGKAN DENGAN PEMBATAS BARIS KOSONG
    hasil_final = []
    hasil_final.extend(hasil_benar)
    hasil_final.append(["", "", "", "", "", "", "", "", ""]) # Pembatas kosong antara tabel atas & bawah
    hasil_final.extend(hasil_salah)

    # TULIS KE CSV YANG SAMA
    os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
    with open(OUTPUT, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["ID_SISWA","SPLIT","KATEGORI_DATA","KATEGORI","MATERI","KOMPONEN","FILE_SISWA","FILE_GURU","SKOR"])
        writer.writerows(hasil_final)

    print("\n>>> RINGKASAN RATA-RATA SKOR SIMILARITY (DATA LATIH) <<<")
    print(f"Rata-rata Abjad (BENAR)     : {round(np.mean(skor_abjad_benar), 4) if skor_abjad_benar else 0.0}")
    print(f"Rata-rata Abjad (SALAH)     : {round(np.mean(skor_abjad_salah), 4) if skor_abjad_salah else 0.0}")
    print(f"Rata-rata Suku Kata (BENAR) : {round(np.mean(skor_sk_benar), 4) if skor_sk_benar else 0.0}")
    print(f"Rata-rata Suku Kata (SALAH) : {round(np.mean(skor_sk_salah), 4) if skor_sk_salah else 0.0}")
    print(f"Rata-rata Kata Dasar (BENAR): {round(np.mean(skor_kd_benar), 4) if skor_kd_benar else 0.0}")
    print(f"Rata-rata Kata Dasar (SALAH): {round(np.mean(skor_kd_salah), 4) if skor_kd_salah else 0.0}") # <--- Menampilkan rata-rata salah
    print("=" * 60)

if __name__ == "__main__":
    main()