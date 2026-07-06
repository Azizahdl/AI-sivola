import os
import io
import json
import tempfile
import subprocess
import librosa
import torch
import numpy as np
from scipy.spatial.distance import cosine
from transformers import Wav2Vec2Processor, Wav2Vec2Model
from fastapi import FastAPI, UploadFile, File, Form, HTTPException

app = FastAPI()


# ============================================================
# 1. LOAD MODEL (Hanya 1x saat server nyala)
# ============================================================
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[INFO] Memuat model Wav2Vec2 (Mode: {device.upper()})...")

NAMA_MODEL = "indonesian-nlp/wav2vec2-large-xlsr-indonesian"
processor  = Wav2Vec2Processor.from_pretrained(NAMA_MODEL)
model      = Wav2Vec2Model.from_pretrained(NAMA_MODEL).to(device)
model.eval()
print("[INFO] Pipeline Pemrosesan AI Sivola Siap Digunakan!")


# ============================================================
# 2. CEK FFMPEG TERSEDIA
# ============================================================
def cek_ffmpeg() -> bool:
    try:
        subprocess.run(["ffmpeg", "-version"], capture_output=True, check=True)
        return True
    except (subprocess.CalledProcessError, FileNotFoundError):
        return False

FFMPEG_TERSEDIA = cek_ffmpeg()
print(f"[INFO] FFmpeg tersedia: {FFMPEG_TERSEDIA}")


# ============================================================
# 3. KONVERSI AUDIO KE WAV 16kHz MONO (pakai ffmpeg)
# ============================================================
def konversi_ke_wav(input_path: str) -> str:
    """
    Konversi file audio (webm, ogg, mp4, mp3, dsb.) ke WAV 16kHz mono.
    Mengembalikan path file WAV hasil konversi.
    """
    output_path = input_path + "_converted.wav"
    cmd = [
        "ffmpeg", "-y",
        "-i", input_path,
        "-ar", "16000",
        "-ac", "1",
        "-sample_fmt", "s16",
        output_path
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"FFmpeg gagal konversi audio.\n"
            f"STDERR: {result.stderr}"
        )
    return output_path


# ============================================================
# 4. TAHAP: PRA-PEMROSESAN
# ============================================================
def pipeline_preprocessing(y: np.ndarray, sr: int, min_durasi: float = 0.1):
    """
    Load, trim silence, dan normalisasi audio.
    Otomatis konversi format jika bukan WAV murni.
    """
    # Trim silence
    y_trimmed, _ = librosa.effects.trim(y, top_db=35)
    durasi = librosa.get_duration(y=y_trimmed, sr=sr)
    print(f"[DEBUG] Setelah trim: durasi={durasi:.2f}s")

    # Jika terlalu pendek setelah trim, pakai audio asli
    if durasi < min_durasi:
        print(f"[WARN] Durasi setelah trim ({durasi:.2f}s) terlalu pendek, pakai audio asli.")
        y_trimmed = y

    # Normalisasi volume
    y_norm = librosa.util.normalize(y_trimmed)
    return y_norm, sr


def load_dan_preprocess(file_path: str) -> tuple:
    """
    Load file audio dari disk (dengan konversi FFmpeg jika diperlukan),
    lalu jalankan preprocessing.
    """
    converted_path = None
    _, ext = os.path.splitext(file_path.lower())
    format_perlu_konversi = [".webm", ".ogg", ".mp4", ".mp3", ".m4a", ".opus", ".flac"]

    try:
        if ext in format_perlu_konversi:
            if not FFMPEG_TERSEDIA:
                raise RuntimeError(
                    "File audio bukan WAV, tetapi ffmpeg tidak ditemukan di sistem. "
                    "Install ffmpeg terlebih dahulu."
                )
            print(f"[DEBUG] Format {ext} terdeteksi → konversi ke WAV 16kHz...")
            converted_path = konversi_ke_wav(file_path)
            load_path = converted_path
        else:
            load_path = file_path

        y, sr = librosa.load(load_path, sr=16000, mono=True)
        print(f"[DEBUG] Audio dimuat: durasi={len(y)/sr:.2f}s, sr={sr}Hz, samples={len(y)}")

        y_bersih, sr = pipeline_preprocessing(y, sr)
        return y_bersih, sr

    finally:
        if converted_path and os.path.exists(converted_path):
            os.remove(converted_path)


# ============================================================
# 5. TAHAP: AUGMENTASI REAL-TIME
# ============================================================
def pipeline_augmentasi(y: np.ndarray, sr: int) -> dict:
    """
    Membuat 4 variasi kondisi suara dari 1 audio siswa secara real-time
    untuk menghasilkan skor yang lebih robust.
    """
    variasi = {}
    variasi["asli"] = y

    # Varian 1: Pitch Shift Naik (simulasi warna suara berbeda)
    variasi["pitch_up"] = librosa.effects.pitch_shift(y, sr=sr, n_steps=1.5)

    # Varian 2: Time Stretch Lambat (simulasi tempo bicara lebih lambat)
    variasi["slow"] = librosa.effects.time_stretch(y, rate=0.85)

    # Varian 3: Tambah Noise (simulasi gangguan mikrofon / ruangan bising)
    noise = np.random.normal(0, 0.004, len(y))
    variasi["noise"] = np.clip(y + noise, -1.0, 1.0)

    return variasi


# ============================================================
# 6. TAHAP: EKSTRAKSI FITUR MULTI-LAYER
# ============================================================
def pipeline_ekstraksi_fitur(y: np.ndarray) -> np.ndarray:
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
# 7. TAHAP: HITUNG COSINE SIMILARITY
# ============================================================
def hitung_cosine_similarity(vektor_siswa: np.ndarray, vektor_guru: np.ndarray) -> float:
    """
    Menghitung kemiripan antara vektor siswa dan vektor guru.
    """
    try:
        if np.linalg.norm(vektor_siswa) == 0 or np.linalg.norm(vektor_guru) == 0:
            print("[WARN] Salah satu vektor adalah zero-vector → skor = 0")
            return 0.0
        skor = float(max(0.0, min(1.0, 1 - cosine(vektor_siswa, vektor_guru))))
        return round(skor, 4)
    except Exception as e:
        print(f"[ERROR Cosine]: {e}")
        return 0.0


# ============================================================
# 8. ENDPOINT: SIMPAN REFERENSI GURU
#    → Ekstrak vektor dari suara guru, kembalikan ke Laravel
#    → Laravel yang menyimpan vektor ke kolom vektor_referensi di DB
# ============================================================
@app.post("/simpan-referensi")
async def simpan_referensi(
    audio          : UploadFile = File(...),
    id_materi      : str        = Form(...),
    teks_referensi : str        = Form(...)
):
    temp_path = None
    try:
        original_filename = audio.filename or "audio.webm"
        _, ext = os.path.splitext(original_filename)
        ext = ext if ext else ".webm"

        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
            tmp.write(await audio.read())
            temp_path = tmp.name

        print(f"\n{'='*55}")
        print(f"[DEBUG] Simpan Referensi Guru")
        print(f"[DEBUG] id_materi      : {id_materi}")
        print(f"[DEBUG] teks_referensi : {teks_referensi}")
        print(f"[DEBUG] File audio     : {original_filename}")

        # Preprocessing & ekstraksi fitur
        y_bersih, sr = load_dan_preprocess(temp_path)
        vektor = pipeline_ekstraksi_fitur(y_bersih)

        print(f"[DEBUG] Shape vektor   : {vektor.shape}")
        print(f"[DEBUG] Norm vektor    : {np.linalg.norm(vektor):.4f}")
        print(f"[DEBUG]  Vektor berhasil diekstrak, dikembalikan ke Laravel")
        print(f"{'='*55}\n")

        return {
            "status"   : "success",
            "vektor"   : vektor.tolist(),
            "id_materi": id_materi
        }

    except Exception as e:
        print(f"[ERROR] simpan_referensi: {str(e)}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)
            print(f"[DEBUG] File temp dihapus: {temp_path}")


# ============================================================
# 9. ENDPOINT: VALIDASI SUARA SISWA (dengan Augmentasi Berbobot)
# ============================================================
@app.post("/api/v1/validasi-suara")
async def validasi_suara(
    audio_siswa      : UploadFile = File(...),
    vektor_referensi : str        = Form(...)
):
    temp_path = None
    try:
        # ── A. Simpan audio ke file sementara ────────────────────────
        original_filename = audio_siswa.filename or "audio.webm"
        _, ext = os.path.splitext(original_filename)
        ext = ext if ext else ".webm"

        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
            tmp.write(await audio_siswa.read())
            temp_path = tmp.name

        print(f"\n{'='*55}")
        print(f"[DEBUG] File diterima: {original_filename} → disimpan ke {temp_path}")

        # ── B. Preprocessing (otomatis konversi jika perlu) ──────────
        y_bersih, sr = load_dan_preprocess(temp_path)

        # ── C. Parse vektor guru dari JSON string ────────────────────
        vektor_guru = np.array(json.loads(vektor_referensi), dtype=np.float64)

        # ── D. Augmentasi Real-Time (4 variasi suara siswa) ──────────
        print(f"[DEBUG] Menjalankan augmentasi real-time (4 variasi)...")
        kamus_audio_variatif = pipeline_augmentasi(y_bersih, sr)

        # ── E. Ekstraksi Fitur & Hitung Similarity per Variasi ───────
        skor_per_kondisi = {}
        for kondisi, audio_varian in kamus_audio_variatif.items():
            vektor_siswa_varian = pipeline_ekstraksi_fitur(audio_varian)

            # Validasi shape sekali (pakai kondisi pertama / "asli")
            if kondisi == "asli" and vektor_siswa_varian.shape != vektor_guru.shape:
                return {
                    "status" : "error",
                    "message": (
                        f"Dimensi vektor tidak cocok! "
                        f"Siswa={vektor_siswa_varian.shape}, Guru={vektor_guru.shape}. "
                        f"Vektor referensi guru perlu diekstrak ulang dengan versi model yang sama."
                    )
                }

            skor = hitung_cosine_similarity(vektor_siswa_varian, vektor_guru)
            skor_per_kondisi[kondisi] = skor
            print(f"[DEBUG] Skor [{kondisi:10s}]: {skor:.4f}")

        # ── F. Rata-rata Berbobot (Audio Asli 80%, Augmentasi 20%) ──
        # Audio asli diberi porsi 80% agar pelafalan salah langsung terdeteksi sensitif.
        # Sisa 20% dibagi rata ke 3 variasi augmentasi (pitch_up, slow, noise).
        bobot_asli = 0.80
        bobot_varian = 0.20 / 3  
        
        skor_akhir = 0.0
        for kondisi, skor in skor_per_kondisi.items():
            if kondisi == "asli":
                skor_akhir += skor * bobot_asli
            else:
                skor_akhir += skor * bobot_varian

        skor_akhir = round(skor_akhir, 4)
        print(f"[DEBUG]  Skor Similarity Final (Weighted 80:20): {skor_akhir:.4f}")
        print(f"{'='*55}\n")

        return {
            "status"          : "success",
            "skor_similarity" : skor_akhir,
            "detail_kondisi"  : skor_per_kondisi   # Masih dikirim untuk mempermudah analisis data skripsimu
        }

    except Exception as e:
        print(f"[ERROR] Exception: {str(e)}")
        import traceback
        traceback.print_exc()
        return {"status": "error", "message": str(e)}

    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)
            print(f"[DEBUG] File temp dihapus: {temp_path}")


# ============================================================
# 10. ENDPOINT HEALTH CHECK
# ============================================================
@app.get("/health")
def health_check():
    return {
        "status"  : "ok",
        "device"  : device,
        "ffmpeg"  : FFMPEG_TERSEDIA,
        "model"   : NAMA_MODEL,
        "version" : "v6-augmented-weighted"
    }