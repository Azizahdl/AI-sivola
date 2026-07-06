import pandas as pd
import numpy as np
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

# =========================================================
# 1. LOAD DATA
# Sesuai flowchart:
# [6] Cosine Similarity → hasil_cosine_similarity.csv (INPUT)
# [7] Threshold         → ditentukan dari data VALIDASI saja
# =========================================================
path_csv = r"D:\Documents\KULIAH\Semester 8\SKRIPSI\AI\sivola\hasil_cosine_validasi.csv"

try:
    df_all = pd.read_csv(path_csv)

    # ⚠️ Filter hanya data VALIDASI untuk menentukan threshold
    df = df_all[df_all['SPLIT'] == 'validasi'].copy()

    if df.empty:
        print("❌ Tidak ada data dengan SPLIT='validasi' di CSV.")
        exit()

    print(f"[INFO] Total data validasi: {len(df)} baris")

    # Ground truth dari kolom KATEGORI_DATA
    df['GROUND_TRUTH'] = df['KATEGORI_DATA'].apply(lambda x: 1 if x == 'benar' else 0)

except FileNotFoundError:
    print("❌ File CSV tidak ditemukan. Pastikan path sudah benar.")
    exit()

# =========================================================
# 2. TENTUKAN THRESHOLD
# =========================================================
threshold = 0.90
df['PREDIKSI_SISTEM'] = [1 if x >= threshold else 0 for x in df['SKOR']]

# =========================================================
# 3. HITUNG EVALUASI
# =========================================================
y_true = df['GROUND_TRUTH']
y_pred = df['PREDIKSI_SISTEM']

tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

acc = accuracy_score(y_true, y_pred)
pre = precision_score(y_true, y_pred, zero_division=0)
rec = recall_score(y_true, y_pred, zero_division=0)
f1  = f1_score(y_true, y_pred, zero_division=0)

# =========================================================
# 4. OUTPUT TEKS
# =========================================================
print(f"a) Threshold = {threshold}")
print("\n   Confusion Matrix")
print(f"   {'='*35}")
print(f"   TP (benar → benar) | {tp}")
print(f"   FN (benar → salah) | {fn}")
print(f"   FP (salah → benar) | {fp}")
print(f"   TN (salah → salah) | {tn}")
print(f"   {'='*35}")

print("\n   Metrik")
print(f"   {'-'*65}")
print(f"   {'Threshold':<12} | {'Akurasi':<10} | {'Precision':<10} | {'Recall':<10} | {'F1-Score':<10}")
print(f"   {'-'*65}")
print(f"{threshold:^15} | {acc:^10.4f} | {pre:^10.4f} | {rec:^10.4f} | {f1:^10.4f}")
print(f"   {'-'*65}")

# =========================================================
# 5. VISUALISASI
# =========================================================
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle(f'Evaluasi Model Pelafalan  |  Threshold = {threshold}',
             fontsize=14, fontweight='bold', y=1.02)

# ── 5a. CONFUSION MATRIX ──────────────────────────────────
cm = np.array([[tn, fp],
               [fn, tp]])

labels = [['TN\n(Salah → Salah)', 'FP\n(Salah → Benar)'],
          ['FN\n(Benar → Salah)', 'TP\n(Benar → Benar)']]

ax1 = axes[0]
sns.heatmap(
    cm,
    annot=False,
    cmap='Blues',
    linewidths=2,
    linecolor='white',
    xticklabels=['Prediksi: Salah (0)', 'Prediksi: Benar (1)'],
    yticklabels=['Aktual: Salah (0)', 'Aktual: Benar (1)'],
    cbar=False,
    ax=ax1
)

colors = [['#d4edda', '#f8d7da'],
          ['#fff3cd', '#cce5ff']]

for i in range(2):
    for j in range(2):
        ax1.add_patch(plt.Rectangle((j, i), 1, 1,
                                    fill=True,
                                    color=colors[i][j],
                                    zorder=0))
        ax1.text(j + 0.5, i + 0.38,
                 labels[i][j],
                 ha='center', va='center',
                 fontsize=9, color='#444444',
                 zorder=2)
        ax1.text(j + 0.5, i + 0.72,
                 str(cm[i, j]),
                 ha='center', va='center',
                 fontsize=22, fontweight='bold',
                 color='#222222', zorder=2)

ax1.set_title('Confusion Matrix', fontsize=12, fontweight='bold', pad=10)
ax1.set_xlabel('Prediksi Sistem', fontsize=10)
ax1.set_ylabel('Ground Truth', fontsize=10)
ax1.tick_params(labelsize=9)

# ── 5b. GRAFIK BATANG METRIK AKURASI ─────────────────────
ax2 = axes[1]

metrik_names  = ['Akurasi', 'Precision', 'Recall', 'F1-Score']
metrik_values = [acc, pre, rec, f1]
bar_colors    = ['#2196F3', '#4CAF50', '#FF9800', '#9C27B0']

bars = ax2.bar(metrik_names, metrik_values,
               color=bar_colors,
               width=0.5,
               edgecolor='white',
               linewidth=1.2,
               zorder=3)

# Nilai di atas setiap batang
for bar, val in zip(bars, metrik_values):
    ax2.text(bar.get_x() + bar.get_width() / 2,
             bar.get_height() + 0.012,
             f'{val:.4f}\n({val*100:.2f}%)',
             ha='center', va='bottom',
             fontsize=9, fontweight='bold',
             color='#222222')

# Garis referensi
ax2.axhline(y=1.0, color='gray', linestyle='--', linewidth=0.8, alpha=0.5)
ax2.axhline(y=0.5, color='gray', linestyle='--', linewidth=0.8, alpha=0.5)

ax2.set_ylim(0, 1.15)
ax2.set_title('Grafik Metrik Evaluasi', fontsize=12, fontweight='bold', pad=10)
ax2.set_xlabel('Metrik', fontsize=10)
ax2.set_ylabel('Nilai (0 – 1)', fontsize=10)
ax2.tick_params(labelsize=10)
ax2.set_facecolor('#f9f9f9')
ax2.grid(axis='y', linestyle='--', alpha=0.4, zorder=0)
ax2.spines[['top', 'right']].set_visible(False)

# Keterangan threshold di bawah
note = (
    "TP=True Positive  |  TN=True Negative\n"
    "FP=False Positive  |  FN=False Negative"
)
fig.text(0.5, -0.04, note, ha='center', fontsize=8.5, color='gray')

plt.tight_layout()
plt.savefig(r'D:\Documents\KULIAH\Semester 8\SKRIPSI\AI\sivola\evaluasi_threshold.png',
            dpi=150, bbox_inches='tight')
plt.show()
print("\n✅ Gambar berhasil disimpan: evaluasi_threshold.png")