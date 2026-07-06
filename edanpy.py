from pathlib import Path
from collections import defaultdict

# =========================
# HITUNG TOTAL FILE .NPY + PER FOLDER
# =========================
def count_npy(input_root):
    root = Path(input_root)

    total = 0
    folder_counts = defaultdict(int)

    for file in root.glob('**/*'):
        if file.is_file() and file.suffix.lower().strip() == '.npy':
            total += 1
            folder_counts[str(file.parent)] += 1

    print("===== TOTAL FILE .NPY =====")
    print(f"Total file .npy: {total}")

    print("\n===== JUMLAH .NPY PER FOLDER =====")
    for folder, count in sorted(folder_counts.items()):
        print(f"{folder} : {count}")


# =========================
# MAIN
# =========================
if __name__ == "__main__":
    PROCESSED_PATH = r"D:\Documents\KULIAH\Semester 8\SKRIPSI\AI\sivola\dataset_fitur"

    count_npy(PROCESSED_PATH)