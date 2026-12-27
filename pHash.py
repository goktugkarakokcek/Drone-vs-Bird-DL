import os
from collections import Counter
from PIL import Image
import imagehash

DATA_DIR = r"C:\Users\goktu\Desktop\Projects\School\DL-HW\dataset"  # içinde 'drones' ve 'birds' olan klasör

sizes = Counter()
hashes = []
sample_names = []

for root, _, files in os.walk(DATA_DIR):
    for f in sorted(files):
        if f.lower().endswith(('.jpg', '.jpeg', '.png')):
            path = os.path.join(root, f)
            if len(sample_names) < 20:
                sample_names.append(os.path.relpath(path, DATA_DIR))
            try:
                with Image.open(path) as img:
                    sizes[img.size] += 1
                    hashes.append((path, imagehash.phash(img)))
            except Exception as e:
                print(f"Bozuk dosya: {path} -> {e}")

print("Örnek dosya isimleri:", sample_names[:10])
print("\nEn sık 10 çözünürlük:", sizes.most_common(10))
print(f"\nToplam geçerli görsel: {len(hashes)}")

# İlk 500 görselde çok yakın kopya / ardışık kare kontrolü (Hamming mesafesi <= 8)
near_dups = 0
subset = hashes[:500]
for i in range(len(subset)):
    for j in range(i + 1, len(subset)):
        if subset[i][1] - subset[j][1] <= 8:
            near_dups += 1

print(f"İlk 500 görsel içindeki yakın/ardışık çift sayısı: {near_dups}")
