"""
pHash tabanlı, veri sızıntısını (data leakage) önleyen grup bazlı
Train / Validation / Test bölme scripti.

Kullanım:
    python prepare_splits.py
"""

from __future__ import annotations

import csv
import random
from collections import Counter, defaultdict
from pathlib import Path

import imagehash
import numpy as np
from PIL import Image

SEED = 42
HAMMING_THRESHOLD = 8
SPLIT_RATIOS = {
    "train": 0.70,
    "val": 0.15,
    "test": 0.15,
}
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png"}

PROJECT_DIR = Path(__file__).resolve().parent
DATASET_DIR = PROJECT_DIR / "dataset"
OUTPUT_CSV = PROJECT_DIR / "splits.csv"


class UnionFind:
    """Path compression ve union-by-size destekli Union-Find (DSU)."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.size = [1] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]


def discover_classes(dataset_dir: Path) -> list[Path]:
    """dataset altındaki sınıf klasörlerini dinamik ve deterministik olarak listeler."""
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"Veri seti klasörü bulunamadı: {dataset_dir}")
    class_dirs = sorted([p for p in dataset_dir.iterdir() if p.is_dir()], key=lambda p: p.name)
    if not class_dirs:
        raise RuntimeError(f"Veri seti klasöründe sınıf alt klasörü bulunamadı: {dataset_dir}")
    return class_dirs


def scan_and_hash_class(class_dir: Path, project_dir: Path) -> tuple[list[dict], list[tuple[str, str]]]:
    """Bir sınıf klasöründeki tüm geçerli görselleri tarar ve pHash değerlerini hesaplar."""
    label = class_dir.name
    image_paths = sorted(
        p
        for p in class_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS
    )

    records: list[dict] = []
    corrupt_files: list[tuple[str, str]] = []

    for img_path in image_paths:
        rel_path = img_path.relative_to(project_dir).as_posix()
        try:
            with Image.open(img_path) as img:
                img.load()
                ph = imagehash.phash(img)
            hash_hex = str(ph)
            hash_uint64 = int(hash_hex, 16)
            records.append(
                {
                    "filepath": rel_path,
                    "label": label,
                    "hash_hex": hash_hex,
                    "hash_uint64": hash_uint64,
                }
            )
        except Exception as exc:
            corrupt_files.append((rel_path, str(exc)))
            print(f"[UYARI] Bozuk dosya atlandı: {rel_path} -> {exc}")

    return records, corrupt_files


def cluster_class_records(records: list[dict], threshold: int = HAMMING_THRESHOLD) -> None:
    """
    Aynı sınıf içindeki görselleri pHash Hamming mesafesi <= threshold olacak
    şekilde Union-Find ile gruplar ve her kayda benzersiz group_id atar.
    """
    n = len(records)
    if n == 0:
        return

    label = records[0]["label"]
    uf = UnionFind(n)
    hashes = np.array([r["hash_uint64"] for r in records], dtype=np.uint64)

    # Bellek dostu ve hızlı vektörel Hamming mesafesi hesabı (satır blokları halinde)
    chunk_size = 512
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        block = hashes[start:end, None]  # (B, 1)
        # Sadece üst üçgeni (j > i) karşılaştırmak için start'tan sonrasını al
        targets = hashes[start:]  # (N - start,)
        dists = np.bitwise_count(block ^ targets[None, :])  # (B, N - start)

        local_i, local_j = np.where(dists <= threshold)
        for li, lj in zip(local_i.tolist(), local_j.tolist()):
            gi = start + li
            gj = start + lj
            if gj > gi:
                uf.union(gi, gj)

    # Deterministik group_id ataması (her kök ilk görülme sırasına göre numaralanır)
    root_to_gid: dict[int, str] = {}
    next_id = 1
    for i, rec in enumerate(records):
        root = uf.find(i)
        if root not in root_to_gid:
            root_to_gid[root] = f"{label}_g{next_id:05d}"
            next_id += 1
        rec["group_id"] = root_to_gid[root]


def warn_cross_class_exact_hashes(all_records: list[dict]) -> None:
    """Sınıflar arasında birebir aynı pHash değerine sahip görseller varsa uyarır."""
    hash_to_classes: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for rec in all_records:
        hash_to_classes[rec["hash_hex"]][rec["label"]].append(rec["filepath"])

    cross_class_dups = {
        h: cls_map for h, cls_map in hash_to_classes.items() if len(cls_map) > 1
    }

    if cross_class_dups:
        print(
            f"\n[UYARI] Sınıflar arasında birebir aynı pHash değerine sahip "
            f"{len(cross_class_dups)} farklı hash tespit edildi!"
        )
        for idx, (h, cls_map) in enumerate(sorted(cross_class_dups.items()), start=1):
            summary = ", ".join(
                f"{cls} ({len(paths)} dosya: {paths[:2]})" for cls, paths in sorted(cls_map.items())
            )
            print(f"  {idx}. pHash={h} -> {summary}")
            if idx >= 10 and len(cross_class_dups) > 10:
                print(f"  ... ve {len(cross_class_dups) - 10} adet daha.")
                break
    else:
        print("\n[BİLGİ] Sınıflar arasında birebir aynı pHash değeri bulunmadı.")


def assign_groups_to_splits(
    class_records: list[dict],
    ratios: dict[str, float],
    rng: random.Random,
) -> dict[str, str]:
    """
    Bir sınıfın gruplarını bölmeden train/val/test setlerine atar.
    Eşit boyutlu gruplar SEED ile karıştırılır, büyükten küçüğe doğru
    hedef oranlara karesel göreli sapmayı en aza indirecek şekilde yerleştirilir.
    """
    group_sizes: Counter[str] = Counter(r["group_id"] for r in class_records)
    total = len(class_records)
    targets = {s: total * r for s, r in ratios.items()}
    counts = {s: 0 for s in ratios}

    # Deterministik ama SEED ile karıştırılmış grup listesi, sonra boyuta göre azalan sıralama
    groups = sorted(group_sizes.items(), key=lambda x: x[0])
    rng.shuffle(groups)
    groups.sort(key=lambda x: x[1], reverse=True)

    split_names = list(ratios.keys())
    group_to_split: dict[str, str] = {}

    for gid, gsize in groups:
        candidate_splits = split_names.copy()
        rng.shuffle(candidate_splits)

        best_split = None
        best_score = None
        for s in candidate_splits:
            t = targets[s]
            c = counts[s]
            # Öncelik 1: Hedef kapasiteyi (t) aşmayan setleri seç (göreli taşmayı minimize et)
            rel_overshoot = max(0.0, (c + gsize - t) / t)
            # Öncelik 2: Göreli karesel hatadaki değişimi minimize et
            rel_sq_delta = (gsize * (2.0 * (c - t) + gsize)) / (t * t)
            score = (rel_overshoot, rel_sq_delta)
            if best_score is None or score < best_score:
                best_score = score
                best_split = s

        assert best_split is not None
        group_to_split[gid] = best_split
        counts[best_split] += gsize

    return group_to_split


def verify_no_group_leakage(records: list[dict]) -> None:
    """Train, Val ve Test arasında ortak group_id olmadığını assert ile doğrular."""
    split_groups: dict[str, set[str]] = {
        "train": set(),
        "val": set(),
        "test": set(),
    }
    for rec in records:
        split_groups[rec["split"]].add(rec["group_id"])

    assert split_groups["train"].isdisjoint(split_groups["val"]), (
        "DATA LEAKAGE: Train ve Val arasında ortak group_id bulundu!"
    )
    assert split_groups["train"].isdisjoint(split_groups["test"]), (
        "DATA LEAKAGE: Train ve Test arasında ortak group_id bulundu!"
    )
    assert split_groups["val"].isdisjoint(split_groups["test"]), (
        "DATA LEAKAGE: Val ve Test arasında ortak group_id bulundu!"
    )


def save_splits_csv(records: list[dict], output_path: Path) -> None:
    """Sonuçları filepath, label, group_id, split sütunlarıyla CSV olarak kaydeder."""
    fieldnames = ["filepath", "label", "group_id", "split"]
    split_order = {"train": 0, "val": 1, "test": 2}
    ordered = sorted(
        records,
        key=lambda r: (split_order[r["split"]], r["label"], r["group_id"], r["filepath"]),
    )
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for rec in ordered:
            writer.writerow({k: rec[k] for k in fieldnames})


def print_summary(records: list[dict], classes: list[str], total_corrupt: int) -> None:
    """İstenen tüm özet istatistikleri ve dağılım tablosunu terminale yazdırır."""
    total_images = len(records)
    print("\n" + "=" * 72)
    print("pHash GRUP BAZLI VERİ BÖLME ÖZETİ")
    print("=" * 72)
    print(f"SEED                     : {SEED}")
    print(f"Hamming Mesafe Eşiği     : <= {HAMMING_THRESHOLD}")
    print(f"Toplam Geçerli Görsel    : {total_images}")
    print(f"Atlanan Bozuk Dosya      : {total_corrupt}")
    print(f"Çıktı CSV                : {OUTPUT_CSV.name}")

    # Sınıf başına görsel ve benzersiz grup sayısı
    print("\n--- Sınıf Bazlı Özet ---")
    print(f"{'Sınıf':<15} {'Görsel':>10} {'Oran':>10} {'Benzersiz Grup':>16}")
    print("-" * 55)
    for cls in classes:
        cls_recs = [r for r in records if r["label"] == cls]
        cls_groups = {r["group_id"] for r in cls_recs}
        pct = 100.0 * len(cls_recs) / total_images if total_images else 0.0
        print(f"{cls:<15} {len(cls_recs):>10} {pct:>9.2f}% {len(cls_groups):>16}")

    # En büyük 5 grup
    group_info: dict[str, dict] = {}
    for rec in records:
        gid = rec["group_id"]
        if gid not in group_info:
            group_info[gid] = {"label": rec["label"], "split": rec["split"], "size": 0}
        group_info[gid]["size"] += 1

    top5 = sorted(group_info.items(), key=lambda x: (-x[1]["size"], x[0]))[:5]
    print("\n--- En Büyük 5 Grup ---")
    print(f"{'Grup ID':<18} {'Sınıf':<12} {'Görsel Sayısı':>14} {'Atanan Set':>12}")
    print("-" * 60)
    for gid, info in top5:
        print(f"{gid:<18} {info['label']:<12} {info['size']:>14} {info['split']:>12}")

    # Train / Val / Test dağılım tablosu (genel ve sınıf bazlı)
    print("\n--- Train / Val / Test Dağılım Tablosu ---")
    header = f"{'Set':<10} {'Toplam':>10} {'Genel %':>10} {'Grup':>10}"
    for cls in classes:
        header += f"  {cls + ' (Adet / %)' :>20}"
    print(header)
    print("-" * len(header))

    for split_name in ("train", "val", "test"):
        s_recs = [r for r in records if r["split"] == split_name]
        s_count = len(s_recs)
        s_pct = 100.0 * s_count / total_images if total_images else 0.0
        s_groups = len({r["group_id"] for r in s_recs})
        row = f"{split_name:<10} {s_count:>10} {s_pct:>9.2f}% {s_groups:>10}"
        for cls in classes:
            c_count = sum(1 for r in s_recs if r["label"] == cls)
            c_pct = 100.0 * c_count / s_count if s_count else 0.0
            row += f"  {f'{c_count} ({c_pct:.1f}%)':>20}"
        print(row)

    print("-" * len(header))
    # Sınıf içi split yüzdeleri (her sınıfın kendi içindeki %70/%15/%15 dengesi)
    print("\n--- Sınıf İçi Split Oranları ---")
    print(f"{'Sınıf':<12} {'Train':>18} {'Val':>18} {'Test':>18}")
    print("-" * 70)
    for cls in classes:
        cls_recs = [r for r in records if r["label"] == cls]
        cls_total = len(cls_recs)
        parts = []
        for s in ("train", "val", "test"):
            cnt = sum(1 for r in cls_recs if r["split"] == s)
            pct = 100.0 * cnt / cls_total if cls_total else 0.0
            parts.append(f"{cnt} ({pct:.2f}%)")
        print(f"{cls:<12} {parts[0]:>18} {parts[1]:>18} {parts[2]:>18}")

    print("\n[OK] Assert doğrulaması geçti: Train, Val ve Test arasında ortak group_id yok.")
    print("=" * 72)


def main() -> None:
    rng = random.Random(SEED)
    class_dirs = discover_classes(DATASET_DIR)
    class_names = [d.name for d in class_dirs]
    print(f"Bulunan sınıflar: {class_names}")

    all_records: list[dict] = []
    total_corrupt = 0

    for class_dir in class_dirs:
        print(f"\n'{class_dir.name}' sınıfı taranıyor ve pHash hesaplanıyor...")
        cls_records, corrupt = scan_and_hash_class(class_dir, PROJECT_DIR)
        total_corrupt += len(corrupt)
        print(f"  -> {len(cls_records)} geçerli görsel okundu, Union-Find gruplama yapılıyor...")

        cluster_class_records(cls_records, threshold=HAMMING_THRESHOLD)
        group_to_split = assign_groups_to_splits(cls_records, SPLIT_RATIOS, rng)
        for rec in cls_records:
            rec["split"] = group_to_split[rec["group_id"]]

        all_records.extend(cls_records)

    warn_cross_class_exact_hashes(all_records)
    verify_no_group_leakage(all_records)
    save_splits_csv(all_records, OUTPUT_CSV)
    print_summary(all_records, class_names, total_corrupt)


if __name__ == "__main__":
    main()
