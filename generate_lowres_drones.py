"""
Adım 1: Düşük Çözünürlüklü Sentetik Drone Üretimi

Kurallar:
- SADECE splits.csv içindeki Train setinden yüksek çözünürlüklü (w >= 640)
  drone görsellerini alır (Val ve Test'e KESİNLİKLE dokunmaz).
- Farklı group_id'lerden dengeli (round-robin) olarak 350 adet görsel seçer.
- En-boy oranını koruyarak genişliği rastgele [250, 320] px aralığına düşürür (cv2.INTER_AREA).
- %50 ihtimalle hafif GaussianBlur (kernel=3x3, sigma in [0.5, 1.0]) uygular.
- Rastgele JPEG kalitesiyle [35, 65] data/synthetic/lowres_drones/ klasörüne kaydeder.

Kullanım:
    python generate_lowres_drones.py
"""

from __future__ import annotations

import csv
import random
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

SEED = 42
NUM_SAMPLES = 350
MIN_ORIG_WIDTH = 640
TARGET_WIDTH_RANGE = (250, 320)
BLUR_PROB = 0.5
BLUR_SIGMA_RANGE = (0.5, 1.0)
JPEG_QUALITY_RANGE = (35, 65)

PROJECT_DIR = Path(__file__).resolve().parent
SPLITS_CSV = PROJECT_DIR / "splits.csv"
SYNTH_ROOT = PROJECT_DIR / "data" / "synthetic"
LOWRES_DRONES_DIR = SYNTH_ROOT / "lowres_drones"
HIGHRES_BIRDS_DIR = SYNTH_ROOT / "highres_birds"
MANIFEST_CSV = SYNTH_ROOT / "lowres_drones_manifest.csv"


def select_balanced_train_drones(
    train_drones: pd.DataFrame,
    num_samples: int,
    rng: random.Random,
) -> list[dict]:
    """Yüksek çözünürlüklü (w >= MIN_ORIG_WIDTH) train drone'larını farklı group_id'lerden dengeli seçer."""
    group_buckets: dict[str, list[dict]] = defaultdict(list)

    for _, row in train_drones.iterrows():
        rel_path = row["filepath"]
        full_path = PROJECT_DIR / rel_path
        with Image.open(full_path) as im:
            w, h = im.size
        if w >= MIN_ORIG_WIDTH:
            group_buckets[row["group_id"]].append(
                {
                    "filepath": rel_path,
                    "group_id": row["group_id"],
                    "orig_w": w,
                    "orig_h": h,
                }
            )

    total_candidates = sum(len(v) for v in group_buckets.values())
    if total_candidates < num_samples:
        raise RuntimeError(
            f"Yeterli yüksek çözünürlüklü train drone bulunamadı: "
            f"istenen={num_samples}, mevcut={total_candidates}"
        )

    # Deterministik sıralama + SEED ile karıştırma
    group_ids = sorted(group_buckets.keys())
    rng.shuffle(group_ids)
    for gid in group_ids:
        group_buckets[gid].sort(key=lambda x: x["filepath"])
        rng.shuffle(group_buckets[gid])

    # Round-robin seçim: her benzersiz gruptan 1 örnek almadan 2. örneğe geçmez
    selected: list[dict] = []
    round_idx = 0
    while len(selected) < num_samples:
        added_this_round = 0
        for gid in group_ids:
            bucket = group_buckets[gid]
            if round_idx < len(bucket):
                selected.append(bucket[round_idx])
                added_this_round += 1
                if len(selected) >= num_samples:
                    break
        if added_this_round == 0:
            break
        round_idx += 1

    return selected


def degrade_and_save(item: dict, out_path: Path, rng: random.Random) -> dict:
    """OpenCV INTER_AREA + %50 GaussianBlur(3x3, sigma 0.5-1.0) + JPEG quality 35-65."""
    src_path = PROJECT_DIR / item["filepath"]
    with Image.open(src_path) as im:
        rgb = im.convert("RGB")
        arr = np.array(rgb)

    orig_h, orig_w = arr.shape[:2]
    new_w = rng.randint(TARGET_WIDTH_RANGE[0], TARGET_WIDTH_RANGE[1])
    new_h = max(1, round(orig_h * (new_w / orig_w)))

    resized = cv2.resize(arr, (new_w, new_h), interpolation=cv2.INTER_AREA)

    apply_blur = rng.random() < BLUR_PROB
    sigma = 0.0
    if apply_blur:
        sigma = round(rng.uniform(BLUR_SIGMA_RANGE[0], BLUR_SIGMA_RANGE[1]), 3)
        resized = cv2.GaussianBlur(resized, (3, 3), sigmaX=sigma, sigmaY=sigma)

    quality = rng.randint(JPEG_QUALITY_RANGE[0], JPEG_QUALITY_RANGE[1])
    Image.fromarray(resized).save(out_path, format="JPEG", quality=quality, optimize=True)

    return {
        "output_filepath": out_path.relative_to(PROJECT_DIR).as_posix(),
        "source_filepath": item["filepath"],
        "source_group_id": item["group_id"],
        "orig_size": f"{orig_w}x{orig_h}",
        "new_size": f"{new_w}x{new_h}",
        "blurred": apply_blur,
        "blur_sigma": sigma if apply_blur else "",
        "jpeg_quality": quality,
    }


def main() -> None:
    rng = random.Random(SEED)

    # Klasörleri hazırla (highres_birds de oluşturulsun)
    LOWRES_DRONES_DIR.mkdir(parents=True, exist_ok=True)
    HIGHRES_BIRDS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(SPLITS_CSV)
    train_df = df[df["split"] == "train"]
    val_groups = set(df[df["split"] == "val"]["group_id"])
    test_groups = set(df[df["split"] == "test"]["group_id"])

    train_drones = train_df[train_df["label"] == "drone"].reset_index(drop=True)
    selected = select_balanced_train_drones(train_drones, NUM_SAMPLES, rng)

    # Veri sızıntısı güvenliği: seçilen hiçbir group_id Val veya Test'te olamaz
    selected_groups = {item["group_id"] for item in selected}
    assert selected_groups.isdisjoint(val_groups), "SIZINTI HATASI: Seçilen drone Val grubunda!"
    assert selected_groups.isdisjoint(test_groups), "SIZINTI HATASI: Seçilen drone Test grubunda!"

    # Tekrar çalıştırmalarda birikme olmaması için önceki üretimleri temizle
    for old_file in LOWRES_DRONES_DIR.glob("lowres_drone_*.jpg"):
        old_file.unlink()

    manifest_rows: list[dict] = []
    widths: list[int] = []
    qualities: list[int] = []
    blur_count = 0

    for idx, item in enumerate(selected, start=1):
        out_path = LOWRES_DRONES_DIR / f"lowres_drone_{idx:04d}.jpg"
        meta = degrade_and_save(item, out_path, rng)
        manifest_rows.append(meta)
        widths.append(int(meta["new_size"].split("x")[0]))
        qualities.append(int(meta["jpeg_quality"]))
        if meta["blurred"]:
            blur_count += 1

    fieldnames = [
        "output_filepath",
        "source_filepath",
        "source_group_id",
        "orig_size",
        "new_size",
        "blurred",
        "blur_sigma",
        "jpeg_quality",
    ]
    with MANIFEST_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(manifest_rows)

    print("=" * 72)
    print("ADIM 1 TAMAMLANDI: DÜŞÜK ÇÖZÜNÜRLÜKLÜ SENTETİK DRONE ÜRETİMİ")
    print("=" * 72)
    print(f"SEED                     : {SEED}")
    print(f"Üretilen Görsel Sayısı   : {len(manifest_rows)}")
    print(f"Benzersiz Kaynak Grup    : {len(selected_groups)} (tümü yalnızca Train)")
    print(f"Genişlik Aralığı (px)    : {min(widths)} .. {max(widths)} (hedef: {TARGET_WIDTH_RANGE})")
    print(f"GaussianBlur Uygulanan   : {blur_count} / {len(manifest_rows)} ({100.0 * blur_count / len(manifest_rows):.1f}%)")
    print(f"JPEG Kalite Aralığı      : {min(qualities)} .. {max(qualities)} (hedef: {JPEG_QUALITY_RANGE})")
    print(f"Çıktı Klasörü            : {LOWRES_DRONES_DIR.relative_to(PROJECT_DIR).as_posix()}/")
    print(f"Manifest CSV             : {MANIFEST_CSV.relative_to(PROJECT_DIR).as_posix()}")
    print(f"Yüksek Çöz. Kuş Klasörü  : {HIGHRES_BIRDS_DIR.relative_to(PROJECT_DIR).as_posix()}/ (hazır)")
    print("[OK] Assert doğrulaması geçti: Val ve Test setleriyle sıfır group_id kesişimi.")
    print("=" * 72)


if __name__ == "__main__":
    main()
