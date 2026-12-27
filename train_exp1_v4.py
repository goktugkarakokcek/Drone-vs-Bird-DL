"""
Adım 2 & 3: Sentetik Veri + Subsampling + Güvenli Augmentation ile exp1_v4 Eğitimi

Kurallar:
- Mevcut splits.csv, exp1, exp1_v2, exp1_v3 ve exp2 dosyalarına KESİNLİKLE dokunmaz.
- Sentetik görseller (lowres_drones + highres_birds) YALNIZCA Train setine eklenir.
- Orijinal Val (n=614) ve Test (n=616) setleri birebir aynı kalır.
- Train içinde drone_g00421 (606 kare) deterministik SEED=42 ile en fazla 200 kareye indirilir.
- data/synthetic/highres_birds/ boşsa uyarı verip durur.
- Mimari: DeepCustomCNN (4 çift-conv blok, 3->32->64->128->256, Dropout=0.3, Softmax YOK).
- Güvenli Train Augmentation (RandomResizedCrop YOK):
    Resize(224,224), RandomHorizontalFlip(0.5), RandomRotation(10), ColorJitter(0.15, 0.15)
- AdamW(lr=1e-3, wd=1e-4), CosineAnnealingLR(T_max=40, eta_min=1e-6), max_epochs=40,
  Early Stopping (val_loss, patience=8).

Kullanım:
    python train_exp1_v4.py
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from train_deep_cnn import DeepCustomCNN, count_trainable_params

SEED = 42
IMAGE_SIZE = 224
BATCH_SIZE = 32
MAX_EPOCHS = 40
PATIENCE = 8

LR = 1e-3
WEIGHT_DECAY = 1e-4
ETA_MIN = 1e-6

SUBSAMPLE_GROUP_ID = "drone_g00421"
SUBSAMPLE_MAX_FRAMES = 200

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

PROJECT_DIR = Path(__file__).resolve().parent
SPLITS_CSV = PROJECT_DIR / "splits.csv"
LOWRES_DRONES_DIR = PROJECT_DIR / "data" / "synthetic" / "lowres_drones"
HIGHRES_BIRDS_DIR = PROJECT_DIR / "data" / "synthetic" / "highres_birds"
ORIG_SUMMARY_JSON = PROJECT_DIR / "outputs" / "results_summary.json"
DEEP_SUMMARY_JSON = PROJECT_DIR / "outputs" / "deep_cnn" / "deep_cnn_results.json"
OUT_DIR = PROJECT_DIR / "outputs" / "exp1_v4"


class Logger:
    def __init__(self, log_path: Path) -> None:
        self.log_path = log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_path.write_text("", encoding="utf-8")

    def log(self, message: str = "") -> None:
        print(message, flush=True)
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(message + "\n")


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


class PathImageDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        project_dir: Path,
        label_to_idx: dict[str, int],
        transform=None,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.project_dir = project_dir
        self.label_to_idx = label_to_idx
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        rel_path = row["filepath"]
        img_path = self.project_dir / rel_path
        with Image.open(img_path) as img:
            img_rgb = img.convert("RGB")
        tensor = self.transform(img_rgb) if self.transform is not None else transforms.ToTensor()(img_rgb)
        label_idx = self.label_to_idx[row["label"]]
        return tensor, label_idx, rel_path


def scan_synthetic_folder(folder: Path, label: str, source_tag: str) -> tuple[list[dict], list[str]]:
    if not folder.is_dir():
        return [], []
    files = sorted(
        p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS
    )
    rows: list[dict] = []
    corrupt: list[str] = []
    for p in files:
        rel = p.relative_to(PROJECT_DIR).as_posix()
        try:
            with Image.open(p) as im:
                im.load()
            rows.append(
                {
                    "filepath": rel,
                    "label": label,
                    "group_id": f"{source_tag}_{p.stem}",
                    "split": "train",
                    "source": source_tag,
                }
            )
        except Exception as exc:
            corrupt.append(f"{rel} ({exc})")
    return rows, corrupt


def prepare_exp1_v4_train_df(orig_train_df: pd.DataFrame, logger: Logger) -> tuple[pd.DataFrame, dict]:
    """
    Adım 2:
    1) drone_g00421 grubunu deterministik SEED=42 ile en fazla 200 kareye düşür.
    2) data/synthetic/lowres_drones/ (drone) ve data/synthetic/highres_birds/ (bird) ekle.
    """
    # Önce sentetik klasörleri kontrol et (boşsa eğitim başlamadan dur)
    highres_bird_rows, bird_corrupt = scan_synthetic_folder(
        HIGHRES_BIRDS_DIR, label="bird", source_tag="synth_highres_bird"
    )
    if not highres_bird_rows:
        HIGHRES_BIRDS_DIR.mkdir(parents=True, exist_ok=True)
        print(
            "\n[UYARI] 'data/synthetic/highres_birds/' klasörü boş veya geçerli görsel bulunamadı!\n"
            "Lütfen yüksek çözünürlüklü sentetik kuş (FLUX) görsellerini\n"
            f"  {HIGHRES_BIRDS_DIR}\n"
            "klasörüne ekledikten sonra 'train_exp1_v4.py' scriptini tekrar çalıştırın.\n"
        )
        sys.exit(1)

    lowres_drone_rows, drone_corrupt = scan_synthetic_folder(
        LOWRES_DRONES_DIR, label="drone", source_tag="synth_lowres_drone"
    )
    if not lowres_drone_rows:
        print(
            "\n[UYARI] 'data/synthetic/lowres_drones/' klasörü boş!\n"
            "Lütfen önce 'python generate_lowres_drones.py' scriptini çalıştırın.\n"
        )
        sys.exit(1)

    for bad in bird_corrupt + drone_corrupt:
        logger.log(f"[UYARI] Bozuk sentetik dosya atlandı: {bad}")

    # Orijinal Train'de drone_g00421 subsampling (diğer gruplara dokunma)
    base_df = orig_train_df.copy()
    base_df["source"] = "original_train"

    mask_big = base_df["group_id"] == SUBSAMPLE_GROUP_ID
    big_group_df = base_df[mask_big].sort_values("filepath").reset_index(drop=True)
    other_df = base_df[~mask_big].reset_index(drop=True)

    orig_big_count = len(big_group_df)
    if orig_big_count > SUBSAMPLE_MAX_FRAMES:
        rng = random.Random(SEED)
        chosen_indices = sorted(rng.sample(range(orig_big_count), SUBSAMPLE_MAX_FRAMES))
        big_group_sub = big_group_df.iloc[chosen_indices].reset_index(drop=True)
    else:
        big_group_sub = big_group_df

    subsampled_orig_df = pd.concat([other_df, big_group_sub], ignore_index=True)
    synth_df = pd.DataFrame(lowres_drone_rows + highres_bird_rows)
    final_train_df = pd.concat([subsampled_orig_df, synth_df], ignore_index=True)

    orig_counts = orig_train_df["label"].value_counts().to_dict()
    sub_counts = subsampled_orig_df["label"].value_counts().to_dict()
    final_counts = final_train_df["label"].value_counts().to_dict()

    stats = {
        "orig_train_total": len(orig_train_df),
        "orig_train_by_class": {k: int(v) for k, v in orig_counts.items()},
        "subsampled_group_id": SUBSAMPLE_GROUP_ID,
        "subsampled_group_before": int(orig_big_count),
        "subsampled_group_after": int(len(big_group_sub)),
        "after_subsampling_total": len(subsampled_orig_df),
        "after_subsampling_by_class": {k: int(v) for k, v in sub_counts.items()},
        "added_lowres_drones": len(lowres_drone_rows),
        "added_highres_birds": len(highres_bird_rows),
        "final_train_total": len(final_train_df),
        "final_train_by_class": {k: int(v) for k, v in final_counts.items()},
    }

    logger.log("\n--- Adım 2: Yeni exp1_v4 Train Seti Hazırlığı ---")
    logger.log(
        f"  1) Orijinal Train             : n={len(orig_train_df)} "
        f"(bird={orig_counts.get('bird', 0)}, drone={orig_counts.get('drone', 0)})"
    )
    logger.log(
        f"  2) {SUBSAMPLE_GROUP_ID} subsampling : {orig_big_count} -> {len(big_group_sub)} kare "
        f"(Train: n={len(subsampled_orig_df)}, bird={sub_counts.get('bird', 0)}, drone={sub_counts.get('drone', 0)})"
    )
    logger.log(f"  3) + lowres_drones (sentetik) : +{len(lowres_drone_rows)} drone")
    logger.log(f"  4) + highres_birds (sentetik) : +{len(highres_bird_rows)} bird")
    fb = final_counts.get("bird", 0)
    fd = final_counts.get("drone", 0)
    ft = len(final_train_df)
    logger.log(
        f"  => YENİ TRAIN TOPLAM          : n={ft} | "
        f"bird={fb} ({100.0 * fb / ft:.2f}%) | drone={fd} ({100.0 * fd / ft:.2f}%)"
    )

    return final_train_df, stats


def get_transforms() -> tuple[transforms.Compose, transforms.Compose]:
    """Güvenli Train Augmentation (RandomResizedCrop YOK) ve temiz Val/Test transform'u."""
    train_tf = transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.15, contrast=0.15),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    eval_tf = transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return train_tf, eval_tf


def create_dataloader(
    df: pd.DataFrame,
    label_to_idx: dict[str, int],
    transform,
    shuffle: bool,
    device: torch.device,
    num_workers: int,
) -> DataLoader:
    dataset = PathImageDataset(df, PROJECT_DIR, label_to_idx, transform=transform)
    generator = torch.Generator()
    generator.manual_seed(SEED)
    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
        worker_init_fn=seed_worker if num_workers > 0 else None,
        generator=generator if shuffle else None,
    )


def run_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, float]:
    is_train = optimizer is not None
    model.train() if is_train else model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for images, labels, _ in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if is_train:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            if is_train:
                loss.backward()
                optimizer.step()

            bs = labels.size(0)
            running_loss += loss.item() * bs
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += bs
    return running_loss / total, correct / total


def evaluate_on_test(
    model: nn.Module,
    checkpoint_path: Path,
    test_loader: DataLoader,
    device: torch.device,
    class_names: list[str],
) -> dict:
    model = model.to(device)
    state_dict = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()

    all_targets, all_preds, all_confs, all_paths = [], [], [], []
    with torch.no_grad():
        for images, labels, paths in test_loader:
            images = images.to(device, non_blocking=True)
            logits = model(images)
            probs = torch.softmax(logits, dim=1)
            confs, preds = probs.max(dim=1)
            all_targets.extend(labels.cpu().tolist())
            all_preds.extend(preds.cpu().tolist())
            all_confs.extend(confs.cpu().tolist())
            all_paths.extend(list(paths))

    acc = accuracy_score(all_targets, all_preds)
    prec_m, rec_m, f1_m, _ = precision_recall_fscore_support(
        all_targets, all_preds, average="macro", zero_division=0
    )
    prec_w, rec_w, f1_w, _ = precision_recall_fscore_support(
        all_targets, all_preds, average="weighted", zero_division=0
    )
    prec_c, rec_c, f1_c, sup_c = precision_recall_fscore_support(
        all_targets, all_preds, average=None, zero_division=0
    )
    cm = confusion_matrix(all_targets, all_preds, labels=list(range(len(class_names))))
    report = classification_report(
        all_targets, all_preds, target_names=class_names, digits=4, zero_division=0
    )

    errors = []
    for p, yt, yp, cf in zip(all_paths, all_targets, all_preds, all_confs):
        if yt != yp:
            errors.append(
                {
                    "filepath": p,
                    "true_label": class_names[yt],
                    "pred_label": class_names[yp],
                    "confidence": float(cf),
                }
            )
    errors.sort(key=lambda x: x["confidence"], reverse=True)

    return {
        "accuracy": float(acc),
        "precision_macro": float(prec_m),
        "recall_macro": float(rec_m),
        "f1_macro": float(f1_m),
        "precision_weighted": float(prec_w),
        "recall_weighted": float(rec_w),
        "f1_weighted": float(f1_w),
        "per_class": {
            cls: {
                "precision": float(prec_c[i]),
                "recall": float(rec_c[i]),
                "f1_score": float(f1_c[i]),
                "support": int(sup_c[i]),
            }
            for i, cls in enumerate(class_names)
        },
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
        "num_errors": len(errors),
        "top6_errors": errors[:6],
    }


def plot_curves(history: dict, best_epoch: int, title: str, save_path: Path) -> None:
    epochs = list(range(1, len(history["train_loss"]) + 1))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=150)

    axes[0].plot(epochs, history["train_loss"], marker="o", linewidth=2, markersize=4, label="Train Loss")
    axes[0].plot(epochs, history["val_loss"], marker="s", linewidth=2, markersize=4, label="Val Loss")
    axes[0].axvline(best_epoch, color="gray", linestyle="--", alpha=0.8, label=f"Best Epoch ({best_epoch})")
    axes[0].set_title(f"{title} - Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("CrossEntropy Loss")
    step = 1 if len(epochs) <= 15 else 2
    axes[0].set_xticks(epochs[::step])
    axes[0].grid(True, linestyle=":", alpha=0.6)
    axes[0].legend()

    axes[1].plot(epochs, [a * 100.0 for a in history["train_acc"]], marker="o", linewidth=2, markersize=4, label="Train Acc")
    axes[1].plot(epochs, [a * 100.0 for a in history["val_acc"]], marker="s", linewidth=2, markersize=4, label="Val Acc")
    axes[1].axvline(best_epoch, color="gray", linestyle="--", alpha=0.8, label=f"Best Epoch ({best_epoch})")
    axes[1].set_title(f"{title} - Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_xticks(epochs[::step])
    axes[1].set_ylim(0, 102)
    axes[1].grid(True, linestyle=":", alpha=0.6)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(cm_list: list[list[int]], class_names: list[str], title: str, save_path: Path) -> None:
    cm = np.array(cm_list, dtype=int)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_pct = np.divide(cm * 100.0, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0)

    fig, ax = plt.subplots(figsize=(5.5, 4.8), dpi=150)
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        title=title,
        ylabel="Gerçek Etiket",
        xlabel="Tahmin Edilen Etiket",
    )

    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "white" if cm[i, j] > thresh else "black"
            ax.text(
                j, i, f"{cm[i, j]}\n({cm_pct[i, j]:.1f}%)",
                ha="center", va="center", color=color, fontsize=11, fontweight="bold",
            )

    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def save_comparison_summary(v4_row: dict, logger: Logger) -> None:
    rows: list[dict] = []
    if ORIG_SUMMARY_JSON.is_file():
        with ORIG_SUMMARY_JSON.open("r", encoding="utf-8") as f:
            orig = json.load(f)
        e1 = orig["experiments"]["exp1_custom_cnn"]
        tm1 = e1["test_metrics"]
        rows.append(
            {
                "experiment": "exp1 (Orijinal 3-Blok CNN)",
                "trainable_params": 93954,
                "best_epoch": f"{e1['best_epoch']}/{e1['epochs_run']}",
                "test_accuracy_pct": round(tm1["accuracy"] * 100.0, 2),
                "macro_precision_pct": round(tm1["precision_macro"] * 100.0, 2),
                "macro_recall_pct": round(tm1["recall_macro"] * 100.0, 2),
                "macro_f1_pct": round(tm1["f1_macro"] * 100.0, 2),
                "num_errors": tm1["num_errors"],
                "train_time_sec": round(e1["train_time_sec"], 2),
            }
        )

    if DEEP_SUMMARY_JSON.is_file():
        with DEEP_SUMMARY_JSON.open("r", encoding="utf-8") as f:
            deep = json.load(f)
        for key, label in (
            ("exp1_v2", "exp1_v2 (DeepCNN + Cosine)"),
            ("exp1_v3", "exp1_v3 (DeepCNN + CropAug)"),
        ):
            item = deep["experiments"][key]
            tm = item["test_metrics"]
            rows.append(
                {
                    "experiment": label,
                    "trainable_params": item["trainable_params"],
                    "best_epoch": f"{item['best_epoch']}/{item['epochs_run']}",
                    "test_accuracy_pct": round(tm["accuracy"] * 100.0, 2),
                    "macro_precision_pct": round(tm["precision_macro"] * 100.0, 2),
                    "macro_recall_pct": round(tm["recall_macro"] * 100.0, 2),
                    "macro_f1_pct": round(tm["f1_macro"] * 100.0, 2),
                    "num_errors": tm["num_errors"],
                    "train_time_sec": round(item["train_time_sec"], 2),
                }
            )

    rows.append(v4_row)

    if ORIG_SUMMARY_JSON.is_file():
        with ORIG_SUMMARY_JSON.open("r", encoding="utf-8") as f:
            orig = json.load(f)
        e2 = orig["experiments"]["exp2_resnet18_aug"]
        tm2 = e2["test_metrics"]
        rows.append(
            {
                "experiment": "exp2 (ResNet18 + Aug)",
                "trainable_params": 11177538,
                "best_epoch": f"{e2['best_epoch']}/{e2['epochs_run']}",
                "test_accuracy_pct": round(tm2["accuracy"] * 100.0, 2),
                "macro_precision_pct": round(tm2["precision_macro"] * 100.0, 2),
                "macro_recall_pct": round(tm2["recall_macro"] * 100.0, 2),
                "macro_f1_pct": round(tm2["f1_macro"] * 100.0, 2),
                "num_errors": tm2["num_errors"],
                "train_time_sec": round(e2["train_time_sec"], 2),
            }
        )

    csv_path = OUT_DIR / "exp1_v4_comparison.csv"
    md_path = OUT_DIR / "exp1_v4_comparison.md"
    fieldnames = [
        "experiment", "trainable_params", "best_epoch",
        "test_accuracy_pct", "macro_precision_pct", "macro_recall_pct",
        "macro_f1_pct", "num_errors", "train_time_sec",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    md_lines = [
        "# Deney Karşılaştırması — exp1_v4 Dahil (Orijinal Test Seti, n = 616)",
        "",
        "| Deney | Parametre | Best Epoch | Test Acc (%) | Macro Prec (%) | Macro Rec (%) | Macro F1 (%) | Hata | Süre (s) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        md_lines.append(
            f"| {r['experiment']} | {r['trainable_params']:,} | {r['best_epoch']} | "
            f"{r['test_accuracy_pct']:.2f}% | {r['macro_precision_pct']:.2f}% | "
            f"{r['macro_recall_pct']:.2f}% | {r['macro_f1_pct']:.2f}% | "
            f"{r['num_errors']} | {r['train_time_sec']:.2f} |"
        )
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    logger.log("\n" + "=" * 116)
    logger.log("TÜM DENEYLER KARŞILAŞTIRMA TABLOSU (ORİJİNAL TEST SETİ, n = 616)")
    logger.log("=" * 116)
    hdr = (
        f"{'Deney':<38} {'Parametre':>11} {'BestEp':>8} {'Acc (%)':>9} "
        f"{'Prec (%)':>10} {'Rec (%)':>9} {'F1 (%)':>9} {'Hata':>6} {'Süre (s)':>10}"
    )
    logger.log(hdr)
    logger.log("-" * len(hdr))
    for r in rows:
        logger.log(
            f"{r['experiment']:<38} {r['trainable_params']:>11,} {r['best_epoch']:>8} "
            f"{r['test_accuracy_pct']:>8.2f}% {r['macro_precision_pct']:>9.2f}% "
            f"{r['macro_recall_pct']:>8.2f}% {r['macro_f1_pct']:>8.2f}% "
            f"{r['num_errors']:>6d} {r['train_time_sec']:>10.2f}"
        )
    logger.log("=" * 116)


def main() -> None:
    parser = argparse.ArgumentParser(description="exp1_v4: Sentetik Veri + Subsampling + DeepCustomCNN")
    parser.add_argument("--num-workers", type=int, default=4, help="DataLoader num_workers (varsayılan: 4).")
    args = parser.parse_args()

    # splits.csv oku ve sızıntı olmadığını doğrula
    df = pd.read_csv(SPLITS_CSV)
    orig_train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    assert set(orig_train_df["group_id"]).isdisjoint(set(val_df["group_id"])), "Train-Val sızıntısı!"
    assert set(orig_train_df["group_id"]).isdisjoint(set(test_df["group_id"])), "Train-Test sızıntısı!"
    assert set(val_df["group_id"]).isdisjoint(set(test_df["group_id"])), "Val-Test sızıntısı!"

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    logger = Logger(OUT_DIR / "train_exp1_v4.log")

    # Adım 2: Yeni Train seti (highres_birds boşsa burada uyarı verip durur)
    train_df, train_prep_stats = prepare_exp1_v4_train_df(orig_train_df, logger)

    set_seed(SEED)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU bulunamadı! Bu script GPU ile çalıştırılmak üzere tasarlandı.")
    device = torch.device("cuda")

    class_names = sorted(df["label"].unique().tolist())
    label_to_idx = {cls: i for i, cls in enumerate(class_names)}

    model = DeepCustomCNN(num_classes=len(class_names), dropout=0.3).to(device)
    deep_params = count_trainable_params(model)

    logger.log(f"\nKullanılan Cihaz       : {device} ({torch.cuda.get_device_name(0)})")
    logger.log(f"PyTorch / CUDA         : {torch.__version__} / {torch.version.cuda}")
    logger.log(f"SEED / Batch / Workers : {SEED} / {BATCH_SIZE} / {args.num_workers}")
    logger.log(f"Model                  : DeepCustomCNN (3->32->64->128->256, Dropout=0.3)")
    logger.log(f"Eğitilebilir Parametre : {deep_params:,}")
    logger.log("Train Augmentation     : Resize(224), HFlip(0.5), Rot(10), ColorJitter(0.15, 0.15) [RandomResizedCrop YOK]")
    logger.log(f"Optimizer / Scheduler  : AdamW(lr={LR}, wd={WEIGHT_DECAY}) + CosineAnnealingLR(T_max={MAX_EPOCHS}, eta_min={ETA_MIN})")
    logger.log(f"Loss / Early Stopping  : CrossEntropyLoss | val_loss patience={PATIENCE}, max_epochs={MAX_EPOCHS}")
    logger.log(f"Orijinal Val / Test    : Val={len(val_df)} (değişmedi), Test={len(test_df)} (değişmedi)")

    train_tf, eval_tf = get_transforms()
    train_loader = create_dataloader(train_df, label_to_idx, train_tf, shuffle=True, device=device, num_workers=args.num_workers)
    val_loader = create_dataloader(val_df, label_to_idx, eval_tf, shuffle=False, device=device, num_workers=args.num_workers)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MAX_EPOCHS, eta_min=ETA_MIN)

    ckpt_path = OUT_DIR / "exp1_v4_best.pt"
    hist_csv_path = OUT_DIR / "exp1_v4_history.csv"

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [], "lr": []}
    history_rows: list[dict] = []
    best_val_loss = float("inf")
    best_val_acc = 0.0
    best_epoch = 0
    no_improve = 0

    logger.log("\n" + "=" * 78)
    logger.log("BAŞLIYOR: exp1_v4 (DeepCustomCNN + Sentetik Veri + Subsampling + Güvenli Aug)")
    logger.log("=" * 78)

    torch.cuda.synchronize()
    start_time = time.perf_counter()

    for epoch in range(1, MAX_EPOCHS + 1):
        current_lr = optimizer.param_groups[0]["lr"]
        ep_start = time.perf_counter()

        tr_loss, tr_acc = run_one_epoch(model, train_loader, criterion, device, optimizer=optimizer)
        va_loss, va_acc = run_one_epoch(model, val_loader, criterion, device, optimizer=None)
        scheduler.step()
        ep_time = time.perf_counter() - ep_start

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(va_acc)
        history["lr"].append(current_lr)

        history_rows.append(
            {
                "epoch": epoch,
                "train_loss": round(tr_loss, 6),
                "val_loss": round(va_loss, 6),
                "train_acc": round(tr_acc, 6),
                "val_acc": round(va_acc, 6),
                "lr": round(current_lr, 8),
            }
        )

        if va_loss < best_val_loss:
            best_val_loss = va_loss
            best_val_acc = va_acc
            best_epoch = epoch
            no_improve = 0
            torch.save(model.state_dict(), ckpt_path)
            marker = " *"
        else:
            no_improve += 1
            marker = ""

        logger.log(
            f"Epoch {epoch:02d}/{MAX_EPOCHS:02d} ({ep_time:5.1f}s) | LR: {current_lr:.6f} | "
            f"Train Loss: {tr_loss:.4f}, Acc: {tr_acc * 100:6.2f}% | "
            f"Val Loss: {va_loss:.4f}, Acc: {va_acc * 100:6.2f}%{marker}"
        )

        if no_improve >= PATIENCE:
            logger.log(
                f"Early Stopping tetiklendi (patience={PATIENCE}, val_loss). "
                f"En iyi epoch: {best_epoch} (Val Loss: {best_val_loss:.4f})"
            )
            break

    torch.cuda.synchronize()
    total_train_time = time.perf_counter() - start_time

    with hist_csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "val_loss", "train_acc", "val_acc", "lr"])
        w.writeheader()
        w.writerows(history_rows)

    plot_curves(
        history,
        best_epoch,
        title="Deney exp1_v4: DeepCustomCNN + Sentetik Veri",
        save_path=OUT_DIR / "exp1_v4_curves.png",
    )

    # Final değerlendirme: Orijinal Test setinde (n=616) BİR KEZ
    logger.log("\n" + "=" * 78)
    logger.log("FİNAL DEĞERLENDİRME: exp1_v4_best.pt İLE ORİJİNAL TEST SETİ (n = 616)")
    logger.log("=" * 78)
    test_loader = create_dataloader(test_df, label_to_idx, eval_tf, shuffle=False, device=device, num_workers=args.num_workers)
    test_res = evaluate_on_test(
        DeepCustomCNN(num_classes=len(class_names), dropout=0.3),
        ckpt_path,
        test_loader,
        device,
        class_names,
    )
    logger.log(test_res["classification_report"])

    plot_confusion_matrix(
        test_res["confusion_matrix"],
        class_names,
        title="Deney exp1_v4 (DeepCNN + Sentetik) - Test Confusion Matrix",
        save_path=OUT_DIR / "exp1_v4_cm.png",
    )

    payload = {
        "seed": SEED,
        "device": torch.cuda.get_device_name(0),
        "classes": class_names,
        "trainable_params": deep_params,
        "train_data_preparation": train_prep_stats,
        "protocol": {
            "image_size": IMAGE_SIZE,
            "batch_size": BATCH_SIZE,
            "augmentation": "Train-only: Resize(224), HFlip(0.5), Rot(10), ColorJitter(0.15, 0.15)",
            "optimizer": f"AdamW(lr={LR}, weight_decay={WEIGHT_DECAY})",
            "scheduler": f"CosineAnnealingLR(T_max={MAX_EPOCHS}, eta_min={ETA_MIN})",
            "loss": "CrossEntropyLoss",
            "max_epochs": MAX_EPOCHS,
            "early_stopping_patience": PATIENCE,
            "early_stopping_metric": "val_loss",
        },
        "best_epoch": best_epoch,
        "epochs_run": len(history_rows),
        "best_val_loss": round(best_val_loss, 6),
        "best_val_acc": round(best_val_acc, 6),
        "train_time_sec": round(total_train_time, 2),
        "history": history_rows,
        "test_metrics": {
            "accuracy": round(test_res["accuracy"], 6),
            "precision_macro": round(test_res["precision_macro"], 6),
            "recall_macro": round(test_res["recall_macro"], 6),
            "f1_macro": round(test_res["f1_macro"], 6),
            "precision_weighted": round(test_res["precision_weighted"], 6),
            "recall_weighted": round(test_res["recall_weighted"], 6),
            "f1_weighted": round(test_res["f1_weighted"], 6),
            "per_class": test_res["per_class"],
            "confusion_matrix": test_res["confusion_matrix"],
            "num_errors": test_res["num_errors"],
            "top6_errors": test_res["top6_errors"],
        },
    }
    with (OUT_DIR / "exp1_v4_results.json").open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    v4_row = {
        "experiment": "exp1_v4 (DeepCNN + Sentetik + SafeAug)",
        "trainable_params": deep_params,
        "best_epoch": f"{best_epoch}/{len(history_rows)}",
        "test_accuracy_pct": round(test_res["accuracy"] * 100.0, 2),
        "macro_precision_pct": round(test_res["precision_macro"] * 100.0, 2),
        "macro_recall_pct": round(test_res["recall_macro"] * 100.0, 2),
        "macro_f1_pct": round(test_res["f1_macro"] * 100.0, 2),
        "num_errors": test_res["num_errors"],
        "train_time_sec": round(total_train_time, 2),
    }
    save_comparison_summary(v4_row, logger)
    logger.log(f"\nTüm exp1_v4 çıktıları kaydedildi: {OUT_DIR}")


if __name__ == "__main__":
    main()
