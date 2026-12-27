"""
Sıfırdan eğitilen geliştirilmiş Custom CNN (DeepCustomCNN) için iki kontrollü
ablasyon deneyi:
  - exp1_v2: DeepCustomCNN + AdamW + CosineAnnealingLR (Data Augmentation YOK)
  - exp1_v3: exp1_v2 + Sadece Train setinde Data Augmentation

Kesin kurallar:
  - Mevcut splits.csv, train_and_eval.py, outputs/exp1_*, outputs/exp2_* ve
    outputs/results_summary.json dosyalarına KESİNLİKLE dokunulmaz (sadece okunur).
  - Tüm yeni çıktılar outputs/deep_cnn/ klasörüne kaydedilir.
  - SEED=42, batch_size=32, input=(3, 224, 224), CrossEntropyLoss (Softmax YOK).
  - Eğitim ve model seçimi yalnızca val_loss üzerinden yapılır; test seti her
    deney için yalnızca en sonda en iyi ağırlıklarla BİR KEZ değerlendirilir.

Kullanım:
    python train_deep_cnn.py
"""

from __future__ import annotations

import argparse
import csv
import json
import random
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

SEED = 42
IMAGE_SIZE = 224
BATCH_SIZE = 32
MAX_EPOCHS = 35
PATIENCE = 7

LR = 1e-3
WEIGHT_DECAY = 1e-4
ETA_MIN = 1e-6

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

PROJECT_DIR = Path(__file__).resolve().parent
SPLITS_CSV = PROJECT_DIR / "splits.csv"
ORIG_SUMMARY_JSON = PROJECT_DIR / "outputs" / "results_summary.json"
OUT_DIR = PROJECT_DIR / "outputs" / "deep_cnn"


class Logger:
    """Hem terminale hem log dosyasına yazan basit loglayıcı."""

    def __init__(self, log_path: Path) -> None:
        self.log_path = log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_path.write_text("", encoding="utf-8")

    def log(self, message: str = "") -> None:
        print(message, flush=True)
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(message + "\n")


def set_seed(seed: int = SEED) -> None:
    """Tekrarlanabilirlik için random, numpy, torch ve CUDA seed'lerini sabitler."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_worker(worker_id: int) -> None:
    """DataLoader alt iş parçacıkları için deterministik seed ataması."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


class SplitImageDataset(Dataset):
    """splits.csv satırlarından görselleri RGB olarak yükleyen PyTorch Dataset."""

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
        if self.transform is not None:
            tensor = self.transform(img_rgb)
        else:
            tensor = transforms.ToTensor()(img_rgb)
        label_idx = self.label_to_idx[row["label"]]
        return tensor, label_idx, rel_path


def _conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    """VGG tarzı çift evrişim bloğu: [Conv(3x3, pad=1, bias=False) -> BN -> ReLU] x2 -> MaxPool(2)."""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(kernel_size=2, stride=2),
    )


class DeepCustomCNN(nn.Module):
    """
    Sıfırdan eğitilen 4 bloklu VGG tarzı Custom CNN:
      3 -> 32 -> 64 -> 128 -> 256
      + AdaptiveAvgPool2d((1, 1)) -> Flatten -> Dropout(0.3) -> Linear(256, 2)
    Not: CrossEntropyLoss kullanıldığı için çıkışta Softmax YOKTUR.
    """

    def __init__(self, num_classes: int = 2, dropout: float = 0.3) -> None:
        super().__init__()
        self.features = nn.Sequential(
            _conv_block(3, 32),
            _conv_block(32, 64),
            _conv_block(64, 128),
            _conv_block(128, 256),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


def count_trainable_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_transforms() -> tuple[transforms.Compose, transforms.Compose]:
    """Temel (aug yok) ve exp1_v3 Train-only Augmentation dönüşümlerini döndürür."""
    base_transform = transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )

    train_aug_transform = transforms.Compose(
        [
            transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return base_transform, train_aug_transform


def create_dataloader(
    df: pd.DataFrame,
    label_to_idx: dict[str, int],
    transform,
    shuffle: bool,
    device: torch.device,
    num_workers: int,
) -> DataLoader:
    dataset = SplitImageDataset(df, PROJECT_DIR, label_to_idx, transform=transform)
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
    """Tek bir eğitim veya doğrulama epoch'u çalıştırır ve (loss, accuracy) döndürür."""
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

            batch_size = labels.size(0)
            running_loss += loss.item() * batch_size
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += batch_size

    return running_loss / total, correct / total


def save_history_csv(history_rows: list[dict], csv_path: Path) -> None:
    fieldnames = ["epoch", "train_loss", "val_loss", "train_acc", "val_acc", "lr"]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in history_rows:
            writer.writerow(row)


def train_experiment(
    exp_id: str,
    exp_title: str,
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    checkpoint_path: Path,
    history_csv_path: Path,
    logger: Logger,
) -> dict:
    """Deneyi AdamW + CosineAnnealingLR + val_loss Early Stopping ile eğitir."""
    logger.log("\n" + "=" * 78)
    logger.log(f"BAŞLIYOR: {exp_title} ({exp_id})")
    logger.log("=" * 78)

    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=MAX_EPOCHS, eta_min=ETA_MIN
    )

    history_rows: list[dict] = []
    history = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
        "lr": [],
    }

    best_val_loss = float("inf")
    best_val_acc = 0.0
    best_epoch = 0
    no_improve_epochs = 0

    if device.type == "cuda":
        torch.cuda.synchronize()
    start_time = time.perf_counter()

    for epoch in range(1, MAX_EPOCHS + 1):
        current_lr = optimizer.param_groups[0]["lr"]
        ep_start = time.perf_counter()

        train_loss, train_acc = run_one_epoch(
            model, train_loader, criterion, device, optimizer=optimizer
        )
        val_loss, val_acc = run_one_epoch(
            model, val_loader, criterion, device, optimizer=None
        )
        scheduler.step()
        ep_time = time.perf_counter() - ep_start

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        history["lr"].append(current_lr)

        history_rows.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 6),
                "val_loss": round(val_loss, 6),
                "train_acc": round(train_acc, 6),
                "val_acc": round(val_acc, 6),
                "lr": round(current_lr, 8),
            }
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_acc = val_acc
            best_epoch = epoch
            no_improve_epochs = 0
            torch.save(model.state_dict(), checkpoint_path)
            marker = " *"
        else:
            no_improve_epochs += 1
            marker = ""

        logger.log(
            f"Epoch {epoch:02d}/{MAX_EPOCHS:02d} ({ep_time:5.1f}s) | LR: {current_lr:.6f} | "
            f"Train Loss: {train_loss:.4f}, Acc: {train_acc * 100:6.2f}% | "
            f"Val Loss: {val_loss:.4f}, Acc: {val_acc * 100:6.2f}%{marker}"
        )

        if no_improve_epochs >= PATIENCE:
            logger.log(
                f"Early Stopping tetiklendi (patience={PATIENCE}, val_loss). "
                f"En iyi epoch: {best_epoch} (Val Loss: {best_val_loss:.4f})"
            )
            break

    if device.type == "cuda":
        torch.cuda.synchronize()
    total_train_time = time.perf_counter() - start_time

    save_history_csv(history_rows, history_csv_path)
    logger.log(
        f"Tamamlandı: {exp_title} | Süre: {total_train_time:.2f}s | "
        f"En iyi epoch: {best_epoch} | En iyi Val Loss: {best_val_loss:.4f} | "
        f"Val Acc: {best_val_acc * 100:.2f}%"
    )

    return {
        "history": history,
        "history_rows": history_rows,
        "best_epoch": best_epoch,
        "epochs_run": len(history_rows),
        "best_val_loss": best_val_loss,
        "best_val_acc": best_val_acc,
        "train_time_sec": total_train_time,
        "checkpoint_path": str(checkpoint_path),
    }


def evaluate_on_test(
    model: nn.Module,
    checkpoint_path: Path,
    test_loader: DataLoader,
    device: torch.device,
    class_names: list[str],
) -> dict:
    """En düşük val_loss ağırlıklarını yükleyip TEST setini tek sefer değerlendirir."""
    model = model.to(device)
    state_dict = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()

    all_targets: list[int] = []
    all_preds: list[int] = []
    all_confs: list[float] = []
    all_paths: list[str] = []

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
    prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(
        all_targets, all_preds, average="macro", zero_division=0
    )
    prec_weighted, rec_weighted, f1_weighted, _ = precision_recall_fscore_support(
        all_targets, all_preds, average="weighted", zero_division=0
    )
    prec_cls, rec_cls, f1_cls, sup_cls = precision_recall_fscore_support(
        all_targets, all_preds, average=None, zero_division=0
    )
    cm = confusion_matrix(all_targets, all_preds, labels=list(range(len(class_names))))
    report = classification_report(
        all_targets, all_preds, target_names=class_names, digits=4, zero_division=0
    )

    errors = []
    for path, y_true, y_pred, conf in zip(all_paths, all_targets, all_preds, all_confs):
        if y_true != y_pred:
            errors.append(
                {
                    "filepath": path,
                    "true_label": class_names[y_true],
                    "pred_label": class_names[y_pred],
                    "confidence": float(conf),
                }
            )
    errors.sort(key=lambda x: x["confidence"], reverse=True)

    per_class = {
        cls_name: {
            "precision": float(prec_cls[i]),
            "recall": float(rec_cls[i]),
            "f1_score": float(f1_cls[i]),
            "support": int(sup_cls[i]),
        }
        for i, cls_name in enumerate(class_names)
    }

    return {
        "accuracy": float(acc),
        "precision_macro": float(prec_macro),
        "recall_macro": float(rec_macro),
        "f1_macro": float(f1_macro),
        "precision_weighted": float(prec_weighted),
        "recall_weighted": float(rec_weighted),
        "f1_weighted": float(f1_weighted),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
        "num_errors": len(errors),
        "top6_errors": errors[:6],
    }


def plot_curves(history: dict, best_epoch: int, title: str, save_path: Path) -> None:
    """Mevcut exp1 grafikleriyle aynı formatta Train vs Val Loss & Accuracy grafiği."""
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

    train_acc_pct = [a * 100.0 for a in history["train_acc"]]
    val_acc_pct = [a * 100.0 for a in history["val_acc"]]
    axes[1].plot(epochs, train_acc_pct, marker="o", linewidth=2, markersize=4, label="Train Acc")
    axes[1].plot(epochs, val_acc_pct, marker="s", linewidth=2, markersize=4, label="Val Acc")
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


def plot_confusion_matrix(
    cm_list: list[list[int]],
    class_names: list[str],
    title: str,
    save_path: Path,
) -> None:
    """Mevcut exp1 grafikleriyle aynı formatta Test Confusion Matrix görseli."""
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
                j,
                i,
                f"{cm[i, j]}\n({cm_pct[i, j]:.1f}%)",
                ha="center",
                va="center",
                color=color,
                fontsize=11,
                fontweight="bold",
            )

    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def load_original_exp1_row() -> dict:
    """Orijinal outputs/results_summary.json dosyasından exp1 sonucunu salt-okunur çeker."""
    with ORIG_SUMMARY_JSON.open("r", encoding="utf-8") as f:
        orig = json.load(f)
    e1 = orig["experiments"]["exp1_custom_cnn"]
    tm = e1["test_metrics"]
    return {
        "experiment": "exp1 (Orijinal 3-Blok CNN)",
        "trainable_params": 93954,
        "best_epoch": f"{e1['best_epoch']}/{e1['epochs_run']}",
        "test_accuracy_pct": round(tm["accuracy"] * 100.0, 2),
        "macro_precision_pct": round(tm["precision_macro"] * 100.0, 2),
        "macro_recall_pct": round(tm["recall_macro"] * 100.0, 2),
        "macro_f1_pct": round(tm["f1_macro"] * 100.0, 2),
        "num_errors": tm["num_errors"],
        "train_time_sec": round(e1["train_time_sec"], 2),
    }


def save_and_print_ablation_table(rows: list[dict], logger: Logger) -> None:
    """exp1, exp1_v2 ve exp1_v3 karşılaştırma tablosunu CSV, Markdown ve terminale yazar."""
    csv_path = OUT_DIR / "ablation_comparison.csv"
    md_path = OUT_DIR / "ablation_comparison.md"

    fieldnames = [
        "experiment",
        "trainable_params",
        "best_epoch",
        "test_accuracy_pct",
        "macro_precision_pct",
        "macro_recall_pct",
        "macro_f1_pct",
        "num_errors",
        "train_time_sec",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)

    md_lines = [
        "# Sıfırdan CNN Ablasyon Karşılaştırması (Test Seti, n = 616)",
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

    logger.log("\n" + "=" * 112)
    logger.log("SIFIRDAN CNN ABLASYON KARŞILAŞTIRMA TABLOSU (TEST SETİ, n = 616)")
    logger.log("=" * 112)
    header = (
        f"{'Deney':<34} {'Parametre':>11} {'BestEp':>8} {'Acc (%)':>9} "
        f"{'Prec (%)':>10} {'Rec (%)':>9} {'F1 (%)':>9} {'Hata':>6} {'Süre (s)':>10}"
    )
    logger.log(header)
    logger.log("-" * len(header))
    for r in rows:
        logger.log(
            f"{r['experiment']:<34} {r['trainable_params']:>11,} {r['best_epoch']:>8} "
            f"{r['test_accuracy_pct']:>8.2f}% {r['macro_precision_pct']:>9.2f}% "
            f"{r['macro_recall_pct']:>8.2f}% {r['macro_f1_pct']:>8.2f}% "
            f"{r['num_errors']:>6d} {r['train_time_sec']:>10.2f}"
        )
    logger.log("=" * 112)


def main() -> None:
    parser = argparse.ArgumentParser(description="DeepCustomCNN Ablasyon Deneyleri (exp1_v2 ve exp1_v3)")
    parser.add_argument(
        "--num-workers",
        type=int,
        default=4,
        help="DataLoader iş parçacığı sayısı (varsayılan: 4; sorun olursa 0 kullanılabilir).",
    )
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    logger = Logger(OUT_DIR / "train_deep_cnn.log")

    set_seed(SEED)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU bulunamadı! Bu script GPU ile çalıştırılmak üzere tasarlandı.")
    device = torch.device("cuda")

    # splits.csv salt-okunur yükle ve veri sızıntısı olmadığını doğrula
    df = pd.read_csv(SPLITS_CSV)
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    assert set(train_df["group_id"]).isdisjoint(set(val_df["group_id"])), "Train-Val group_id sızıntısı!"
    assert set(train_df["group_id"]).isdisjoint(set(test_df["group_id"])), "Train-Test group_id sızıntısı!"
    assert set(val_df["group_id"]).isdisjoint(set(test_df["group_id"])), "Val-Test group_id sızıntısı!"

    class_names = sorted(df["label"].unique().tolist())
    label_to_idx = {cls_name: idx for idx, cls_name in enumerate(class_names)}

    probe_model = DeepCustomCNN(num_classes=len(class_names), dropout=0.3)
    deep_params = count_trainable_params(probe_model)
    del probe_model

    logger.log(f"Kullanılan Cihaz       : {device} ({torch.cuda.get_device_name(0)})")
    logger.log(f"PyTorch / CUDA         : {torch.__version__} / {torch.version.cuda}")
    logger.log(f"SEED / Batch / Workers : {SEED} / {BATCH_SIZE} / {args.num_workers}")
    logger.log(f"Model                  : DeepCustomCNN (3->32->64->128->256, Dropout=0.3)")
    logger.log(f"Eğitilebilir Parametre : {deep_params:,}")
    logger.log(f"Optimizer / Scheduler  : AdamW(lr={LR}, wd={WEIGHT_DECAY}) + CosineAnnealingLR(T_max={MAX_EPOCHS}, eta_min={ETA_MIN})")
    logger.log(f"Loss / Early Stopping  : CrossEntropyLoss (standart, ağırlıksız) | val_loss patience={PATIENCE}, max_epochs={MAX_EPOCHS}")
    logger.log(f"Sınıf Haritası         : {label_to_idx}")

    # Sınıf dağılımını bozmadan logla
    logger.log("\n--- Split ve Sınıf Dağılımı (Salt-Okunur splits.csv) ---")
    for sp_name, sp_df in (("train", train_df), ("val", val_df), ("test", test_df)):
        counts = sp_df["label"].value_counts().to_dict()
        parts = ", ".join(
            f"{cls}: {counts.get(cls, 0)} ({100.0 * counts.get(cls, 0) / len(sp_df):.1f}%)"
            for cls in class_names
        )
        logger.log(f"  {sp_name:<5} (n={len(sp_df):4d}, grup={sp_df['group_id'].nunique():4d}) -> {parts}")

    base_tf, train_aug_tf = get_transforms()

    # =========================================================================
    # DENEY exp1_v2: DeepCustomCNN + AdamW + CosineAnnealingLR (Aug YOK)
    # =========================================================================
    set_seed(SEED)
    v2_train_loader = create_dataloader(
        train_df, label_to_idx, base_tf, shuffle=True, device=device, num_workers=args.num_workers
    )
    v2_val_loader = create_dataloader(
        val_df, label_to_idx, base_tf, shuffle=False, device=device, num_workers=args.num_workers
    )
    v2_model = DeepCustomCNN(num_classes=len(class_names), dropout=0.3)
    v2_ckpt = OUT_DIR / "exp1_v2_best.pt"
    v2_hist_csv = OUT_DIR / "exp1_v2_history.csv"

    v2_train_info = train_experiment(
        exp_id="exp1_v2",
        exp_title="DeepCustomCNN + AdamW + Cosine (Aug Yok)",
        model=v2_model,
        train_loader=v2_train_loader,
        val_loader=v2_val_loader,
        device=device,
        checkpoint_path=v2_ckpt,
        history_csv_path=v2_hist_csv,
        logger=logger,
    )
    plot_curves(
        v2_train_info["history"],
        v2_train_info["best_epoch"],
        title="Deney exp1_v2: DeepCustomCNN (Aug Yok)",
        save_path=OUT_DIR / "exp1_v2_curves.png",
    )

    # =========================================================================
    # DENEY exp1_v3: DeepCustomCNN + AdamW + CosineAnnealingLR + Train-only Aug
    # =========================================================================
    set_seed(SEED)
    v3_train_loader = create_dataloader(
        train_df, label_to_idx, train_aug_tf, shuffle=True, device=device, num_workers=args.num_workers
    )
    v3_val_loader = create_dataloader(
        val_df, label_to_idx, base_tf, shuffle=False, device=device, num_workers=args.num_workers
    )
    v3_model = DeepCustomCNN(num_classes=len(class_names), dropout=0.3)
    v3_ckpt = OUT_DIR / "exp1_v3_best.pt"
    v3_hist_csv = OUT_DIR / "exp1_v3_history.csv"

    v3_train_info = train_experiment(
        exp_id="exp1_v3",
        exp_title="DeepCustomCNN + AdamW + Cosine + Train Aug",
        model=v3_model,
        train_loader=v3_train_loader,
        val_loader=v3_val_loader,
        device=device,
        checkpoint_path=v3_ckpt,
        history_csv_path=v3_hist_csv,
        logger=logger,
    )
    plot_curves(
        v3_train_info["history"],
        v3_train_info["best_epoch"],
        title="Deney exp1_v3: DeepCustomCNN + Train Aug",
        save_path=OUT_DIR / "exp1_v3_curves.png",
    )

    # =========================================================================
    # FİNAL DEĞERLENDİRME: TEST SETİ (Her iki eğitim bittikten sonra BİR KEZ)
    # =========================================================================
    logger.log("\n" + "=" * 78)
    logger.log("FİNAL DEĞERLENDİRME: EN DÜŞÜK VAL_LOSS AĞIRLIKLARI İLE TEST SETİ")
    logger.log("=" * 78)
    test_loader = create_dataloader(
        test_df, label_to_idx, base_tf, shuffle=False, device=device, num_workers=args.num_workers
    )

    v2_test = evaluate_on_test(
        DeepCustomCNN(num_classes=len(class_names), dropout=0.3),
        v2_ckpt,
        test_loader,
        device,
        class_names,
    )
    logger.log("\n--- Deney exp1_v2 (DeepCustomCNN, Aug Yok) Test Classification Report ---")
    logger.log(v2_test["classification_report"])

    v3_test = evaluate_on_test(
        DeepCustomCNN(num_classes=len(class_names), dropout=0.3),
        v3_ckpt,
        test_loader,
        device,
        class_names,
    )
    logger.log("--- Deney exp1_v3 (DeepCustomCNN + Train Aug) Test Classification Report ---")
    logger.log(v3_test["classification_report"])

    plot_confusion_matrix(
        v2_test["confusion_matrix"],
        class_names,
        title="Deney exp1_v2 (DeepCustomCNN) - Test Confusion Matrix",
        save_path=OUT_DIR / "exp1_v2_cm.png",
    )
    plot_confusion_matrix(
        v3_test["confusion_matrix"],
        class_names,
        title="Deney exp1_v3 (DeepCustomCNN + Aug) - Test Confusion Matrix",
        save_path=OUT_DIR / "exp1_v3_cm.png",
    )

    # JSON özet kaydet
    results_payload = {
        "seed": SEED,
        "device": torch.cuda.get_device_name(0),
        "classes": class_names,
        "trainable_params": deep_params,
        "protocol": {
            "image_size": IMAGE_SIZE,
            "batch_size": BATCH_SIZE,
            "optimizer": f"AdamW(lr={LR}, weight_decay={WEIGHT_DECAY})",
            "scheduler": f"CosineAnnealingLR(T_max={MAX_EPOCHS}, eta_min={ETA_MIN})",
            "loss": "CrossEntropyLoss",
            "max_epochs": MAX_EPOCHS,
            "early_stopping_patience": PATIENCE,
            "early_stopping_metric": "val_loss",
        },
        "experiments": {
            "exp1_v2": {
                "name": "exp1_v2 (DeepCustomCNN + Cosine)",
                "augmentation": "None",
                "trainable_params": deep_params,
                "best_epoch": v2_train_info["best_epoch"],
                "epochs_run": v2_train_info["epochs_run"],
                "best_val_loss": round(v2_train_info["best_val_loss"], 6),
                "best_val_acc": round(v2_train_info["best_val_acc"], 6),
                "train_time_sec": round(v2_train_info["train_time_sec"], 2),
                "history": v2_train_info["history_rows"],
                "test_metrics": {
                    "accuracy": round(v2_test["accuracy"], 6),
                    "precision_macro": round(v2_test["precision_macro"], 6),
                    "recall_macro": round(v2_test["recall_macro"], 6),
                    "f1_macro": round(v2_test["f1_macro"], 6),
                    "precision_weighted": round(v2_test["precision_weighted"], 6),
                    "recall_weighted": round(v2_test["recall_weighted"], 6),
                    "f1_weighted": round(v2_test["f1_weighted"], 6),
                    "per_class": v2_test["per_class"],
                    "confusion_matrix": v2_test["confusion_matrix"],
                    "num_errors": v2_test["num_errors"],
                    "top6_errors": v2_test["top6_errors"],
                },
            },
            "exp1_v3": {
                "name": "exp1_v3 (DeepCustomCNN + Aug)",
                "augmentation": "Train-only: RandomResizedCrop(224, 0.8-1.0), HFlip(0.5), Rot(15), ColorJitter(0.2,0.2,0.2)",
                "trainable_params": deep_params,
                "best_epoch": v3_train_info["best_epoch"],
                "epochs_run": v3_train_info["epochs_run"],
                "best_val_loss": round(v3_train_info["best_val_loss"], 6),
                "best_val_acc": round(v3_train_info["best_val_acc"], 6),
                "train_time_sec": round(v3_train_info["train_time_sec"], 2),
                "history": v3_train_info["history_rows"],
                "test_metrics": {
                    "accuracy": round(v3_test["accuracy"], 6),
                    "precision_macro": round(v3_test["precision_macro"], 6),
                    "recall_macro": round(v3_test["recall_macro"], 6),
                    "f1_macro": round(v3_test["f1_macro"], 6),
                    "precision_weighted": round(v3_test["precision_weighted"], 6),
                    "recall_weighted": round(v3_test["recall_weighted"], 6),
                    "f1_weighted": round(v3_test["f1_weighted"], 6),
                    "per_class": v3_test["per_class"],
                    "confusion_matrix": v3_test["confusion_matrix"],
                    "num_errors": v3_test["num_errors"],
                    "top6_errors": v3_test["top6_errors"],
                },
            },
        },
    }

    with (OUT_DIR / "deep_cnn_results.json").open("w", encoding="utf-8") as f:
        json.dump(results_payload, f, indent=2, ensure_ascii=False)

    ablation_rows = [
        load_original_exp1_row(),
        {
            "experiment": "exp1_v2 (DeepCNN + Cosine)",
            "trainable_params": deep_params,
            "best_epoch": f"{v2_train_info['best_epoch']}/{v2_train_info['epochs_run']}",
            "test_accuracy_pct": round(v2_test["accuracy"] * 100.0, 2),
            "macro_precision_pct": round(v2_test["precision_macro"] * 100.0, 2),
            "macro_recall_pct": round(v2_test["recall_macro"] * 100.0, 2),
            "macro_f1_pct": round(v2_test["f1_macro"] * 100.0, 2),
            "num_errors": v2_test["num_errors"],
            "train_time_sec": round(v2_train_info["train_time_sec"], 2),
        },
        {
            "experiment": "exp1_v3 (DeepCNN + Cosine + Aug)",
            "trainable_params": deep_params,
            "best_epoch": f"{v3_train_info['best_epoch']}/{v3_train_info['epochs_run']}",
            "test_accuracy_pct": round(v3_test["accuracy"] * 100.0, 2),
            "macro_precision_pct": round(v3_test["precision_macro"] * 100.0, 2),
            "macro_recall_pct": round(v3_test["recall_macro"] * 100.0, 2),
            "macro_f1_pct": round(v3_test["f1_macro"] * 100.0, 2),
            "num_errors": v3_test["num_errors"],
            "train_time_sec": round(v3_train_info["train_time_sec"], 2),
        },
    ]
    save_and_print_ablation_table(ablation_rows, logger)
    logger.log(f"\nTüm yeni çıktılar kaydedildi: {OUT_DIR}")


if __name__ == "__main__":
    main()
