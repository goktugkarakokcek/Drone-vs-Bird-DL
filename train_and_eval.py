"""
splits.csv kullanarak GPU üzerinde iki kontrollü CNN deneyini çalıştıran,
eğitim grafiklerini, confusion matrix'leri, hata analizini ve özet sonuçları
outputs/ klasörüne kaydeden eğitim/değerlendirme scripti.

Deney 1 (Baseline): 3 bloklu Custom CNN, Data Augmentation YOK.
Deney 2 (Geliştirme): ResNet18 (ImageNet pretrained) + Sadece Train'de Data Augmentation.

Kullanım:
    python train_and_eval.py
"""

from __future__ import annotations

import json
import math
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
from torchvision import models, transforms
from torchvision.models import ResNet18_Weights

SEED = 42
IMAGE_SIZE = 224
BATCH_SIZE = 32
MAX_EPOCHS = 15
PATIENCE = 4

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

PROJECT_DIR = Path(__file__).resolve().parent
SPLITS_CSV = PROJECT_DIR / "splits.csv"
OUTPUT_DIR = PROJECT_DIR / "outputs"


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


class SplitImageDataset(Dataset):
    """splits.csv satırlarından görselleri yükleyen PyTorch Dataset sınıfı."""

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


class CustomCNN(nn.Module):
    """Deney 1 (Baseline): 3 evrişim bloğu + AdaptiveAvgPool2d + Dropout(0.5) + Linear(128, 2)."""

    def __init__(self, num_classes: int = 2) -> None:
        super().__init__()
        self.features = nn.Sequential(
            # Blok 1: 3 -> 32
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # Blok 2: 32 -> 64
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # Blok 3: 64 -> 128
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


def build_resnet18(num_classes: int = 2, pretrained: bool = True) -> nn.Module:
    """Deney 2: ImageNet ön eğitimli ResNet18 + Dropout(0.3) + Linear(in_features, 2)."""
    weights = ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(in_features, num_classes),
    )
    return model


def get_transforms() -> tuple[transforms.Compose, transforms.Compose]:
    """Temel (aug yok) ve Train Augmentation transform'larını döndürür."""
    base_transform = transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )

    train_aug_transform = transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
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
) -> DataLoader:
    dataset = SplitImageDataset(df, PROJECT_DIR, label_to_idx, transform=transform)
    generator = torch.Generator()
    generator.manual_seed(SEED)
    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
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

    avg_loss = running_loss / total
    acc = correct / total
    return avg_loss, acc


def train_experiment(
    exp_name: str,
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    checkpoint_path: Path,
    max_epochs: int = MAX_EPOCHS,
    patience: int = PATIENCE,
) -> dict:
    """Bir deneyi early stopping ile eğitir ve en iyi validation ağırlıklarını diske kaydeder."""
    print("\n" + "=" * 72)
    print(f"BAŞLIYOR: {exp_name}")
    print("=" * 72)

    model = model.to(device)
    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
    }

    best_val_loss = float("inf")
    best_val_acc = 0.0
    best_epoch = 0
    no_improve_epochs = 0

    if device.type == "cuda":
        torch.cuda.synchronize()
    start_time = time.perf_counter()

    for epoch in range(1, max_epochs + 1):
        ep_start = time.perf_counter()
        train_loss, train_acc = run_one_epoch(model, train_loader, criterion, device, optimizer=optimizer)
        val_loss, val_acc = run_one_epoch(model, val_loader, criterion, device, optimizer=None)
        ep_time = time.perf_counter() - ep_start

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        improved = val_loss < best_val_loss
        if improved:
            best_val_loss = val_loss
            best_val_acc = val_acc
            best_epoch = epoch
            no_improve_epochs = 0
            torch.save(model.state_dict(), checkpoint_path)
            marker = " *"
        else:
            no_improve_epochs += 1
            marker = ""

        print(
            f"Epoch {epoch:02d}/{max_epochs:02d} ({ep_time:5.1f}s) | "
            f"Train Loss: {train_loss:.4f}, Acc: {train_acc * 100:6.2f}% | "
            f"Val Loss: {val_loss:.4f}, Acc: {val_acc * 100:6.2f}%{marker}"
        )

        if no_improve_epochs >= patience:
            print(
                f"Early Stopping tetiklendi (patience={patience}). "
                f"En iyi epoch: {best_epoch} (Val Loss: {best_val_loss:.4f})"
            )
            break

    if device.type == "cuda":
        torch.cuda.synchronize()
    total_train_time = time.perf_counter() - start_time

    print(
        f"Tamamlandı: {exp_name} | Süre: {total_train_time:.2f}s | "
        f"En iyi epoch: {best_epoch} | En iyi Val Loss: {best_val_loss:.4f} | "
        f"Val Acc: {best_val_acc * 100:.2f}%"
    )

    return {
        "history": history,
        "best_epoch": best_epoch,
        "epochs_run": len(history["train_loss"]),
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
    """En iyi validation ağırlıklarını yükleyip TEST seti üzerinde değerlendirme yapar."""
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

    per_class_metrics = {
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
        "per_class": per_class_metrics,
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
        "num_errors": len(errors),
        "errors": errors,
    }


def plot_curves(history: dict, best_epoch: int, title: str, save_path: Path) -> None:
    """Train vs Val loss ve accuracy eğrilerini yan yana kaydeder."""
    epochs = list(range(1, len(history["train_loss"]) + 1))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=150)

    # Loss grafiği
    axes[0].plot(epochs, history["train_loss"], marker="o", linewidth=2, label="Train Loss")
    axes[0].plot(epochs, history["val_loss"], marker="s", linewidth=2, label="Val Loss")
    axes[0].axvline(best_epoch, color="gray", linestyle="--", alpha=0.8, label=f"Best Epoch ({best_epoch})")
    axes[0].set_title(f"{title} - Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("CrossEntropy Loss")
    axes[0].set_xticks(epochs)
    axes[0].grid(True, linestyle=":", alpha=0.6)
    axes[0].legend()

    # Accuracy grafiği
    train_acc_pct = [a * 100.0 for a in history["train_acc"]]
    val_acc_pct = [a * 100.0 for a in history["val_acc"]]
    axes[1].plot(epochs, train_acc_pct, marker="o", linewidth=2, label="Train Acc")
    axes[1].plot(epochs, val_acc_pct, marker="s", linewidth=2, label="Val Acc")
    axes[1].axvline(best_epoch, color="gray", linestyle="--", alpha=0.8, label=f"Best Epoch ({best_epoch})")
    axes[1].set_title(f"{title} - Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_xticks(epochs)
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
    """Test seti Confusion Matrix görselini adet ve satır yüzdesiyle kaydeder."""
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


def plot_top_errors(
    errors: list[dict],
    project_dir: Path,
    save_path: Path,
    max_items: int = 6,
) -> None:
    """Deney 2'nin en yüksek güvenli yanlış tahminlerini tek bir grid görsel olarak kaydeder."""
    top_errors = errors[:max_items]

    if not top_errors:
        fig, ax = plt.subplots(figsize=(8, 3), dpi=150)
        ax.text(
            0.5,
            0.5,
            "Deney 2 Test Setinde Yanlış Tahmin Bulunamadı (100% Accuracy)",
            ha="center",
            va="center",
            fontsize=13,
            fontweight="bold",
        )
        ax.axis("off")
        fig.savefig(save_path, bbox_inches="tight")
        plt.close(fig)
        return

    n = len(top_errors)
    ncols = min(3, n)
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.5 * ncols, 4.4 * nrows), dpi=150)
    axes_flat = np.array(axes).reshape(-1) if n > 1 else [axes]

    for idx, ax in enumerate(axes_flat):
        if idx >= n:
            ax.axis("off")
            continue
        err = top_errors[idx]
        img_path = project_dir / err["filepath"]
        with Image.open(img_path) as img:
            img_disp = img.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE))
        ax.imshow(img_disp)
        fname = Path(err["filepath"]).name
        ax.set_title(
            f"Gerçek: {err['true_label']} | Tahmin: {err['pred_label']}\n"
            f"Güven: {err['confidence'] * 100:.2f}% ({fname})",
            fontsize=10,
            color="#b00020",
            fontweight="bold",
        )
        ax.axis("off")

    fig.suptitle(
        f"Deney 2 (ResNet18) - En Yüksek Güvenli Yanlış Tahminler (Top {n} / Toplam {len(errors)} Hata)",
        fontsize=12,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def print_comparison_table(summary: dict) -> None:
    """İki deneyin Test seti karşılaştırmalı sonuç tablosunu terminale yazdırır."""
    print("\n" + "=" * 96)
    print("DENEY KARŞILAŞTIRMA TABLOSU (TEST SETİ - MACRO METRİKLER)")
    print("=" * 96)
    header = (
        f"{'Deney':<34} {'Acc (%)':>9} {'Prec (%)':>10} {'Rec (%)':>9} "
        f"{'F1 (%)':>9} {'Best Ep':>8} {'Süre (s)':>10}"
    )
    print(header)
    print("-" * len(header))

    for exp_key in ("exp1_custom_cnn", "exp2_resnet18_aug"):
        item = summary["experiments"][exp_key]
        tm = item["test_metrics"]
        print(
            f"{item['name']:<34} "
            f"{tm['accuracy'] * 100:>8.2f}% "
            f"{tm['precision_macro'] * 100:>9.2f}% "
            f"{tm['recall_macro'] * 100:>8.2f}% "
            f"{tm['f1_macro'] * 100:>8.2f}% "
            f"{item['best_epoch']:>8d} "
            f"{item['train_time_sec']:>10.2f}"
        )
    print("=" * 96)


def main() -> None:
    set_seed(SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU bulunamadı! Bu script GPU ile çalıştırılmak üzere tasarlandı.")
    device = torch.device("cuda")
    print(f"Kullanılan Cihaz: {device} ({torch.cuda.get_device_name(0)})")
    print(f"PyTorch: {torch.__version__} | CUDA: {torch.version.cuda} | SEED: {SEED}")

    # splits.csv yükle ve veri sızıntısı olmadığını doğrula
    df = pd.read_csv(SPLITS_CSV)
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    assert set(train_df["group_id"]).isdisjoint(set(val_df["group_id"])), "Train-Val group_id sızıntısı!"
    assert set(train_df["group_id"]).isdisjoint(set(test_df["group_id"])), "Train-Test group_id sızıntısı!"
    assert set(val_df["group_id"]).isdisjoint(set(test_df["group_id"])), "Val-Test group_id sızıntısı!"

    class_names = sorted(df["label"].unique().tolist())
    label_to_idx = {cls_name: idx for idx, cls_name in enumerate(class_names)}
    print(
        f"Sınıflar: {label_to_idx} | "
        f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}"
    )

    base_tf, train_aug_tf = get_transforms()
    criterion = nn.CrossEntropyLoss()

    # =========================================================================
    # DENEY 1: Baseline - Custom CNN (Data Augmentation YOK)
    # =========================================================================
    set_seed(SEED)
    exp1_train_loader = create_dataloader(train_df, label_to_idx, base_tf, shuffle=True, device=device)
    exp1_val_loader = create_dataloader(val_df, label_to_idx, base_tf, shuffle=False, device=device)

    exp1_model = CustomCNN(num_classes=len(class_names))
    exp1_optimizer = torch.optim.Adam(exp1_model.parameters(), lr=1e-3)
    exp1_ckpt = OUTPUT_DIR / "exp1_best.pt"

    exp1_train_info = train_experiment(
        exp_name="Deney 1 - Baseline Custom CNN (Aug Yok)",
        model=exp1_model,
        train_loader=exp1_train_loader,
        val_loader=exp1_val_loader,
        optimizer=exp1_optimizer,
        criterion=criterion,
        device=device,
        checkpoint_path=exp1_ckpt,
        max_epochs=MAX_EPOCHS,
        patience=PATIENCE,
    )

    plot_curves(
        exp1_train_info["history"],
        exp1_train_info["best_epoch"],
        title="Deney 1: Custom CNN (Baseline)",
        save_path=OUTPUT_DIR / "exp1_curves.png",
    )

    # =========================================================================
    # DENEY 2: Transfer Learning (ResNet18) + Sadece Train'de Data Augmentation
    # =========================================================================
    set_seed(SEED)
    exp2_train_loader = create_dataloader(train_df, label_to_idx, train_aug_tf, shuffle=True, device=device)
    exp2_val_loader = create_dataloader(val_df, label_to_idx, base_tf, shuffle=False, device=device)

    exp2_model = build_resnet18(num_classes=len(class_names))
    exp2_optimizer = torch.optim.Adam(exp2_model.parameters(), lr=1e-4, weight_decay=1e-4)
    exp2_ckpt = OUTPUT_DIR / "exp2_best.pt"

    exp2_train_info = train_experiment(
        exp_name="Deney 2 - ResNet18 + Data Augmentation",
        model=exp2_model,
        train_loader=exp2_train_loader,
        val_loader=exp2_val_loader,
        optimizer=exp2_optimizer,
        criterion=criterion,
        device=device,
        checkpoint_path=exp2_ckpt,
        max_epochs=MAX_EPOCHS,
        patience=PATIENCE,
    )

    plot_curves(
        exp2_train_info["history"],
        exp2_train_info["best_epoch"],
        title="Deney 2: ResNet18 + Augmentation",
        save_path=OUTPUT_DIR / "exp2_curves.png",
    )

    # =========================================================================
    # FİNAL DEĞERLENDİRME: TEST SETİ (Her iki deneyin eğitimi bittikten sonra)
    # =========================================================================
    print("\n" + "=" * 72)
    print("FİNAL DEĞERLENDİRME: EN İYİ VALİDATION AĞIRLIKLARI İLE TEST SETİ")
    print("=" * 72)
    test_loader = create_dataloader(test_df, label_to_idx, base_tf, shuffle=False, device=device)

    exp1_test = evaluate_on_test(
        CustomCNN(num_classes=len(class_names)),
        exp1_ckpt,
        test_loader,
        device,
        class_names,
    )
    print("\n--- Deney 1 (Custom CNN) Test Classification Report ---")
    print(exp1_test["classification_report"])

    exp2_test = evaluate_on_test(
        build_resnet18(num_classes=len(class_names), pretrained=False),
        exp2_ckpt,
        test_loader,
        device,
        class_names,
    )
    print("--- Deney 2 (ResNet18 + Aug) Test Classification Report ---")
    print(exp2_test["classification_report"])

    plot_confusion_matrix(
        exp1_test["confusion_matrix"],
        class_names,
        title="Deney 1 (Custom CNN) - Test Confusion Matrix",
        save_path=OUTPUT_DIR / "exp1_cm.png",
    )
    plot_confusion_matrix(
        exp2_test["confusion_matrix"],
        class_names,
        title="Deney 2 (ResNet18 + Aug) - Test Confusion Matrix",
        save_path=OUTPUT_DIR / "exp2_cm.png",
    )
    plot_top_errors(
        exp2_test["errors"],
        PROJECT_DIR,
        save_path=OUTPUT_DIR / "exp2_errors.png",
        max_items=6,
    )

    summary = {
        "seed": SEED,
        "device": torch.cuda.get_device_name(0),
        "classes": class_names,
        "dataset_splits": {
            "train": len(train_df),
            "val": len(val_df),
            "test": len(test_df),
        },
        "experiments": {
            "exp1_custom_cnn": {
                "name": "Exp 1: Custom CNN (Baseline)",
                "best_epoch": exp1_train_info["best_epoch"],
                "epochs_run": exp1_train_info["epochs_run"],
                "best_val_loss": round(exp1_train_info["best_val_loss"], 6),
                "best_val_acc": round(exp1_train_info["best_val_acc"], 6),
                "train_time_sec": round(exp1_train_info["train_time_sec"], 2),
                "test_metrics": {
                    "accuracy": round(exp1_test["accuracy"], 6),
                    "precision_macro": round(exp1_test["precision_macro"], 6),
                    "recall_macro": round(exp1_test["recall_macro"], 6),
                    "f1_macro": round(exp1_test["f1_macro"], 6),
                    "precision_weighted": round(exp1_test["precision_weighted"], 6),
                    "recall_weighted": round(exp1_test["recall_weighted"], 6),
                    "f1_weighted": round(exp1_test["f1_weighted"], 6),
                    "per_class": exp1_test["per_class"],
                    "confusion_matrix": exp1_test["confusion_matrix"],
                    "num_errors": exp1_test["num_errors"],
                },
            },
            "exp2_resnet18_aug": {
                "name": "Exp 2: ResNet18 + Augmentation",
                "best_epoch": exp2_train_info["best_epoch"],
                "epochs_run": exp2_train_info["epochs_run"],
                "best_val_loss": round(exp2_train_info["best_val_loss"], 6),
                "best_val_acc": round(exp2_train_info["best_val_acc"], 6),
                "train_time_sec": round(exp2_train_info["train_time_sec"], 2),
                "test_metrics": {
                    "accuracy": round(exp2_test["accuracy"], 6),
                    "precision_macro": round(exp2_test["precision_macro"], 6),
                    "recall_macro": round(exp2_test["recall_macro"], 6),
                    "f1_macro": round(exp2_test["f1_macro"], 6),
                    "precision_weighted": round(exp2_test["precision_weighted"], 6),
                    "recall_weighted": round(exp2_test["recall_weighted"], 6),
                    "f1_weighted": round(exp2_test["f1_weighted"], 6),
                    "per_class": exp2_test["per_class"],
                    "confusion_matrix": exp2_test["confusion_matrix"],
                    "num_errors": exp2_test["num_errors"],
                    "top6_errors": exp2_test["errors"][:6],
                },
            },
        },
    }

    summary_path = OUTPUT_DIR / "results_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print_comparison_table(summary)
    print(f"\nTüm çıktılar kaydedildi: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
