"""
Kontrollü Deney exp2_v2: ResNet18 + Sentetik Veri (lowres_drones + highres_birds) + Subsampling

Amaç:
- Orijinal exp2 (ResNet18 + Aug, sentetik verisiz) ile birebir aynı mimari,
  hiperparametreler (Adam lr=1e-4, wd=1e-4, Dropout=0.3, max_epochs=15, patience=4)
  ve Train Augmentation kullanılarak; yalnızca Train setine exp1_v4 ile aynı
  sentetik veri + drone_g00421 subsampling uygulandığında ResNet18'in:
    1) Orijinal Test setinde (n=616) nasıl değiştiğini,
    2) Düşük çözünürlüklü drone stres testinde (275x183, JPEG q=45) orijinal exp2'ye
       göre çözünürlük yanlılığı / overfit farkı olup olmadığını ölçmek.

Kurallar:
- Mevcut splits.csv, outputs/exp1_*, outputs/exp2_*, outputs/deep_cnn/* ve
  outputs/exp1_v4/* dosyalarına KESİNLİKLE dokunmaz.
- Tüm yeni çıktılar outputs/exp2_v2/ klasörüne kaydedilir.

Kullanım:
    python train_exp2_v2.py
"""

from __future__ import annotations

import argparse
import csv
import json
import math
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
from torch.utils.data import DataLoader
from torchvision import transforms

from stress_test_resolution import (
    STRESS_DRONE_SIZE,
    STRESS_JPEG_QUALITY,
    StressTestDataset,
    evaluate_model as evaluate_stress_model,
)
from train_and_eval import build_resnet18
from train_exp1_v4 import (
    BATCH_SIZE,
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    Logger,
    PROJECT_DIR,
    SEED,
    SPLITS_CSV,
    create_dataloader,
    evaluate_on_test,
    plot_confusion_matrix,
    plot_curves,
    prepare_exp1_v4_train_df,
    run_one_epoch,
    set_seed,
)

MAX_EPOCHS = 15
PATIENCE = 4
LR = 1e-4
WEIGHT_DECAY = 1e-4

OUT_DIR = PROJECT_DIR / "outputs" / "exp2_v2"
ORIG_EXP2_CKPT = PROJECT_DIR / "outputs" / "exp2_best.pt"


def get_exp2_transforms() -> tuple[transforms.Compose, transforms.Compose]:
    """Orijinal exp2 ile birebir aynı Train Augmentation ve Val/Test transform'ları."""
    train_tf = transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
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


def plot_top_errors(errors: list[dict], project_dir: Path, save_path: Path, max_items: int = 6) -> None:
    top_errors = errors[:max_items]
    if not top_errors:
        fig, ax = plt.subplots(figsize=(8, 3), dpi=150)
        ax.text(
            0.5, 0.5,
            "exp2_v2 Test Setinde Yanlış Tahmin Bulunamadı (100% Accuracy)",
            ha="center", va="center", fontsize=13, fontweight="bold",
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
        with Image.open(project_dir / err["filepath"]) as im:
            img_disp = im.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE))
        ax.imshow(img_disp)
        fname = Path(err["filepath"]).name
        ax.set_title(
            f"Gerçek: {err['true_label']} | Tahmin: {err['pred_label']}\n"
            f"Güven: {err['confidence'] * 100:.2f}% ({fname})",
            fontsize=10, color="#b00020", fontweight="bold",
        )
        ax.axis("off")

    fig.suptitle(
        f"Deney exp2_v2 (ResNet18 + Sentetik) - Yanlış Tahminler (Top {n} / Toplam {len(errors)} Hata)",
        fontsize=12, fontweight="bold", y=1.01,
    )
    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="exp2_v2: ResNet18 + Sentetik Veri + Subsampling")
    parser.add_argument("--num-workers", type=int, default=4, help="DataLoader num_workers (varsayılan: 4).")
    args = parser.parse_args()

    df = pd.read_csv(SPLITS_CSV)
    orig_train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    assert set(orig_train_df["group_id"]).isdisjoint(set(val_df["group_id"])), "Train-Val sızıntısı!"
    assert set(orig_train_df["group_id"]).isdisjoint(set(test_df["group_id"])), "Train-Test sızıntısı!"
    assert set(val_df["group_id"]).isdisjoint(set(test_df["group_id"])), "Val-Test sızıntısı!"

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    logger = Logger(OUT_DIR / "train_exp2_v2.log")

    # exp1_v4 ile birebir aynı sentetik + subsampled Train seti
    train_df, train_prep_stats = prepare_exp1_v4_train_df(orig_train_df, logger)

    set_seed(SEED)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU bulunamadı!")
    device = torch.device("cuda")

    class_names = sorted(df["label"].unique().tolist())
    label_to_idx = {c: i for i, c in enumerate(class_names)}

    model = build_resnet18(num_classes=len(class_names), pretrained=True).to(device)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    logger.log(f"\nKullanılan Cihaz       : {device} ({torch.cuda.get_device_name(0)})")
    logger.log(f"PyTorch / CUDA         : {torch.__version__} / {torch.version.cuda}")
    logger.log(f"SEED / Batch / Workers : {SEED} / {BATCH_SIZE} / {args.num_workers}")
    logger.log(f"Model                  : ResNet18 (ImageNet pretrained, Dropout=0.3 + Linear(512, 2))")
    logger.log(f"Eğitilebilir Parametre : {trainable_params:,}")
    logger.log("Train Augmentation     : Resize(224), HFlip(0.5), Rot(15), ColorJitter(0.2, 0.2) [exp2 ile birebir]")
    logger.log(f"Optimizer / EarlyStop  : Adam(lr={LR}, wd={WEIGHT_DECAY}) | CrossEntropyLoss | val_loss patience={PATIENCE}, max_epochs={MAX_EPOCHS}")
    logger.log(f"Orijinal Val / Test    : Val={len(val_df)} (değişmedi), Test={len(test_df)} (değişmedi)")

    train_tf, eval_tf = get_exp2_transforms()
    train_loader = create_dataloader(train_df, label_to_idx, train_tf, shuffle=True, device=device, num_workers=args.num_workers)
    val_loader = create_dataloader(val_df, label_to_idx, eval_tf, shuffle=False, device=device, num_workers=args.num_workers)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    ckpt_path = OUT_DIR / "exp2_v2_best.pt"
    hist_csv_path = OUT_DIR / "exp2_v2_history.csv"

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [], "lr": []}
    history_rows: list[dict] = []
    best_val_loss = float("inf")
    best_val_acc = 0.0
    best_epoch = 0
    no_improve = 0

    logger.log("\n" + "=" * 78)
    logger.log("BAŞLIYOR: exp2_v2 (ResNet18 + Sentetik Veri + Subsampling + Aug)")
    logger.log("=" * 78)

    torch.cuda.synchronize()
    start_time = time.perf_counter()

    for epoch in range(1, MAX_EPOCHS + 1):
        current_lr = optimizer.param_groups[0]["lr"]
        ep_start = time.perf_counter()

        tr_loss, tr_acc = run_one_epoch(model, train_loader, criterion, device, optimizer=optimizer)
        va_loss, va_acc = run_one_epoch(model, val_loader, criterion, device, optimizer=None)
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
            f"Epoch {epoch:02d}/{MAX_EPOCHS:02d} ({ep_time:5.1f}s) | "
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
        title="Deney exp2_v2: ResNet18 + Sentetik Veri",
        save_path=OUT_DIR / "exp2_v2_curves.png",
    )

    # Final Test Değerlendirmesi (Orijinal Test Seti, n=616)
    logger.log("\n" + "=" * 78)
    logger.log("FİNAL DEĞERLENDİRME: exp2_v2_best.pt İLE ORİJİNAL TEST SETİ (n = 616)")
    logger.log("=" * 78)
    test_loader = create_dataloader(test_df, label_to_idx, eval_tf, shuffle=False, device=device, num_workers=args.num_workers)
    test_res = evaluate_on_test(
        build_resnet18(num_classes=len(class_names), pretrained=False),
        ckpt_path,
        test_loader,
        device,
        class_names,
    )
    logger.log(test_res["classification_report"])

    plot_confusion_matrix(
        test_res["confusion_matrix"],
        class_names,
        title="Deney exp2_v2 (ResNet18 + Sentetik) - Test CM",
        save_path=OUT_DIR / "exp2_v2_cm.png",
    )
    plot_top_errors(
        test_res["top6_errors"],
        PROJECT_DIR,
        save_path=OUT_DIR / "exp2_v2_errors.png",
        max_items=6,
    )

    # Birebir Stres Testi Karşılaştırması: Orijinal exp2 vs exp2_v2
    logger.log("\n" + "=" * 112)
    logger.log(
        f"RESNET18 STRES TESTİ KARŞILAŞTIRMASI (exp2 vs exp2_v2 | "
        f"Drone: {STRESS_DRONE_SIZE[0]}x{STRESS_DRONE_SIZE[1]} JPEG q={STRESS_JPEG_QUALITY})"
    )
    logger.log("=" * 112)
    orig_loader = DataLoader(
        StressTestDataset(test_df, PROJECT_DIR, label_to_idx, eval_tf, degrade_drones=False),
        batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True,
    )
    stress_loader = DataLoader(
        StressTestDataset(test_df, PROJECT_DIR, label_to_idx, eval_tf, degrade_drones=True),
        batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True,
    )

    stress_compare = {}
    hdr = (
        f"{'Model':<34} {'Orij Acc':>9} {'Orij F1':>9} {'Stres Acc':>10} "
        f"{'Stres F1':>9} {'DroneRec':>9} {'Δ Acc':>8} {'Δ F1':>8} {'Hata(O->S)':>11}"
    )
    logger.log(hdr)
    logger.log("-" * len(hdr))

    for label, ckpt in (
        ("exp2 (ResNet18, Sentetik Yok)", ORIG_EXP2_CKPT),
        ("exp2_v2 (ResNet18 + Sentetik)", ckpt_path),
    ):
        o_res = evaluate_stress_model(build_resnet18(len(class_names), pretrained=False), ckpt, orig_loader, device, class_names)
        s_res = evaluate_stress_model(build_resnet18(len(class_names), pretrained=False), ckpt, stress_loader, device, class_names)
        d_acc = (s_res["accuracy"] - o_res["accuracy"]) * 100.0
        d_f1 = (s_res["f1_macro"] - o_res["f1_macro"]) * 100.0
        err_s = f"{o_res['num_errors']}->{s_res['num_errors']}"
        logger.log(
            f"{label:<34} {o_res['accuracy']*100:>8.2f}% {o_res['f1_macro']*100:>8.2f}% "
            f"{s_res['accuracy']*100:>9.2f}% {s_res['f1_macro']*100:>8.2f}% "
            f"{s_res['drone_recall']*100:>8.2f}% {d_acc:>+7.2f} {d_f1:>+7.2f} {err_s:>11}"
        )
        stress_compare[label] = {
            "original_test": o_res,
            "lowres_drone_stress_test": s_res,
            "delta_acc_pp": round(d_acc, 2),
            "delta_f1_pp": round(d_f1, 2),
        }
    logger.log("=" * 112)

    payload = {
        "seed": SEED,
        "device": torch.cuda.get_device_name(0),
        "classes": class_names,
        "trainable_params": trainable_params,
        "train_data_preparation": train_prep_stats,
        "protocol": {
            "image_size": IMAGE_SIZE,
            "batch_size": BATCH_SIZE,
            "augmentation": "Train-only: Resize(224), HFlip(0.5), Rot(15), ColorJitter(0.2, 0.2)",
            "optimizer": f"Adam(lr={LR}, weight_decay={WEIGHT_DECAY})",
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
        "stress_test_comparison": stress_compare,
    }
    with (OUT_DIR / "exp2_v2_results.json").open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    logger.log(f"\nTüm exp2_v2 çıktıları kaydedildi: {OUT_DIR}")


if __name__ == "__main__":
    main()
