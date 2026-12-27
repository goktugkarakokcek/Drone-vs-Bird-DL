"""
Adım 4: Çözünürlük Yanlılığı (Domain Bias) Stres Testi

Amaç:
- Orijinal Test setindeki (n=616) tüm drone görsellerini YALNIZCA BELLEKTE
  (diskteki dosyalara dokunmadan) 275x183 + JPEG quality=45 seviyesine düşürür.
  bird görsellerine hiç dokunulmaz.
- exp1 (orijinal 94K CustomCNN), exp1_v2 (sentetik verisiz DeepCustomCNN),
  exp1_v4 (sentetik verili DeepCustomCNN) ve exp2 (ResNet18) modellerini hem
  Orijinal Test hem Düşük Çözünürlüklü Drone Stres Testi üzerinde karşılaştırır.

Kullanım:
    python stress_test_resolution.py
"""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from train_and_eval import CustomCNN, build_resnet18
from train_deep_cnn import DeepCustomCNN

IMAGE_SIZE = 224
BATCH_SIZE = 32
STRESS_DRONE_SIZE = (275, 183)  # (width, height) — baskın bird çözünürlüğü
STRESS_JPEG_QUALITY = 45

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

PROJECT_DIR = Path(__file__).resolve().parent
SPLITS_CSV = PROJECT_DIR / "splits.csv"
OUT_DIR = PROJECT_DIR / "outputs" / "exp1_v4"


class StressTestDataset(Dataset):
    """
    degrade_drones=False -> Orijinal Test seti.
    degrade_drones=True  -> Yalnızca drone görsellerini bellekte 275x183 + JPEG q=45 bozar;
                            bird görsellerine ve diske dokunmaz.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        project_dir: Path,
        label_to_idx: dict[str, int],
        transform: transforms.Compose,
        degrade_drones: bool = False,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.project_dir = project_dir
        self.label_to_idx = label_to_idx
        self.transform = transform
        self.degrade_drones = degrade_drones

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img_path = self.project_dir / row["filepath"]
        label_name = row["label"]

        with Image.open(img_path) as im:
            img_rgb = im.convert("RGB")

        if self.degrade_drones and label_name == "drone":
            arr = np.array(img_rgb)
            lowres = cv2.resize(arr, STRESS_DRONE_SIZE, interpolation=cv2.INTER_AREA)
            buf = io.BytesIO()
            Image.fromarray(lowres).save(buf, format="JPEG", quality=STRESS_JPEG_QUALITY)
            buf.seek(0)
            with Image.open(buf) as degraded_im:
                img_rgb = degraded_im.convert("RGB")

        tensor = self.transform(img_rgb)
        return tensor, self.label_to_idx[label_name]


def evaluate_model(
    model: nn.Module,
    ckpt_path: Path,
    loader: DataLoader,
    device: torch.device,
    class_names: list[str],
) -> dict:
    model = model.to(device)
    state_dict = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()

    targets: list[int] = []
    preds: list[int] = []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            logits = model(images)
            preds.extend(logits.argmax(dim=1).cpu().tolist())
            targets.extend(labels.tolist())

    acc = accuracy_score(targets, preds)
    prec_m, rec_m, f1_m, _ = precision_recall_fscore_support(
        targets, preds, average="macro", zero_division=0
    )
    _, rec_c, f1_c, _ = precision_recall_fscore_support(
        targets, preds, average=None, zero_division=0
    )
    cm = confusion_matrix(targets, preds, labels=list(range(len(class_names))))
    num_errors = int(sum(1 for t, p in zip(targets, preds) if t != p))

    return {
        "accuracy": float(acc),
        "precision_macro": float(prec_m),
        "recall_macro": float(rec_m),
        "f1_macro": float(f1_m),
        "bird_recall": float(rec_c[0]),
        "drone_recall": float(rec_c[1]),
        "bird_f1": float(f1_c[0]),
        "drone_f1": float(f1_c[1]),
        "num_errors": num_errors,
        "confusion_matrix": cm.tolist(),
    }


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU bulunamadı!")
    device = torch.device("cuda")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(SPLITS_CSV)
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    class_names = sorted(df["label"].unique().tolist())
    label_to_idx = {c: i for i, c in enumerate(class_names)}

    eval_tf = transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )

    orig_loader = DataLoader(
        StressTestDataset(test_df, PROJECT_DIR, label_to_idx, eval_tf, degrade_drones=False),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )
    stress_loader = DataLoader(
        StressTestDataset(test_df, PROJECT_DIR, label_to_idx, eval_tf, degrade_drones=True),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )

    model_specs = [
        (
            "exp1 (Orijinal 94K CNN)",
            lambda: CustomCNN(num_classes=len(class_names)),
            PROJECT_DIR / "outputs" / "exp1_best.pt",
        ),
        (
            "exp1_v2 (DeepCNN, Sentetik Yok)",
            lambda: DeepCustomCNN(num_classes=len(class_names), dropout=0.3),
            PROJECT_DIR / "outputs" / "deep_cnn" / "exp1_v2_best.pt",
        ),
        (
            "exp1_v4 (DeepCNN + Sentetik)",
            lambda: DeepCustomCNN(num_classes=len(class_names), dropout=0.3),
            PROJECT_DIR / "outputs" / "exp1_v4" / "exp1_v4_best.pt",
        ),
        (
            "exp2 (ResNet18 + Aug)",
            lambda: build_resnet18(num_classes=len(class_names), pretrained=False),
            PROJECT_DIR / "outputs" / "exp2_best.pt",
        ),
    ]

    missing = [f"{name}: {ckpt}" for name, _, ckpt in model_specs if not ckpt.is_file()]
    if missing:
        print("[UYARI] Bazı model ağırlıkları henüz bulunamadı:")
        for m in missing:
            print(f"  - {m}")
        print("Lütfen önce eksik eğitimi (örn. train_exp1_v4.py) tamamlayın.")
        return

    summary_rows: list[dict] = []
    json_results: dict[str, dict] = {}

    print("=" * 118)
    print(
        f"ÇÖZÜNÜRLÜK YANLILIĞI STRES TESTİ (n={len(test_df)} | "
        f"Drone: bellekte {STRESS_DRONE_SIZE[0]}x{STRESS_DRONE_SIZE[1]} JPEG q={STRESS_JPEG_QUALITY}, Bird: orijinal)"
    )
    print("=" * 118)

    for name, builder, ckpt in model_specs:
        orig_res = evaluate_model(builder(), ckpt, orig_loader, device, class_names)
        stress_res = evaluate_model(builder(), ckpt, stress_loader, device, class_names)

        delta_acc = (stress_res["accuracy"] - orig_res["accuracy"]) * 100.0
        delta_f1 = (stress_res["f1_macro"] - orig_res["f1_macro"]) * 100.0

        row = {
            "model": name,
            "orig_acc_pct": round(orig_res["accuracy"] * 100.0, 2),
            "orig_f1_pct": round(orig_res["f1_macro"] * 100.0, 2),
            "stress_acc_pct": round(stress_res["accuracy"] * 100.0, 2),
            "stress_f1_pct": round(stress_res["f1_macro"] * 100.0, 2),
            "stress_drone_rec_pct": round(stress_res["drone_recall"] * 100.0, 2),
            "delta_acc_pp": round(delta_acc, 2),
            "delta_f1_pp": round(delta_f1, 2),
            "orig_errors": orig_res["num_errors"],
            "stress_errors": stress_res["num_errors"],
        }
        summary_rows.append(row)
        json_results[name] = {
            "checkpoint": ckpt.relative_to(PROJECT_DIR).as_posix(),
            "original_test": orig_res,
            "lowres_drone_stress_test": stress_res,
            "delta_acc_pp": round(delta_acc, 2),
            "delta_f1_pp": round(delta_f1, 2),
        }

    header = (
        f"{'Model':<34} {'Orij Acc':>9} {'Orij F1':>9} {'Stres Acc':>10} "
        f"{'Stres F1':>9} {'DroneRec':>9} {'Δ Acc':>8} {'Δ F1':>8} {'Hata(O->S)':>11}"
    )
    print(header)
    print("-" * len(header))
    for r in summary_rows:
        err_str = f"{r['orig_errors']}->{r['stress_errors']}"
        print(
            f"{r['model']:<34} {r['orig_acc_pct']:>8.2f}% {r['orig_f1_pct']:>8.2f}% "
            f"{r['stress_acc_pct']:>9.2f}% {r['stress_f1_pct']:>8.2f}% "
            f"{r['stress_drone_rec_pct']:>8.2f}% {r['delta_acc_pp']:>+7.2f} "
            f"{r['delta_f1_pp']:>+7.2f} {err_str:>11}"
        )
    print("=" * 118)

    # CSV, Markdown ve JSON olarak kaydet
    csv_path = OUT_DIR / "stress_test_results.csv"
    md_path = OUT_DIR / "stress_test_results.md"
    json_path = OUT_DIR / "stress_test_results.json"

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    md_lines = [
        f"# Çözünürlük Yanlılığı Stres Testi (n = {len(test_df)})",
        "",
        f"Test setindeki tüm `drone` görselleri bellekte `{STRESS_DRONE_SIZE[0]}×{STRESS_DRONE_SIZE[1]}` + JPEG `quality={STRESS_JPEG_QUALITY}` seviyesine düşürüldü (`bird` görsellerine dokunulmadı).",
        "",
        "| Model | Orijinal Acc | Orijinal Macro F1 | Stres Acc | Stres Macro F1 | Stres Drone Recall | Δ Acc (puan) | Δ F1 (puan) | Hata (O→S) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in summary_rows:
        md_lines.append(
            f"| {r['model']} | {r['orig_acc_pct']:.2f}% | {r['orig_f1_pct']:.2f}% | "
            f"{r['stress_acc_pct']:.2f}% | {r['stress_f1_pct']:.2f}% | "
            f"{r['stress_drone_rec_pct']:.2f}% | {r['delta_acc_pp']:+.2f} | "
            f"{r['delta_f1_pp']:+.2f} | {r['orig_errors']}→{r['stress_errors']} |"
        )
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "stress_spec": {
                    "drone_size": list(STRESS_DRONE_SIZE),
                    "jpeg_quality": STRESS_JPEG_QUALITY,
                    "bird_modified": False,
                    "test_count": len(test_df),
                },
                "results": json_results,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    print(f"\nStres testi çıktıları kaydedildi: {OUT_DIR}")


if __name__ == "__main__":
    main()
