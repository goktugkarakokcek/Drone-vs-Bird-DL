"""
Yerel ComfyUI API (http://127.0.0.1:8188) üzerinden yüksek çözünürlüklü
sentetik kuş görselleri üreten, kaldığı yerden devam edebilen (resume) script.

Özellikler:
- /object_info üzerinden ComfyUI bağlantısını ve kurulu FLUX modelini otomatik keşfeder.
- 6 farklı gerçekçi vahşi yaşam promptu × 40 farklı seed = 240 görsel üretir.
- data/synthetic/highres_birds/bird_syn_001.jpg .. bird_syn_240.jpg (JPEG quality=92).
- Var olan geçerli dosyaları atlayarak kaldığı yerden devam eder (resume).
- Her prompttan 2 rastgele örnekle outputs/synthetic_preview_grid.png önizleme grid'i üretir.
- Eğitim öncesi VRAM boşaltmak için POST /free {"unload_models": true, "free_memory": true} atar.

Kullanım:
    python generate_highres_birds_comfyui.py --test-samples 3   # Önce 3 örnek görsel
    python generate_highres_birds_comfyui.py                    # 240 görsellik tam üretim + grid + VRAM temizliği
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import random
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

COMFY_URL = "http://127.0.0.1:8188"
PROJECT_DIR = Path(__file__).resolve().parent
OUT_DIR = PROJECT_DIR / "data" / "synthetic" / "highres_birds"
MANIFEST_CSV = PROJECT_DIR / "data" / "synthetic" / "highres_birds_manifest.csv"
PREVIEW_GRID_PATH = PROJECT_DIR / "outputs" / "synthetic_preview_grid.png"
TEST_PREVIEW_PATH = PROJECT_DIR / "outputs" / "synthetic_test_preview.png"

IMAGES_PER_PROMPT = 40
BASE_SEED = 42000
JPEG_QUALITY = 92

PROMPTS = [
    "A candid wildlife photograph of a single seagull flying high against a clear blue sky, shot on 400mm telephoto lens, natural daylight, sharp focus, realistic feather details, 4k raw photo",
    "A distant small dark bird soaring in an overcast grey sky, natural outdoor photography, slight motion blur on wingtips, candid sky shot, high resolution DSLR photo",
    "A hawk gliding mid-air over distant green pine trees and mountains, bright afternoon sunlight, natural colors, telephoto wildlife photography, crisp details",
    "A pigeon flying across a partly cloudy urban sky, natural lighting, shot from below looking up, realistic candid photo, 1080p DSLR camera",
    "A small swallow flying far away in a pale morning sky, tiny silhouette in the upper third of the frame, realistic outdoor photograph, natural grain, high resolution",
    "A crow flying with spread wings against bright white clouds, backlit silhouette, candid handheld camera shot, sharp natural photo",
]


def http_json(url: str, payload: dict | None = None, timeout: int = 15) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
        return json.loads(raw) if raw.strip() else {}


def discover_comfy_model(base_url: str, preferred: str = "dev") -> dict:
    """/object_info üzerinden ComfyUI bağlantısını ve kurulu FLUX modelini otomatik tespit eder."""
    try:
        info = http_json(f"{base_url}/object_info", timeout=8)
    except Exception as exc:
        print(
            f"\n[HATA] ComfyUI sunucusuna ({base_url}) bağlanılamadı: {exc}\n"
            "Lütfen yerel ComfyUI sunucusunu başlatıp tekrar deneyin.\n"
        )
        sys.exit(1)

    # 1) Öncelik: CheckpointLoaderSimple içindeki all-in-one FLUX checkpoint'i
    ckpts = info.get("CheckpointLoaderSimple", {}).get("input", {}).get("required", {}).get("ckpt_name", [[]])[0]
    flux_ckpts = [c for c in ckpts if "flux" in c.lower()]
    if flux_ckpts:
        chosen = None
        for c in flux_ckpts:
            if preferred.lower() in c.lower():
                chosen = c
                break
        if chosen is None:
            chosen = flux_ckpts[0]
        is_schnell = "schnell" in chosen.lower()
        return {
            "mode": "checkpoint",
            "ckpt_name": chosen,
            "is_schnell": is_schnell,
            "available_flux_ckpts": flux_ckpts,
        }

    # 2) Yedek: Ayrı UNETLoader + DualCLIPLoader + VAELoader
    unets = info.get("UNETLoader", {}).get("input", {}).get("required", {}).get("unet_name", [[]])[0]
    clips = info.get("DualCLIPLoader", {}).get("input", {}).get("required", {}).get("clip_name1", [[]])[0]
    vaes = info.get("VAELoader", {}).get("input", {}).get("required", {}).get("vae_name", [[]])[0]

    flux_unets = [u for u in unets if "flux" in u.lower()]
    clip_l = next((c for c in clips if "clip_l" in c.lower()), None)
    t5 = next((c for c in clips if "t5" in c.lower()), None)
    ae = next((v for v in vaes if "ae" in v.lower() or "flux" in v.lower()), vaes[0] if vaes else None)

    if flux_unets and clip_l and t5 and ae:
        chosen_unet = next((u for u in flux_unets if preferred.lower() in u.lower()), flux_unets[0])
        return {
            "mode": "split_unet",
            "unet_name": chosen_unet,
            "clip_l": clip_l,
            "t5": t5,
            "vae_name": ae,
            "is_schnell": "schnell" in chosen_unet.lower(),
        }

    print(
        "\n[HATA] ComfyUI ayakta ancak kurulu bir FLUX modeli tespit edilemedi!\n"
        f"  Checkpointler: {ckpts}\n  UNetler: {unets}\n"
    )
    sys.exit(1)


def build_flux_workflow(
    model_cfg: dict,
    prompt_text: str,
    seed: int,
    width: int,
    height: int,
    steps: int,
    guidance: float,
) -> dict:
    """ComfyUI API prompt grafiğini oluşturur (PreviewImage ile temp'ten indirilir)."""
    workflow: dict = {}

    if model_cfg["mode"] == "checkpoint":
        workflow["1"] = {
            "class_type": "CheckpointLoaderSimple",
            "inputs": {"ckpt_name": model_cfg["ckpt_name"]},
        }
        model_ref = ["1", 0]
        clip_ref = ["1", 1]
        vae_ref = ["1", 2]
    else:
        workflow["10"] = {
            "class_type": "UNETLoader",
            "inputs": {"unet_name": model_cfg["unet_name"], "weight_dtype": "default"},
        }
        workflow["11"] = {
            "class_type": "DualCLIPLoader",
            "inputs": {"clip_name1": model_cfg["clip_l"], "clip_name2": model_cfg["t5"], "type": "flux"},
        }
        workflow["12"] = {
            "class_type": "VAELoader",
            "inputs": {"vae_name": model_cfg["vae_name"]},
        }
        model_ref = ["10", 0]
        clip_ref = ["11", 0]
        vae_ref = ["12", 0]

    workflow["2"] = {
        "class_type": "CLIPTextEncode",
        "inputs": {"text": prompt_text, "clip": clip_ref},
    }
    workflow["3"] = {
        "class_type": "FluxGuidance",
        "inputs": {"conditioning": ["2", 0], "guidance": guidance},
    }
    workflow["4"] = {
        "class_type": "ConditioningZeroOut",
        "inputs": {"conditioning": ["2", 0]},
    }
    workflow["5"] = {
        "class_type": "EmptySD3LatentImage",
        "inputs": {"width": width, "height": height, "batch_size": 1},
    }
    workflow["6"] = {
        "class_type": "KSampler",
        "inputs": {
            "model": model_ref,
            "seed": seed,
            "steps": steps,
            "cfg": 1.0,
            "sampler_name": "euler",
            "scheduler": "simple",
            "positive": ["3", 0],
            "negative": ["4", 0],
            "latent_image": ["5", 0],
            "denoise": 1.0,
        },
    }
    workflow["7"] = {
        "class_type": "VAEDecode",
        "inputs": {"samples": ["6", 0], "vae": vae_ref},
    }
    workflow["8"] = {
        "class_type": "PreviewImage",
        "inputs": {"images": ["7", 0]},
    }
    return workflow


def queue_and_fetch_image(base_url: str, workflow: dict, client_id: str, timeout_sec: int = 300) -> bytes:
    """Workflow'u ComfyUI kuyruğuna gönderir, tamamlanmasını bekler ve üretilen görsel baytlarını indirir."""
    res = http_json(f"{base_url}/prompt", payload={"prompt": workflow, "client_id": client_id}, timeout=30)
    prompt_id = res["prompt_id"]

    deadline = time.perf_counter() + timeout_sec
    while time.perf_counter() < deadline:
        hist = http_json(f"{base_url}/history/{prompt_id}", timeout=15)
        if prompt_id in hist:
            entry = hist[prompt_id]
            status = entry.get("status", {})
            if status.get("status_str") == "error":
                raise RuntimeError(f"ComfyUI üretim hatası ({prompt_id}): {status}")

            outputs = entry.get("outputs", {})
            for node_out in outputs.values():
                images = node_out.get("images")
                if images:
                    img_info = images[0]
                    params = urllib.parse.urlencode(
                        {
                            "filename": img_info["filename"],
                            "subfolder": img_info.get("subfolder", ""),
                            "type": img_info.get("type", "temp"),
                        }
                    )
                    with urllib.request.urlopen(f"{base_url}/view?{params}", timeout=30) as r:
                        return r.read()
            raise RuntimeError(f"ComfyUI tamamlandı ama çıktı görseli bulunamadı: {outputs}")
        time.sleep(0.5)

    raise TimeoutError(f"ComfyUI {timeout_sec} saniye içinde yanıt vermedi (prompt_id={prompt_id}).")


def free_comfy_vram(base_url: str) -> None:
    """PyTorch eğitimi öncesi GPU VRAM'ini temizlemek için ComfyUI /free endpoint'ini çağırır."""
    try:
        http_json(f"{base_url}/free", payload={"unload_models": True, "free_memory": True}, timeout=20)
        print("[OK] ComfyUI VRAM temizlendi: POST /free (unload_models=True, free_memory=True).")
    except Exception as exc:
        print(f"[UYARI] ComfyUI /free isteği başarısız oldu: {exc}")


def is_valid_image(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        with Image.open(path) as im:
            im.load()
        return True
    except Exception:
        return False


def build_task_plan() -> list[dict]:
    """6 prompt × 40 seed = 240 deterministik üretim planı oluşturur."""
    tasks: list[dict] = []
    global_idx = 1
    for p_idx, prompt_text in enumerate(PROMPTS, start=1):
        for k in range(IMAGES_PER_PROMPT):
            seed = BASE_SEED + global_idx * 137
            filename = f"bird_syn_{global_idx:03d}.jpg"
            tasks.append(
                {
                    "index": global_idx,
                    "filename": filename,
                    "path": OUT_DIR / filename,
                    "prompt_id": p_idx,
                    "prompt": prompt_text,
                    "seed": seed,
                }
            )
            global_idx += 1
    return tasks


def save_preview_grid(tasks: list[dict], out_path: Path, per_prompt: int = 2, title: str = "") -> None:
    """Her prompttan rastgele per_prompt görsel seçip kalite kontrol grid'i oluşturur."""
    rng = random.Random(42)
    picked: list[dict] = []
    for p_idx in range(1, len(PROMPTS) + 1):
        available = [t for t in tasks if t["prompt_id"] == p_idx and is_valid_image(t["path"])]
        if not available:
            continue
        k = min(per_prompt, len(available))
        picked.extend(rng.sample(available, k))

    if not picked:
        print("[UYARI] Önizleme grid'i için geçerli görsel bulunamadı.")
        return

    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = len(picked)
    ncols = 4 if n >= 8 else n
    nrows = (n + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=(4.5 * ncols, 3.0 * nrows), dpi=140)
    axes_list = list(axes.flat) if hasattr(axes, "flat") else [axes]

    for ax, item in zip(axes_list, picked):
        with Image.open(item["path"]) as im:
            ax.imshow(im.convert("RGB"))
        ax.set_title(f"P{item['prompt_id']} | {item['filename']} (seed={item['seed']})", fontsize=9.5, fontweight="bold")
        ax.axis("off")
    for ax in axes_list[n:]:
        ax.axis("off")

    if title:
        fig.suptitle(title, fontsize=13, fontweight="bold", y=0.995)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Önizleme grid'i kaydedildi: {out_path.relative_to(PROJECT_DIR).as_posix()} ({n} görsel)")


def write_manifest(tasks: list[dict], model_name: str, width: int, height: int, steps: int) -> None:
    rows = []
    for t in tasks:
        if is_valid_image(t["path"]):
            rows.append(
                {
                    "filepath": t["path"].relative_to(PROJECT_DIR).as_posix(),
                    "prompt_id": t["prompt_id"],
                    "seed": t["seed"],
                    "width": width,
                    "height": height,
                    "steps": steps,
                    "model": model_name,
                    "prompt": t["prompt"],
                }
            )
    MANIFEST_CSV.parent.mkdir(parents=True, exist_ok=True)
    with MANIFEST_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f, fieldnames=["filepath", "prompt_id", "seed", "width", "height", "steps", "model", "prompt"]
        )
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="ComfyUI FLUX ile Yüksek Çözünürlüklü Sentetik Kuş Üretimi")
    parser.add_argument("--url", default=COMFY_URL, help="ComfyUI sunucu adresi (varsayılan: http://127.0.0.1:8188)")
    parser.add_argument("--model", default="dev", choices=["dev", "schnell"], help="Tercih edilen FLUX varyantı (varsayılan: dev)")
    parser.add_argument("--width", type=int, default=1280, help="Görsel genişliği (varsayılan: 1280)")
    parser.add_argument("--height", type=int, default=720, help="Görsel yüksekliği (varsayılan: 720)")
    parser.add_argument("--steps", type=int, default=None, help="Örnekleme adımı (dev=20, schnell=4)")
    parser.add_argument("--guidance", type=float, default=3.5, help="FluxGuidance değeri (varsayılan: 3.5)")
    parser.add_argument(
        "--test-samples",
        type=int,
        default=0,
        help=">0 verilirse yalnızca farklı promptlardan N adet örnek görsel üretir (tam 240 üretimini başlatmaz).",
    )
    parser.add_argument("--no-free", action="store_true", help="Bitişte ComfyUI /free VRAM temizliğini atla.")
    args = parser.parse_args()

    model_cfg = discover_comfy_model(args.url, preferred=args.model)
    model_name = model_cfg.get("ckpt_name") or model_cfg.get("unet_name")
    steps = args.steps if args.steps is not None else (4 if model_cfg["is_schnell"] else 20)
    guidance = 1.0 if model_cfg["is_schnell"] else args.guidance

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_tasks = build_task_plan()

    if args.test_samples > 0:
        # Farklı promptlardan eşit aralıklı örnek seç (ör. 3 örnek -> P1, P3, P5)
        n_test = min(args.test_samples, len(PROMPTS))
        step_p = max(1, len(PROMPTS) // n_test)
        chosen_pids = [1 + i * step_p for i in range(n_test)]
        target_tasks = [next(t for t in all_tasks if t["prompt_id"] == pid) for pid in chosen_pids]
        mode_label = f"ÖRNEK TEST ({len(target_tasks)} görsel)"
    else:
        target_tasks = all_tasks
        mode_label = f"TAM ÜRETİM ({len(target_tasks)} görsel)"

    print("=" * 78)
    print(f"COMFYUI SENTETİK KUŞ ÜRETİMİ — {mode_label}")
    print("=" * 78)
    print(f"ComfyUI URL   : {args.url}")
    print(f"Tespit Model  : {model_name} (mode={model_cfg['mode']})")
    print(f"Çözünürlük    : {args.width}x{args.height} | Steps: {steps} | Guidance: {guidance} | JPEG q={JPEG_QUALITY}")
    print(f"Hedef Klasör  : {OUT_DIR.relative_to(PROJECT_DIR).as_posix()}/")

    client_id = str(uuid.uuid4())
    skipped = 0
    generated = 0
    gen_times: list[float] = []
    t_start_all = time.perf_counter()

    for idx_in_run, task in enumerate(target_tasks, start=1):
        out_path: Path = task["path"]
        if is_valid_image(out_path):
            skipped += 1
            continue

        t0 = time.perf_counter()
        wf = build_flux_workflow(
            model_cfg=model_cfg,
            prompt_text=task["prompt"],
            seed=task["seed"],
            width=args.width,
            height=args.height,
            steps=steps,
            guidance=guidance,
        )
        img_bytes = queue_and_fetch_image(args.url, wf, client_id=client_id)

        with Image.open(io.BytesIO(img_bytes)) as im:
            im.convert("RGB").save(out_path, format="JPEG", quality=JPEG_QUALITY, optimize=True)

        dt = time.perf_counter() - t0
        gen_times.append(dt)
        generated += 1

        remaining = len(target_tasks) - idx_in_run
        avg_dt = sum(gen_times) / len(gen_times)
        eta_min = (remaining * avg_dt) / 60.0
        print(
            f"[{idx_in_run:03d}/{len(target_tasks):03d}] {task['filename']} "
            f"(P{task['prompt_id']}, seed={task['seed']}) -> {dt:.1f}s "
            f"| Kalan tahmini: {eta_min:.1f} dk",
            flush=True,
        )

    total_sec = time.perf_counter() - t_start_all
    print("-" * 78)
    print(
        f"Özet: Yeni üretilen={generated}, Atlanan (resume)={skipped}, "
        f"Toplam süre={total_sec:.1f}s ({total_sec/60.0:.1f} dk)"
    )

    write_manifest(all_tasks, model_name=model_name, width=args.width, height=args.height, steps=steps)

    if args.test_samples > 0:
        save_preview_grid(
            target_tasks,
            TEST_PREVIEW_PATH,
            per_prompt=1,
            title=f"ComfyUI FLUX Örnek Kalite Kontrol ({model_name}, {args.width}x{args.height})",
        )
    else:
        save_preview_grid(
            all_tasks,
            PREVIEW_GRID_PATH,
            per_prompt=2,
            title=f"Sentetik Kuş Önizleme Grid'i (6 Prompt × 2 Örnek | {model_name})",
        )
        if not args.no_free:
            free_comfy_vram(args.url)


if __name__ == "__main__":
    main()
