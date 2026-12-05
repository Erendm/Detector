import os
import csv
import torch
from anomalib.data import MVTecAD
from anomalib.models import Patchcore
from anomalib.engine import Engine

CATEGORIES = ["bottle", "metal_nut", "capsule"]
CLEAN_ROOT = os.path.join("data", "mvtec")
VARIED_ROOT = os.path.join("data", "mvtec_varied")
RESULTS_DIR = "results"

def evaluate_category(category):
    print(f"\n--- Running PatchCore Baseline for Category: {category} ---", flush=True)

    print("  [1/4] Preparing clean dataset...", flush=True)
    clean_datamodule = MVTecAD(
        root=CLEAN_ROOT,
        category=category,
        train_batch_size=32,
        eval_batch_size=32,
        num_workers=0,
    )

    print("  [2/4] Loading PatchCore backbone (wide_resnet50_2)...", flush=True)
    model = Patchcore(
        backbone="wide_resnet50_2",
        layers=["layer2", "layer3"],
        coreset_sampling_ratio=0.1,
    )

    engine = Engine(
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        default_root_dir=os.path.join(RESULTS_DIR, category),
        logger=False,
    )

    print("  [3/4] Building memory bank on GPU...", flush=True)
    engine.fit(model=model, datamodule=clean_datamodule)

    print("  [4/4] Evaluating on clean and varied test sets...", flush=True)
    clean_metrics = engine.test(model=model, datamodule=clean_datamodule, verbose=True)[0]
    clean_img_auroc = round(clean_metrics.get("image_AUROC", 0.0) * 100, 2)
    clean_pix_auroc = round(clean_metrics.get("pixel_AUROC", 0.0) * 100, 2)

    varied_datamodule = MVTecAD(
        root=VARIED_ROOT,
        category=category,
        train_batch_size=32,
        eval_batch_size=32,
        num_workers=0,
    )

    varied_metrics = engine.test(model=model, datamodule=varied_datamodule, verbose=True)[0]
    varied_img_auroc = round(varied_metrics.get("image_AUROC", 0.0) * 100, 2)
    varied_pix_auroc = round(varied_metrics.get("pixel_AUROC", 0.0) * 100, 2)

    drop = round(clean_img_auroc - varied_img_auroc, 2)

    print(f"Category: {category}", flush=True)
    print(f"  Clean Test Set  -> Image AUROC: {clean_img_auroc}% | Pixel AUROC: {clean_pix_auroc}%", flush=True)
    print(f"  Varied Test Set -> Image AUROC: {varied_img_auroc}% | Pixel AUROC: {varied_pix_auroc}%", flush=True)
    print(f"  Performance Drop (Image AUROC): -{drop}%", flush=True)

    return {
        "Category": category,
        "Clean_Image_AUROC (%)": clean_img_auroc,
        "Clean_Pixel_AUROC (%)": clean_pix_auroc,
        "Varied_Image_AUROC (%)": varied_img_auroc,
        "Varied_Pixel_AUROC (%)": varied_pix_auroc,
        "Image_AUROC_Drop (%)": drop,
    }

def main():
    print("Initializing libraries and GPU...", flush=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    summary_rows = []

    for cat in CATEGORIES:
        if not os.path.exists(os.path.join(CLEAN_ROOT, cat)):
            print(f"Warning: '{cat}' directory not found, skipping...", flush=True)
            continue
        row = evaluate_category(cat)
        summary_rows.append(row)

    csv_path = os.path.join(RESULTS_DIR, "month1_baseline_results.csv")
    if summary_rows:
        with open(csv_path, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=summary_rows[0].keys())
            writer.writeheader()
            writer.writerows(summary_rows)

        print(f"\nAll baseline experiments finished! Summary saved to '{csv_path}'.", flush=True)

if __name__ == "__main__":
    main()