import os
import stat
import shutil
import tempfile
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import MinMaxScaler
from anomalib.data import MVTecAD
from anomalib.models import Patchcore
from anomalib.engine import Engine

CATEGORIES = ["bottle", "metal_nut", "capsule"]
CLEAN_ROOT = os.path.join("data", "mvtec")
AL_ROOT = os.path.join("data", "mvtec_al")
WORK_ROOT = os.path.join(tempfile.gettempdir(), "patchcore_al_work")
RESULTS_DIR = "results"
BUDGET_RATIOS = [0.10, 0.25, 0.40]
RANDOM_SEED = 42


def remove_readonly(func, path, exc_info):
    os.chmod(path, stat.S_IWRITE)
    func(path)


def safe_rmtree(folder_path):
    if os.path.exists(folder_path):
        shutil.rmtree(folder_path, onerror=remove_readonly)


def prepare_work_dir(category, queried_good_paths, test_source_folder):
    cat_work_dir = os.path.join(WORK_ROOT, category)
    safe_rmtree(cat_work_dir)

    train_good_dst = os.path.join(cat_work_dir, "train", "good")
    os.makedirs(train_good_dst, exist_ok=True)

    orig_train_good = os.path.join(CLEAN_ROOT, category, "train", "good")
    for fname in os.listdir(orig_train_good):
        src_file = os.path.join(orig_train_good, fname)
        if os.path.isfile(src_file):
            shutil.copy2(src_file, os.path.join(train_good_dst, fname))

    for idx, src_file in enumerate(queried_good_paths):
        ext = os.path.splitext(src_file)[1]
        shutil.copy2(src_file, os.path.join(train_good_dst, f"al_{idx:04d}{ext}"))

    test_src = os.path.join(AL_ROOT, category, test_source_folder)
    test_dst = os.path.join(cat_work_dir, "test")
    shutil.copytree(test_src, test_dst)

    gt_src = os.path.join(CLEAN_ROOT, category, "ground_truth")
    gt_dst = os.path.join(cat_work_dir, "ground_truth")
    if os.path.exists(gt_src):
        for defect_type in os.listdir(test_dst):
            if defect_type == "good":
                continue
            defect_test_dir = os.path.join(test_dst, defect_type)
            if not os.path.isdir(defect_test_dir):
                continue
            defect_gt_dst = os.path.join(gt_dst, defect_type)
            os.makedirs(defect_gt_dst, exist_ok=True)
            for fname in os.listdir(defect_test_dir):
                stem = os.path.splitext(fname)[0]
                mask_name = f"{stem}_mask.png"
                src_mask = os.path.join(gt_src, defect_type, mask_name)
                if os.path.exists(src_mask):
                    shutil.copy2(src_mask, os.path.join(defect_gt_dst, mask_name))


def train_and_evaluate(category, queried_good_paths):
    prepare_work_dir(category, queried_good_paths, "test")

    datamodule = MVTecAD(
        root=WORK_ROOT,
        category=category,
        train_batch_size=32,
        eval_batch_size=32,
        num_workers=0,
    )

    model = Patchcore(
        backbone="wide_resnet50_2",
        layers=["layer2", "layer3"],
        coreset_sampling_ratio=0.1,
    )

    engine = Engine(
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        default_root_dir=os.path.join(RESULTS_DIR, "al_logs"),
        logger=False,
    )

    engine.fit(model=model, datamodule=datamodule)
    metrics = engine.test(model=model, datamodule=datamodule, verbose=False)[0]
    image_auroc = round(metrics.get("image_AUROC", 0.0) * 100, 2)
    pixel_auroc = round(metrics.get("pixel_AUROC", 0.0) * 100, 2)
    return model, image_auroc, pixel_auroc


def score_unlabeled_pool(category, model):
    prepare_work_dir(category, [], "pool")

    pool_datamodule = MVTecAD(
        root=WORK_ROOT,
        category=category,
        train_batch_size=32,
        eval_batch_size=32,
        num_workers=0,
    )

    engine = Engine(
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        default_root_dir=os.path.join(RESULTS_DIR, "al_logs"),
        logger=False,
    )

    predictions = engine.predict(model=model, datamodule=pool_datamodule)

    pool_records = []
    for batch in predictions:
        paths = batch.image_path if hasattr(batch, "image_path") else batch["image_path"]
        scores = batch.pred_score if hasattr(batch, "pred_score") else batch["pred_score"]
        scores_list = scores.detach().cpu().numpy().tolist()

        for img_path, raw_score in zip(paths, scores_list):
            parent_folder = os.path.basename(os.path.dirname(img_path))
            orig_pool_path = os.path.join(AL_ROOT, category, "pool", parent_folder, os.path.basename(img_path))
            is_good = parent_folder == "good"
            pool_records.append({
                "path": orig_pool_path,
                "is_good": is_good,
                "raw_score": float(raw_score),
            })

    df_pool = pd.DataFrame(pool_records)
    scaler = MinMaxScaler()
    df_pool["norm_score"] = scaler.fit_transform(df_pool[["raw_score"]])
    df_pool["uncertainty"] = 1.0 - np.abs(df_pool["norm_score"] - 0.5) * 2.0
    return df_pool


def run_category_experiment(category):
    print(f"\n==========================================", flush=True)
    print(f"Active Learning Experiment: {category}", flush=True)
    print(f"==========================================", flush=True)

    rows = []

    print("[1/3] Evaluating 0% budget baseline on hold-out test set...", flush=True)
    base_model, base_img_auroc, base_pix_auroc = train_and_evaluate(category, [])
    print(f"  Budget 0% -> Image AUROC: {base_img_auroc}% | Pixel AUROC: {base_pix_auroc}%", flush=True)

    for strategy in ["Uncertainty Sampling", "Random Sampling"]:
        rows.append({
            "Category": category,
            "Strategy": strategy,
            "Budget_Ratio (%)": 0,
            "Queried_Images": 0,
            "Added_Normal_Images": 0,
            "Holdout_Image_AUROC (%)": base_img_auroc,
            "Holdout_Pixel_AUROC (%)": base_pix_auroc,
        })

    print("[2/3] Computing uncertainty scores on unlabeled pool...", flush=True)
    df_pool = score_unlabeled_pool(category, base_model)
    pool_size = len(df_pool)
    rng = np.random.default_rng(RANDOM_SEED)

    print("[3/3] Running budget comparison (Uncertainty vs. Random)...", flush=True)
    for ratio in BUDGET_RATIOS:
        k = max(1, int(round(pool_size * ratio)))
        budget_pct = int(round(ratio * 100))

        unc_subset = df_pool.sort_values(by="uncertainty", ascending=False).head(k)
        unc_good_paths = unc_subset[unc_subset["is_good"]]["path"].tolist()
        _, unc_img_auroc, unc_pix_auroc = train_and_evaluate(category, unc_good_paths)
        print(
            f"  [Uncertainty {budget_pct}% | k={k}, normal_added={len(unc_good_paths)}] -> "
            f"Image AUROC: {unc_img_auroc}%",
            flush=True,
        )
        rows.append({
            "Category": category,
            "Strategy": "Uncertainty Sampling",
            "Budget_Ratio (%)": budget_pct,
            "Queried_Images": k,
            "Added_Normal_Images": len(unc_good_paths),
            "Holdout_Image_AUROC (%)": unc_img_auroc,
            "Holdout_Pixel_AUROC (%)": unc_pix_auroc,
        })

        rand_indices = rng.choice(pool_size, size=k, replace=False)
        rand_subset = df_pool.iloc[rand_indices]
        rand_good_paths = rand_subset[rand_subset["is_good"]]["path"].tolist()
        _, rand_img_auroc, rand_pix_auroc = train_and_evaluate(category, rand_good_paths)
        print(
            f"  [Random      {budget_pct}% | k={k}, normal_added={len(rand_good_paths)}] -> "
            f"Image AUROC: {rand_img_auroc}%",
            flush=True,
        )
        rows.append({
            "Category": category,
            "Strategy": "Random Sampling",
            "Budget_Ratio (%)": budget_pct,
            "Queried_Images": k,
            "Added_Normal_Images": len(rand_good_paths),
            "Holdout_Image_AUROC (%)": rand_img_auroc,
            "Holdout_Pixel_AUROC (%)": rand_pix_auroc,
        })

    return rows


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    all_rows = []
    for category in CATEGORIES:
        all_rows.extend(run_category_experiment(category))

    safe_rmtree(WORK_ROOT)

    out_csv = os.path.join(RESULTS_DIR, "month2_active_learning_results.csv")
    pd.DataFrame(all_rows).to_csv(out_csv, index=False)
    print(f"\nAll Active Learning experiments finished! Results saved to '{out_csv}'.", flush=True)


if __name__ == "__main__":
    main()