import os
import shutil
from sklearn.model_selection import train_test_split

CATEGORIES = ["bottle", "metal_nut", "capsule"]
VARIED_ROOT = os.path.join("data", "mvtec_varied")
AL_ROOT = os.path.join("data", "mvtec_al")
POOL_RATIO = 0.60
RANDOM_SEED = 42

def split_category(category):
    src_test_dir = os.path.join(VARIED_ROOT, category, "test")
    pool_dir = os.path.join(AL_ROOT, category, "pool")
    holdout_dir = os.path.join(AL_ROOT, category, "test")

    if os.path.exists(os.path.join(AL_ROOT, category)):
        shutil.rmtree(os.path.join(AL_ROOT, category))

    image_paths = []
    labels = []

    for defect_type in sorted(os.listdir(src_test_dir)):
        defect_folder = os.path.join(src_test_dir, defect_type)
        if not os.path.isdir(defect_folder):
            continue
        for fname in sorted(os.listdir(defect_folder)):
            if fname.lower().endswith((".png", ".jpg", ".jpeg")):
                image_paths.append((defect_type, fname, os.path.join(defect_folder, fname)))
                labels.append(defect_type)

    pool_items, holdout_items = train_test_split(
        image_paths,
        train_size=POOL_RATIO,
        random_state=RANDOM_SEED,
        stratify=labels,
    )

    for defect_type, fname, src_path in pool_items:
        dst_folder = os.path.join(pool_dir, defect_type)
        os.makedirs(dst_folder, exist_ok=True)
        shutil.copy2(src_path, os.path.join(dst_folder, fname))

    for defect_type, fname, src_path in holdout_items:
        dst_folder = os.path.join(holdout_dir, defect_type)
        os.makedirs(dst_folder, exist_ok=True)
        shutil.copy2(src_path, os.path.join(dst_folder, fname))

    print(f"Category: {category} -> Pool: {len(pool_items)} images | Hold-out Test: {len(holdout_items)} images")

def main():
    os.makedirs(AL_ROOT, exist_ok=True)
    for category in CATEGORIES:
        split_category(category)
    print("\nActive Learning data split completed successfully.")

if __name__ == "__main__":
    main()