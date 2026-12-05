import os
import shutil
import cv2
import numpy as np

SOURCE_DIR = os.path.join("data", "mvtec")
TARGET_DIR = os.path.join("data", "mvtec_varied")
CATEGORIES = ["bottle", "metal_nut", "capsule"]

np.random.seed(42)

def apply_industrial_variations(img):
    h, w = img.shape[:2]

    alpha = np.random.uniform(0.70, 1.35)
    beta = np.random.randint(-35, 40)
    varied = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)

    angle = np.random.uniform(-12, 12)
    tx = np.random.uniform(-0.04 * w, 0.04 * w)
    ty = np.random.uniform(-0.04 * h, 0.04 * h)

    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    M[0, 2] += tx
    M[1, 2] += ty


    varied = cv2.warpAffine(varied, M, (w, h), borderMode=cv2.BORDER_REFLECT_101)
    return varied

def main():
    if not os.path.exists(SOURCE_DIR):
        print(f"Error: '{SOURCE_DIR}' directory was not found. Please make sure the dataset is extracted there.")
        return

    for cat in CATEGORIES:
        src_cat = os.path.join(SOURCE_DIR, cat)
        dst_cat = os.path.join(TARGET_DIR, cat)

        if not os.path.exists(src_cat):
            print(f"Warning: Category '{cat}' was not found, skipping...")
            continue

        print(f"Processing category: {cat}...")

        for sub in ["train", "ground_truth"]:
            s = os.path.join(src_cat, sub)
            d = os.path.join(dst_cat, sub)
            if os.path.exists(s):
                shutil.copytree(s, d, dirs_exist_ok=True)

        src_test = os.path.join(src_cat, "test")
        dst_test = os.path.join(dst_cat, "test")

        count = 0
        for root, _, files in os.walk(src_test):
            rel_path = os.path.relpath(root, src_test)
            out_folder = os.path.join(dst_test, rel_path)
            os.makedirs(out_folder, exist_ok=True)

            for file in files:
                if file.lower().endswith((".png", ".jpg", ".jpeg")):
                    img_path = os.path.join(root, file)
                    img = cv2.imread(img_path)
                    if img is not None:
                        varied_img = apply_industrial_variations(img)
                        cv2.imwrite(os.path.join(out_folder, file), varied_img)
                        count += 1

        print(f"  -> {cat} completed! {count} test images were transformed.")

    print("\nAll variations have been successfully saved to the 'data/mvtec_varied' directory.")

if __name__ == "__main__":
    main()