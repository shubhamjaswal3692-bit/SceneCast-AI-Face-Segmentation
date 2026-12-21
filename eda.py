import os
import sys
import json
import numpy as np
import pandas as pd
import cv2
import matplotlib.pyplot as plt
import seaborn as sns

IMG_SIZE = 256
DATA_DIR = "Data"
PLOT_DIR = "eda_plots"
os.makedirs(PLOT_DIR, exist_ok=True)


def find_npy_file(data_dir):
    for root, _, files in os.walk(data_dir):
        for f in files:
            if f.lower().endswith(".npy"):
                return os.path.join(root, f)
    return None


def to_rgb_uint8(img):
    arr = np.asarray(img)
    if arr.ndim == 2:
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        arr = arr[:, :, :3]
    elif arr.ndim == 3 and arr.shape[2] == 1:
        arr = np.repeat(arr, 3, axis=2)

    if arr.dtype != np.uint8:
        if arr.max() <= 1.0:
            arr = (arr * 255.0).clip(0, 255).astype(np.uint8)
        else:
            arr = arr.clip(0, 255).astype(np.uint8)
    return arr


def build_binary_mask(ann, h, w):
    """Converts either a mask ndarray or a list/dict of face bounding-box/polygon annotations into a binary mask."""
    mask = np.zeros((h, w), dtype=np.uint8)
    face_count = 0

    if ann is None:
        return mask, 0

    if isinstance(ann, np.ndarray):
        m = ann
        if m.ndim == 3:
            m = m.max(axis=2)
        if m.shape[:2] != (h, w):
            m = cv2.resize(m.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
        mask = (m > 0.5).astype(np.uint8) if m.max() <= 1.0 else (m > 127).astype(np.uint8)
        num_labels, _ = cv2.connectedComponents(mask)
        return mask, max(0, num_labels - 1)

    if isinstance(ann, dict):
        ann = [ann]

    if isinstance(ann, (list, tuple)):
        for item in ann:
            if not isinstance(item, dict):
                continue
            points = item.get("points")
            if not points or len(points) < 2:
                continue

            xs, ys = [], []
            for p in points:
                if isinstance(p, dict) and "x" in p and "y" in p:
                    xs.append(float(p["x"]))
                    ys.append(float(p["y"]))
                elif isinstance(p, (list, tuple)) and len(p) >= 2:
                    xs.append(float(p[0]))
                    ys.append(float(p[1]))

            if len(xs) < 2:
                continue

            is_normalized = max(xs + ys) <= 1.05
            if is_normalized:
                px = [int(round(x * w)) for x in xs]
                py = [int(round(y * h)) for y in ys]
            else:
                orig_w = float(item.get("imageWidth", w) or w)
                orig_h = float(item.get("imageHeight", h) or h)
                px = [int(round((x / orig_w) * w)) for x in xs]
                py = [int(round((y / orig_h) * h)) for y in ys]

            if len(px) == 2:
                x1, x2 = max(0, min(px)), min(w - 1, max(px))
                y1, y2 = max(0, min(py)), min(h - 1, max(py))
                if x2 > x1 and y2 > y1:
                    cv2.rectangle(mask, (x1, y1), (x2, y2), 1, thickness=-1)
                    face_count += 1
            else:
                pts = np.array(list(zip(px, py)), dtype=np.int32)
                cv2.fillPoly(mask, [pts], 1)
                face_count += 1

    return mask, face_count


def main():
    npy_path = find_npy_file(DATA_DIR)
    if not npy_path:
        print("Error: Data folder me koi .npy file nahi mili!")
        return

    print(f"Loading dataset: {npy_path} (please wait 10-20 seconds)...", flush=True)
    raw_data = np.load(npy_path, allow_pickle=True)
    print(f"Loaded shape: {raw_data.shape}", flush=True)
    print(f"Annotation sample type: {type(raw_data[0, 1]).__name__}", flush=True)

    images_list = []
    masks_list = []
    heights, widths, face_counts, coverages = [], [], [], []

    for idx in range(len(raw_data)):
        try:
            img_raw = raw_data[idx, 0]
            ann_raw = raw_data[idx, 1]
            img = to_rgb_uint8(img_raw)
            h, w = img.shape[:2]

            mask_full, f_cnt = build_binary_mask(ann_raw, h, w)

            img_res = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
            mask_res = cv2.resize(mask_full, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST)
            mask_res = (mask_res > 0).astype(np.uint8)

            images_list.append(img_res)
            masks_list.append(mask_res[..., np.newaxis])

            heights.append(h)
            widths.append(w)
            face_counts.append(f_cnt)
            coverages.append(float(mask_res.mean() * 100.0))
        except Exception as e:
            print(f"Skipping index {idx} due to error: {e}")

    X = np.array(images_list, dtype=np.uint8)
    Y = np.array(masks_list, dtype=np.uint8)

    out_npz = os.path.join(DATA_DIR, "processed_dataset.npz")
    np.savez_compressed(out_npz, images=X, masks=Y)
    npz_mb = os.path.getsize(out_npz) / (1024 * 1024)
    print(f"Saved preprocessed dataset: {out_npz} ({npz_mb:.2f} MB)")
    print(f"X shape: {X.shape}, Y shape: {Y.shape}, Avg Face Coverage: {np.mean(coverages):.2f}%")

    # 1. Sample Images, Binary Masks & Overlays (4 samples)
    sns.set_theme(style="whitegrid")
    sample_indices = np.linspace(0, len(X) - 1, min(4, len(X)), dtype=int)
    fig, axes = plt.subplots(len(sample_indices), 3, figsize=(11, 3.2 * len(sample_indices)))
    if len(sample_indices) == 1:
        axes = np.array([axes])

    for r, idx in enumerate(sample_indices):
        img = X[idx]
        msk = Y[idx, :, :, 0]
        overlay = img.copy()
        green_layer = np.zeros_like(img)
        green_layer[:, :, 1] = 255
        overlay = np.where(msk[..., None] == 1, (0.6 * img + 0.4 * green_layer).astype(np.uint8), img)

        axes[r, 0].imshow(img)
        axes[r, 0].set_title(f"Movie Scene #{idx} (256x256)")
        axes[r, 0].axis("off")

        axes[r, 1].imshow(msk, cmap="gray")
        axes[r, 1].set_title(f"Binary Face Mask ({face_counts[idx]} faces)")
        axes[r, 1].axis("off")

        axes[r, 2].imshow(overlay)
        axes[r, 2].set_title(f"Overlay ({coverages[idx]:.1f}% face area)")
        axes[r, 2].axis("off")

    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "01_sample_images_and_masks.png"), dpi=150)
    plt.close()

    # 2. Faces per Image Distribution
    plt.figure(figsize=(9, 4.5))
    fc_series = pd.Series(face_counts).value_counts().sort_index()
    sns.barplot(x=fc_series.index.astype(str), y=fc_series.values, color="#0068C9")
    plt.title("Distribution of Faces per Movie Scene Image", fontsize=13, fontweight="bold")
    plt.xlabel("Number of Faces in Image")
    plt.ylabel("Number of Images")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "02_faces_per_image.png"), dpi=150)
    plt.close()

    # 3. Face Mask Area Coverage (%) Distribution
    plt.figure(figsize=(9, 4.5))
    sns.histplot(coverages, bins=25, kde=True, color="#0068C9")
    plt.title("Face Mask Pixel Coverage (%) Across Dataset", fontsize=13, fontweight="bold")
    plt.xlabel("Face Pixels (% of Image Area)")
    plt.ylabel("Image Count")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "03_mask_coverage.png"), dpi=150)
    plt.close()

    # 4. Original Image Dimensions Scatter
    plt.figure(figsize=(8, 4.5))
    sns.scatterplot(x=widths, y=heights, alpha=0.65, color="#0068C9")
    plt.title("Original Movie Scene Image Dimensions (Width vs Height)", fontsize=13, fontweight="bold")
    plt.xlabel("Original Width (px)")
    plt.ylabel("Original Height (px)")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "04_image_dimensions.png"), dpi=150)
    plt.close()

    # Save EDA summary JSON for Streamlit dashboard
    summary = {
        "total_images": int(len(X)),
        "target_size": f"{IMG_SIZE}x{IMG_SIZE}",
        "total_faces_annotated": int(sum(face_counts)),
        "avg_faces_per_image": round(float(np.mean(face_counts)), 2),
        "max_faces_in_scene": int(max(face_counts)) if face_counts else 0,
        "avg_face_coverage_pct": round(float(np.mean(coverages)), 2),
        "avg_orig_width": round(float(np.mean(widths)), 1),
        "avg_orig_height": round(float(np.mean(heights)), 1),
        "faces_distribution": {str(k): int(v) for k, v in fc_series.items()},
    }
    with open(os.path.join(PLOT_DIR, "eda_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n--- Environment Check ---")
    print(f"Python version: {sys.version.split()[0]}")
    try:
        import tensorflow as tf
        print(f"TensorFlow version: {tf.__version__}")
    except Exception:
        print("TensorFlow: NOT installed in this Python version")

    print("\nDone! Saved 4 EDA plots, eda_summary.json, and Data\\processed_dataset.npz.")


if __name__ == "__main__":
    main()
