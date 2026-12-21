import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

print("Step 1/5: Loading TensorFlow & OpenCV libraries...", flush=True)

import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from sklearn.model_selection import train_test_split

tf.random.set_seed(42)
np.random.seed(42)

IMG_SIZE = 256
BATCH_SIZE = 16
DATA_NPZ = os.path.join("Data", "processed_dataset.npz")
MODEL_DIR = "models"
PLOT_DIR = "eda_plots"

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(PLOT_DIR, exist_ok=True)


# ---------------- CUSTOM METRICS & LOSS ----------------
@tf.keras.utils.register_keras_serializable(package="SceneCast")
def dice_coef(y_true, y_pred, smooth=1e-6):
    y_true_f = tf.reshape(tf.cast(y_true, tf.float32), [-1])
    y_pred_f = tf.reshape(tf.cast(y_pred, tf.float32), [-1])
    intersection = tf.reduce_sum(y_true_f * y_pred_f)
    return (2.0 * intersection + smooth) / (tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_f) + smooth)


@tf.keras.utils.register_keras_serializable(package="SceneCast")
def iou_metric(y_true, y_pred, smooth=1e-6):
    y_true_f = tf.reshape(tf.cast(y_true, tf.float32), [-1])
    y_pred_b = tf.cast(tf.reshape(y_pred, [-1]) > 0.5, tf.float32)
    intersection = tf.reduce_sum(y_true_f * y_pred_b)
    union = tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_b) - intersection
    return (intersection + smooth) / (union + smooth)


@tf.keras.utils.register_keras_serializable(package="SceneCast")
def dice_loss(y_true, y_pred):
    return 1.0 - dice_coef(y_true, y_pred)


@tf.keras.utils.register_keras_serializable(package="SceneCast")
def bce_dice_loss(y_true, y_pred):
    bce = tf.keras.losses.binary_crossentropy(y_true, y_pred)
    return tf.reduce_mean(bce) + dice_loss(y_true, y_pred)


# ---------------- DATA AUGMENTATION ----------------
def augment_pair(img, mask):
    img = tf.cast(img, tf.float32)
    mask = tf.cast(mask, tf.float32)

    # Random horizontal flip (identical for image and mask)
    if tf.random.uniform(()) > 0.5:
        img = tf.image.flip_left_right(img)
        mask = tf.image.flip_left_right(mask)

    # Random slight zoom/crop for scale & pose robustness
    if tf.random.uniform(()) > 0.6:
        scale = tf.random.uniform((), 0.85, 1.0)
        crop_size = tf.cast(scale * IMG_SIZE, tf.int32)
        combined = tf.concat([img, mask], axis=-1)
        combined = tf.image.random_crop(combined, size=[crop_size, crop_size, 4])
        img = tf.image.resize(combined[:, :, :3], [IMG_SIZE, IMG_SIZE], method="bilinear")
        mask = tf.image.resize(combined[:, :, 3:], [IMG_SIZE, IMG_SIZE], method="nearest")

    # Lighting variations (image only)
    img = tf.image.random_brightness(img, max_delta=18.0)
    img = tf.image.random_contrast(img, lower=0.85, upper=1.15)
    img = tf.clip_by_value(img, 0.0, 255.0)
    mask = tf.cast(mask > 0.5, tf.float32)
    return img, mask


def preprocess_val(img, mask):
    return tf.cast(img, tf.float32), tf.cast(mask, tf.float32)


# ---------------- MODEL BUILDERS ----------------
def conv_block(x, filters):
    x = layers.Conv2D(filters, (3, 3), padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    return x


def build_baseline_unet():
    inputs = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = layers.Rescaling(1.0 / 255.0)(inputs)

    c1 = conv_block(x, 16)
    p1 = layers.MaxPooling2D((2, 2))(c1)

    c2 = conv_block(p1, 32)
    p2 = layers.MaxPooling2D((2, 2))(c2)

    c3 = conv_block(p2, 64)
    p3 = layers.MaxPooling2D((2, 2))(c3)

    bn = conv_block(p3, 128)

    u3 = layers.UpSampling2D((2, 2))(bn)
    u3 = layers.Concatenate()([u3, c3])
    u3 = conv_block(u3, 64)

    u2 = layers.UpSampling2D((2, 2))(u3)
    u2 = layers.Concatenate()([u2, c2])
    u2 = conv_block(u2, 32)

    u1 = layers.UpSampling2D((2, 2))(u2)
    u1 = layers.Concatenate()([u1, c1])
    u1 = conv_block(u1, 16)

    outputs = layers.Conv2D(1, (1, 1), activation="sigmoid")(u1)
    return models.Model(inputs, outputs, name="Baseline_UNet")


def build_mobilenetv2_unet():
    inputs = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = layers.Rescaling(1.0 / 127.5, offset=-1.0)(inputs)

    base_model = MobileNetV2(input_tensor=x, include_top=False, weights="imagenet")
    for layer in base_model.layers:
        layer.trainable = False

    # Skip connections from MobileNetV2 encoder
    s1 = base_model.get_layer("block_1_expand_relu").output    # 128x128
    s2 = base_model.get_layer("block_3_expand_relu").output    # 64x64
    s3 = base_model.get_layer("block_6_expand_relu").output    # 32x32
    s4 = base_model.get_layer("block_13_expand_relu").output   # 16x16
    b1 = base_model.get_layer("block_16_project").output       # 8x8

    # Custom U-Net Decoder with Skip Connections
    d1 = layers.UpSampling2D((2, 2))(b1)
    d1 = layers.Concatenate()([d1, s4])
    d1 = conv_block(d1, 128)
    d1 = layers.Dropout(0.2)(d1)

    d2 = layers.UpSampling2D((2, 2))(d1)
    d2 = layers.Concatenate()([d2, s3])
    d2 = conv_block(d2, 64)

    d3 = layers.UpSampling2D((2, 2))(d2)
    d3 = layers.Concatenate()([d3, s2])
    d3 = conv_block(d3, 32)

    d4 = layers.UpSampling2D((2, 2))(d3)
    d4 = layers.Concatenate()([d4, s1])
    d4 = conv_block(d4, 16)

    d5 = layers.UpSampling2D((2, 2))(d4)
    d5 = conv_block(d5, 16)

    outputs = layers.Conv2D(1, (1, 1), activation="sigmoid")(d5)
    model = models.Model(inputs, outputs, name="MobileNetV2_UNet")
    return model, base_model


# ---------------- EVALUATION ----------------
def evaluate_segmentation(model, X_val, y_val):
    preds = model.predict(X_val.astype(np.float32), batch_size=BATCH_SIZE, verbose=0)
    pred_bin = (preds > 0.5).astype(np.float32)
    true_bin = (y_val > 0.5).astype(np.float32)

    tp = np.sum(pred_bin * true_bin)
    fp = np.sum(pred_bin * (1.0 - true_bin))
    fn = np.sum((1.0 - pred_bin) * true_bin)

    smooth = 1e-6
    dice = (2.0 * tp + smooth) / (2.0 * tp + fp + fn + smooth)
    iou = (tp + smooth) / (tp + fp + fn + smooth)
    precision = (tp + smooth) / (tp + fp + smooth)
    recall = (tp + smooth) / (tp + fn + smooth)
    f1 = (2.0 * precision * recall + smooth) / (precision + recall + smooth)

    # Measure real-time single-image inference latency (ms/image)
    sample_count = min(15, len(X_val))
    warmup_img = tf.convert_to_tensor(X_val[0:1].astype(np.float32))
    _ = model(warmup_img, training=False)
    _ = model(warmup_img, training=False)

    t0 = time.perf_counter()
    for i in range(sample_count):
        inp = tf.convert_to_tensor(X_val[i : i + 1].astype(np.float32))
        _ = model(inp, training=False)
    avg_ms = ((time.perf_counter() - t0) / sample_count) * 1000.0

    return {
        "Dice": round(float(dice), 4),
        "IoU": round(float(iou), 4),
        "Precision": round(float(precision), 4),
        "Recall": round(float(recall), 4),
        "F1_Score": round(float(f1), 4),
        "Inference_ms": round(float(avg_ms), 2),
    }, preds


def main():
    if not os.path.exists(DATA_NPZ):
        print(f"Error: {DATA_NPZ} not found! Please run 'python src\\eda.py' first.")
        return

    print("Step 2/5: Loading preprocessed 256x256 images and masks...", flush=True)
    data = np.load(DATA_NPZ)
    X = data["images"]
    Y = data["masks"].astype(np.float32)

    print(f"Dataset loaded -> Images: {X.shape}, Masks: {Y.shape}, Avg Face Pixel Ratio: {Y.mean()*100:.2f}%", flush=True)

    X_train, X_val, y_train, y_val = train_test_split(X, Y, test_size=0.2, random_state=42)
    print(f"Train samples: {len(X_train)} | Validation samples: {len(X_val)}", flush=True)

    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = (
        tf.data.Dataset.from_tensor_slices((X_train, y_train))
        .shuffle(buffer_size=len(X_train), seed=42)
        .map(augment_pair, num_parallel_calls=AUTOTUNE)
        .batch(BATCH_SIZE)
        .prefetch(AUTOTUNE)
    )
    val_ds = (
        tf.data.Dataset.from_tensor_slices((X_val, y_val))
        .map(preprocess_val, num_parallel_calls=AUTOTUNE)
        .batch(BATCH_SIZE)
        .prefetch(AUTOTUNE)
    )

    experiments = []
    histories = {}
    best_dice = -1.0
    best_model = None
    best_name = None
    best_preds = None

    # ---------------- EXPERIMENT 1: BASELINE U-NET ----------------
    print("\nStep 3/5: Experiment 1 — Training Baseline U-Net (BCE Loss, lr=1e-3)...", flush=True)
    m1 = build_baseline_unet()
    m1.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=[dice_coef, iou_metric],
    )
    h1 = m1.fit(
        train_ds,
        validation_data=val_ds,
        epochs=6,
        callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_dice_coef", mode="max", patience=3, restore_best_weights=True)],
        verbose=1,
    )
    met1, p1 = evaluate_segmentation(m1, X_val, y_val)
    print(f"[Baseline_UNet] {met1}", flush=True)
    experiments.append({
        "Model": "Baseline_UNet",
        "Optimizer": "Adam (lr=1e-3)",
        "Loss": "Binary Cross-Entropy",
        **met1,
    })
    histories["Baseline_UNet"] = h1.history
    if met1["Dice"] > best_dice:
        best_dice, best_model, best_name, best_preds = met1["Dice"], m1, "Baseline_UNet", p1

    # ---------------- EXPERIMENT 2: MOBILENETV2 U-NET (FROZEN ENCODER) ----------------
    print("\nStep 4/5: Experiment 2 — Training MobileNetV2 U-Net (BCE + Dice Loss, Frozen Encoder)...", flush=True)
    m2, base_encoder = build_mobilenetv2_unet()
    m2.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss=bce_dice_loss,
        metrics=[dice_coef, iou_metric],
    )
    stage1_weights = os.path.join(MODEL_DIR, "mobilenetv2_stage1.weights.h5")
    h2 = m2.fit(
        train_ds,
        validation_data=val_ds,
        epochs=10,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(monitor="val_dice_coef", mode="max", patience=3, restore_best_weights=True),
            tf.keras.callbacks.ModelCheckpoint(stage1_weights, monitor="val_dice_coef", mode="max", save_best_only=True, save_weights_only=True),
        ],
        verbose=1,
    )
    if os.path.exists(stage1_weights):
        m2.load_weights(stage1_weights)
    met2, p2 = evaluate_segmentation(m2, X_val, y_val)
    print(f"[MobileNetV2_UNet_Stage1] {met2}", flush=True)
    experiments.append({
        "Model": "MobileNetV2_UNet_Stage1",
        "Optimizer": "Adam (lr=1e-3)",
        "Loss": "BCE + Dice Loss",
        **met2,
    })
    histories["MobileNetV2_Stage1"] = h2.history
    if met2["Dice"] > best_dice:
        best_dice, best_model, best_name, best_preds = met2["Dice"], m2, "MobileNetV2_UNet_Stage1", p2

    # ---------------- EXPERIMENT 3: FINE-TUNING FROM SAVED WEIGHTS ----------------
    print("\nStep 5/5: Experiment 3 — Fine-Tuning MobileNetV2 U-Net from Saved Weights (lr=1e-4)...", flush=True)
    m3, base_encoder_ft = build_mobilenetv2_unet()
    if os.path.exists(stage1_weights):
        m3.load_weights(stage1_weights)

    # Unfreeze top 35 layers of MobileNetV2 encoder (keeping BatchNorm frozen for stability)
    for layer in base_encoder_ft.layers[-35:]:
        if not isinstance(layer, layers.BatchNormalization):
            layer.trainable = True

    m3.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss=bce_dice_loss,
        metrics=[dice_coef, iou_metric],
    )
    best_weights_path = os.path.join(MODEL_DIR, "best_unet.weights.h5")
    h3 = m3.fit(
        train_ds,
        validation_data=val_ds,
        epochs=8,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(monitor="val_dice_coef", mode="max", patience=3, restore_best_weights=True),
            tf.keras.callbacks.ModelCheckpoint(best_weights_path, monitor="val_dice_coef", mode="max", save_best_only=True, save_weights_only=True),
            tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6),
        ],
        verbose=1,
    )
    if os.path.exists(best_weights_path):
        m3.load_weights(best_weights_path)
    met3, p3 = evaluate_segmentation(m3, X_val, y_val)
    print(f"[MobileNetV2_UNet_FineTuned] {met3}", flush=True)
    experiments.append({
        "Model": "MobileNetV2_UNet_FineTuned",
        "Optimizer": "Adam (lr=1e-4, Fine-Tuned)",
        "Loss": "BCE + Dice Loss",
        **met3,
    })
    histories["MobileNetV2_FineTuned"] = h3.history
    if met3["Dice"] > best_dice:
        best_dice, best_model, best_name, best_preds = met3["Dice"], m3, "MobileNetV2_UNet_FineTuned", p3

    # ---------------- SAVE BEST MODEL & REPORTS ----------------
    best_keras_path = os.path.join(MODEL_DIR, "best_unet_model.keras")
    best_model.save(best_keras_path)
    best_model.save_weights(best_weights_path)

    # Also attempt legacy .h5 full save for deliverable compatibility
    try:
        best_model.save(os.path.join(MODEL_DIR, "best_unet_model.h5"))
    except Exception:
        pass

    model_size_mb = round(os.path.getsize(best_keras_path) / (1024 * 1024), 2)

    comp_df = pd.DataFrame(experiments).sort_values("Dice", ascending=False)
    comp_df.to_csv(os.path.join(MODEL_DIR, "model_comparison.csv"), index=False)

    # Plot 5: Model Comparison
    sns.set_theme(style="whitegrid")
    plot_df = comp_df.melt(id_vars=["Model"], value_vars=["Dice", "IoU", "F1_Score"], var_name="Metric", value_name="Score")
    plt.figure(figsize=(9, 4.8))
    sns.barplot(data=plot_df, x="Model", y="Score", hue="Metric", palette="Blues_d")
    plt.ylim(0, 1.05)
    plt.title("Segmentation Model Comparison (Dice, IoU, F1-Score)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "05_model_comparison.png"), dpi=150)
    plt.close()

    # Plot 6: Sample Validation Predictions (4 scenes)
    vis_idx = np.linspace(0, len(X_val) - 1, min(4, len(X_val)), dtype=int)
    fig, axes = plt.subplots(len(vis_idx), 4, figsize=(14, 3.3 * len(vis_idx)))
    if len(vis_idx) == 1:
        axes = np.array([axes])

    for r, idx in enumerate(vis_idx):
        img = X_val[idx]
        gt = y_val[idx, :, :, 0]
        pr = (best_preds[idx, :, :, 0] > 0.5).astype(np.uint8)

        overlay = img.copy()
        green = np.zeros_like(img)
        green[:, :, 1] = 255
        overlay = np.where(pr[..., None] == 1, (0.6 * img + 0.4 * green).astype(np.uint8), img)

        axes[r, 0].imshow(img)
        axes[r, 0].set_title("Validation Scene")
        axes[r, 0].axis("off")

        axes[r, 1].imshow(gt, cmap="gray")
        axes[r, 1].set_title("Ground Truth Mask")
        axes[r, 1].axis("off")

        axes[r, 2].imshow(pr, cmap="gray")
        axes[r, 2].set_title("Predicted Mask")
        axes[r, 2].axis("off")

        axes[r, 3].imshow(overlay)
        axes[r, 3].set_title("Segmented Overlay")
        axes[r, 3].axis("off")

    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "06_sample_predictions.png"), dpi=150)
    plt.close()

    # Plot 7: Validation Dice Curve Across Experiments
    plt.figure(figsize=(9, 4.5))
    for label, hist in histories.items():
        if "val_dice_coef" in hist:
            plt.plot(range(1, len(hist["val_dice_coef"]) + 1), hist["val_dice_coef"], marker="o", label=label)
    plt.title("Validation Dice Coefficient Across Training Epochs", fontsize=13, fontweight="bold")
    plt.xlabel("Epoch")
    plt.ylabel("Validation Dice Coefficient")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "07_training_history.png"), dpi=150)
    plt.close()

    top_row = comp_df.iloc[0].to_dict()
    metadata = {
        "best_model_name": best_name,
        "model_size_mb": model_size_mb,
        "img_size": IMG_SIZE,
        "train_samples": int(len(X_train)),
        "val_samples": int(len(X_val)),
        "dice_coefficient": float(top_row["Dice"]),
        "iou": float(top_row["IoU"]),
        "precision": float(top_row["Precision"]),
        "recall": float(top_row["Recall"]),
        "f1_score": float(top_row["F1_Score"]),
        "inference_ms": float(top_row["Inference_ms"]),
    }
    with open(os.path.join(MODEL_DIR, "best_model_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("\n==========================================", flush=True)
    print(f"Best Model Selected : {best_name}", flush=True)
    print(f"Validation Dice     : {metadata['dice_coefficient']:.4f}", flush=True)
    print(f"Validation IoU      : {metadata['iou']:.4f}", flush=True)
    print(f"Validation F1-Score : {metadata['f1_score']:.4f}", flush=True)
    print(f"Inference Speed     : {metadata['inference_ms']:.2f} ms/image", flush=True)
    print(f"Saved Model Size    : {model_size_mb} MB -> {best_keras_path}", flush=True)
    print("Done! Face segmentation model training & evaluation completed.", flush=True)


if __name__ == "__main__":
    main()
