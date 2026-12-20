"""Train an ImageNet-pretrained plant classifier and install only if validation improves."""
import argparse
import json
import random
import shutil
import zipfile
from collections import defaultdict
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "app/src/main/assets"


def load_data(archive_path, samples):
    rng = random.Random(42)
    with zipfile.ZipFile(archive_path) as archive:
        groups = defaultdict(list)
        for name in archive.namelist():
            parts = name.split("/")
            if (len(parts) == 5 and parts[0] == "New Plant Diseases Dataset(Augmented)"
                    and parts[2] in ("train", "valid")
                    and name.lower().endswith((".jpg", ".jpeg", ".png"))):
                groups[parts[2], parts[3]].append(name)
        labels = sorted({label for split, label in groups if split == "train"})
        if not labels:
            raise ValueError("Dataset layout not found")

        def read_split(split, limit):
            images, targets = [], []
            for index, label in enumerate(labels):
                unique = {}
                for name in sorted(groups[split, label]):
                    unique.setdefault(Path(name).name.split("___")[0], name)
                names = list(unique.values())
                rng.shuffle(names)
                for name in names[:limit]:
                    try:
                        with Image.open(BytesIO(archive.read(name))) as image:
                            images.append(np.asarray(image.convert("RGB").resize((96, 96))))
                            targets.append(index)
                    except (OSError, ValueError):
                        continue
            return np.asarray(images), np.asarray(targets, dtype=np.int32)

        train = read_split("train", samples)
        valid = read_split("valid", max(8, samples // 4))
    return labels, train, valid


def main():
    import tensorflow as tf

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ROOT / "plant-diseases-and-pests-main/archive.zip")
    parser.add_argument("--samples", type=int, default=120)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--baseline", type=float, default=0.5631579160690308)
    parser.add_argument("--out", type=Path, default=ROOT / "training-output/plant_transfer")
    parser.add_argument("--install", action="store_true")
    args = parser.parse_args()
    tf.keras.utils.set_random_seed(42)
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    labels, (x, y), (xv, yv) = load_data(args.archive, args.samples)
    if not len(xv) or not len(x):
        raise ValueError("Empty training or validation split")
    print(f"Training {len(x)} images, validation {len(xv)}, classes {len(labels)}", flush=True)

    backbone = tf.keras.applications.MobileNetV2(
        input_shape=(96, 96, 3), alpha=0.75, include_top=False,
        weights="imagenet", pooling="avg")
    backbone.trainable = False
    inputs = tf.keras.Input((96, 96, 3))
    normalized = tf.keras.layers.Rescaling(1.0 / 127.5, offset=-1)(inputs)
    features = backbone(normalized, training=False)
    extractor = tf.keras.Model(inputs, features)
    train_features = extractor.predict(x, batch_size=64, verbose=2)
    valid_features = extractor.predict(xv, batch_size=64, verbose=2)

    head = tf.keras.Sequential([
        tf.keras.layers.Input((train_features.shape[1],)),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(len(labels), activation="softmax")
    ])
    head.compile(optimizer=tf.keras.optimizers.Adam(0.001),
                 loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    head.fit(train_features, y, validation_data=(valid_features, yv),
             epochs=args.epochs, batch_size=64, verbose=2,
             callbacks=[tf.keras.callbacks.EarlyStopping(
                 monitor="val_accuracy", patience=8, restore_best_weights=True)])
    model = tf.keras.Model(inputs, head(features))
    args.out.mkdir(parents=True, exist_ok=True)
    model.save(args.out / "plant.keras")
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_types = [tf.float16]
    data = converter.convert()
    (args.out / "plant_classifier.tflite").write_bytes(data)
    (args.out / "plant_labels.txt").write_text("\n".join(labels) + "\n", encoding="utf-8")

    interpreter = tf.lite.Interpreter(model_content=data, num_threads=4)
    interpreter.allocate_tensors()
    inp = interpreter.get_input_details()[0]
    out = interpreter.get_output_details()[0]
    if tuple(inp["shape"]) != (1, 96, 96, 3) or tuple(out["shape"]) != (1, len(labels)):
        raise ValueError("Unexpected TFLite tensor shapes")
    correct = 0
    for image, target in zip(xv, yv):
        interpreter.set_tensor(inp["index"], image[None].astype(np.float32))
        interpreter.invoke()
        correct += int(interpreter.get_tensor(out["index"])[0].argmax() == target)
    accuracy = correct / len(yv)
    metrics = {"train_images": len(x), "validation_images": len(xv), "classes": len(labels),
               "validation": {"accuracy": accuracy}, "baseline_accuracy": args.baseline,
               "architecture": "MobileNetV2 alpha 0.75 ImageNet, frozen backbone",
               "seed": 42, "tflite_weights": "float16"}
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"TFLite validation accuracy: {accuracy:.4%}; baseline: {args.baseline:.4%}", flush=True)
    if args.install and accuracy > args.baseline:
        for name in ("plant_classifier.tflite", "plant_labels.txt", "metrics.json"):
            shutil.copy2(args.out / name, ASSETS / name)
        print("Installed improved model", flush=True)
    elif args.install:
        print("Baseline retained because validation did not improve", flush=True)


if __name__ == "__main__":
    main()
