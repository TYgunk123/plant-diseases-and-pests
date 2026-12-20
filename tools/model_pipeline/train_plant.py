import argparse
import json
import random
import zipfile
from pathlib import Path
from io import BytesIO
from collections import defaultdict
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]

def main():
    import tensorflow as tf
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, default=ROOT / "plant-diseases-and-pests-main/archive.zip")
    parser.add_argument("--samples", type=int, default=48)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--out", type=Path, default=ROOT / "training-output/plant")
    parser.add_argument("--install", action="store_true")
    args = parser.parse_args()
    tf.keras.utils.set_random_seed(42)
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    rng = random.Random(42)
    size = 96
    with zipfile.ZipFile(args.archive) as archive:
        groups = defaultdict(list)
        for name in archive.namelist():
            parts = name.split("/")
            if len(parts) == 5 and parts[0] == "New Plant Diseases Dataset(Augmented)" and parts[2] in ("train", "valid") and name.lower().endswith((".jpg", ".jpeg", ".png")):
                groups[(parts[2], parts[3])].append(name)
        labels = sorted({label for split, label in groups if split == "train"})
        if not labels:
            raise ValueError("Dataset layout not found")
        def load(split, limit):
            images, targets = [], []
            for idx, label in enumerate(labels):
                # Keep a single image per source UUID to avoid augmented duplicates.
                unique = {}
                for name in sorted(groups[(split, label)]):
                    key = Path(name).name.split("___")[0]
                    unique.setdefault(key, name)
                names = list(unique.values())
                rng.shuffle(names)
                for name in names[:limit]:
                    try:
                        with Image.open(BytesIO(archive.read(name))) as image:
                            images.append(np.asarray(image.convert("RGB").resize((size, size)), dtype=np.uint8))
                            targets.append(idx)
                    except (OSError, ValueError):
                        continue
            return np.asarray(images), np.asarray(targets, dtype=np.int32)
        x, y = load("train", args.samples)
        xv, yv = load("valid", max(8, args.samples // 4))
    if len(xv) == 0:
        raise ValueError("No validation images")
    print(f"Training {len(x)} images, validation {len(xv)}, classes {len(labels)}", flush=True)
    model = tf.keras.Sequential([
        tf.keras.layers.Input((size, size, 3)),
        tf.keras.layers.Rescaling(1./255),
        tf.keras.layers.Conv2D(16, 5, strides=2, activation="relu"),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Conv2D(32, 3, activation="relu"),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Conv2D(48, 3, activation="relu"),
        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dense(len(labels), activation="softmax")
    ])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.fit(x, y, validation_data=(xv, yv), epochs=args.epochs, batch_size=32, verbose=2)
    args.out.mkdir(parents=True, exist_ok=True)
    model.save(args.out / "plant.keras")
    # Convert only after training and saving the trained model.
    trained = tf.keras.models.load_model(args.out / "plant.keras")
    converted = tf.lite.TFLiteConverter.from_keras_model(trained).convert()
    (args.out / "plant_classifier.tflite").write_bytes(converted)
    (args.out / "plant_labels.txt").write_text("\n".join(labels) + "\n", encoding="utf-8")
    metrics = trained.evaluate(xv, yv, verbose=0, return_dict=True)
    (args.out / "metrics.json").write_text(json.dumps({"train_images":len(x), "validation_images":len(xv), "classes":len(labels), "validation":{k:float(v) for k,v in metrics.items()}, "seed":42}, indent=2), encoding="utf-8")
    if args.install:
        import shutil
        assets = ROOT / "app/src/main/assets"
        for filename in ("plant_classifier.tflite", "plant_labels.txt", "metrics.json"):
            shutil.copy2(args.out / filename, assets / filename)
    print("Export complete", flush=True)

if __name__ == "__main__":
    main()
