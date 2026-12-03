"""Обучение CNN на Kaggle Animals-10 и оценка на отложенной выборке."""
import csv
import json
import random
from collections import Counter
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf
from keras import layers

ROOT = Path(__file__).resolve().parent
IMAGE_ROOT = ROOT / "data" / "raw-img"
ARTIFACTS = ROOT / "artifacts"
MODEL_PATH = ARTIFACTS / "animals10_mobilenet.keras"
CLASS_FILE = ARTIFACTS / "classes.json"
TEST_FILE = ARTIFACTS / "test_manifest.csv"
HISTORY_FILE = ARTIFACTS / "history_mobilenet.json"
IMAGE_SIZE = (96, 96)
SEED = 42
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

DISPLAY_NAMES = {
    "cane": "собака", "cavallo": "лошадь", "elefante": "слон",
    "farfalla": "бабочка", "gallina": "курица", "gatto": "кошка",
    "mucca": "корова", "pecora": "овца", "ragno": "паук",
    "scoiattolo": "белка",
}


def collect_split():
    if not IMAGE_ROOT.is_dir():
        raise FileNotFoundError(
            f"Не найдена папка {IMAGE_ROOT}. Скачайте Animals-10 с Kaggle, "
            "распакуйте архив и положите raw-img в data."
        )

    class_dirs = sorted(path for path in IMAGE_ROOT.iterdir() if path.is_dir())
    if len(class_dirs) < 2:
        raise ValueError("В raw-img должны находиться подпапки классов животных.")

    classes = []
    train_rows, val_rows, test_rows = [], [], []
    rng = random.Random(SEED)
    for class_id, class_dir in enumerate(class_dirs):
        files = [p for p in class_dir.rglob("*")
                 if p.is_file() and p.suffix.lower() in EXTENSIONS]
        if len(files) < 3:
            print(f"Пропускаю класс {class_dir.name}: найдено меньше трех изображений.")
            continue
        rng.shuffle(files)
        train_end = int(len(files) * 0.70)
        val_end = int(len(files) * 0.85)
        display = DISPLAY_NAMES.get(class_dir.name.lower(), class_dir.name)
        classes.append({"id": len(classes), "folder": class_dir.name, "name": display})
        new_id = len(classes) - 1
        train_rows.extend((p, new_id) for p in files[:train_end])
        val_rows.extend((p, new_id) for p in files[train_end:val_end])
        test_rows.extend((p, new_id) for p in files[val_end:])

    if len(classes) < 2:
        raise ValueError("Не удалось найти минимум два класса с изображениями.")
    return classes, train_rows, val_rows, test_rows


def make_dataset(rows, training=False):
    paths = [str(path) for path, _ in rows]
    labels = [label for _, label in rows]
    dataset = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        dataset = dataset.shuffle(min(len(rows), 5000), seed=SEED,
                                  reshuffle_each_iteration=True)

    def decode(path, label):
        contents = tf.io.read_file(path)
        image = tf.image.decode_image(contents, channels=3, expand_animations=False)
        image.set_shape([None, None, 3])
        image = tf.image.resize(image, IMAGE_SIZE)
        return image, label

    return dataset.map(decode, num_parallel_calls=tf.data.AUTOTUNE).batch(64).prefetch(tf.data.AUTOTUNE)


def build_model(class_count):
    inputs = keras.Input(shape=(*IMAGE_SIZE, 3))
    x = layers.RandomFlip("horizontal")(inputs)
    x = layers.RandomRotation(0.05)(x)
    x = layers.RandomZoom(0.10)(x)
    backbone = keras.applications.MobileNetV2(
        input_shape=(*IMAGE_SIZE, 3), include_top=False,
        weights="imagenet", pooling="avg")
    backbone.trainable = False
    x = layers.Rescaling(scale=1.0 / 127.5, offset=-1)(x)
    x = backbone(x, training=False)
    x = layers.Dropout(0.30)(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.40)(x)
    outputs = layers.Dense(class_count, activation="softmax")(x)
    model = keras.Model(inputs, outputs, name="animals10_mobilenet")
    model.compile(optimizer=keras.optimizers.Adam(1e-3),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model, backbone


def main():
    keras.utils.set_random_seed(SEED)
    ARTIFACTS.mkdir(exist_ok=True)
    classes, train_rows, val_rows, test_rows = collect_split()
    CLASS_FILE.write_text(json.dumps(classes, ensure_ascii=False, indent=2), encoding="utf-8")
    with TEST_FILE.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["image_path", "label_id", "class_name"])
        for path, label in test_rows:
            writer.writerow([str(path.resolve()), label, classes[label]["name"]])

    print("Классы:", ", ".join(item["name"] for item in classes))
    print(f"Изображений: train={len(train_rows)}, validation={len(val_rows)}, test={len(test_rows)}")
    model, backbone = build_model(len(classes))
    model.summary()
    counts = Counter(label for _, label in train_rows)
    total = len(train_rows)
    class_weight = {label: total / (len(classes) * count)
                    for label, count in counts.items()}
    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=4,
                                      restore_best_weights=True),
        keras.callbacks.ModelCheckpoint(MODEL_PATH, monitor="val_accuracy",
                                        save_best_only=True),
        keras.callbacks.CSVLogger(ARTIFACTS / "training_log_mobilenet.csv"),
    ]
    history = model.fit(make_dataset(train_rows, training=True),
                        validation_data=make_dataset(val_rows),
                        epochs=8, callbacks=callbacks, class_weight=class_weight,
                        verbose=1)

    # Fine-tune only the final backbone layers with a lower learning rate.
    backbone.trainable = True
    for layer in backbone.layers[:-30]:
        layer.trainable = False
    for layer in backbone.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False
    model.compile(optimizer=keras.optimizers.Adam(1e-5),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    fine_tune_callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=4,
                                      restore_best_weights=True),
        keras.callbacks.ModelCheckpoint(MODEL_PATH, monitor="val_accuracy",
                                        save_best_only=True),
        keras.callbacks.CSVLogger(ARTIFACTS / "training_log_mobilenet.csv",
                                  append=True),
    ]
    fine_history = model.fit(make_dataset(train_rows, training=True),
                             validation_data=make_dataset(val_rows),
                             epochs=12, callbacks=fine_tune_callbacks,
                             class_weight=class_weight, verbose=1)
    model.save(MODEL_PATH)
    combined_history = {
        key: history.history.get(key, []) + fine_history.history.get(key, [])
        for key in set(history.history) | set(fine_history.history)
    }
    HISTORY_FILE.write_text(json.dumps(combined_history, indent=2), encoding="utf-8")
    loss, accuracy = model.evaluate(make_dataset(test_rows), verbose=0)
    print(f"Test loss: {loss:.4f}")
    print(f"Test accuracy: {accuracy:.2%}")
    print("Модель сохранена:", MODEL_PATH)
    print("Теперь для проверки запускайте Test_Animals10.py — обучение повторять не нужно.")


if __name__ == "__main__":
    main()
