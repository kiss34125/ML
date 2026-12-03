"""Проверка сохраненной Animals-10 CNN без повторного обучения."""
import csv
import json
from pathlib import Path

import keras
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
MODEL_PATH = ARTIFACTS / "animals10_mobilenet.keras"
CLASS_FILE = ARTIFACTS / "classes.json"
TEST_FILE = ARTIFACTS / "test_manifest.csv"
HISTORY_FILE = ARTIFACTS / "history_mobilenet.json"
IMAGE_SIZE = (96, 96)
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_image(path):
    image = Image.open(path).convert("RGB").resize(IMAGE_SIZE)
    return np.asarray(image, dtype="float32")


def predict_paths(model, paths, batch_size=64):
    batches = []
    for start in range(0, len(paths), batch_size):
        batch_paths = paths[start:start + batch_size]
        batch = np.stack([load_image(path) for path in batch_paths])
        batches.append(model.predict(batch, verbose=0))
    return np.concatenate(batches, axis=0)


def show_training_history():
    if not HISTORY_FILE.is_file():
        print("Не найдена история обучения:", HISTORY_FILE)
        return
    history = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(history.get("accuracy", []), label="обучение")
    axes[0].plot(history.get("val_accuracy", []), label="проверка")
    axes[0].set_title("Точность по эпохам")
    axes[0].set_xlabel("Эпоха")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[1].plot(history.get("loss", []), label="обучение")
    axes[1].plot(history.get("val_loss", []), label="проверка")
    axes[1].set_title("Функция потерь по эпохам")
    axes[1].set_xlabel("Эпоха")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    fig.tight_layout()
    output = ARTIFACTS / "training_history.png"
    fig.savefig(output, dpi=150, bbox_inches="tight")
    print("График обучения сохранен:", output)
    plt.show()


def evaluate_saved_test(model, classes):
    if not TEST_FILE.is_file():
        print("Нет сохраненного списка тестовых изображений. Сначала обучите модель.")
        return
    with TEST_FILE.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    rows = [row for row in rows if Path(row["image_path"]).is_file()]
    if not rows:
        print("Тестовые изображения не найдены по путям из test_manifest.csv.")
        return

    y_true = np.asarray([int(row["label_id"]) for row in rows])
    paths = [row["image_path"] for row in rows]
    scores = predict_paths(model, paths)
    y_pred = scores.argmax(axis=1)
    names = [item["name"] for item in classes]
    print(f"\nПроверка на отложенной выборке: {len(rows)} изображений")
    print(f"Test accuracy: {np.mean(y_true == y_pred):.2%}")
    print(classification_report(y_true, y_pred, labels=list(range(len(names))),
                                target_names=names, digits=3, zero_division=0))
    fig, ax = plt.subplots(figsize=(9, 8))
    ConfusionMatrixDisplay(confusion_matrix(y_true, y_pred, labels=list(range(len(names)))),
                           display_labels=names).plot(xticks_rotation=45, cmap="Blues",
                                                     colorbar=False, ax=ax)
    plt.title("Матрица ошибок Animals-10")
    plt.tight_layout()
    output = ARTIFACTS / "test_confusion_matrix.png"
    fig.savefig(output, dpi=150, bbox_inches="tight")
    print("Матрица ошибок сохранена:", output)
    plt.show()


def predict_custom(model, classes, path):
    if path.is_file():
        files = [path]
    elif path.is_dir():
        files = sorted(p for p in path.rglob("*")
                       if p.is_file() and p.suffix.lower() in EXTENSIONS)
    else:
        print("Путь не найден:", path)
        return
    if not files:
        print("В папке нет изображений поддерживаемого формата.")
        return

    scores = predict_paths(model, files)
    predicted = scores.argmax(axis=1)
    output_csv = ROOT / "custom_predictions.csv"
    with output_csv.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["image", "predicted_class", "confidence"])
        for image_path, class_id, row_scores in zip(files, predicted, scores):
            confidence = float(row_scores[class_id])
            name = classes[int(class_id)]["name"]
            print(f"{image_path.name}: {name} ({confidence:.1%})")
            writer.writerow([str(image_path), name, f"{confidence:.6f}"])
    print("Результаты сохранены:", output_csv)


def main():
    if not MODEL_PATH.is_file() or not CLASS_FILE.is_file():
        print("Сначала один раз запустите Train_Animals10.py для новой MobileNet-модели.")
        return
    model = keras.models.load_model(MODEL_PATH)
    classes = json.loads(CLASS_FILE.read_text(encoding="utf-8"))
    show_training_history()
    evaluate_saved_test(model, classes)
    choice = input("\nПуть к своему изображению или папке (Enter — закончить): ").strip().strip('"')
    if choice:
        predict_custom(model, classes, Path(choice))


if __name__ == "__main__":
    main()
