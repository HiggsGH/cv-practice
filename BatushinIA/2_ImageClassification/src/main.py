import argparse
import csv
import logging
import os
from pathlib import Path

from threadpoolctl import threadpool_limits

from bow import BagOfWords
from data import LandmarksDataLoader, read_image
from features import EXTRACTORS


def run_train(args):
    samples = LandmarksDataLoader(args.data).load("trainval")
    logging.info("Обучение: %d фото, метод %s", len(samples), args.method)
    model = BagOfWords.create(args.method, args.words, args.classifier)
    model.fit(samples)
    model.save_model(args.model)
    logging.info("Модель сохранена: %s", args.model)


def run_test(args):
    model = BagOfWords.load_model(args.model)
    samples = LandmarksDataLoader(args.data).load("test")
    rows = []
    correct = 0
    for path, expected in samples:
        predicted, _ = model.predict(read_image(path))
        rows.append((path.relative_to(args.data), expected, predicted))
        correct += int(expected == predicted)
    print(f"Точность: {correct}/{len(rows)} = {correct / len(rows):.2%}")
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(("image", "expected", "predicted"))
            writer.writerows(rows)


def run_predict(args):
    from visualization import visualize_image_with_histogram

    model = BagOfWords.load_model(args.model)
    image = read_image(args.image)
    label, histogram = model.predict(image)
    visualize_image_with_histogram(image, histogram, label, args.output)
    print(f"Предсказанный класс: {label}\nФото и гистограмма: {args.output}")


def main():
    cache = Path(__file__).resolve().parents[1] / ".cache"
    os.environ.setdefault("TORCH_HOME", str(cache / "torch"))
    os.environ.setdefault("MPLCONFIGDIR", str(cache / "matplotlib"))
    parser = argparse.ArgumentParser(description="Классификация достопримечательностей по BoW")
    modes = parser.add_subparsers(dest="mode", required=True)
    train = modes.add_parser("train", help="обучить словарь и классификатор")
    test = modes.add_parser("test", help="оценить точность на тестовых фото")
    predict = modes.add_parser("predict", help="классифицировать одно фото")
    for mode in (train, test, predict):
        mode.add_argument("--model", type=Path, default=Path("artifacts/model.joblib"))
    for mode in (train, test):
        mode.add_argument("--data", type=Path, required=True, help="папка с trainval и test")
    train.add_argument("--method", choices=EXTRACTORS, default="sift")
    train.add_argument("--words", type=int, default=128, help="размер словаря (по умолчанию 128)")
    train.add_argument("--classifier", choices=["svm", "forest"], default="svm")
    test.add_argument("--csv", type=Path, help="сохранить таблицу ответов")
    predict.add_argument("--image", type=Path, required=True)
    predict.add_argument("--output", type=Path, default=Path("artifacts/prediction.png"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        with threadpool_limits(limits=4):
            {"train": run_train, "test": run_test, "predict": run_predict}[args.mode](args)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Ошибка: {error}\n")


if __name__ == "__main__":
    main()
