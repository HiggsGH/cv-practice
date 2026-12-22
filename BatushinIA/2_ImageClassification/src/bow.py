import logging
from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from data import read_image
from features import FeatureExtractor


class BagOfWords:
    def __init__(self, method, vocabulary, classifier):
        self.method = method
        self.extractor = FeatureExtractor.create(method)
        self.vocabulary = vocabulary
        self.classifier = classifier

    def fit(self, samples):
        if len({label for _, label in samples}) < 2:
            raise ValueError("Для обучения нужны фотографии хотя бы двух классов.")
        rng = np.random.default_rng(42)
        pool = []
        # Ограничиваем память при обучении словаря на больших коллекциях.
        for index in rng.permutation(len(samples))[:300]:
            path, _ = samples[index]
            descriptors = self.extractor.detect_and_compute(read_image(path))
            if len(descriptors):
                indices = rng.choice(len(descriptors), min(128, len(descriptors)), replace=False)
                pool.append(descriptors[indices])
        count = sum(map(len, pool))
        if count < self.vocabulary.n_clusters:
            raise ValueError(f"Для словаря мало дескрипторов ({count}). Уменьшите --words или добавьте фото.")
        logging.info("Обучение словаря на %d дескрипторах", count)
        self.vocabulary.fit(np.vstack(pool))
        histograms = []
        labels = []
        for index, (path, label) in enumerate(samples, start=1):
            histograms.append(self.histogram(read_image(path)))
            labels.append(label)
            if index % 100 == 0:
                logging.info("Гистограммы: %d/%d", index, len(samples))
        self.classifier.fit(histograms, labels)

    @classmethod
    def create(cls, method, words, classifier_name):
        if words < 1:
            raise ValueError("--words должен быть положительным.")
        vocabulary = MiniBatchKMeans(n_clusters=words, random_state=42, n_init=3)
        if classifier_name == "svm":
            classifier = SVC(kernel="rbf", C=10)
        else:
            classifier = RandomForestClassifier(n_estimators=200, random_state=42)
        return cls(method, vocabulary, classifier)

    def histogram(self, image):
        descriptors = self.extractor.detect_and_compute(image)
        words = self.vocabulary.n_clusters
        if len(descriptors) == 0:
            return np.zeros(words, dtype=np.float32)
        indices = self.vocabulary.predict(descriptors)
        return np.bincount(indices, minlength=words).astype(np.float32) / len(indices)

    def predict(self, image):
        histogram = self.histogram(image)
        label = self.classifier.predict([histogram])[0]
        return label, histogram

    def save_model(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        state = {"method": self.method, "vocabulary": self.vocabulary,
                 "classifier": self.classifier}
        with NamedTemporaryFile(dir=path.parent, delete=False) as file:
            temporary = Path(file.name)
        try:
            joblib.dump(state, temporary)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)

    @classmethod
    def load_model(cls, path: Path):
        return cls(**joblib.load(path))
