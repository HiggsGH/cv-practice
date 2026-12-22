from abc import ABC, abstractmethod
from pathlib import Path

import cv2
import numpy as np


def read_image(path: Path) -> np.ndarray:
    """Читает цветное изображение OpenCV в порядке каналов BGR."""
    if not path.is_file():
        raise FileNotFoundError(f"Файл не найден: {path}")
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Не удалось прочитать изображение: {path}")
    return image


class DataLoader(ABC):
    @abstractmethod
    def load(self, split: str) -> list[tuple[Path, str]]:
        """Возвращает пары (путь, название класса) для выбранной выборки."""


class LandmarksDataLoader(DataLoader):
    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

    def __init__(self, root: Path):
        self.root = root

    def load(self, split: str) -> list[tuple[Path, str]]:
        samples = []
        for source in ("ExtDataset", "NNSUDataset"):
            folder = self.root / split / source
            if not folder.is_dir():
                continue
            for category in sorted(folder.iterdir()):
                if category.is_dir():
                    for path in sorted(category.rglob("*")):
                        if path.is_file() and path.suffix.lower() in self.extensions:
                            samples.append((path, category.name))
        if not samples:
            raise ValueError(f"Нет изображений в {self.root / split}. Проверьте путь --data.")
        return samples
