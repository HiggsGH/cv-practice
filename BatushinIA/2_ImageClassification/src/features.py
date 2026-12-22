from abc import ABC, abstractmethod

import cv2
import numpy as np


class FeatureExtractor(ABC):
    @abstractmethod
    def detect_and_compute(self, image: np.ndarray) -> np.ndarray:
        """Одна строка результата — один локальный дескриптор."""

    @staticmethod
    def create(name: str):
        return EXTRACTORS[name]()


class ClassicalExtractor(FeatureExtractor):
    @abstractmethod
    def create_detector(self):
        """Создаёт детектор и дескриптор OpenCV."""

    def __init__(self):
        self.detector = self.create_detector()

    def detect_and_compute(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        scale = 640 / max(gray.shape)
        if scale < 1:
            gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        _, descriptors = self.detector.detectAndCompute(gray, None)
        if descriptors is None:
            return self.convert(np.empty((0, self.detector.descriptorSize()), np.uint8))
        return self.convert(descriptors)

    def convert(self, descriptors):
        return descriptors.astype(np.float32)


class SiftExtractor(ClassicalExtractor):
    def create_detector(self):
        return cv2.SIFT_create(nfeatures=400)


class OrbExtractor(ClassicalExtractor):
    def create_detector(self):
        return cv2.ORB_create(nfeatures=400)

    def convert(self, descriptors):
        # Каждый бинарный тест ORB становится отдельной координатой для K-средних.
        return np.unpackbits(descriptors, axis=1).astype(np.float32)


class CnnExtractorBase(FeatureExtractor):
    @abstractmethod
    def build(self):
        """Возвращает свёрточную часть сети и преобразование входа."""

    def __init__(self):
        import torch

        self.network, self.preprocess = self.build()
        self.network.eval()
        torch.set_num_threads(min(4, torch.get_num_threads()))

    def detect_and_compute(self, image):
        import torch
        from PIL import Image

        rgb = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        batch = self.preprocess(rgb).unsqueeze(0)
        with torch.inference_mode():
            feature_map = self.network(batch)[0]
            channels = feature_map.shape[0]
            return feature_map.permute(1, 2, 0).reshape(-1, channels).contiguous().numpy()


class ResNet18Extractor(CnnExtractorBase):
    def build(self):
        from torch import nn
        from torchvision.models import ResNet18_Weights, resnet18

        weights = ResNet18_Weights.IMAGENET1K_V1
        model = resnet18(weights=weights)
        network = nn.Sequential(model.conv1, model.bn1, model.relu, model.maxpool,
                                model.layer1, model.layer2, model.layer3)
        return network, weights.transforms()


class SqueezeNetExtractor(CnnExtractorBase):
    def build(self):
        from torchvision.models import SqueezeNet1_1_Weights, squeezenet1_1

        weights = SqueezeNet1_1_Weights.IMAGENET1K_V1
        return squeezenet1_1(weights=weights).features, weights.transforms()


EXTRACTORS = {"sift": SiftExtractor, "orb": OrbExtractor,
              "resnet18": ResNet18Extractor, "squeezenet": SqueezeNetExtractor}
