from abc import ABC, abstractmethod
import numpy as np


class TrackerBase(ABC):
    name: str = "base"

    @abstractmethod
    def init(self, frame: np.ndarray, bbox: tuple) -> bool:
        """
        Initialize tracker on first frame.
        bbox: (x, y, w, h) in pixels.
        Returns True on success.
        """

    @abstractmethod
    def update(self, frame: np.ndarray) -> tuple[bool, tuple]:
        """
        Update tracker on new frame.
        Returns (success, bbox) where bbox is (x, y, w, h).
        On failure returns (False, last_known_bbox).
        """
