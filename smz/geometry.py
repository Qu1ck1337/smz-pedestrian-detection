"""Геометрия в исходных пикселях; рамки внутри программы — continuous xyxy."""
from __future__ import annotations
from dataclasses import dataclass
from math import isfinite, sqrt
import numpy as np

LEVELS = (320, 640, 960, 1280)
GROUPS = ('T', 'S', 'M', 'L', 'C')


def boxes_array(values: object) -> np.ndarray:
    a = np.asarray(values, dtype=np.float64)
    if a.shape == (0,):
        a = a.reshape(0, 4)
    if a.ndim != 2 or a.shape[1] != 4 or not np.isfinite(a).all():
        raise ValueError('Рамки должны иметь форму N×4 и конечные координаты')
    if np.any(a[:, 2:] <= a[:, :2]):
        raise ValueError('Ширина и высота рамки должны быть положительными')
    return a


def groups_for_box(box: object, occluded: bool | None = None,
                   truncated: bool | None = None) -> tuple[str, ...]:
    a = boxes_array([box])[0]
    if any(v is not None and type(v) is not bool for v in (occluded, truncated)):
        raise ValueError('Атрибуты видимости: только bool или None')
    w, h = a[2:] - a[:2]
    area = w * h  # Сравнение площадей исключает лишнее округление sqrt на границе.
    group = 'S' if area < 32**2 else 'M' if area < 96**2 else 'L'
    result = [group]
    if area < 16**2:
        result.append('T')
    if group == 'S' and 44 <= h <= 56 and occluded is False and truncated is False:
        result.append('C')
    return tuple(result)


def scalabel_box_to_xyxy(box: dict[str, float]) -> list[float]:
    """Явное преобразование inclusive Box2D по правилу Scalabel box2d_to_bbox (+1).

    COCO xywh уже содержит ширину/высоту: повторно +1 к нему НЕ прибавлять.
    Источник и ограничения адаптера зафиксированы в IMPLEMENTATION.md.
    """
    if set(box) != {'x1', 'y1', 'x2', 'y2'}:
        raise ValueError('Нужны ровно координаты x1, y1, x2, y2')
    if any(type(v) not in (int, float) or not isfinite(v) for v in box.values()):
        raise ValueError('Координаты должны быть конечными числами')
    if box['x2'] < box['x1'] or box['y2'] < box['y1']:
        raise ValueError('Переставленные границы Box2D')
    return [box['x1'], box['y1'], box['x2'] + 1, box['y2'] + 1]


def legacy_bdd_box_to_xyxy(box: dict[str, float]) -> list[float]:
    """Старая BDD-конвенция: w=x2-x1, h=y2-y1, без +1 и обрезки."""
    if not isinstance(box, dict) or set(box) != {'x1', 'y1', 'x2', 'y2'}:
        raise ValueError('Нужны ровно координаты x1, y1, x2, y2')
    if any(type(v) not in (int, float) or not isfinite(v) for v in box.values()):
        raise ValueError('Координаты должны быть конечными числами')
    result = [box[k] for k in ('x1', 'y1', 'x2', 'y2')]
    boxes_array([result])
    return result


@dataclass(frozen=True)
class LetterboxMap:
    original_hw: tuple[int, int]
    content_wh: tuple[int, int]
    tensor_hw: tuple[int, int]
    ratio: float
    left: int
    top: int
    right: int
    bottom: int

    def forward(self, boxes: object) -> np.ndarray:
        a = boxes_array(boxes).copy()
        return a * self.ratio + np.array([self.left, self.top, self.left, self.top])

    def inverse(self, boxes: object, clip: bool = True) -> np.ndarray:
        a = (boxes_array(boxes).copy() - [self.left, self.top, self.left, self.top]) / self.ratio
        if clip:
            h, w = self.original_hw
            a[:, [0, 2]] = np.clip(a[:, [0, 2]], 0, w)
            a[:, [1, 3]] = np.clip(a[:, [1, 3]], 0, h)
        return a


def letterbox_map(shape: tuple[int, int], imgsz: int) -> LetterboxMap:
    if len(shape) != 2 or any(type(x) is not int or x <= 0 for x in shape):
        raise ValueError('Нужны положительные целые height и width')
    if imgsz not in LEVELS or type(imgsz) is not int:
        raise ValueError(f'imgsz должен принадлежать {LEVELS}')
    h, w = shape
    r = min(imgsz / h, imgsz / w, 1.0)
    nw, nh = max(round(w * r), 1), max(round(h * r), 1)
    dw, dh = (imgsz - nw) % 32, (imgsz - nh) % 32
    left, right = round(dw / 2 - .1), round(dw / 2 + .1)
    top, bottom = round(dh / 2 - .1), round(dh / 2 + .1)
    return LetterboxMap(shape, (nw, nh), (nh + top + bottom, nw + left + right),
                        r, left, top, right, bottom)


def prepare_image(bgr: np.ndarray, imgsz: int) -> tuple[np.ndarray, LetterboxMap]:
    """Один OpenCV INTER_LINEAR resize; uint8 BGR → FP32 RGB NCHW /255."""
    import cv2
    if not isinstance(bgr, np.ndarray) or bgr.dtype != np.uint8 or bgr.ndim != 3 or bgr.shape[2] != 3:
        raise ValueError('Ожидается uint8 BGR H×W×3')
    mapping = letterbox_map(tuple(bgr.shape[:2]), imgsz)
    image = bgr
    if mapping.content_wh != (bgr.shape[1], bgr.shape[0]):
        image = cv2.resize(image, mapping.content_wh, interpolation=cv2.INTER_LINEAR)
    image = cv2.copyMakeBorder(image, mapping.top, mapping.bottom, mapping.left,
                              mapping.right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    tensor = np.ascontiguousarray(image[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255.0
    assert tuple(tensor.shape[2:]) == mapping.tensor_hw
    return tensor, mapping


def iou_matrix(a: object, b: object) -> np.ndarray:
    aa, bb = boxes_array(a), boxes_array(b)
    wh = np.maximum(0, np.minimum(aa[:, None, 2:], bb[None, :, 2:]) -
                    np.maximum(aa[:, None, :2], bb[None, :, :2]))
    intersection = np.prod(wh, axis=2)
    areas_a = np.prod(aa[:, 2:] - aa[:, :2], axis=1)
    areas_b = np.prod(bb[:, 2:] - bb[:, :2], axis=1)
    return intersection / (areas_a[:, None] + areas_b[None, :] - intersection)
