"""Однократное сопоставление person-предсказаний после NMS с GT исходного кадра."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from smz.geometry import boxes_array, iou_matrix


@dataclass(frozen=True)
class MatchResult:
    pairs: tuple[tuple[int, int], ...]  # (prediction index, pedestrian index)
    false_positives: tuple[int, ...]
    false_negatives: tuple[int, ...]
    ignored_rider: tuple[int, ...]
    below_confidence: tuple[int, ...]


def match_frame(predictions: object, scores: object, pedestrians: object,
                riders: object = (), *, confidence: float = .25,
                iou_threshold: float = .5) -> MatchResult:
    p, g, r = (boxes_array(v) for v in (predictions, pedestrians, riders))
    score = np.asarray(scores, dtype=float)
    if score.shape != (len(p),) or not np.isfinite(score).all() or np.any((score < 0) | (score > 1)):
        raise ValueError('По одной конечной вероятности [0,1] на предсказание')
    if not 0 <= confidence <= 1 or not 0 < iou_threshold <= 1:
        raise ValueError('Неверный порог confidence/IoU')
    overlaps, rider_overlaps = iou_matrix(p, g), iou_matrix(p, r)
    # При равном confidence сохраняется исходный индекс; при равном IoU — индекс GT.
    order = np.argsort(-score, kind='stable')
    available = np.ones(len(g), dtype=bool)
    pairs, fp, ignored, below = [], [], [], []
    for raw_i in order:
        i = int(raw_i)
        if score[i] < confidence:
            below.append(i)
            continue
        candidates = np.flatnonzero(available & (overlaps[i] >= iou_threshold))
        if len(candidates):
            j = int(candidates[np.argmax(overlaps[i, candidates])])
            available[j] = False
            pairs.append((i, j))
        # Даже занятый pedestrian имеет приоритет: его дубликат не скрывается rider.
        elif not np.any(overlaps[i] >= iou_threshold) and np.any(rider_overlaps[i] >= iou_threshold):
            ignored.append(i)
        else:
            fp.append(i)
    return MatchResult(tuple(pairs), tuple(fp), tuple(map(int, np.flatnonzero(available))),
                       tuple(ignored), tuple(below))
