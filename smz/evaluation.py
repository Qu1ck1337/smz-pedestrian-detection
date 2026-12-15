"""Общий matching, затем разбиение найденных GT по исходным размерным группам."""
from __future__ import annotations
from typing import Any
import numpy as np
from smz.geometry import GROUPS, groups_for_box
from smz.matching import match_frame


def evaluate_frame(predictions: object, scores: object, gt: list[dict[str, Any]],
                   riders: object = ()) -> dict[str, Any]:
    """GT содержит уже преобразованные xyxy, occluded, truncated, уникальные id."""
    ids = [item.get('id') for item in gt]
    if any(type(x) not in (str, int) or x == '' for x in ids) or len(set(map(str, ids))) != len(ids):
        raise ValueError('У GT должны быть уникальные ID')
    groups = [groups_for_box(item['xyxy'], item.get('occluded'), item.get('truncated')) for item in gt]
    matches = match_frame(predictions, scores, [item['xyxy'] for item in gt], riders)
    found = {j for _, j in matches.pairs}
    total = np.array([sum(group in membership for membership in groups) for group in GROUPS],dtype=np.int64)
    tp = np.array([sum(group in groups[j] for j in found) for group in GROUPS],dtype=np.int64)
    return {'gt': total, 'tp': tp, 'fp': len(matches.false_positives), 'matches': matches}
