"""Перепись BDD/Scalabel JSON без изображений, весов и инференса."""
from __future__ import annotations
from collections import Counter
from math import isfinite
from typing import Any
from smz.geometry import GROUPS, groups_for_box, scalabel_box_to_xyxy, legacy_bdd_box_to_xyxy


def census_frames(frames: list[dict[str, Any]], *, coordinate_convention: str,
                  target_category: str = 'pedestrian') -> dict[str, Any]:
    converters = {'scalabel-inclusive': scalabel_box_to_xyxy,
                  'bdd-legacy-continuous': legacy_bdd_box_to_xyxy}
    if coordinate_convention not in converters:
        raise ValueError('Требуется явная поддерживаемая конвенция; COCO сюда не подавать')
    if target_category not in ('pedestrian', 'person'):
        raise ValueError('Целевой класс pedestrian или явно подтверждённый person')
    if not isinstance(frames, list) or not frames:
        raise ValueError('Ожидается непустой список кадров')
    totals, image_counts, c_hist = Counter(), Counter(), Counter()
    excluded, categories, condition_counts = Counter(), Counter(), Counter()
    per_image, names, no_gt = [], set(), 0
    for frame in frames:
        if not isinstance(frame, dict) or not isinstance(frame.get('name'), str) or not frame['name']:
            raise ValueError('У кадра нет имени')
        name = frame['name']
        if name in names:
            raise ValueError(f'Повторный кадр: {name}')
        names.add(name)
        labels = frame.get('labels')
        if not isinstance(labels, list):
            raise ValueError(f'{name}: labels должен быть списком, включая [] для отрицательного кадра')
        size = frame.get('size')
        if size is not None and size != {'width': 1280, 'height': 720}:
            raise ValueError(f'{name}: неожиданный размер кадра')
        group_counts, c_ids, seen_ids = Counter(), [], set()
        for label in labels:
            if not isinstance(label, dict) or not isinstance(label.get('category'), str):
                raise ValueError(f'{name}: некорректный label/category')
            category = label['category']
            categories[category] += 1
            if category in ('person', 'pedestrian') and category != target_category:
                raise ValueError('Найден другой вариант целевой категории; сначала проверить схему разметки')
            if category != target_category:
                continue
            ident = label.get('id')
            if type(ident) not in (int, str) or ident == '' or str(ident) in seen_ids:
                raise ValueError(f'{name}: отсутствующий или повторный ID целевого объекта')
            seen_ids.add(str(ident))
            attributes = label.get('attributes', {})
            if not isinstance(attributes, dict):
                raise ValueError('attributes должен быть объектом')
            if any(attributes.get(k) not in (None, False) for k in ('crowd', 'ignored')):
                raise ValueError('Нужен отдельный разбор crowd/ignored перед подсчётом')
            occ, trunc = attributes.get('occluded'), attributes.get('truncated')
            box = converters[coordinate_convention](label.get('box2d', {}))
            if box[0] < 0 or box[1] < 0 or box[2] > 1280 or box[3] > 720:
                raise ValueError(f'{name}/{ident}: рамка вне 1280×720 после преобразования; проверить конвенцию')
            groups = groups_for_box(box, occ, trunc)
            group_counts.update(groups)
            h = box[3] - box[1]
            if 44 <= h <= 56:
                if 'S' not in groups:
                    excluded['height_band_not_S'] += 1
                else:
                    if 'C' in groups:
                        c_ids.append(str(ident))
                    else:
                        excluded['S_height_band_excluded_unique'] += 1
                    for key, value in (('occluded', occ), ('truncated', trunc)):
                        if value is True:
                            excluded[key+'_true'] += 1
                        elif value is None:
                            excluded[key+'_unknown'] += 1
            condition_counts[f'occluded:{occ}'] += 1
            condition_counts[f'truncated:{trunc}'] += 1
        totals.update(group_counts)
        image_counts.update(g for g in GROUPS if group_counts[g])
        c_hist[group_counts['C']] += 1
        no_gt += int(not any(group_counts[g] for g in ('S', 'M', 'L')))
        per_image.append({'name': name, 'groups': {g: group_counts[g] for g in GROUPS}, 'C_ids': c_ids})
    return {'kind': 'annotation_census_no_inference', 'coordinate_convention': coordinate_convention,
            'target_category': target_category, 'images': len(frames), 'negative_images': no_gt,
            'GT': {g: totals[g] for g in GROUPS}, 'images_with_group': {g: image_counts[g] for g in GROUPS},
            'C_objects_per_image_histogram_including_zero': dict(sorted(c_hist.items())),
            'C_exclusions': dict(excluded),
            'exclusion_reason_counts_can_overlap': True, 'categories': dict(categories),
            'visibility_counts': dict(condition_counts),
            'image_dimensions_verified_from_pixels': False,
            'actual_C_sufficiency_established': False, 'per_image': per_image}
