"""Чтение покадрового BDD100K до 28.08.2018 без изменения исходного ZIP."""
from __future__ import annotations

from copy import deepcopy
import json
from math import isfinite
from pathlib import Path, PurePosixPath
from typing import Any
from zipfile import ZipFile


def normalize_legacy_frame(payload: Any, member: str) -> dict[str, Any]:
    """Меняет только оболочку frames[0].objects → labels; сохраняет все объекты."""
    path = PurePosixPath(member)
    if path.suffix != '.json' or '..' in path.parts or path.is_absolute():
        raise ValueError('Некорректный путь JSON внутри архива')
    if not isinstance(payload, dict) or payload.get('name') not in (path.stem, path.stem + '.jpg'):
        raise ValueError(f'{member}: имя записи не совпадает с именем файла')
    frames = payload.get('frames')
    if not isinstance(frames, list) or len(frames) != 1 or not isinstance(frames[0], dict):
        raise ValueError(f'{member}: ожидается ровно один опорный кадр')
    objects = frames[0].get('objects')
    if not isinstance(objects, list):
        raise ValueError(f'{member}: objects должен быть списком, включая пустой')
    ids: set[str] = set()
    for obj in objects:
        if not isinstance(obj, dict) or not isinstance(obj.get('category'), str):
            raise ValueError(f'{member}: некорректный объект')
        ident = obj.get('id')
        if type(ident) not in (int, str) or ident == '' or str(ident) in ids:
            raise ValueError(f'{member}: некорректный или повторный ID')
        ids.add(str(ident))
        attrs = obj.get('attributes', {})
        if not isinstance(attrs, dict):
            raise ValueError(f'{member}: некорректные attributes')
        for key in ('occluded', 'truncated'):
            if attrs.get(key) is not None and type(attrs[key]) is not bool:
                raise ValueError(f'{member}: {key} должен быть bool или null')
    return {'name': path.stem + '.jpg', 'attributes': deepcopy(payload.get('attributes', {})),
            'labels': deepcopy(objects)}


def read_legacy_split(archive: Path, split: str) -> list[dict[str, Any]]:
    """Читает JSON выбранного split без распаковки файлов и фильтрации кадров."""
    if split not in ('train', 'val'):
        raise ValueError('Разрешены только train и val')
    with ZipFile(archive) as z:
        entries = [i for i in z.infolist() if not i.is_dir()]
        names = [i.filename for i in entries]
        if len(names) != len(set(names)):
            raise ValueError('Повторные пути внутри ZIP')
        selected = [i for i in entries if PurePosixPath(i.filename).parent.name == split
                    and i.filename.endswith('.json')]
        if not selected:
            raise ValueError(f'В архиве отсутствует {split}')
        result = []
        seen: set[str] = set()
        for item in sorted(selected, key=lambda i: i.filename):
            if item.file_size > 10_000_000:
                raise ValueError('Неожиданно большой покадровый JSON')
            frame = normalize_legacy_frame(json.loads(z.read(item)), item.filename)
            if frame['name'] in seen:
                raise ValueError('Повторное имя кадра')
            seen.add(frame['name'])
            result.append(frame)
        return result


def exclude_degenerate_boxes(frames: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Явное правило v4: исключить нулевые/отрицательные person/rider, сохранив аудит и кадры.

    Повторяет геометрическое условие старого label2det_v1; другие дефекты — ошибка.
    Исходный GT не изменяется. Фильтр не применяется к другим категориям/полигонам.
    """
    result, excluded = [], []
    for frame in frames:
        kept = []
        for obj in frame['labels']:
            if obj['category'] in ('person', 'rider'):
                b = obj.get('box2d', {})
                if not isinstance(b, dict) or set(b) != {'x1', 'y1', 'x2', 'y2'} or any(
                        type(v) not in (int, float) or not isfinite(v) for v in b.values()):
                    raise ValueError(f"{frame['name']}: некорректная рамка")
                if b['x1'] < 0 or b['y1'] < 0 or b['x2'] > 1280 or b['y2'] > 720:
                    raise ValueError(f"{frame['name']}: рамка вне изображения")
                if b['x2'] <= b['x1'] or b['y2'] <= b['y1']:
                    excluded.append({'name': frame['name'], 'id': obj['id'], 'category': obj['category'],
                                     'box2d': deepcopy(b), 'reason': 'nonpositive_extent'})
                    continue
            kept.append(deepcopy(obj))
        result.append({**deepcopy(frame), 'labels': kept})
    return result, excluded
