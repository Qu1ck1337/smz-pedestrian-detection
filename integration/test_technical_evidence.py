"""Контроль сохранённых входов и рамок без модели, изображений и архива разметки."""
from __future__ import annotations

import json
import unittest
from collections import Counter
from math import isfinite
from pathlib import Path
from typing import Any


REPORTS = Path(__file__).resolve().parents[1] / "reports" / "technical"
# Условия для исходного изображения 1280 × 720, независимо от smz.geometry.
# Ключ — ширина входа, значения — высота тензора и верхнее поле.
GEOMETRY = {320: (192, 6), 640: (384, 12), 960: (544, 2), 1280: (736, 8)}


def original_box(level: int, xyxy: list[float]) -> list[float]:
    """Явно убрать поля, восстановить исходный масштаб и ограничить границами кадра."""
    if type(level) is not int or level not in GEOMETRY:
        raise ValueError("Недопустимый размер входа")
    if len(xyxy) != 4 or any(type(v) not in (int, float) or not isfinite(v) for v in xyxy):
        raise ValueError("Ожидаются четыре конечные координаты")
    if xyxy[0] >= xyxy[2] or xyxy[1] >= xyxy[3]:
        raise ValueError("Неположительный размер рамки")
    top = GEOMETRY[level][1]
    ratio = level / 1280
    return [
        min(max((v - offset) / ratio, 0), limit)
        for v, offset, limit in zip(xyxy, (0, top, 0, top), (1280, 720, 1280, 720))
    ]


class TechnicalEvidenceTests(unittest.TestCase):
    def test_inverse_known_answers_and_invalid_inputs(self) -> None:
        self.assertEqual(original_box(640, [50, 112, 60, 137]), [100, 200, 120, 250])
        self.assertEqual(original_box(960, [-2, 1, 980, 544]), [0, 0, 1280, 720])
        for level, box in ((641, [0, 0, 1, 1]), (640, [0, 0, 0, 1]),
                           (640, []), (640, [0, 0, 1, float("nan")])):
            with self.assertRaises(ValueError):
                original_box(level, box)

    def check_row(self, row: dict[str, Any]) -> None:
        """Пересчитать рамки person и проверить однозначность записанных исходов."""
        z = row["level"]
        key = (row["name"], z)
        self.assertEqual(row["shape"], [1, 3, GEOMETRY[z][0], z], key)
        people = [d for d in row["all_postnms_input_xyxy"] if d[5] == 0]
        self.assertEqual(row["scores"], [d[4] for d in people], key)
        self.assertEqual(row["boxes"], [original_box(z, d[:4]) for d in people], key)
        matches = row["matches"]
        pairs = matches["pairs"]
        pred = [i for i, _ in pairs] + matches["false_positives"] + matches["ignored_rider"]
        gt = [j for _, j in pairs] + matches["false_negatives"]
        self.assertEqual(matches["below_confidence"], [], key)
        self.assertEqual(sorted(pred), list(range(len(people))), key)
        self.assertEqual(sorted(gt), list(range(len(row["gt_ids"]))), key)
        self.assertEqual(row["fp"], len(matches["false_positives"]), key)
        # T и C входят в S и не должны повторно увеличивать общее число TP или GT.
        self.assertEqual(sum(row["tp"][1:4]), len(pairs), key)
        self.assertEqual(sum(row["gt"][1:4]), len(gt), key)

    def check_split(self, split: str, n: int, blocks: list[str]) -> None:
        folder = REPORTS / f"2026-12-01_mac_{split}"
        names = json.loads((folder / "images.json").read_text(encoding="utf-8"))["images"]
        self.assertEqual(len(names), n)
        pending = {(name, z) for name in names for z in GEOMETRY}
        boxes: Counter[int] = Counter()
        ignored: Counter[int] = Counter()
        empty: Counter[int] = Counter()
        for block in blocks:
            data = json.loads((folder / "run" / block).read_text(encoding="utf-8"))
            for row in data:
                z = row["level"]
                key = (row["name"], z)
                if key not in pending:
                    self.fail(f"Повтор или неизвестная запись {key}")
                pending.remove(key)
                self.check_row(row)
                boxes[z] += len(row["boxes"])
                ignored[z] += len(row["matches"]["ignored_rider"])
                empty[z] += not row["gt_ids"]
        self.assertEqual(len(pending), 0)
        for z in GEOMETRY:
            print(f"{split} {z} | входов {n} | рамок person {boxes[z]} | "
                  f"игнорировано по rider {ignored[z]} | кадров без GT person {empty[z]}")

    def test_pilot_recorded_inputs_boxes_and_indices(self) -> None:
        self.check_split("pilot", 1000, ["records.json"])

    def test_val_recorded_inputs_boxes_and_indices(self) -> None:
        self.check_split("val", 10000, [f"block_{i:03}.json" for i in range(100)])


if __name__ == "__main__":
    unittest.main()
