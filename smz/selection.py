"""Отбор по готовым скорректированным границам; точечный Recall не заменяет их."""
from __future__ import annotations
from math import isfinite
from typing import Any
from smz.geometry import LEVELS


def choose_mode(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if len(rows) != 4 or {r.get('imgsz') for r in rows} != set(LEVELS):
        raise ValueError('Нужны ровно четыре различных уровня 320/640/960/1280')
    assessed, passing = [], []
    any_missing = False
    for row in rows:
        reasons, missing = [], []
        checks = (('RS_lower', .85, 'min'), ('RC_lower', .85, 'min'),
                  ('FPPI_upper', .10, 'max'), ('pipeline_p95_ms', 50., 'max'))
        if row.get('quality_bounds_family') != 'bonferroni_12_one_sided_alpha_0.05':
            missing.append('не подтверждена семья скорректированных границ')
        if row.get('quality_precision_validated') is not True:
            missing.append('точность обязательных метрик не подтверждена')
        for key, limit, direction in checks:
            value = row.get(key)
            if value is None:
                missing.append(key)
                continue
            if type(value) not in (float, int) or not isfinite(value) or value < 0:
                raise ValueError(f'Некорректное значение {key}')
            if key.startswith(('RS_', 'RC_')) and value > 1:
                raise ValueError('Recall вне [0,1]')
            if (direction == 'min' and value < limit) or (direction == 'max' and value > limit):
                reasons.append(f'{key}={value} не проходит {limit}')
        any_missing |= bool(missing)
        status = 'insufficient_data' if missing else 'rejected' if reasons else 'passed'
        assessed.append({'imgsz': row['imgsz'], 'status': status, 'reasons': reasons, 'missing': missing})
        if status == 'passed':
            passing.append(row)
    best = min(passing, key=lambda r: (r['pipeline_p95_ms'], r['imgsz'])) if passing else None
    return {'status': 'admissible_mode' if best else 'insufficient_data' if any_missing else 'no_admissible_configuration',
            'selected_imgsz': best['imgsz'] if best else None, 'modes': assessed}
