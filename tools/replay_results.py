"""Пересчитать таблицы из покадровых счётчиков и замеров без запуска детектора."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import io
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
from scipy.special import ndtri

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from smz.batch_statistics import evaluate, matrix, metrics, samples
from smz.geometry import GROUPS, LEVELS, letterbox_map
from smz.selection import choose_mode
from smz.statistics import ImageCounts
from tools.val_planning import KEYS, P, R, load_records

VAL, PILOT = ROOT / R, ROOT / P
CENSUS = ROOT / 'reports/technical/2026-11-24_data_revision/census_val.json'
SEED = 20261012


def read(path: Path) -> Any:
    return json.loads(path.read_text(encoding='utf-8'))


def compare(value: Any, reference: Any, label: str) -> None:
    """Проверить структуру и все значения с допуском на округление при расчёте BCa."""
    if isinstance(value, dict) and isinstance(reference, dict) and value.keys() == reference.keys():
        for key in value:
            compare(value[key], reference[key], f'{label}.{key}')
    elif isinstance(value, (list, tuple)) and isinstance(reference, (list, tuple)) and len(value) == len(reference):
        for i, (x, y) in enumerate(zip(value, reference)):
            compare(x, y, f'{label}[{i}]')
    elif type(value) is float and type(reference) in (float, int):
        if not math.isclose(value, reference, abs_tol=1e-10, rel_tol=0):
            raise ValueError(f'{label}: получено {value}, ожидалось {reference}')
    elif type(value) is not type(reference) or value != reference:
        raise ValueError(f'Расхождение с сохранёнными данными: {label}')


def check_record(row: dict, census: dict | None) -> None:
    """Проверить разбиение GT и предсказаний, не повторяя matching без исходных рамок."""
    name, z, hits = row['name'], row['level'], row['matches']
    ids = list(map(str, row['gt_ids']))
    found = [j for _, j in hits['pairs']]
    predictions = [i for i, _ in hits['pairs']] + hits['false_positives'] + hits['ignored_rider'] + hits['below_confidence']
    if (len(ids) != len(set(ids)) or len(ids) != sum(row['gt'][1:4])
            or len(found) != sum(row['tp'][1:4]) or row['fp'] != len(hits['false_positives'])
            or sorted(found + hits['false_negatives']) != list(range(len(ids)))
            or sorted(predictions) != list(range(len(row['boxes'])))
            or len(row['boxes']) != len(row['scores'])
            or row['shape'] != [1, 3, *letterbox_map((720, 1280), z).tensor_hw]):
        raise ValueError(f'Некорректная запись {name}, {z}')
    if census is not None:
        frame = census[name]
        critical = set(frame['C_ids'])
        if (row['gt'] != [frame['groups'][g] for g in GROUPS] or not critical.issubset(ids)
                or len(critical) != row['gt'][-1] or sum(ids[j] in critical for j in found) != row['tp'][-1]):
            raise ValueError(f'Расхождение с переписью или TP в C: {name}, {z}')


def counts(paths: list[Path], names: list[str], census: dict | None = None) -> tuple[ImageCounts, dict]:
    # Обрабатываем по одному блоку, не храним все выходы NMS в памяти.
    compact, ignored = [], {str(z): 0 for z in LEVELS}
    for path in paths:
        for row in read(path):
            check_record(row, census)
            ignored[str(row['level'])] += len(row['matches']['ignored_rider'])
            compact.append({k: row[k] for k in ('name', 'level', 'gt_ids', 'gt', 'tp', 'fp')})
    result = load_records(compact)
    if sorted(names) != list(result.image_ids):
        raise ValueError('Состав выборки не совпадает с перечнем кадров')
    return result, ignored


def group_counts(c: ImageCounts) -> dict:
    return dict(images=len(c.image_ids), negative_images=int((c.gt.sum(axis=1) == 0).sum()),
                GT=dict(zip(GROUPS, c.gt.sum(axis=0).tolist())),
                images_with_group=dict(zip(GROUPS, (c.gt > 0).sum(axis=0).tolist())),
                C_objects_per_image_histogram_including_zero=dict(Counter(map(str, c.gt[:, -1]))))


def planning(pilot: ImageCounts) -> dict:
    """Сценарий из FREEZE.md. Здесь границы нормальные, в основной серии — BCa."""
    ds, dl, mid, high = .15, .03, .11, .04
    expected = np.array([ds - .10, ds - dl - .05, ds - 2*dl, .5*mid - high, mid - .02])
    a = matrix(pilot)
    total = a.sum(axis=0, keepdims=True)
    point, jack = metrics(total), metrics(total - a)
    se0 = np.array([jack[k].std() * np.sqrt(len(a)-1) for k in KEYS])
    power, examples = {}, []
    for n in (2500, 5000, 10000):
        sums = samples(a, 2000, SEED, n)
        draws = metrics(sums)
        centered = np.column_stack([draws[k] - point[k] for k in KEYS])
        se = se0 * np.sqrt(len(a)/n)
        if not np.isfinite(centered).all() or not np.isfinite(se).all():
            raise ValueError('Неопределённый контраст в пилоте или в повторной выборке')
        passed = centered + expected > ndtri(.99)*se
        power[str(n)] = dict(zip(KEYS, passed.mean(axis=0).tolist()),
                             H2_joint=float(passed[:, 1:3].all(axis=1).mean()),
                             H3_joint=float(passed[:, 3:5].all(axis=1).mean()))
        if n == 2500:
            for i, row in enumerate(np.vstack((total, sums[:2]))):
                loss = float(metrics(row[None, :])['delta_S'][0])
                deviation = loss - float(point['delta_S'][0])
                tp = row[5:25].reshape(len(LEVELS), len(GROUPS))
                examples.append(dict(frames=int(row[-1]), S=int(row[1]), tp1280=int(tp[3, 1]),
                                     tp640=int(tp[1, 1]), loss=loss, deviation=deviation,
                                     scenario=ds+deviation if i else None))
    return dict(scenario=dict(delta_S=ds, delta_L=dl, G_mid=mid, G_high=high), power=power,
                pilot_examples=examples, pilot_se_delta_S=float(se0[0]))


def timing_stats(times: np.ndarray) -> dict:
    if (times.ndim != 2 or times.shape[1] != 2 or not len(times) or times.dtype.kind not in 'fiu'
            or not np.isfinite(times).all() or (times < 0).any() or (times[:, 0] > times[:, 1]).any()):
        raise ValueError('Ожидались пары времён 0 ≤ Ldet ≤ Lpipe')
    (d50, p50), (d95, p95) = np.quantile(times, [.50, .95], axis=0).tolist()
    return dict(n=len(times), det50=d50, det95=d95, pipe50=p50, pipe95=p95,
                over50=float(np.mean(times[:, 1] > 50)))


def timing(folder: Path, names: tuple[str, ...]) -> tuple[dict, str]:
    plan = read(folder / 'timing_plan.json')
    images, orders = plan['images'], plan['orders']
    if (len(images) != 2000 or len(set(images)) != 2000 or not set(images).issubset(names)
            or len(orders) != 3 or any(sorted(order) != list(LEVELS) for order in orders)):
        raise ValueError('Неверный план измерений')
    raw: dict[int, list[np.ndarray]] = {z: [] for z in LEVELS}
    stats: dict[str, dict] = {str(z): {} for z in LEVELS}
    stream = io.StringIO()
    writer = csv.writer(stream)
    writer.writerow(['pass', 'level_order', 'imgsz', 'image_order', 'image', 'Ldet_ms', 'Lpipe_ms'])
    for k, order in enumerate(orders, 1):
        for pos, z in enumerate(order, 1):
            a = np.load(folder / f'time_{k}_{z}.npy', allow_pickle=False)
            if a.shape != (len(images), 2):
                raise ValueError(f'Неполная серия времени: проход {k}, ширина {z}')
            stats[str(z)][str(k)] = timing_stats(a)
            raw[z].append(a)
            for i, (image, pair) in enumerate(zip(images, a), 1):
                writer.writerow([k, pos, z, i, image, *pair])
    for z in LEVELS:
        stats[str(z)]['pooled'] = timing_stats(np.concatenate(raw[z]))
    return stats, stream.getvalue()


def measurements(c: ImageCounts, results: dict) -> str:
    stream = io.StringIO()
    writer = csv.writer(stream)
    writer.writerow(['imgsz', 'metric', 'numerator', 'denominator', 'estimate', 'BCa_lo95',
                     'BCa_hi95', 'quality_lower', 'quality_upper'])
    for i, z in enumerate(LEVELS):
        for j, g in enumerate((*GROUPS, 'FPPI')):
            fp = g == 'FPPI'
            m = results[f'FPPI_{z}' if fp else f'R_{g}_{z}']
            writer.writerow([z, g, c.fp[:, i].sum() if fp else c.tp[:, i, j].sum(),
                             len(c.image_ids) if fp else c.gt[:, j].sum(),
                             m['estimate'], m['lo95'], m['hi95'],
                             m['lo_quality'] if g in ('S', 'C') else '', m['hi_quality'] if fp else ''])
    return stream.getvalue()


def measurement_rows(content: str) -> list:
    rows = csv.reader(io.StringIO(content))
    return [next(rows), *[[*row[:2], *(float(v) if v else None for v in row[2:])] for row in rows]]


def decisions(results: dict, times: dict) -> dict:
    rows = []
    for z in LEVELS:
        s, c, fp = (results[k][col] for k, col in ((f'R_S_{z}', 'lo_quality'),
                                                    (f'R_C_{z}', 'lo_quality'),
                                                    (f'FPPI_{z}', 'hi_quality')))
        rows.append(dict(imgsz=z, RS_lower=s, RC_lower=c, FPPI_upper=fp,
                         pipeline_p95_ms=times[str(z)]['pooled']['pipe95'],
                         quality_bounds_family='bonferroni_12_one_sided_alpha_0.05',
                         quality_precision_validated=None not in (s, c, fp)))
    return choose_mode(rows)


def decision_summary(result: dict) -> dict:
    # Числа проверяются по metrics и timing отдельно с допуском на машинную погрешность.
    modes = [dict(mode, reasons=[reason.split('=')[0] for reason in mode['reasons']])
             for mode in result['modes']]
    return dict(result, modes=modes)


def replay() -> tuple[dict, str, str]:
    census = read(CENSUS)
    names = list(read(VAL / 'images.json')['images'])
    pilot_names = read(PILOT / 'selection.json')['names']
    if len(names) != 10000 or len(pilot_names) != 1000 or set(names).intersection(pilot_names):
        raise ValueError('Нарушен состав или разделение train и val')
    compare(sorted(r['name'] for r in census['per_image']), sorted(names), 'перепись val')
    paths = [VAL / 'run' / f'block_{i:03}.json' for i in range(100)]
    val, ignored = counts(paths, names, {r['name']: r for r in census['per_image']})
    groups = group_counts(val)
    compare(groups, {key: census[key] for key in groups}, 'перепись групп')
    pilot, _ = counts([PILOT / 'run/records.json'], pilot_names)
    plan = planning(pilot)
    saved_plan = read(VAL / 'planning.json')
    for key in ('scenario', 'power'):
        compare(plan[key], saved_plan[key], key)

    a = matrix(val)
    prefix, index = np.unique([name.split('-')[0] for name in val.image_ids], return_inverse=True)
    pooled = np.zeros((len(prefix), a.shape[1]), dtype=np.int64)
    np.add.at(pooled, index, a)
    m = evaluate(a)
    flags = {k: m[k]['lo99'] is not None and m[k]['lo99'] > 0 for k in KEYS}
    analysis = dict(n=len(names), n_prefix=len(prefix), ignored_rider=ignored, hypotheses=flags,
                    totals=dict(gt=val.gt.sum(axis=0).tolist(), tp=val.tp.sum(axis=0).tolist(),
                                fp=val.fp.sum(axis=0).tolist()),
                    metrics=m, second_seed=evaluate(a, 10000, 20261201),
                    prefix_sensitivity=evaluate(pooled))
    saved = read(VAL / 'analysis.json')
    compare(analysis, {key: saved[key] for key in analysis}, 'analysis.json')
    record = measurements(val, m)
    compare(measurement_rows(record), measurement_rows((VAL / 'measurements.csv').read_text(encoding='utf-8')),
            'measurements.csv')
    times, latency = timing(VAL, val.image_ids)
    compare(times, read(VAL / 'timing.json'), 'timing.json')
    selection = decisions(m, times)
    compare(decision_summary(selection), decision_summary(read(VAL / 'selection.json')['mac_cpu']), 'selection.json')
    joint = {h: all(flags[k] for k in KEYS if k.startswith(h)) for h in ('H1', 'H2', 'H3')}
    return dict(groups=groups, planning=plan, analysis=analysis, timing=times,
                confirmed=joint, mac_cpu=selection), record, latency


def overall_recall(totals: dict, level: int) -> float:
    """Общая полнота без повторного включения T и C."""
    idx = [GROUPS.index(g) for g in ('S', 'M', 'L')]
    row = totals['tp'][LEVELS.index(level)]
    if any(not 0 <= row[i] <= totals['gt'][i] for i in idx):
        raise ValueError('Неверные счётчики для общей полноты')
    n = sum(totals['gt'][i] for i in idx)
    if not n:
        raise ValueError('Нет объектов S, M или L')
    return sum(row[i] for i in idx) / n


def tables(result: dict) -> str:
    """Числовые строки таблиц статьи. Все расчёты до вывода ведутся без округления."""
    groups, plan, analysis = result['groups'], result['planning'], result['analysis']
    m, times = analysis['metrics'], result['timing']
    lines = ['# Пересчёт по сохранённым данным', '',
             'Источник — покадровые счётчики пилота и val, сопоставления и замеры CPU Apple M4 Pro. '
             'Рамки заново с разметкой не сопоставлялись.', '']

    def fmt(x: float | None, digits: int = 1, factor: int = 100) -> str:
        return '—' if x is None else f'{x*factor:.{digits}f}'.replace('.', ',').replace('-', '−')

    def table(title: str, header: list, rows: list) -> None:
        lines.extend([f'## {title}', ''])
        for row in [header, ['---'] * len(header), *rows]:
            lines.append('| ' + ' | '.join(map(str, row)) + ' |')
        lines.append('')

    table('Состав val', ['Группа', 'Объекты', 'Кадры'],
          [[g, groups['GT'][g], groups['images_with_group'][g]] for g in ('S', 'M', 'L', 'T', 'C')])
    table('Мощность в заданном сценарии, %', ['Кадры', 'H1', 'H2, оба условия', 'H3, оба условия'],
          [[n, *[fmt(p[k]) for k in ('H1', 'H2_joint', 'H3_joint')]] for n, p in plan['power'].items()])
    table('Полнота, %', ['Вход', *GROUPS],
          [[z, *[fmt(m[f'R_{g}_{z}']['estimate']) for g in GROUPS]] for z in LEVELS])
    total = analysis['totals']
    lines.extend([f"Общая полнота по группам S, M и L при переходе 1280 → 640 снизилась "
                  f"с {fmt(overall_recall(total, 1280))} до {fmt(overall_recall(total, 640))} %. "
                  "Подгруппы T и C входят в S и повторно не учитываются.", ""])
    table('Разности, п. п.', ['Показатель', 'Оценка', 'Нижняя 95%', 'Верхняя 95%'],
          [[label, *[fmt(m[k][col], 2) for col in ('estimate', 'lo95', 'hi95')]]
           for k, label in zip(('delta_S', 'delta_L', 'difference', 'G_mid', 'G_high'),
                              ('ΔS', 'ΔL', 'ΔS − ΔL', 'G₁', 'G₂'))])
    table('Проверка условий, п. п.', ['Гипотеза', 'Разность', 'Оценка', 'Нижняя 99%'],
          [[k[:2], label, fmt(m[k]['estimate'], 2), fmt(m[k]['lo99'], 2)] for k, label in
           zip(KEYS, ('ΔS − 10', 'ΔS − ΔL − 5', 'ΔS − 2ΔL', '0,5G₁ − G₂', 'G₁ − 2'))])
    lines.extend([', '.join(k + (' подтверждена' if v else ' не подтверждена')
                            for k, v in result['confirmed'].items()) + '.', ''])
    rows = []
    for i, z in enumerate(LEVELS):
        c, s, fp = m[f'R_C_{z}'], m[f'R_S_{z}'], m[f'FPPI_{z}']
        rows.append([z, analysis['totals']['tp'][i][-1], fmt(c['estimate']),
                     fmt(c['lo95']) + '…' + fmt(c['hi95']), fmt(c['lo_quality']), fmt(s['lo_quality']),
                     fmt(fp['estimate'], 3, 1), fmt(fp['hi_quality'], 3, 1)])
    table('Показатели для допуска', ['Вход', 'TP в C', 'RC, %', '95% ДИ, %', 'RC нижняя, %',
                                    'RS нижняя, %', 'FPPI', 'FPPI верхняя'], rows)
    table('Задержка, три прохода вместе', ['Вход', 'Ldet P50, мс', 'Ldet P95, мс', 'Lpipe P50, мс',
                                          'Lpipe P95, мс', 'Дольше 50 мс, %'],
          [[z, *[fmt(t['pooled'][k], 1, 1) for k in ('det50', 'det95', 'pipe50', 'pipe95')],
            fmt(t['pooled']['over50'], 2)] for z, t in times.items()])
    table('P95 полного времени обработки, мс', ['Вход', 'Проход 1', 'Проход 2', 'Проход 3'],
          [[z, *[fmt(t[k]['pipe95'], 1, 1) for k in ('1', '2', '3')]] for z, t in times.items()])
    selection = result['mac_cpu']
    verdict = {'admissible_mode': f"выбран вход {selection['selected_imgsz']}",
               'no_admissible_configuration': 'нет допустимой конфигурации',
               'insufficient_data': 'недостаточно данных'}
    lines.extend(['Результат отбора на CPU Apple M4 Pro — ' + verdict[selection['status']] + '.', ''])
    table('Пример из пилота', ['Кадры', 'Объекты S', 'TP 1280', 'TP 640', 'ΔS, п. п.',
                              'Отклонение, п. п.', 'Сценарий, п. п.'],
          [[row[k] for k in ('frames', 'S', 'tp1280', 'tp640')] +
           [fmt(row[k], 2) for k in ('loss', 'deviation', 'scenario')] for row in plan['pilot_examples']])
    return '\n'.join(lines)


def save(folder: Path, outputs: dict[str, str]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name, value in outputs.items():
        path = folder / name
        if path.exists() and path.read_bytes() != value.encode('utf-8'):
            raise ValueError(f'Файл {path} уже существует и отличается. Укажите новую папку через --out')
    for name, value in outputs.items():
        path = folder / name
        if not path.exists():
            with path.open('xb') as stream:
                stream.write(value.encode('utf-8'))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('replay'), help='Папка для вывода (по умолчанию replay)')
    args = parser.parse_args()
    try:
        result, record, latency = replay()
        save(args.out, {'tables.md': tables(result), 'measurements.csv': record, 'latency.csv': latency,
                        'replay.json': json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)})
    except (OSError, EOFError, ValueError, TypeError, KeyError, IndexError, StopIteration, csv.Error) as error:
        parser.error(f'Пересчёт остановлен. {error}')
    print('Пересчёт совпал с сохранёнными сводками. Таблицы:', args.out / 'tables.md')
    print('Решения:', result['confirmed'], result['mac_cpu']['status'])


if __name__ == '__main__':
    main()
