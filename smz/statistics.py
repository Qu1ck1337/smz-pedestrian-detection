"""Парные суммы по изображениям. Пустые/вырожденные оценки не заменяются нулём."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Callable
import warnings
import numpy as np
from scipy.stats import bootstrap, DegenerateDataWarning
from smz.geometry import GROUPS, LEVELS


@dataclass(frozen=True)
class ImageCounts:
    image_ids: tuple[str, ...]
    gt: np.ndarray  # image × group
    tp: np.ndarray  # image × level × group
    fp: np.ndarray  # image × level

    def __post_init__(self) -> None:
        n = len(self.image_ids)
        if not n or len(set(self.image_ids)) != n or any(not isinstance(x, str) or not x for x in self.image_ids):
            raise ValueError('Нужны уникальные непустые ID изображений')
        shapes = ((n, len(GROUPS)), (n, len(LEVELS), len(GROUPS)), (n, len(LEVELS)))
        for name, shape in zip(('gt', 'tp', 'fp'), shapes):
            value = np.asarray(getattr(self, name))
            if value.dtype.kind not in 'iu' or value.shape != shape or np.any(value < 0):
                raise ValueError(f'{name}: нужны целые неотрицательные счётчики формы {shape}')
            value = value.astype(np.int64, copy=True)
            value.setflags(write=False)
            object.__setattr__(self, name, value)
        if np.any(self.tp > self.gt[:, None, :]):
            raise ValueError('TP превышает GT')
        t, s, _, _, c = range(len(GROUPS))
        for child in (t, c):
            if np.any(self.gt[:, child] > self.gt[:, s]) or np.any(self.tp[:, :, child] > self.tp[:, :, s]):
                raise ValueError('T и C должны быть подгруппами S')
            if np.any(self.tp[:, :, s] - self.tp[:, :, child] > (self.gt[:, s] - self.gt[:, child])[:, None]):
                raise ValueError('Несогласованные TP подгрупп')

    def totals(self, indices: object) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        idx = np.asarray(indices)
        if idx.ndim != 1 or idx.dtype.kind not in 'iu' or not len(idx) or np.any(idx < 0) or np.any(idx >= len(self.image_ids)):
            raise ValueError('Нужны допустимые индексы изображений с сохранёнными повторами')
        # Advanced indexing сохраняет повторный вклад одного кадра; set/unique запрещены.
        return self.gt[idx].sum(axis=0), self.tp[idx].sum(axis=0), self.fp[idx].sum(axis=0)

    def metrics(self, indices: object) -> dict[str, float]:
        gt, tp, fp = self.totals(indices)
        n = len(np.asarray(indices))
        result = {}
        for k, level in enumerate(LEVELS):
            for j, group in enumerate(GROUPS):
                result[f'R_{group}_{level}'] = float(tp[k, j] / gt[j]) if gt[j] else float('nan')
            result[f'FPPI_{level}'] = float(fp[k] / n)
        ds = result['R_S_1280'] - result['R_S_640']
        dl = result['R_L_1280'] - result['R_L_640']
        mid = result['R_S_960'] - result['R_S_640']
        high = result['R_S_1280'] - result['R_S_960']
        result.update(delta_S=ds, delta_L=dl, G_mid=mid, G_high=high,
                      H1=ds-.10, H2_difference=ds-dl-.05, H2_double=ds-2*dl,
                      H3_gain=.5*mid-high, H3_minimum=mid-.02)
        return result


def paired_draws(n_images: int, n_resamples: int, seed: int) -> np.ndarray:
    if type(n_images) is not int or type(n_resamples) is not int or min(n_images, n_resamples) < 1:
        raise ValueError('Число кадров и повторов должно быть положительным целым')
    return np.random.default_rng(seed).integers(0, n_images, size=(n_resamples, n_images))


def bca_interval(counts: ImageCounts, metric: str, *, confidence: float = .95,
                 alternative: str = 'two-sided', resamples: int = 10000,
                 seed: int = 20261012) -> dict[str, object]:
    """SciPy BCa по индексам кадров. Один seed даёт одинаковые выборки всем метрикам.

    Сходимость хвостов/покрытие на пилоте требуют отдельной проверки.
    Status ok означает вычислимость, не доказанную достаточность выборки.
    """
    if not 0 < confidence < 1 or alternative not in ('two-sided', 'less', 'greater'):
        raise ValueError('Неверные параметры интервала')
    if type(resamples) is not int or resamples < 2:
        raise ValueError('Не менее двух повторов')
    indices = np.arange(len(counts.image_ids))
    all_metrics = counts.metrics(indices)
    if metric not in all_metrics:
        raise ValueError(f'Неизвестная метрика: {metric}')
    estimate = all_metrics[metric]
    base = {'metric': metric, 'estimate': estimate if np.isfinite(estimate) else None,
            'method': 'BCa', 'confidence': confidence, 'alternative': alternative,
            'resamples': resamples, 'seed': seed, 'lower': None, 'upper': None}
    if len(indices) < 3 or not np.isfinite(estimate):
        return dict(base, status='insufficient_data', reason='empty_group_or_fewer_than_3_images')
    invalid = 0

    def statistic(idx: np.ndarray) -> float:
        nonlocal invalid
        value = counts.metrics(idx)[metric]
        if not np.isfinite(value):
            invalid += 1
        return value

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        result = bootstrap((indices,), statistic, vectorized=False, paired=True,
                           n_resamples=resamples, batch=64, confidence_level=confidence,
                           alternative=alternative, method='BCa', rng=np.random.default_rng(seed))
    low, high = float(result.confidence_interval.low), float(result.confidence_interval.high)
    finite_bounds = ((alternative == 'less' or np.isfinite(low)) and
                     (alternative == 'greater' or np.isfinite(high)))
    distribution = result.bootstrap_distribution
    # Постоянный контраст может иметь шум порядка машинного epsilon при вычитании.
    degenerate = (np.isfinite(distribution).all() and
                  np.ptp(distribution) <= 64 * np.finfo(float).eps * max(1., abs(estimate)))
    if invalid or not np.isfinite(distribution).all() or not finite_bounds or caught or degenerate:
        return dict(base, status='insufficient_data', reason='invalid_or_degenerate_BCa',
                    invalid_statistic_calls=invalid,
                    warnings=[str(w.message) for w in caught])
    return dict(base, status='ok', lower=low if alternative != 'less' else None,
                upper=high if alternative != 'greater' else None, invalid_statistic_calls=0)
