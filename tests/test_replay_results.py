"""Автономные проверки пересчёта по небольшим искусственным данным."""
from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from smz.geometry import GROUPS, LEVELS, letterbox_map
from tools.replay_results import (compare, counts, decisions, group_counts, measurement_rows, overall_recall,
                                  save, timing, timing_stats)


class ReplayTest(unittest.TestCase):
    def setUp(self) -> None:
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.block = self.folder / 'sample.json'
        self.records = [dict(name='a.jpg', level=z, shape=[1, 3, *letterbox_map((720, 1280), z).tensor_hw],
                             gt_ids=[7], gt=[0, 1, 0, 0, 1], tp=[0, 1, 0, 0, 1], fp=1,
                             matches=dict(pairs=[[0, 0]], false_negatives=[], false_positives=[1],
                                          ignored_rider=[2], below_confidence=[]),
                             scores=[.8, .6, .35], boxes=[[1, 1, 12, 49]] * 3)
                        for z in reversed(LEVELS)]
        self.census = {'a.jpg': dict(groups=dict(zip(GROUPS, [0, 1, 0, 0, 1])), C_ids=['7'])}

    def test_paired_results_use_frame_once_and_exclude_rider(self) -> None:
        self.block.write_text(json.dumps(self.records))
        c, ignored = counts([self.block], ['a.jpg'], self.census)
        self.assertEqual(ignored, {str(z): 1 for z in LEVELS})
        self.assertEqual(group_counts(c)['images_with_group']['C'], 1)
        self.assertEqual(group_counts(c)['GT']['S'], 1)
        self.assertEqual(c.fp.tolist(), [[1, 1, 1, 1]])

    def test_incomplete_or_duplicate_pairs_stop_replay(self) -> None:
        for rows in (self.records[:-1], self.records + self.records[:1]):
            self.block.write_text(json.dumps(rows))
            with self.assertRaises(ValueError):
                counts([self.block], ['a.jpg'])

    def test_overall_excludes_nested_groups_and_rejects_empty_gt(self) -> None:
        totals = dict(gt=[1, 4, 3, 1, 2], tp=[[1, 3, 1, 0, 2]] * 4)
        self.assertEqual(overall_recall(totals, 1280), 4/8)
        with self.assertRaises(ValueError):
            overall_recall(dict(gt=[0]*5, tp=[[0]*5]*4), 640)

    def test_swapped_critical_id_stops_replay(self) -> None:
        self.census['a.jpg']['C_ids'] = ['8']
        self.block.write_text(json.dumps(self.records))
        with self.assertRaises(ValueError):
            counts([self.block], ['a.jpg'], self.census)

    def test_duplicate_prediction_stops_replay(self) -> None:
        self.records[0]['matches']['false_positives'] = [0]
        self.block.write_text(json.dumps(self.records))
        with self.assertRaises(ValueError):
            counts([self.block], ['a.jpg'])

    def test_combined_quantile_is_not_mean_of_pass_quantiles(self) -> None:
        names = tuple(f'f{i}.jpg' for i in range(2000))
        orders = [list(reversed(LEVELS)), list(LEVELS), list(LEVELS)]
        (self.folder / 'timing_plan.json').write_text(json.dumps(dict(images=names, orders=orders)))
        for k, pipe in enumerate((10, 50, 80), 1):
            for z in LEVELS:
                np.save(self.folder / f'time_{k}_{z}.npy', np.tile([5., pipe], (2000, 1)))
        stats, rows = timing(self.folder, names)
        self.assertEqual(stats['320']['pooled']['pipe95'], 80)
        self.assertAlmostEqual(stats['320']['pooled']['over50'], 1/3)
        first = next(csv.DictReader(io.StringIO(rows)))
        self.assertEqual((first['imgsz'], first['image'], first['Lpipe_ms']), ('1280', 'f0.jpg', '10.0'))
        self.assertEqual(len(rows.splitlines()), 24001)

    def test_invalid_times_rejected(self) -> None:
        for values in ([], [[1, 2, 3]], [[-1, 2]], [[3, 2]], [[2, np.nan]]):
            with self.assertRaises(ValueError):
                timing_stats(np.array(values))

    def test_missing_lower_bound_is_not_replaced_by_point_estimate(self) -> None:
        m = {}
        t = {}
        for z in LEVELS:
            m[f'R_S_{z}'] = dict(lo_quality=.90)
            m[f'R_C_{z}'] = dict(lo_quality=None, estimate=.99)
            m[f'FPPI_{z}'] = dict(hi_quality=.05)
            t[str(z)] = dict(pooled=dict(pipe95=20))
        self.assertEqual(decisions(m, t)['status'], 'insufficient_data')

    def test_empty_interval_and_numeric_drift_are_distinct(self) -> None:
        a = measurement_rows('width,g,estimate,lo95\n320,T,0,\n')
        b = measurement_rows('width,g,estimate,lo95\n320,T,0,0\n')
        with self.assertRaises(ValueError):
            compare(a, b, 'csv')
        compare(.1, .1 + 1e-12, 'граница')
        with self.assertRaises(ValueError):
            compare(.1, .1 + 1e-6, 'граница')

    def test_repeated_export_preserves_original_files(self) -> None:
        save(self.folder, {'test.csv': '1\r\n'})
        save(self.folder, {'test.csv': '1\r\n'})
        with self.assertRaises(ValueError):
            save(self.folder, {'test.csv': '2\r\n'})
        self.assertEqual((self.folder / 'test.csv').read_bytes(), b'1\r\n')
